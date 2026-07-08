/*
 * Bridge Node
 *
 * 作用：在DDPGTest（clang++编译）和ROS2（g++编译）之间建立通信桥梁
 *
 * 架构：
 * - 读取DDPGTest写入的共享内存（state, reward, done）
 * - 发布到ROS2话题 /auv_state
 * - 订阅ROS2话题 /auv_action
 * - 写入到共享内存（DDPGTest读取）
 *
 * 编译：使用g++（与ROS2兼容）
 */

#include <rclcpp/rclcpp.hpp>
#include <auv_msgs/msg/auv_state.hpp>
#include <auv_msgs/msg/auv_action.hpp>
#include <auv_msgs/srv/episode_control.hpp>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <chrono>
#include <thread>
#include <algorithm>
#include <array>
#include <vector>
#include <cstdlib>  // getenv

// 共享内存消息格式（必须与DDPGTest中的定义完全一致）
struct SharedAUVState
{
    double state[7];         // 7维状态空间
    double reward;           // 奖励值
    bool done;               // Episode结束标志
    int32_t episode_step;    // 当前步数
    bool training_complete;  // 训练完成信号（Python → C++）
    uint8_t auv_id;          // 🆕 AUV标识符（多AUV支持）
};

struct SharedAUVAction
{
    double thrust[2];        // 2维动作空间 [stern, bow]
    bool ready;              // 新动作可用标志
    bool applied;            // 动作已被应用
    bool training_complete;  // 训练完成信号（Python → C++）
    uint8_t auv_id;          // 🆕 AUV标识符（多AUV支持）
};

// 共享内存名称前缀
#define SHM_STATE_NAME_PREFIX "/auv_state_shm_"
#define SHM_ACTION_NAME_PREFIX "/auv_action_shm_"

class BridgeNode : public rclcpp::Node
{
public:
    BridgeNode()
    : Node("auv_bridge_node"),
      num_aucs_(1)  // 默认1个AUV
    {
        // 🆕 读取NUM_AUVS环境变量
        const char* num_aucs_env = std::getenv("NUM_AUVS");
        if (num_aucs_env != nullptr)
        {
            num_aucs_ = std::atoi(num_aucs_env);
            if (num_aucs_ < 1) num_aucs_ = 1;
            if (num_aucs_ > 16) num_aucs_ = 16;  // 限制最大值
        }
        RCLCPP_INFO(this->get_logger(), "Multi-AUV mode: %d AUV(s)", num_aucs_);

        // 初始化共享内存
        InitSharedMemory();

        // 创建ROS2发布者
        state_pub_ = this->create_publisher<auv_msgs::msg::AUVState>("/auv_state", 10);

        // 创建ROS2订阅者
        action_sub_ = this->create_subscription<auv_msgs::msg::AUVAction>(
            "/auv_action", 10,
            std::bind(&BridgeNode::ActionCallback, this, std::placeholders::_1)
        );

        // 创建Episode服务
        episode_srv_ = this->create_service<auv_msgs::srv::EpisodeControl>(
            "/episode_control",
            std::bind(&BridgeNode::EpisodeControlCallback, this,
                     std::placeholders::_1, std::placeholders::_2)
        );

        RCLCPP_INFO(this->get_logger(), "Bridge Node initialized");
        RCLCPP_INFO(this->get_logger(), "Publishing on: /auv_state");
        RCLCPP_INFO(this->get_logger(), "Subscribing on: /auv_action");
        RCLCPP_INFO(this->get_logger(), "Service: /episode_control");
    }

    ~BridgeNode()
    {
        // 🆕 清理所有AUV的共享内存
        for (size_t i = 0; i < shared_states_.size(); i++)
        {
            if (shared_states_[i])
            {
                munmap(shared_states_[i], sizeof(SharedAUVState));
            }
            if (shared_actions_[i])
            {
                munmap(shared_actions_[i], sizeof(SharedAUVAction));
            }
        }

        for (size_t i = 0; i < shm_state_fds_.size(); i++)
        {
            if (shm_state_fds_[i] != -1)
            {
                close(shm_state_fds_[i]);
            }
            if (shm_action_fds_[i] != -1)
            {
                close(shm_action_fds_[i]);
            }
        }

        RCLCPP_INFO(this->get_logger(), "Shared memory cleaned up");
    }

    void Run()
    {
        // 主循环：读取所有AUV的共享内存并发布到ROS2
        rclcpp::Rate rate(100);  // 100Hz

        int print_counter = 0;
        const int PRINT_INTERVAL = 10;  // 每10次循环打印一次（0.1秒）

        while (rclcpp::ok())
        {
            // 🆕 读取所有AUV的状态
            for (size_t auv_id = 0; auv_id < num_aucs_; auv_id++)
            {
                if (ReadStateFromSharedMemory(auv_id))
                {
                    // 发布到ROS2
                    PublishState(auv_id);
                }
            }

            // 调试输出（每0.1秒一次，只打印AUV0）
            if (++print_counter >= PRINT_INTERVAL)
            {
                print_counter = 0;
                PrintStateDebug(0);  // 只打印AUV0避免刷屏
                PrintStateDebug(1);  
                PrintStateDebug(2);  
                PrintStateDebug(3);
            }

            // 处理ROS2回调（服务、订阅）
            // 使用spin_once避免阻塞
            rclcpp::spin_some(this->get_node_base_interface());

            rate.sleep();
        }
    }

private:
    void InitSharedMemory()
    {
        // 🆕 多AUV模式：为每个AUV创建独立的共享内存连接
        shm_state_fds_.resize(num_aucs_);
        shm_action_fds_.resize(num_aucs_);
        shared_states_.resize(num_aucs_);
        shared_actions_.resize(num_aucs_);

        for (size_t i = 0; i < num_aucs_; i++)
        {
            // 生成共享内存名称（与C++端一致）
            std::string state_name = std::string(SHM_STATE_NAME_PREFIX) + std::to_string(i);
            std::string action_name = std::string(SHM_ACTION_NAME_PREFIX) + std::to_string(i);

            // 打开共享内存（由DDPGTest创建）
            shm_state_fds_[i] = shm_open(state_name.c_str(), O_RDONLY, 0666);
            shm_action_fds_[i] = shm_open(action_name.c_str(), O_RDWR, 0666);

            if (shm_state_fds_[i] == -1 || shm_action_fds_[i] == -1)
            {
                RCLCPP_ERROR(this->get_logger(), "Failed to open shared memory for AUV%zu. Make sure DDPGTest is running!", i);
                return;
            }

            // 映射共享内存
            shared_states_[i] = static_cast<SharedAUVState*>(mmap(nullptr, sizeof(SharedAUVState),
                                                                     PROT_READ, MAP_SHARED, shm_state_fds_[i], 0));
            shared_actions_[i] = static_cast<SharedAUVAction*>(mmap(nullptr, sizeof(SharedAUVAction),
                                                                      PROT_READ | PROT_WRITE, MAP_SHARED, shm_action_fds_[i], 0));

            if (shared_states_[i] == MAP_FAILED || shared_actions_[i] == MAP_FAILED)
            {
                RCLCPP_ERROR(this->get_logger(), "Failed to mmap shared memory for AUV%zu", i);
                shared_states_[i] = nullptr;
                shared_actions_[i] = nullptr;
                return;
            }
        }

        RCLCPP_INFO(this->get_logger(), "Shared memory connected for %d AUV(s)", num_aucs_);
    }

    bool ReadStateFromSharedMemory(size_t auv_id)
    {
        if (auv_id >= shared_states_.size() || !shared_states_[auv_id])
            return false;

        // 从共享内存读取状态
        SharedAUVState* state = shared_states_[auv_id];
        std::copy(std::begin(state->state), std::end(state->state),
                  current_state_.state.begin());
        current_state_.reward = state->reward;
        current_state_.done = state->done;

        return true;
    }

    void PublishState(size_t auv_id)
    {
        auto msg = auv_msgs::msg::AUVState();
        msg.state = current_state_.state;
        msg.reward = current_state_.reward;
        msg.done = current_state_.done;
        msg.auv_id = auv_id;  // 🆕 设置AUV标识符

        state_pub_->publish(msg);
    }

    void PrintStateDebug(size_t auv_id)
    {
        if (auv_id >= shared_states_.size() || !shared_states_[auv_id])
            return;

        // 7维状态布局：
        // [0]   ω_y           y轴角速度       rad/s
        // [1]   a_z           z轴线加速度     m/s²
        // [2]   深度误差      (target - depth) m
        // [3]   深度差分      (depth_dot)     m/s
        // [4]   pitch         俯仰角          rad
        // [5]   last_stern    上一时刻尾部推进器动作 [-1, 1]
        // [6]   last_bow      上一时刻头部推进器动作 [-1, 1]

        SharedAUVState* state = shared_states_[auv_id];
        printf("[Bridge] AUV%zu State: [ω_y=%+7.3f, a_z=%+7.3f, d_err=%+7.3f, d_dot=%+7.3f, pitch=%+7.3f, lst=%+7.3f, lbow=%+7.3f] R=%+8.2f done=%d step=%d\n",
               auv_id,
               state->state[0], state->state[1], state->state[2],
               state->state[3], state->state[4], state->state[5],
               state->state[6],
               current_state_.reward, current_state_.done,
               state->episode_step);

        // 计算当前深度：depth_error = target - current => current = target - depth_error
        double target_depth = 5.0;  // 已知目标深度
        double current_depth = target_depth - state->state[2];

        printf("[Bridge] AUV%zu Depth: target=%+6.2fm, current=%+6.2fm, error=%+6.2fm\n",
               auv_id, target_depth, current_depth, state->state[2]);
    }

    void ActionCallback(const auv_msgs::msg::AUVAction::SharedPtr msg)
    {
        size_t auv_id = msg->auv_id;

        // 🆕 检查auv_id是否有效
        if (auv_id >= shared_actions_.size() || !shared_actions_[auv_id])
        {
            RCLCPP_WARN(this->get_logger(), "Invalid auv_id: %d (max: %zu)", msg->auv_id, shared_actions_.size() - 1);
            return;
        }

        // 检查训练完成信号
        if (msg->training_complete)
        {
            RCLCPP_INFO(this->get_logger(), "[BRIDGE] Received training complete signal from Python");
            shared_actions_[auv_id]->training_complete = true;
            // 不需要返回，继续处理最后的动作
        }

        // 只在action真正改变时才更新共享内存
        // 这样DDPGTest可以保持使用最后一个有效的action
        static std::vector<std::array<double, 2>> last_sent_actions(16, {999.0, 999.0});  // 支持最多16个AUV

        double new_action[2] = {msg->thrust[0], msg->thrust[1]};
        double action_diff = std::abs(new_action[0] - last_sent_actions[auv_id][0]) +
                            std::abs(new_action[1] - last_sent_actions[auv_id][1]);

        if (action_diff < 0.001)
        {
            // Action没变化，不更新共享内存
            // DDPGTest会继续使用last_action_
            return;
        }

        // Action改变了，更新共享内存
        SharedAUVAction* action = shared_actions_[auv_id];
        action->thrust[0] = new_action[0];  // stern
        action->thrust[1] = new_action[1];  // bow
        action->ready = true;
        action->applied = false;
        action->auv_id = auv_id;
        last_sent_actions[auv_id][0] = new_action[0];
        last_sent_actions[auv_id][1] = new_action[1];

        // DEBUG: 打印写入的action
        RCLCPP_INFO(get_logger(), "Updated shared memory action: auv_id=%d, stern=%.3f, bow=%.3f",
                    msg->auv_id, new_action[0], new_action[1]);
    }

    void EpisodeControlCallback(
        const std::shared_ptr<auv_msgs::srv::EpisodeControl::Request> request,
        std::shared_ptr<auv_msgs::srv::EpisodeControl::Response> response)
    {
        // 注意：实际的episode控制由DDPGTest内部处理
        // 这个服务只是一个占位符，因为Python训练节点需要它

        RCLCPP_INFO(this->get_logger(), "Received episode control command: %s", request->command.c_str());

        response->success = true;
        response->message = "Episode control forwarded (DDPGTest handles internally)";
    }

private:
    // 🆕 多AUV支持
    size_t num_aucs_;  // AUV数量

    // 共享内存（每个AUV独立）
    std::vector<int> shm_state_fds_;
    std::vector<int> shm_action_fds_;
    std::vector<SharedAUVState*> shared_states_;
    std::vector<SharedAUVAction*> shared_actions_;

    // 当前状态缓存
    struct
    {
        std::array<double, 7> state;
        double reward;
        bool done;
    } current_state_;

    // ROS2接口
    rclcpp::Publisher<auv_msgs::msg::AUVState>::SharedPtr state_pub_;
    rclcpp::Subscription<auv_msgs::msg::AUVAction>::SharedPtr action_sub_;
    rclcpp::Service<auv_msgs::srv::EpisodeControl>::SharedPtr episode_srv_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    auto bridge_node = std::make_shared<BridgeNode>();

    try
    {
        bridge_node->Run();
    }
    catch (const std::exception& e)
    {
        RCLCPP_ERROR(rclcpp::get_logger("main"), "Exception: %s", e.what());
        return 1;
    }

    rclcpp::shutdown();
    return 0;
}
