/*
    This file is a part of Stonefish.

    Stonefish is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    Stonefish is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

//
//  DDPGTestManager.h
//  Stonefish
//
//  Deep Deterministic Policy Gradient (DDPG) Reinforcement Learning Test
//  Created by Assistant on 03/02/2025.
//  Copyright(c) 2025. All rights reserved.
//

#ifndef __Stonefish__DDPGTestManager__
#define __Stonefish__DDPGTestManager__

#include <core/SimulationManager.h>
#include <core/FeatherstoneRobot.h>
#include <iostream>
#include <string>
#include <vector>
#include <tuple>
#include <memory>
#include <cmath>
#include <fstream>      // CSV日志文件
#include <chrono>       // 时间戳生成
#include <iomanip>      // 时间格式化
#include <sstream>      // 字符串流
#include <cstdlib>      // std::getenv, std::atoi
#include <cstring>      // strlen
#include <random>       // OU过程需要随机数生成

// 前向声明（Stonefish类）
namespace sf
{
    class Uniform;  // 洋流力场
}

// 清除Stonefish的宏定义，避免与ROS2冲突
#ifdef Max
#undef Max
#endif
#ifdef Min
#undef Min
#endif

// ============================================================================
// OU过程（Ornstein-Uhlenbeck）- 产生平滑的随机扰动
// ============================================================================
class OUProcess
{
public:
    OUProcess(double theta, double mu, double sigma, double clip_min, double clip_max)
        : theta_(theta), mu_(mu), sigma_(sigma),
          clip_min_(clip_min), clip_max_(clip_max), state_(mu)
    {
        std::random_device rd;
        rng_.seed(rd());
    }

    // 更新OU状态，返回新值
    double step(double dt)
    {
        // OU过程离散形式: x(t+dt) = x(t) + θ(μ - x)dt + σ√dt × N(0,1)
        std::normal_distribution<double> dist(0.0, 1.0);
        double noise = dist(rng_);
        state_ = state_ + theta_ * (mu_ - state_) * dt + sigma_ * std::sqrt(dt) * noise;
        state_ = std::max(clip_min_, std::min(clip_max_, state_));
        return state_;
    }

    void reset() { state_ = mu_; }
    double getState() const { return state_; }

    // 设置随机种子（用于可复现的测试）
    void setSeed(unsigned int seed)
    {
        rng_.seed(seed);
        state_ = mu_;
    }

    // 设置波动率
    void setSigma(double sigma) { sigma_ = sigma; }

private:
    double theta_, mu_, sigma_;
    double clip_min_, clip_max_;
    double state_;
    std::mt19937 rng_;
};

// 共享内存接口（替代ROS2）
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <semaphore.h>
#include <cstring>

// 共享内存消息格式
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

// 共享内存名称
#define SHM_STATE_NAME "/auv_state_shm"
#define SHM_ACTION_NAME "/auv_action_shm"

// ============================================================================
// AUV配置常量 - DDPG环境参数（遵循Sim2Real原则）
// ============================================================================
struct AUVConfig
{
    // -------- 推进器参数 --------
    static constexpr double THRUSTER_ORIGINAL = 105.0;          // 原始推力 [N]
    static constexpr double THRUSTER_MAX_THRUST = 210.0;        // 最大推力 [N]（优化后：2.0×原始，加快收敛）
    static constexpr double THRUSTER_FORCE_SCALE = 2.0;         // 推力缩放因子

    // -------- 浮力补偿参数 --------
    static constexpr double BUOYANCY_COMPENSATION = 0.0;          // 浮力补偿setpoint（测试：设置为0让Agent自己学习平衡）

    // -------- AUV物理参数 --------
    static constexpr double AUV_MASS = 138.507;                  // AUV质量 [kg]
    static constexpr double GRAVITY = 9.81;                      // 重力加速度 [m/s²]
    static constexpr double INITIAL_DEPTH = 4.0;                // AUV初始深度 [m]（用于BuildScenario）

    // -------- RL环境参数 --------
    static constexpr double TARGET_DEPTH_MIN = 2.0;             // 目标深度最小值 [m]
    static constexpr double TARGET_DEPTH_MAX = 10.0;            // 目标深度最大值 [m]
    // MAX_EPISODE_STEPS已移到终端奖励部分（下方）
    // 注意：MAX_TRAINING_STEPS已删除，训练终止由Python端通过共享内存控制
    static constexpr double DEPTH_TOLERANCE = 0.2;              // 目标到达容差 [m]
    static constexpr double MAX_PITCH_DEG = 85.0;               // Pitch终止阈值 [度]
    static constexpr double PITCH_PENALTY_THRESHOLD = 0.0;      // Pitch惩罚起始角度 [度]

    // -------- Episode初始参数 --------
    static constexpr double INITIAL_DEPTH_MIN = 1.0;           // 初始深度最小值 [m]（随机范围）
    static constexpr double INITIAL_DEPTH_MAX = 10.0;          // 初始深度最大值 [m]（随机范围）
    static constexpr size_t TERMINATION_GRACE_PERIOD = 10;     // Episode开始前N步不检查终止条件（物理稳定）

    // -------- 洋流扰动参数 --------
    static constexpr double CURRENT_SPEED_MIN = 0.0;           // 洋流速度最小值 [m/s]（包含无流）
    static constexpr double CURRENT_SPEED_MAX = 0.5;           // 洋流速度最大值 [m/s]（中等洋流）
    static constexpr double CURRENT_VERTICAL_MIN = -0.05;      // 垂直流最小值 [m/s]（轻微下沉）
    static constexpr double CURRENT_VERTICAL_MAX = 0.05;       // 垂直流最大值 [m/s]（轻微上浮）

    // -------- 随机扰动参数（OU过程，与RLTest保持一致）--------
    static constexpr double OU_THETA = 0.5;                    // 回归速度（越大回归均值越快）
    static constexpr double OU_MU = 0.0;                       // 长期均值（0=无偏扰动）
    static constexpr double OU_SIGMA_HORIZONTAL = 0.5;         // 水平扰动波动率 [m/s]
    static constexpr double OU_SIGMA_VERTICAL = 0.2;           // 垂直扰动波动率 [m/s]
    static constexpr double OU_CLIP_HORIZONTAL = 1.0;          // 水平扰动限幅 [m/s]
    static constexpr double OU_CLIP_VERTICAL = 0.4;            // 垂直扰动限幅 [m/s]

    // -------- Sim2Real参数：接口频率 --------
    static constexpr int PHYSICS_FREQUENCY = 100;               // 物理仿真频率 [Hz]
    static constexpr int STATE_PUBLISH_FREQUENCY = 50;          // 状态发布频率 [Hz]（匹配真实AUV控制系统）
    static constexpr int STATE_DOWNSAMPLE_FACTOR = PHYSICS_FREQUENCY / STATE_PUBLISH_FREQUENCY;  // 降采样因子（2）

    // -------- 奖励函数权重 --------
//    通过测试了解各项作用,权重先保持深度和pitch权重。
    static constexpr double REWARD_DEPTH_ERROR_WEIGHT = 3.0;    // 深度误差权重
    static constexpr double REWARD_SMOOTHNESS_WEIGHT = 0.4;     // 动作平滑性权重（平方：-weight × Δaction²）扩大两倍（0.4->0.8）
    static constexpr double REWARD_ENERGY_WEIGHT = 0.2;         // 能量消耗权重： -weight × action²（扩大四倍 0.05->0.2）
    static constexpr double REWARD_CONVERGENCE_WEIGHT = 0;     // 收敛速度奖励
    static constexpr double REWARD_PITCH_WEIGHT = 0.8;          // Pitch惩罚权重
    static constexpr double REWARD_PITCH_REFERENCE = 3.0;     // Pitch惩罚参考角度（该角度时惩罚为-1*REWARD_PITCH_WEIGHT）
    static constexpr double CONVERGENCE_ZONE = 2.0;             // 收敛区：区内无收敛奖励/惩罚

    // -------- 新增：目标距离与稳定奖励（2026-04-12） --------
    static constexpr double REWARD_TARGET_DISTANCE_MAX = 10.0;   // 目标距离奖励最大值（高斯函数峰值）
    static constexpr double REWARD_TARGET_DISTANCE_SIGMA = 0.2; // 高斯函数标准差（控制衰减速度）
    static constexpr double REWARD_DEPTH_STABILITY_WEIGHT = 5.0; // 深度稳定累积权重（log10增长）
    static constexpr double REWARD_PITCH_STABILITY_WEIGHT = 0.1;  // 姿态稳定累积权重（log10增长）
    static constexpr double REWARD_PITCH_STABILITY_THRESHOLD = 3.0; // 姿态稳定阈值（度）

/*
    static constexpr double REWARD_DEPTH_ERROR_WEIGHT = 1.0;    // 深度误差权重
    static constexpr double REWARD_SMOOTHNESS_WEIGHT = 0.8;     // 动作平滑性权重（平方：-weight × Δaction²）
    static constexpr double REWARD_ENERGY_WEIGHT = 1;         // 能量消耗权重： -weight × action²
    static constexpr double REWARD_CONVERGENCE_WEIGHT = 40;     // 收敛速度奖励
    static constexpr double REWARD_PITCH_WEIGHT = 2.0;          // Pitch惩罚权重
    static constexpr double CONVERGENCE_ZONE = 2.0;             // 收敛区：区内无收敛奖励/惩罚
*/
    // -------- 终端奖励（2026-03-13） --------
    // 通过测试了解各项作用,权重先保持深度和pitch权重。
    static constexpr double REWARD_SUCCESS = +0;            // 成功奖励
    static constexpr double REWARD_FAILURE = -0;           // 失败惩罚
    static constexpr double REWARD_BOUNDARY = -1000;           // depth越界惩罚
    static constexpr double REWARD_PITCH_FAILURE = -800;     // Pitch越界惩罚
    static constexpr size_t SUCCESS_STEPS_REQUIRED = 800;      // 成功步数要求（保持800步）
    static constexpr size_t MAX_EPISODE_STEPS = 5000;           // 最大episode步数（3000→5000）

    // -------- 🆕 多AUV训练参数（2026-04-16） --------
    static constexpr size_t MAX_NUM_AUVS = 4;                   // 最大AUV数量
    static constexpr double AUV_SPACING = 20.0;                // AUV间距 [m]（方形阵列）
    /*
    // 基于累计reward约-4000的2:1比例设计
    static constexpr double REWARD_SUCCESS = +1200.0;            // 成功奖励
    static constexpr double REWARD_FAILURE = -600.0;           // 失败惩罚
    static constexpr double REWARD_BOUNDARY = -200.0;           // 越界惩罚
    static constexpr double REWARD_PITCH_FAILURE = -200.0;     // Pitch越界惩罚

    static constexpr size_t SUCCESS_STEPS_REQUIRED = 400;      // 成功步数要求（保持400步）
    static constexpr size_t MAX_EPISODE_STEPS = 5000;           // 最大episode步数（3000→5000）
    */
};

// ============================================================================
// 课程学习：概率性平静水域配置
// ============================================================================
struct CalmWaterConfig
{
    // ===== 课程学习总开关 =====
    static constexpr bool ENABLE_CURRICULUM = true;   // 启用课程学习动态权重

    static constexpr size_t NUM_STAGES = 4;           // 阶段数量

    // Episode边界
    static constexpr size_t STAGE1_EPISODES = 50;     // 
    static constexpr size_t STAGE2_EPISODES = 90;     // 
    static constexpr size_t STAGE3_EPISODES = 110;     // 60-100

    // 各阶段OU启用概率
    static constexpr double STAGE1_PROB = 0.4;       // 50%
    static constexpr double STAGE2_PROB = 0.6;       // 40%
    static constexpr double STAGE3_PROB = 0.6;       // 30%
    static constexpr double STAGE4_PROB = 0.7;       // 20%

    // ===== 各阶段权重配置结构体 =====
    struct StageWeights
    {
        double depth_error_weight;
        double pitch_weight;
        double smoothness_weight;
        double energy_weight;
        double pitch_reference;
        double depth_tolerance;
        double target_distance_sigma;
        double depth_stability_weight;
        double pitch_stability_weight;
        double pitch_stability_threshold;
    };

    // 获取指定阶段的权重配置
    static StageWeights GetStageWeights(size_t stage);
};

// ============================================================================
// 强化学习环境接口（OpenAI Gym风格）
// 遵循Sim2Real原则：只使用传感器数据，不读取Robot真值
// ============================================================================
class DDPGEnvironment
{
public:
    // Reward分解结构体（用于CSV日志）
    struct RewardComponents
    {
        double target_distance;  // 目标距离奖励（高斯）
        double depth_stability;  // 深度稳定累积奖励
        double pitch_stability;  // 姿态稳定累积奖励
        double depth_error;      // 深度误差奖励
        double smoothness;       // 动作平滑性奖励
        double energy;           // 能量消耗奖励
        double pitch;            // Pitch惩罚
        double convergence;      // 收敛速度奖励
        double total;            // 总奖励
    };

    // 状态空间维度定义
    static constexpr size_t STATE_DIM = 7;
    // 状态布局：
    // [0]   ω_y           从IMU获取 [rad/s]
    // [1]   a_z           从IMU获取 [m/s²]
    // [2]   深度误差 (target - current) [m]
    // [3]   深度差分 (depth_t - depth_{t-1}) × 1000 [mm/frame]
    // [4]   pitch         从IMU获取 [rad]
    // [5]   last_stern    上一时刻尾部推进器动作 [-1, 1]
    // [6]   last_bow      上一时刻头部推进器动作 [-1, 1]

    // 动作空间维度定义
    static constexpr size_t ACTION_DIM = 2;
    // 动作：[stern, bow] 独立控制两个垂直推进器 [-1, 1]

    DDPGEnvironment();

    // 重置环境，返回初始状态（可指定初始深度，默认使用INITIAL_DEPTH）
    std::vector<double> reset(double target_depth, double initial_depth = AUVConfig::INITIAL_DEPTH);

    // 执行动作，返回(状态, 奖励, 完成, 信息)
    std::tuple<std::vector<double>, double, bool, std::string>
        step(const std::vector<double>& action,
             const std::vector<double>& imu_data,  // [roll,pitch,yaw,ω,a] 9维
             double current_depth);

    // 获取当前状态（不推进仿真）
    std::vector<double> get_state() const;

    // 检查episode是否活跃
    bool is_active() const { return episode_active_; }

    // 获取当前步数
    size_t get_step_count() const { return episode_step_; }

    // 重置episode
    void reset_episode();

    // 设置目标深度
    void set_target_depth(double target) { target_depth_ = target; }

    // 获取目标深度
    double get_target_depth() const { return target_depth_; }

    // 获取累积奖励（用于调试）
    double get_cumulative_reward() const { return cumulative_reward_; }
    size_t GetEpisodeCount() const { return episode_count_; }

    // 获取最后一次step的reward components（用于CSV日志）
    const RewardComponents& get_last_reward_components() const { return last_reward_components_; }

    // 🆕 获取最后一次episode的终止原因
    const std::string& get_terminal_info() const { return last_terminal_info_; }

    // 🆕 课程学习：设置当前阶段的动态权重
    void set_current_weights(const CalmWaterConfig::StageWeights& weights) {
        current_weights_ = weights;
    }

private:
    // 从IMU数据中提取角速度和加速度（遵循Sim2Real）
    // imu_data: [roll, pitch, yaw, ω_x, ω_y, ω_z, a_x, a_y, a_z]
    std::vector<double> extract_state_from_imu(const std::vector<double>& imu_data,
                                                 double current_depth);

    // 计算奖励
    double compute_reward(double depth_error,
                         const std::vector<double>& action,
                         const std::vector<double>& imu_data);  // 移除const，因为要修改last_reward_components_

    // 检查终止条件
    bool check_termination(const std::vector<double>& imu_data) const;

    // 状态变量
    double target_depth_;
    double current_depth_;
    double last_depth_;
    std::vector<double> last_action_;
    std::vector<double> current_state_;

    // Episode管理
    bool episode_active_;
    size_t episode_step_;
    size_t episode_count_;              // Episode计数器
    size_t consecutive_success_steps_;  // 连续成功步数（用于判定收敛）
    size_t consecutive_stable_pitch_steps_;  // 连续姿态稳定步数（<5°，全程跟踪）

    // 统计信息
    double cumulative_reward_;

    // Reward分解记录（最后一次step的reward components）
    RewardComponents last_reward_components_;

    // 🆕 保存最后一次episode的终止原因
    std::string last_terminal_info_;

    // 🆕 课程学习：当前阶段的动态权重（由DDPGTestManager设置）
    CalmWaterConfig::StageWeights current_weights_;
};

class DDPGTestManager : public sf::SimulationManager
{
public:
    DDPGTestManager(sf::Scalar stepsPerSecond);

    // 析构函数
    ~DDPGTestManager();

    // 初始化Reward日志文件
    void InitRewardLog();

    // 🆕 保存C++端训练参数到txt文件
    void SaveTrainingConfig();

    void BuildScenario();
    void SimulationStepCompleted(sf::Scalar timeStep);

    // ========== 传感器数据获取接口（遵循Sim2Real） ==========

    // 获取当前深度（允许的例外：从Robot位置读取）
    double GetCurrentDepth(size_t auv_id = 0) const;  // 🆕 多AUV支持：指定AUV ID

    // 获取当前Pitch角度 [度]
    double GetCurrentPitch(size_t auv_id = 0) const;  // 🆕 多AUV支持：指定AUV ID

    // 获取IMU数据（9维：[roll,pitch,yaw,ω_x,ω_y,ω_z,a_x,a_y,a_z]）
    std::vector<double> getIMUData(size_t auv_id = 0) const;  // 🆕 多AUV支持：指定AUV ID

    // 设置推进器动作
    void SetThrusterAction(const std::vector<double>& action, size_t auv_id = 0);  // 🆕 多AUV支持：指定AUV ID

    // ========== Episode管理接口 ==========

    // 启动新episode
    void StartEpisode(double target_depth);

    // 重置当前episode
    void ResetEpisode();

    // 重置AUV物理状态（随机初始深度），返回随机深度值
    double ResetAUVPhysics(size_t auv_id);  // 🆕 多AUV支持：指定AUV ID

    // 检查episode是否活跃（多AUV模式：检查是否有任意AUV活跃）
    bool IsEpisodeActive() const {
        if (rl_envs_.empty()) return false;
        for (const auto& env : rl_envs_) {
            if (env->is_active()) return true;
        }
        return false;
    }

    // 获取当前episode步数（返回第一个AUV的步数，用于日志）
    size_t GetEpisodeStep() const { return rl_envs_.empty() ? 0 : rl_envs_[0]->get_step_count(); }

    // 获取episode总数（返回第一个AUV的episode计数，用于日志）
    size_t GetEpisodeCount() const { return rl_envs_.empty() ? 0 : rl_envs_[0]->GetEpisodeCount(); }

    // 获取训练时长（秒）
    double GetTrainingDuration() const {
        auto now = std::chrono::steady_clock::now();
        std::chrono::duration<double> duration = now - training_start_time_;
        return duration.count();
    }

    // 获取当前累积reward（返回第一个AUV的累积reward，用于日志）
    double GetCumulativeReward() const {
        return rl_envs_.empty() ? 0.0 : rl_envs_[0]->get_cumulative_reward();
    }

    // ========== RL环境访问 ==========

    // 获取指定AUV的RL环境指针（用于调试）
    DDPGEnvironment* GetRLEnvironment(size_t auv_id = 0) {
        return auv_id < rl_envs_.size() ? rl_envs_[auv_id].get() : nullptr;
    }

    // 获取当前状态（7维）
    std::vector<double> GetState() const;

    // 执行动作
    std::tuple<std::vector<double>, double, bool, std::string> StepRL(
        const std::vector<double>& action);

    // ========== 共享内存接口 ==========

    // 初始化共享内存
    void InitSharedMemory();

    // 发布状态到共享内存
    void PublishToSharedMemory(const std::vector<double>& state,
                               double reward,
                               bool done,
                               int32_t episode_step,
                               size_t auv_id = 0);

    // 从共享内存读取动作
    bool ReadActionFromSharedMemory(std::vector<double>& action, size_t auv_id = 0);

    // 获取目标深度（返回第一个AUV的目标深度，用于日志）
    double GetTargetDepth() const { return rl_envs_.empty() ? 0.0 : rl_envs_[0]->get_target_depth(); }

    // ========== 随机扰动控制接口（OU过程）==========

    // 启用/禁用随机扰动
    void EnableRandomPerturbation(bool enable);

    // 查询扰动状态
    bool IsRandomPerturbationEnabled() const;

    // 获取当前扰动值
    void GetCurrentPerturbation(double& horizontal, double& vertical) const;

    // 🆕 课程学习：概率性平静水域
    double GetOUEnableProbability() const;
    double GenerateRandomOUIntensity() const;
    size_t GetCurrentStage() const;  // 返回当前课程阶段 (1-4)

private:
    // 上一帧深度（用于计算depth_dot）
    double last_depth_;
    double current_pitch_;            // 当前pitch角度（度）
    bool first_frame_;

    // 🆕 多AUV模式：每个AUV独立的共享内存
    std::vector<SharedAUVState*> shared_states_;
    std::vector<SharedAUVAction*> shared_actions_;
    std::vector<int> shm_state_fds_;
    std::vector<int> shm_action_fds_;

    // 最后的action（用于保持控制信号）- 每个AUV独立
    std::vector<std::vector<double>> last_actions_;

    // 状态发布帧计数器（用于降采样）
    int state_publish_frame_count_;

    // CSV日志文件（Reward分解记录）
    std::ofstream reward_log_file_;
    bool reward_log_enabled_;
    std::string reward_log_filename_;

    // 🆕 多AUV模式：每个AUV独立的日志文件
    std::vector<std::ofstream> reward_log_files_;
    std::vector<std::string> reward_log_filenames_;

    // 训练统计
    std::chrono::time_point<std::chrono::steady_clock> training_start_time_;

    // 洋流力场（用于动态设置随机洋流）
    sf::Uniform* ocean_current_field_;

    // 随机扰动（OU过程）
    OUProcess* ou_horizontal_;
    OUProcess* ou_vertical_;
    bool perturbation_enabled_;

    // 信号量（用于同步）
    sem_t* state_sem_;
    sem_t* action_sem_;

    // 🆕 多AUV支持（2026-04-16）
    size_t num_aucs_;                                  // AUV数量（从环境变量NUM_AUVS读取）
    std::vector<sf::FeatherstoneRobot*> auv_robots_;  // 多个AUV机器人指针
    std::vector<std::unique_ptr<DDPGEnvironment>> rl_envs_;  // 多个RL环境实例
    size_t current_auv_id_;                            // 当前正在控制的AUV ID
};

#endif
