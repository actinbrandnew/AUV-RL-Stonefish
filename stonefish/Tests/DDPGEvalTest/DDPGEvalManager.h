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
//  DDPGEvalManager.h
//  Stonefish
//
//  DDPG模型评估测试（纯推理模式，独立于训练代码）
//  Created by Assistant on 03/20/2026.
//

#ifndef __Stonefish__DDPGEvalManager__
#define __Stonefish__DDPGEvalManager__

#include <core/SimulationManager.h>
#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <cmath>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <random>           // OUProcess需要随机数生成

namespace sf
{
    class Uniform;  // 洋流力场
}

// ============================================================================
// 测试配置
// ============================================================================

// 测试模式枚举
enum class TestMode
{
    TEST_MODE_NONE = 0,                      // 正常调参模式
    TEST_MODE_NO_CURRENT_7M = 1,             // 无洋流，目标深度7m（基准测试）
    TEST_MODE_NO_CURRENT_2M = 2,             // 无洋流，目标深度2m（浅水测试）
    TEST_MODE_OU_PERTURBATION_LARGE_7M = 3, // OU随机扰动（大波动），目标7m
    TEST_MODE_OU_PERTURBATION_SMALL_7M = 4  // OU随机扰动（小波动），目标7m
};

// 测试配置结构体
struct TestConfig
{
    double target_depth;           // 目标深度 [m]
    double horizontal_current;     // 水平洋流速度 [m/s]（模式1-2使用）
    double vertical_current;       // 垂直洋流速度 [m/s]（模式1-2使用）
    double duration;               // 测试时长 [s]
    bool use_ou_perturbation;      // 是否使用OU随机扰动（模式3-4使用）
    double ou_sigma_horizontal;    // OU水平扰动波动率 [m/s]
    double ou_sigma_vertical;      // OU垂直扰动波动率 [m/s]
    unsigned int ou_seed_horizontal; // OU水平扰动随机种子
    unsigned int ou_seed_vertical;   // OU垂直扰动随机种子

    static TestConfig GetConfig(TestMode mode)
    {
        switch (mode)
        {
            case TestMode::TEST_MODE_NONE:
                return {4.0, 0.0, 0.0, 0.0, false, 0.0, 0.0, 0, 0};
            case TestMode::TEST_MODE_NO_CURRENT_7M:
                return {7.0, 0.0, 0.0, 60.0, false, 0.0, 0.0, 0, 0};
            case TestMode::TEST_MODE_NO_CURRENT_2M:
                return {2.0, 0.0, 0.0, 60.0, false, 0.0, 0.0, 0, 0};
            case TestMode::TEST_MODE_OU_PERTURBATION_LARGE_7M:
                // 大波动：使用AUVConfig中的OU参数
                return {7.0, 0.0, 0.0, 60.0, true,
                        0.5,  // OU_SIGMA_HORIZONTAL
                        0.2,  // OU_SIGMA_VERTICAL
                        42, 43};  // 固定种子（与RLTest相同）
            case TestMode::TEST_MODE_OU_PERTURBATION_SMALL_7M:
                // 小波动：减半的波动率
                return {7.0, 0.0, 0.0, 60.0, true,
                        0.25, // OU_SIGMA_HORIZONTAL / 2
                        0.1,  // OU_SIGMA_VERTICAL / 2
                        44, 45};  // 不同种子
            default:
                return {4.0, 0.0, 0.0, 0.0, false, 0.0, 0.0, 0, 0};
        }
    }
};

// 从环境变量获取测试模式
inline TestMode GetTestMode()
{
    const char* env_mode = std::getenv("DDPG_TEST_MODE");
    if (env_mode != nullptr)
    {
        int mode = std::atoi(env_mode);
        if (mode >= 0 && mode <= 4)
        {
            return static_cast<TestMode>(mode);
        }
    }
    return TestMode::TEST_MODE_OU_PERTURBATION_LARGE_7M;  // 默认使用模式3
}

// 从环境变量获取模型路径
inline std::string GetModelPath()
{
    const char* env_path = std::getenv("DDPG_MODEL_PATH");
    if (env_path != nullptr && strlen(env_path) > 0)
    {
        return std::string(env_path);
    }
    return std::string("/home/jacobi/ros2_ws/src/auv_training/models/ddpg_model_final.zip");
}

// ============================================================================
// AUV配置常量
// ============================================================================

struct AUVConfig
{
    // 推进器参数
    static constexpr double THRUSTER_MAX_THRUST = 210.0;    // 最大推力 [N]

    // 浮力补偿
    static constexpr double BUOYANCY_COMPENSATION = 0.0;    // 让DDPG自己学习

    // 初始深度
    static constexpr double INITIAL_DEPTH = 4.0;            // AUV初始深度 [m]（训练用）
    static constexpr double EVAL_INITIAL_DEPTH = 8.0;       // Eval测试初始深度 [m]

    // 深度安全边界（保护模式）
    static constexpr double DEPTH_SAFETY_MIN = 1.0;         // 安全深度下限 [m]
    static constexpr double DEPTH_SAFETY_MAX = 10.0;        // 安全深度上限 [m]

    // 物理频率
    static constexpr int PHYSICS_FREQUENCY = 100;           // 物理仿真频率 [Hz]
    static constexpr int STATE_PUBLISH_FREQUENCY = 50;      // 状态发布频率 [Hz] (与PID一致)
    static constexpr int STATE_DOWNSAMPLE_FACTOR = PHYSICS_FREQUENCY / STATE_PUBLISH_FREQUENCY;  // = 2
};

// ============================================================================
// 环境变量辅助函数
// ============================================================================

inline TestMode GetTestMode();
inline std::string GetModelPath();

// ============================================================================
// 共享内存结构（与训练代码兼容）
// ============================================================================

#define SHM_STATE_NAME "/auv_state_shm"
#define SHM_ACTION_NAME "/auv_action_shm"

struct SharedAUVState
{
    double state[7];           // 7维状态空间
    double reward;             // 奖励值
    bool done;                 // Episode结束标志
    int32_t episode_step;      // 当前步数
    volatile bool ready;       // C++设置：新状态就绪 (volatile防止编译器缓存)
    volatile bool applied;     // Python设置：已读取状态 (volatile防止编译器缓存)
};

struct SharedAUVAction
{
    double thrust[2];         // 2维动作空间 [stern, bow]
    volatile bool ready;       // 动作是否就绪 (volatile防止编译器缓存)
    volatile bool applied;     // 动作是否已应用 (volatile防止编译器缓存)
    bool training_complete;    // 训练/测试完成信号
};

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
        state_ = mu_;  // 重置状态到均值
    }

    // 设置波动率（用于不同扰动强度的测试）
    void setSigma(double sigma) { sigma_ = sigma; }

private:
    double theta_, mu_, sigma_;
    double clip_min_, clip_max_;
    double state_;
    std::mt19937 rng_;
};

// ============================================================================
// 同步状态机枚举
// ============================================================================
enum class SyncState
{
    IDLE,           // 可以发布新状态
    WAIT_ACK,       // 等待Python确认(applied=1)
    WAIT_ACTION,    // 等待Python动作(action.ready=1)
    WAIT_TIME       // 等待20ms时间间隔
};

// ============================================================================
// DDPGEvalManager - 纯测试管理器
// ============================================================================

class DDPGEvalManager : public sf::SimulationManager
{
public:
    DDPGEvalManager(sf::Scalar stepsPerSecond);
    ~DDPGEvalManager();

    void BuildScenario();

    // 测试控制
    void StartTest(TestMode mode);
    bool IsTestActive() const { return test_active_; }
    double GetTestTime() const { return getSimulationTime() - test_start_time_; }

    // 传感器数据获取（public for UI access）
    double GetCurrentDepth() const;

    // 获取当前Pitch角度 [度]
    double GetCurrentPitch() const;

protected:
    void SimulationStepCompleted(sf::Scalar timeStep);

private:
    std::vector<double> getIMUData() const;

    // 推进器控制
    void SetThrusterAction(const std::vector<double>& action);

    // 共享内存接口
    void InitSharedMemory();
    void PublishToSharedMemory(const std::vector<double>& state, double reward, bool done, int32_t step);
    bool ReadActionFromSharedMemory(std::vector<double>& action);

    // 同步状态机
    void SyncStateMachine();
    void PublishLatestState();
    bool CheckTimeConstraint();

    // 数据记录
    void LogTestData(double time, double depth, const std::vector<double>& action, double pitch);
    void LogPerturbationData(double time, double horizontal_vel, double vertical_vel);

    // 成员变量
    bool first_frame_;
    double last_depth_;
    double current_pitch_;            // 当前pitch角度（度）
    double target_depth_;
    std::vector<double> last_action_;

    // 洋流力场
    sf::Uniform* ocean_current_field_;

    // 测试状态
    bool test_active_;
    TestMode test_mode_;
    double test_start_time_;
    double test_duration_;

    // 数据记录
    std::ofstream test_data_log_;
    std::string test_csv_filename_;
    std::ofstream perturbation_log_;
    std::string perturbation_csv_filename_;

    // OU随机扰动
    OUProcess* ou_horizontal_;
    OUProcess* ou_vertical_;
    TestConfig test_config_;

    // 共享内存
    int shm_state_fd_;
    int shm_action_fd_;
    SharedAUVState* shared_state_;
    SharedAUVAction* shared_action_;

    // 状态发布降采样
    int state_publish_frame_count_;

    // Episode步数计数器（独立的，不被重置）
    int32_t episode_step_ = 0;

    // 同步警告标志
    bool has_warned_sync_ = false;

    // Python连接状态
    bool python_connected_ = false;

    // ===== 同步状态机成员变量 =====
    SyncState sync_state_ = SyncState::IDLE;
    std::chrono::steady_clock::time_point last_action_time_;

    // 最新传感器数据（每step更新）
    std::vector<double> latest_imu_data_;
    double latest_depth_;
    double latest_depth_dot_;
};

#endif /* defined(__Stonefish__DDPGEvalManager__) */
