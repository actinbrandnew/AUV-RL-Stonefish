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
//  DDPGTestManager.cpp
//  Stonefish
//
//  Deep Deterministic Policy Gradient (DDPG) Reinforcement Learning Test
//  Created by Assistant on 03/02/2025.
//  Copyright(c) 2025. All rights reserved.
//

#include "DDPGTestManager.h"

#include "DDPGTestApp.h"
#include <core/FeatherstoneRobot.h>

#include <random>
#include <algorithm>
#include <cmath>
#include <entities/statics/Obstacle.h>
#include <entities/solids/Polyhedron.h>
#include <entities/solids/Cylinder.h>
#include <entities/solids/Compound.h>
#include <graphics/OpenGLPointLight.h>
#include <graphics/OpenGLSpotLight.h>
#include <utils/SystemUtil.hpp>
#include <entities/statics/Terrain.h>
#include <actuators/Thruster.h>
#include <sensors/scalar/Pressure.h>
#include <sensors/scalar/IMU.h>
#include <sensors/Sample.h>
#include <actuators/Light.h>
#include <entities/forcefields/Jet.h>
#include <entities/forcefields/Uniform.h>
#include <utils/UnitSystem.h>
#include <core/NED.h>
#include <iomanip>
#include <chrono>
#include <ctime>
#include <sstream>

// ============================================================================
// DDPGEnvironment 实现
// ============================================================================

DDPGEnvironment::DDPGEnvironment()
    : target_depth_(5.0), current_depth_(AUVConfig::INITIAL_DEPTH),
      last_depth_(AUVConfig::INITIAL_DEPTH),
      episode_active_(false), episode_step_(0), episode_count_(0),
      consecutive_success_steps_(0), consecutive_stable_pitch_steps_(0), cumulative_reward_(0.0)
{
    last_action_.resize(ACTION_DIM, 0.0);
    current_state_.resize(STATE_DIM, 0.0);

    // 🆕 初始化权重为固定参数（向后兼容）
    current_weights_ = {
        AUVConfig::REWARD_DEPTH_ERROR_WEIGHT,
        AUVConfig::REWARD_PITCH_WEIGHT,
        AUVConfig::REWARD_SMOOTHNESS_WEIGHT,
        AUVConfig::REWARD_ENERGY_WEIGHT,
        AUVConfig::REWARD_PITCH_REFERENCE,
        AUVConfig::DEPTH_TOLERANCE,
        AUVConfig::REWARD_TARGET_DISTANCE_SIGMA,
        AUVConfig::REWARD_DEPTH_STABILITY_WEIGHT,
        AUVConfig::REWARD_PITCH_STABILITY_WEIGHT,
        AUVConfig::REWARD_PITCH_STABILITY_THRESHOLD
    };
}

std::vector<double> DDPGEnvironment::reset(double target_depth, double initial_depth)
{
    target_depth_ = target_depth;
    current_depth_ = initial_depth;  // 使用传入的初始深度（支持随机化）
    last_depth_ = initial_depth;

    // 🔧 重置状态
    last_action_.assign(ACTION_DIM, 0.0);
    current_state_.assign(STATE_DIM, 0.0);

    // 重置episode
    episode_active_ = true;
    episode_step_ = 0;
    consecutive_success_steps_ = 0;
    cumulative_reward_ = 0.0;

    // 返回初始状态（depth_error和depth_dot为0）
    return current_state_;
}

std::vector<double> DDPGEnvironment::extract_state_from_imu(
    const std::vector<double>& imu_data,
    double current_depth)
{
    // imu_data: [roll, pitch, yaw, ω_x, ω_y, ω_z, a_x, a_y, a_z]
    std::vector<double> state(STATE_DIM);

    // 🔧 添加边界检查，防止 imu_data 大小不足时崩溃
    // [0] ω_y（只保留y轴角速度）
    state[0] = (imu_data.size() > 4) ? imu_data[4] : 0.0;  // ω_y

    // [1] a_z（只保留z轴线加速度）
    state[1] = (imu_data.size() > 8) ? imu_data[8] : 0.0;  // a_z

    // [2] 深度误差
    state[2] = target_depth_ - current_depth;

    // [3] 深度差分 = (depth_t - depth_{t-1}) × 1000 (放大1000倍改善归一化)
    state[3] = (current_depth - last_depth_) * 1000.0;

    // [4] Pitch角（从IMU获取，单位：rad）
    state[4] = (imu_data.size() > 1) ? imu_data[1] : 0.0;  // pitch

    // [5-6] 上一次动作（两个推进器）- 添加边界检查防止 length_error
    state[5] = (last_action_.size() >= 2) ? last_action_[0] : 0.0;  // last_stern
    state[6] = (last_action_.size() >= 2) ? last_action_[1] : 0.0;  // last_bow

    return state;
}

std::tuple<std::vector<double>, double, bool, std::string>
DDPGEnvironment::step(const std::vector<double>& action,
                      const std::vector<double>& imu_data,
                      double current_depth)
{
    if (!episode_active_)
    {
        return {current_state_, 0.0, true, "Episode not active"};
    }

    // 更新深度
    last_depth_ = current_depth_;
    current_depth_ = current_depth;

    // 提取状态
    current_state_ = extract_state_from_imu(imu_data, current_depth);

    // 计算深度误差
    double depth_error = target_depth_ - current_depth_;

    // 计算奖励
    double reward = compute_reward(depth_error, action, imu_data);

    // 更新记忆（2D动作）
    last_action_[0] = action[0];  // stern
    last_action_[1] = action[1];  // bow

    // 检查终止条件
    bool done = check_termination(imu_data);

    // 检查成功收敛（需要连续步在动态容差内，与课程学习一致）
    if (!done && std::abs(depth_error) < current_weights_.depth_tolerance)
    {
        consecutive_success_steps_++;
        if (consecutive_success_steps_ >= AUVConfig::SUCCESS_STEPS_REQUIRED)
        {
            done = true;
        }
    }
    else
    {
        consecutive_success_steps_ = 0;
    }

    // 更新步数
    episode_step_++;
    cumulative_reward_ += reward;

    // 检查超时
    if (!done && episode_step_ >= AUVConfig::MAX_EPISODE_STEPS)
    {
        done = true;
    }

    // 🆕 处理终端奖励（当episode结束时）
    if (done)
    {
        double terminal_reward = 0.0;
        std::string terminal_info;

        // 🆕 优先检查pitch终止
        double pitch = imu_data[1];
        double pitch_deg = std::abs(pitch * 180.0 / M_PI);
        if (pitch_deg > AUVConfig::MAX_PITCH_DEG)
        {
            // Pitch越界
            terminal_reward = AUVConfig::REWARD_PITCH_FAILURE;
            std::stringstream ss;
            ss << "[PITCH_FAILURE] Pitch exceeded limit! pitch=" << pitch_deg
               << "° (limit: " << AUVConfig::MAX_PITCH_DEG << "°) | reward=" << terminal_reward;
            terminal_info = ss.str();
        }
        else if (consecutive_success_steps_ >= AUVConfig::SUCCESS_STEPS_REQUIRED)
        {
            // 成功到达目标
            terminal_reward = AUVConfig::REWARD_SUCCESS;
            std::stringstream ss;
            ss << "[SUCCESS] Target achieved! Maintained for " << consecutive_success_steps_
               << " steps | reward=+" << terminal_reward;
            terminal_info = ss.str();
        }
        /*
        else if (current_depth_ < 1.0 || current_depth_ > 9.0)
        {
            // 越界
            terminal_reward = AUVConfig::REWARD_BOUNDARY;
            std::stringstream ss;
            ss << "[BOUNDARY] Depth out of range! depth=" << current_depth_
               << "m | reward=" << terminal_reward;
            terminal_info = ss.str();
        }
        */
        else
        {
            // 超时
            terminal_reward = AUVConfig::REWARD_FAILURE;
            std::stringstream ss;
            ss << "[TIMEOUT] Max steps reached. Final error=" << depth_error
               << "m | reward=" << terminal_reward;
            terminal_info = ss.str();
        }

        // 添加终端奖励到累计reward
        cumulative_reward_ += terminal_reward;

        // 🆕 保存终止原因
        last_terminal_info_ = terminal_info;

        // 🆕 标记episode结束（必须在return之前）
        episode_active_ = false;

        return {current_state_, reward + terminal_reward, done, terminal_info};
    }

    // 生成info信息
    std::stringstream info;
    info << "Step: " << episode_step_
         << " Depth: " << std::fixed << std::setprecision(2) << current_depth_
         << "m Error: " << depth_error << "m"
         << " Reward: " << reward;

    return {current_state_, reward, done, info.str()};
}

double DDPGEnvironment::compute_reward(
    double depth_error,
    const std::vector<double>& action,
    const std::vector<double>& imu_data)
{
    double reward = 0.0;

    double abs_error = std::abs(depth_error);
    double pitch_rad = imu_data[1];
    double pitch_deg = std::abs(pitch_rad * 180.0 / M_PI);

    // 🆕 获取当前权重（课程学习或固定参数）
    const auto& w = current_weights_;

    // ===== 1: 目标距离奖励（高斯函数）=====
    double sigma = w.target_distance_sigma;
    double r_target_distance = AUVConfig::REWARD_TARGET_DISTANCE_MAX *
        std::exp(-abs_error * abs_error / (sigma * sigma));
    reward += r_target_distance;

    // ===== 2: 深度稳定累积奖励（容差内，log10增长）=====
    double r_depth_stability = 0.0;
    if (abs_error < w.depth_tolerance && consecutive_success_steps_ > 0) {
        r_depth_stability = w.depth_stability_weight *
            std::log10(1.0 + consecutive_success_steps_);
    }
    reward += r_depth_stability;

    // ===== 3: 姿态稳定累积奖励（log10增长）=====
    double r_pitch_stability = 0.0;
    if (pitch_deg < w.pitch_stability_threshold) {
        consecutive_stable_pitch_steps_++;
        r_pitch_stability = w.pitch_stability_weight *
            std::log10(1.0 + consecutive_stable_pitch_steps_);
    } else {
        consecutive_stable_pitch_steps_ = 0;
    }
    reward += r_pitch_stability;

    // ===== 4: 深度误差惩罚 =====
    double r_depth_error = -w.depth_error_weight * abs_error;
    reward += r_depth_error;

    // ===== 5: 动作平滑性 =====
    double r_smooth = 0.0;
    if (!last_action_.empty())
    {
        double stern_diff = action[0] - last_action_[0];
        double bow_diff = action[1] - last_action_[1];
        r_smooth = -w.smoothness_weight *
                   (stern_diff * stern_diff + bow_diff * bow_diff);
    }
    reward += r_smooth;

    // ===== 6: 能量消耗 =====
    double r_energy = -w.energy_weight *
                       (action[0] * action[0] + action[1] * action[1]);
    reward += r_energy;

    // ===== 7: Pitch惩罚（二次函数）=====
    double r_pitch_penalty = 0.0;
    if (pitch_deg > AUVConfig::PITCH_PENALTY_THRESHOLD)
    {
        double a = 1.0 / (w.pitch_reference * w.pitch_reference);
        r_pitch_penalty = -a * w.pitch_weight * pitch_deg * pitch_deg;
        reward += r_pitch_penalty;
    }

    // ===== 8: 收敛速度奖励（保持固定，不参与课程学习）=====
    double r_convergence = 0.0;
    if (abs_error >= AUVConfig::CONVERGENCE_ZONE && episode_step_ > 1)
    {
        double depth_dot = current_state_[3];

        if (std::abs(depth_dot) < 2.0)
        {
            double directional_progress = 0.0;
            if (depth_error > 0)
                directional_progress = depth_dot;
            else
                directional_progress = -depth_dot;

            r_convergence = AUVConfig::REWARD_CONVERGENCE_WEIGHT * directional_progress;
        }
    }
    reward += r_convergence;

    // 保存reward components（包括新增的3项）
    last_reward_components_.target_distance = r_target_distance;
    last_reward_components_.depth_stability = r_depth_stability;
    last_reward_components_.pitch_stability = r_pitch_stability;
    last_reward_components_.depth_error = r_depth_error;
    last_reward_components_.smoothness = r_smooth;
    last_reward_components_.energy = r_energy;
    last_reward_components_.pitch = r_pitch_penalty;
    last_reward_components_.convergence = r_convergence;
    last_reward_components_.total = reward;

    return reward;
}

bool DDPGEnvironment::check_termination(const std::vector<double>& imu_data) const
{
    // 宽限期：Episode开始的前N步不检查终止条件，让物理引擎稳定
    if (episode_step_ < AUVConfig::TERMINATION_GRACE_PERIOD)
    {
        return false;
    }
    // 检查深度边界（对称于5m目标深度）
    if (current_depth_ < 1.0 || current_depth_ > 10.0)
    {
        std::cout << "[TERMINATE] Depth boundary exceeded! depth=" << current_depth_
                  << "m (limit: 1.0~10.0m) at step=" << episode_step_ << std::endl;
        return true;
    }
    // Pitch终止检查
    double pitch = imu_data[1];
    double pitch_deg = std::abs(pitch * 180.0 / M_PI);
    if (pitch_deg > AUVConfig::MAX_PITCH_DEG)
    {
        std::cout << "[TERMINATE] Pitch exceeded! pitch=" << pitch_deg
                  << "° (limit: " << AUVConfig::MAX_PITCH_DEG
                  << "°) at step=" << episode_step_ << std::endl;
        return true;
    }

    // Roll检查已删除

    return false;
}

std::vector<double> DDPGEnvironment::get_state() const
{
    return current_state_;
}

void DDPGEnvironment::reset_episode()
{
    episode_active_ = false;
    episode_step_ = 0;
    episode_count_++;  // 增加episode计数
    consecutive_success_steps_ = 0;
    consecutive_stable_pitch_steps_ = 0;  // 重置姿态稳定步数
    cumulative_reward_ = 0.0;
}

// ============================================================================
// DDPGTestManager 实现
// ============================================================================

DDPGTestManager::DDPGTestManager(sf::Scalar stepsPerSecond)
: SimulationManager(stepsPerSecond, sf::Solver::SI, sf::CollisionFilter::EXCLUSIVE),
  last_depth_(AUVConfig::INITIAL_DEPTH), current_pitch_(0.0), first_frame_(true),
  state_publish_frame_count_(0),  // 初始化帧计数器
  state_sem_(nullptr), action_sem_(nullptr),
  reward_log_enabled_(false),
  training_start_time_(std::chrono::steady_clock::now()),  // 训练开始时间
  ocean_current_field_(nullptr),  // 初始化洋流力场指针
  ou_horizontal_(nullptr), ou_vertical_(nullptr), perturbation_enabled_(true),  // OU扰动默认启用
  num_aucs_(1),  // 🆕 默认单AUV
  current_auv_id_(0)  // 🆕 当前AUV ID
{
    // 🆕 读取NUM_AUVS环境变量（多AUV支持）
    const char* num_auvs_env = std::getenv("NUM_AUVS");
    if (num_auvs_env != nullptr) {
        int num_auvs = std::atoi(num_auvs_env);
        if (num_auvs > 0 && num_auvs <= static_cast<int>(AUVConfig::MAX_NUM_AUVS)) {
            num_aucs_ = static_cast<size_t>(num_auvs);
            std::cout << "[DDPGTest] Multi-AUV mode enabled: " << num_aucs_ << " AUVs" << std::endl;
        } else {
            std::cout << "[DDPGTest] WARNING: Invalid NUM_AUVS value (" << num_auvs
                      << "), using default (1)" << std::endl;
        }
    }

    // 🆕 初始化多个RL环境实例
    rl_envs_.resize(num_aucs_);
    for (size_t i = 0; i < num_aucs_; i++) {
        rl_envs_[i] = std::make_unique<DDPGEnvironment>();
    }

    // 初始化CSV日志文件（多AUV模式：每个AUV独立日志）
    InitRewardLog();

    // 初始化共享内存（多AUV模式：每个AUV独立共享内存）
    InitSharedMemory();

    // 🆕 保存C++端训练参数配置
    SaveTrainingConfig();

    std::cout << "[DDPGTest] DDPG Reinforcement Learning Environment initialized" << std::endl;
    std::cout << "[DDPGTest] Number of AUVs: " << num_aucs_ << std::endl;
    std::cout << "[DDPGTest] State space: " << DDPGEnvironment::STATE_DIM << " dimensions" << std::endl;
    std::cout << "[DDPGTest] Action space: " << DDPGEnvironment::ACTION_DIM << " dimension" << std::endl;
    std::cout << "[DDPGTest] Physics frequency: " << AUVConfig::PHYSICS_FREQUENCY << " Hz" << std::endl;
    std::cout << "[DDPGTest] State publish frequency: " << AUVConfig::STATE_PUBLISH_FREQUENCY << " Hz (downsample factor: "
              << AUVConfig::STATE_DOWNSAMPLE_FACTOR << ")" << std::endl;
    std::cout << "[DDPGTest] Shared memory enabled for state/action communication" << std::endl;
}

void DDPGTestManager::InitRewardLog()
{
    // 生成带时间戳的基础文件名
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss_base;
    ss_base << "./reward_log_";
    ss_base << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S");

    // 🆕 多AUV模式：为每个AUV创建独立的日志文件
    if (num_aucs_ > 1) {
        reward_log_files_.resize(num_aucs_);
        reward_log_filenames_.resize(num_aucs_);

        for (size_t i = 0; i < num_aucs_; i++) {
            std::stringstream ss;
            ss << ss_base.str() << "_auv" << i << ".csv";
            reward_log_filenames_[i] = ss.str();

            // 打开文件
            reward_log_files_[i].open(reward_log_filenames_[i], std::ios::out | std::ios::trunc);

            if (reward_log_files_[i].is_open()) {
                // 写入CSV头
                reward_log_files_[i] << "timestamp,episode_step,depth,depth_error,pitch_deg,action_stern,action_bow,"
                                    << "reward_target_distance,reward_depth_stability,reward_pitch_stability,"
                                    << "reward_depth,reward_smooth,reward_energy,reward_pitch,reward_convergence,reward_total,"
                                    << "curriculum_stage"
                                    << std::endl;
            } else {
                std::cerr << "[DDPGTest] WARNING: Failed to open reward log file for AUV" << i
                          << ": " << reward_log_filenames_[i] << std::endl;
            }
        }

        reward_log_enabled_ = true;
        std::cout << "[DDPGTest] Multi-AUV reward logs initialized: " << num_aucs_ << " files" << std::endl;
    } else {
        // 单AUV模式（保持向后兼容）
        std::stringstream ss;
        ss << ss_base.str() << ".csv";
        reward_log_filename_ = ss.str();

        // 打开文件
        reward_log_file_.open(reward_log_filename_, std::ios::out | std::ios::trunc);

        if (reward_log_file_.is_open()) {
            // 写入CSV头（2D动作空间 + pitch_deg + 新增3项奖励）
            reward_log_file_ << "timestamp,episode_step,depth,depth_error,pitch_deg,action_stern,action_bow,"
                            << "reward_target_distance,reward_depth_stability,reward_pitch_stability,"
                            << "reward_depth,reward_smooth,reward_energy,reward_pitch,reward_convergence,reward_total,"
                            << "curriculum_stage"
                            << std::endl;

            reward_log_enabled_ = true;
            std::cout << "[DDPGTest] Reward log initialized: " << reward_log_filename_ << std::endl;
        } else {
            std::cerr << "[DDPGTest] WARNING: Failed to open reward log file: " << reward_log_filename_ << std::endl;
            reward_log_enabled_ = false;
        }
    }
}

void DDPGTestManager::SaveTrainingConfig()
{
    // 🆕 从环境变量获取Python端设置的模型保存路径
    const char* model_path_env = std::getenv("DDPG_MODEL_PATH");
    const char* timestamp_env = std::getenv("DDPG_TIMESTAMP");

    // 🐛 DEBUG：打印环境变量读取状态
    std::cout << "[C++ CONFIG] Checking environment variables..." << std::endl;
    std::cout << "[C++ CONFIG] DDPG_MODEL_PATH: " << (model_path_env ? model_path_env : "NULL") << std::endl;
    std::cout << "[C++ CONFIG] DDPG_TIMESTAMP: " << (timestamp_env ? timestamp_env : "NULL") << std::endl;

    if (!model_path_env || !timestamp_env)
    {
        std::cout << "[DDPGTest] WARNING: DDPG_MODEL_PATH or DDP_TIMESTAMP not set, skipping C++ config save" << std::endl;
        return;
    }

    std::string model_path = model_path_env;
    std::string timestamp = timestamp_env;

    // 🐛 DEBUG：打印接收到的路径
    std::cout << "[C++ CONFIG] Received path: " << model_path << std::endl;
    std::cout << "[C++ CONFIG] Received timestamp: " << timestamp << std::endl;

    // 确保目录存在
    std::string mkdir_cmd = "mkdir -p " + model_path;
    std::system(mkdir_cmd.c_str());

    // 创建配置文件路径
    std::string config_path = model_path + "/training_config_cpp.txt";

    // 打开文件
    std::ofstream config_file(config_path);
    if (!config_file.is_open())
    {
        std::cerr << "[DDPGTest] ERROR: Failed to open C++ config file: " << config_path << std::endl;
        return;
    }

    // 写入配置信息
    config_file << "==================================================" << std::endl;
    config_file << "DDPG C++ Environment Configuration" << std::endl;
    config_file << "==================================================" << std::endl;
    config_file << "Timestamp: " << timestamp << std::endl;
    config_file << std::endl;

    config_file << "----- AUV物理参数 -----" << std::endl;
    config_file << "AUV_MASS: " << AUVConfig::AUV_MASS << " kg" << std::endl;
    config_file << "GRAVITY: " << AUVConfig::GRAVITY << " m/s²" << std::endl;
    config_file << "THRUSTER_ORIGINAL: " << AUVConfig::THRUSTER_ORIGINAL << " N" << std::endl;
    config_file << "THRUSTER_MAX_THRUST: " << AUVConfig::THRUSTER_MAX_THRUST << " N" << std::endl;
    config_file << "THRUSTER_FORCE_SCALE: " << AUVConfig::THRUSTER_FORCE_SCALE << std::endl;
    config_file << "BUOYANCY_COMPENSATION: " << AUVConfig::BUOYANCY_COMPENSATION << std::endl;
    config_file << "INITIAL_DEPTH: " << AUVConfig::INITIAL_DEPTH << " m" << std::endl;
    config_file << std::endl;

    config_file << "----- RL环境参数 -----" << std::endl;
    config_file << "TARGET_DEPTH_MIN: " << AUVConfig::TARGET_DEPTH_MIN << " m" << std::endl;
    config_file << "TARGET_DEPTH_MAX: " << AUVConfig::TARGET_DEPTH_MAX << " m" << std::endl;
    config_file << "DEPTH_TOLERANCE: " << AUVConfig::DEPTH_TOLERANCE << " m" << std::endl;
    config_file << "MAX_PITCH_DEG: " << AUVConfig::MAX_PITCH_DEG << " deg" << std::endl;
    config_file << "PITCH_PENALTY_THRESHOLD: " << AUVConfig::PITCH_PENALTY_THRESHOLD << " deg" << std::endl;
    config_file << "INITIAL_DEPTH_MIN: " << AUVConfig::INITIAL_DEPTH_MIN << " m" << std::endl;
    config_file << "INITIAL_DEPTH_MAX: " << AUVConfig::INITIAL_DEPTH_MAX << " m" << std::endl;
    config_file << "TERMINATION_GRACE_PERIOD: " << AUVConfig::TERMINATION_GRACE_PERIOD << " steps" << std::endl;
    config_file << std::endl;

    config_file << "----- OU随机扰动参数 -----" << std::endl;
    config_file << "OU_THETA: " << AUVConfig::OU_THETA << std::endl;
    config_file << "OU_MU: " << AUVConfig::OU_MU << std::endl;
    config_file << "OU_SIGMA_HORIZONTAL: " << AUVConfig::OU_SIGMA_HORIZONTAL << " m/s" << std::endl;
    config_file << "OU_SIGMA_VERTICAL: " << AUVConfig::OU_SIGMA_VERTICAL << " m/s" << std::endl;
    config_file << "OU_CLIP_HORIZONTAL: " << AUVConfig::OU_CLIP_HORIZONTAL << " m/s" << std::endl;
    config_file << "OU_CLIP_VERTICAL: " << AUVConfig::OU_CLIP_VERTICAL << " m/s" << std::endl;
    config_file << std::endl;

    config_file << "----- 仿真频率参数 -----" << std::endl;
    config_file << "PHYSICS_FREQUENCY: " << AUVConfig::PHYSICS_FREQUENCY << " Hz" << std::endl;
    config_file << "STATE_PUBLISH_FREQUENCY: " << AUVConfig::STATE_PUBLISH_FREQUENCY << " Hz" << std::endl;
    config_file << "STATE_DOWNSAMPLE_FACTOR: " << AUVConfig::STATE_DOWNSAMPLE_FACTOR << std::endl;
    config_file << std::endl;

    config_file << "----- 奖励函数权重 -----" << std::endl;
    config_file << "REWARD_DEPTH_ERROR_WEIGHT: " << AUVConfig::REWARD_DEPTH_ERROR_WEIGHT << std::endl;
    config_file << "REWARD_SMOOTHNESS_WEIGHT: " << AUVConfig::REWARD_SMOOTHNESS_WEIGHT << std::endl;
    config_file << "REWARD_ENERGY_WEIGHT: " << AUVConfig::REWARD_ENERGY_WEIGHT << std::endl;
    config_file << "REWARD_CONVERGENCE_WEIGHT: " << AUVConfig::REWARD_CONVERGENCE_WEIGHT << std::endl;
    config_file << "REWARD_PITCH_WEIGHT: " << AUVConfig::REWARD_PITCH_WEIGHT << std::endl;
    config_file << "REWARD_PITCH_REFERENCE: " << AUVConfig::REWARD_PITCH_REFERENCE << " deg" << std::endl;
    config_file << "CONVERGENCE_ZONE: " << AUVConfig::CONVERGENCE_ZONE << " m" << std::endl;
    config_file << std::endl;

    // 🆕 新增：目标距离与稳定奖励（2026-04-12）
    config_file << "----- 新增奖励项（2026-04-12）-----" << std::endl;
    config_file << "REWARD_TARGET_DISTANCE_MAX: " << AUVConfig::REWARD_TARGET_DISTANCE_MAX << std::endl;
    config_file << "REWARD_TARGET_DISTANCE_SIGMA: " << AUVConfig::REWARD_TARGET_DISTANCE_SIGMA << std::endl;
    config_file << "REWARD_DEPTH_STABILITY_WEIGHT: " << AUVConfig::REWARD_DEPTH_STABILITY_WEIGHT << std::endl;
    config_file << "REWARD_PITCH_STABILITY_WEIGHT: " << AUVConfig::REWARD_PITCH_STABILITY_WEIGHT << std::endl;
    config_file << "REWARD_PITCH_STABILITY_THRESHOLD: " << AUVConfig::REWARD_PITCH_STABILITY_THRESHOLD << " deg" << std::endl;
    config_file << std::endl;

    config_file << "----- 终端奖励 -----" << std::endl;
    config_file << "REWARD_SUCCESS: " << AUVConfig::REWARD_SUCCESS << std::endl;
    config_file << "REWARD_FAILURE: " << AUVConfig::REWARD_FAILURE << std::endl;
    config_file << "REWARD_BOUNDARY: " << AUVConfig::REWARD_BOUNDARY << std::endl;
    config_file << "REWARD_PITCH_FAILURE: " << AUVConfig::REWARD_PITCH_FAILURE << std::endl;
    config_file << std::endl;

    config_file << "----- Episode终止条件 -----" << std::endl;
    config_file << "SUCCESS_STEPS_REQUIRED: " << AUVConfig::SUCCESS_STEPS_REQUIRED << " steps" << std::endl;
    config_file << "MAX_EPISODE_STEPS: " << AUVConfig::MAX_EPISODE_STEPS << " steps" << std::endl;
    config_file << std::endl;

    config_file << "----- 状态空间（7维）-----" << std::endl;
    config_file << "[0] ω_y: y轴角速度 [rad/s]" << std::endl;
    config_file << "[1] a_z: z轴线加速度 [m/s²]" << std::endl;
    config_file << "[2] 深度误差: (target - depth) [m]" << std::endl;
    config_file << "[3] 深度差分: (depth_t - depth_{t-1}) × 1000 [mm/frame]" << std::endl;
    config_file << "[4] pitch: 俯仰角 [rad]" << std::endl;
    config_file << "[5] last_stern: 上一时刻尾部动作 [-1, 1]" << std::endl;
    config_file << "[6] last_bow: 上一时刻头部动作 [-1, 1]" << std::endl;
    config_file << "STATE_DIM: 7" << std::endl;
    config_file << std::endl;

    config_file << "----- 动作空间（2维）-----" << std::endl;
    config_file << "[0] stern: 尾部推进器 [-1, 1]" << std::endl;
    config_file << "[1] bow: 头部推进器 [-1, 1]" << std::endl;
    config_file << "ACTION_DIM: 2" << std::endl;
    config_file << std::endl;

    config_file << "--------------------------------------------------" << std::endl;
    config_file << "Generated by: DDPGTestManager.cpp (AUVConfig)" << std::endl;
    config_file << "==================================================" << std::endl;

    config_file.close();

    std::cout << "[DDPGTest] C++ training config saved to: " << config_path << std::endl;
}

DDPGTestManager::~DDPGTestManager()
{
    // 🆕 多AUV模式：清理所有共享内存
    for (size_t i = 0; i < num_aucs_; i++) {
        if (shared_states_[i])
        {
            munmap(shared_states_[i], sizeof(SharedAUVState));
            shared_states_[i] = nullptr;
        }
        if (shared_actions_[i])
        {
            munmap(shared_actions_[i], sizeof(SharedAUVAction));
            shared_actions_[i] = nullptr;
        }

        std::string state_name = "/auv_state_shm_" + std::to_string(i);
        std::string action_name = "/auv_action_shm_" + std::to_string(i);

        if (shm_state_fds_[i] != -1)
        {
            close(shm_state_fds_[i]);
            shm_unlink(state_name.c_str());
        }
        if (shm_action_fds_[i] != -1)
        {
            close(shm_action_fds_[i]);
            shm_unlink(action_name.c_str());
        }
    }

    // 关闭CSV日志文件（单AUV模式）
    if (reward_log_file_.is_open())
    {
        reward_log_file_.close();
        std::cout << "[DDPGTest] Reward log closed: " << reward_log_filename_ << std::endl;
    }

    // 🆕 关闭多AUV CSV日志文件
    for (size_t i = 0; i < num_aucs_; i++) {
        if (i < reward_log_files_.size() && reward_log_files_[i].is_open()) {
            reward_log_files_[i].close();
            std::cout << "[DDPGTest] Reward log closed for AUV" << i << ": " << reward_log_filenames_[i] << std::endl;
        }
    }

    // 清理OU过程
    delete ou_horizontal_;
    delete ou_vertical_;

    std::cout << "[DDPGTest] Shared memory cleaned up for " << num_aucs_ << " AUVs" << std::endl;
}

void DDPGTestManager::BuildScenario()
{
#ifdef PARSED_SCENARIO
    sf::ScenarioParser parser(this);
    bool success = parser.Parse(sf::GetDataPath() + "underwater_test.scn");
    parser.SaveLog("underwater_test.log");
    if(!success)
        cCritical("Scenario parser: Parsing failed!");
#else
    ///////MATERIALS////////
    CreateMaterial("Dummy", sf::UnitSystem::Density(sf::CGS, sf::MKS, 0.9), 0.3);
    CreateMaterial("Fiberglass", sf::UnitSystem::Density(sf::CGS, sf::MKS, 1.5), 0.9);
    CreateMaterial("Rock", sf::UnitSystem::Density(sf::CGS, sf::MKS, 3.0), 0.6);
    SetMaterialsInteraction("Dummy", "Dummy", 0.5, 0.2);
    SetMaterialsInteraction("Fiberglass", "Fiberglass", 0.5, 0.2);
    SetMaterialsInteraction("Rock", "Rock", 0.9, 0.7);
    SetMaterialsInteraction("Fiberglass", "Dummy", 0.5, 0.2);
    SetMaterialsInteraction("Rock", "Dummy", 0.6, 0.4);
    SetMaterialsInteraction("Rock", "Fiberglass", 0.6, 0.4);

    ///////LOOKS///////////
    CreateLook("yellow", sf::Color::RGB(1.f, 0.9f, 0.f), 0.3f, 0.f);
    CreateLook("grey", sf::Color::RGB(0.3f, 0.3f, 0.3f), 0.4f, 0.5f);
    CreateLook("seabed", sf::Color::RGB(0.7f, 0.7f, 0.5f), 0.9f, 0.f, 0.f, "", sf::GetDataPath() + "sand_normal.png");
    CreateLook("propeller", sf::Color::RGB(1.f, 1.f, 1.f), 0.3f, 0.f, 0.f, sf::GetDataPath() + "propeller_tex.png");
    CreateLook("black", sf::Color::RGB(0.1f, 0.1f, 0.1f), 0.4f, 0.5f);

    ////////OBJECTS
    //Create environment
    EnableOcean(0.0);
    getOcean()->setWaterType(0.2);

    // 创建洋流力场（用于OU随机扰动）
    ocean_current_field_ = new sf::Uniform(sf::Vector3(0, 0, 0));
    getOcean()->AddVelocityField(ocean_current_field_);
    getOcean()->EnableCurrents();

    // 初始化OU过程（随机扰动）
    ou_horizontal_ = new OUProcess(
        AUVConfig::OU_THETA, AUVConfig::OU_MU, AUVConfig::OU_SIGMA_HORIZONTAL,
        -AUVConfig::OU_CLIP_HORIZONTAL, AUVConfig::OU_CLIP_HORIZONTAL);
    ou_vertical_ = new OUProcess(
        AUVConfig::OU_THETA, AUVConfig::OU_MU, AUVConfig::OU_SIGMA_VERTICAL,
        -AUVConfig::OU_CLIP_VERTICAL, AUVConfig::OU_CLIP_VERTICAL);

    std::cout << "[DDPGTest] Ocean current field initialized with OU perturbation (enabled by default)" << std::endl;
    std::cout << "[DDPGTest]   Horizontal: sigma=" << AUVConfig::OU_SIGMA_HORIZONTAL
              << " m/s, clip=±" << AUVConfig::OU_CLIP_HORIZONTAL << " m/s" << std::endl;
    std::cout << "[DDPGTest]   Vertical:   sigma=" << AUVConfig::OU_SIGMA_VERTICAL
              << " m/s, clip=±" << AUVConfig::OU_CLIP_VERTICAL << " m/s" << std::endl;

    getAtmosphere()->SetSunPosition(0.0, 60.0);
    getNED()->Init(41.77737, 3.03376, 0.0);

    sf::Terrain* seabed = new sf::Terrain("Seabed", sf::GetDataPath() + "terrain.png", 1.0, 1.0, 5.0, "Rock", "seabed", 5.f);
    AddStaticEntity(seabed, sf::Transform(sf::IQ(), sf::Vector3(0,0,20.0)));

    // 圆柱体障碍物已注释（训练时专注于定深控制，后续如需避障可启用）
    // sf::Obstacle* cyl = new sf::Obstacle("Cyl", 0.5, 5.0, sf::I4(), "Fiberglass", "seabed");
    // AddStaticEntity(cyl, sf::Transform(sf::Quaternion(0,M_PI_2,0), sf::Vector3(6.0,2.0,5.0)));

    sf::Light* spot = new sf::Light("Spot", 0.02, 50.0, sf::Color::BlackBody(5000.0), 100.0);
    spot->AttachToWorld(sf::Transform(sf::Quaternion(0,0,M_PI/3.0), sf::Vector3(0.0,0.0,1.0)));
    AddActuator(spot);

    sf::Light* omni = new sf::Light("Omni", 0.02, sf::Color::BlackBody(5000.0), 10000.0);
    omni->AttachToWorld(sf::Transform(sf::Quaternion(0,0,M_PI/3.0), sf::Vector3(2.0,2.0,0.5)));
    AddActuator(omni);

    //Create underwater vehicle body
    //Externals
    sf::PhysicsSettings phy;
    phy.mode = sf::PhysicsMode::SUBMERGED;
    phy.collisions = true;

    phy.buoyancy = false;
    sf::Polyhedron* hullB = new sf::Polyhedron("HullBottom", phy, sf::GetDataPath() + "hull_hydro.obj", sf::Scalar(1), sf::I4(), "Fiberglass", "yellow", sf::Scalar(0.003));
    sf::Polyhedron* hullP = new sf::Polyhedron("HullPort", phy, sf::GetDataPath() + "hull_hydro.obj", sf::Scalar(1), sf::I4(), "Fiberglass", "yellow", sf::Scalar(0.003));
    sf::Polyhedron* hullS = new sf::Polyhedron("HullStarboard", phy, sf::GetDataPath() + "hull_hydro.obj", sf::Scalar(1), sf::I4(), "Fiberglass", "yellow", sf::Scalar(0.003));
    sf::Polyhedron* vBarStern = new sf::Polyhedron("VBarStern", phy, sf::GetDataPath() + "vbar_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "grey", sf::Scalar(0.003));
    sf::Polyhedron* vBarBow = new sf::Polyhedron("VBarBow", phy, sf::GetDataPath() + "vbar_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "grey", sf::Scalar(0.003));

    phy.buoyancy = true;
    sf::Polyhedron* ductSway = new sf::Polyhedron("DuctSway", phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");
    sf::Polyhedron* ductSurgeP = new sf::Polyhedron("DuctSurgePort", phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");
    sf::Polyhedron* ductSurgeS = new sf::Polyhedron("DuctSurgeStarboard", phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");
    sf::Polyhedron* ductHeaveS = new sf::Polyhedron("DuctHeaveStern", phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");
    sf::Polyhedron* ductHeaveB = new sf::Polyhedron("DuctHeaveBow", phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");

    //Internals
    sf::Cylinder* batteryCyl = new sf::Cylinder("BatteryCylinder", phy, 0.13, 0.6, sf::I4(), "Dummy", "manipulator");
    batteryCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(70));
    sf::Cylinder* portCyl = new sf::Cylinder("PortCylinder", phy, 0.13, 1.0, sf::I4(), "Dummy", "manipulator");
    portCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(20));
    sf::Cylinder* starboardCyl = new sf::Cylinder("StarboardCylinder", phy, 0.13, 1.0, sf::I4(), "Dummy", "manipulator");
    starboardCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(20));

    //Build whole body
    sf::Compound* vehicle = new sf::Compound("Vehicle", phy, hullB, sf::I4());
    vehicle->AddExternalPart(hullP, sf::Transform(sf::IQ(), sf::Vector3(0,-0.35,-0.7)));
    vehicle->AddExternalPart(hullS, sf::Transform(sf::IQ(), sf::Vector3(0,0.35,-0.7)));
    vehicle->AddExternalPart(vBarStern, sf::Transform(sf::Quaternion::getIdentity(), sf::Vector3(-0.25,0.0,-0.15)));
    vehicle->AddExternalPart(vBarBow, sf::Transform(sf::Quaternion::getIdentity(), sf::Vector3(0.30,0.0,-0.15)));
    vehicle->AddExternalPart(ductSway, sf::Transform(sf::Quaternion(M_PI_2,M_PI,0), sf::Vector3(-0.0137, 0.0307, -0.38)));
    vehicle->AddExternalPart(ductSurgeP, sf::Transform(sf::Quaternion(0,0,M_PI), sf::Vector3(-0.2807,-0.2587,-0.38)));
    vehicle->AddExternalPart(ductSurgeS, sf::Transform(sf::Quaternion(0,0,0), sf::Vector3(-0.2807,0.2587,-0.38)));
    vehicle->AddExternalPart(ductHeaveS, sf::Transform(sf::Quaternion(M_PI_2,-M_PI_2,0), sf::Vector3(-0.5337,0.0,-0.6747)));
    vehicle->AddExternalPart(ductHeaveB, sf::Transform(sf::Quaternion(-M_PI_2,-M_PI_2,0), sf::Vector3(0.5837,0.0,-0.6747)));
    vehicle->AddInternalPart(batteryCyl, sf::Transform(sf::Quaternion(0,M_PI_2,0), sf::Vector3(-0.1,0,0)));
    vehicle->AddInternalPart(portCyl, sf::Transform(sf::Quaternion(0,M_PI_2,0), sf::Vector3(0.0,-0.35,-0.7)));
    vehicle->AddInternalPart(starboardCyl, sf::Transform(sf::Quaternion(0,M_PI_2,0), sf::Vector3(0.0,0.35,-0.7)));

    vehicle->setDisplayInternalParts(false);

    // 🆕 多AUV支持：创建多个AUV（方形阵列）
    auv_robots_.resize(num_aucs_);

    for (size_t i = 0; i < num_aucs_; i++) {
        // 🆕 为每个AUV创建独立的Vehicle对象（修复段错误）
        // 复制vehicle的定义到循环内部
        sf::PhysicsSettings phy;
        phy.mode = sf::PhysicsMode::SUBMERGED;
        phy.collisions = true;
        phy.buoyancy = false;

        sf::Polyhedron* hullB = new sf::Polyhedron("HullBottom_" + std::to_string(i), phy, sf::GetDataPath() + "hull_hydro.obj", sf::Scalar(1), sf::I4(), "Fiberglass", "yellow", sf::Scalar(0.003));
        sf::Polyhedron* hullP = new sf::Polyhedron("HullPort_" + std::to_string(i), phy, sf::GetDataPath() + "hull_hydro.obj", sf::Scalar(1), sf::I4(), "Fiberglass", "yellow", sf::Scalar(0.003));
        sf::Polyhedron* hullS = new sf::Polyhedron("HullStarboard_" + std::to_string(i), phy, sf::GetDataPath() + "hull_hydro.obj", sf::Scalar(1), sf::I4(), "Fiberglass", "yellow", sf::Scalar(0.003));
        sf::Polyhedron* vBarStern = new sf::Polyhedron("VBarStern_" + std::to_string(i), phy, sf::GetDataPath() + "vbar_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "grey", sf::Scalar(0.003));
        sf::Polyhedron* vBarBow = new sf::Polyhedron("VBarBow_" + std::to_string(i), phy, sf::GetDataPath() + "vbar_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "grey", sf::Scalar(0.003));

        phy.buoyancy = true;
        sf::Polyhedron* ductSway = new sf::Polyhedron("DuctSway_" + std::to_string(i), phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");
        sf::Polyhedron* ductSurgeP = new sf::Polyhedron("DuctSurgePort_" + std::to_string(i), phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");
        sf::Polyhedron* ductSurgeS = new sf::Polyhedron("DuctSurgeStarboard_" + std::to_string(i), phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");
        sf::Polyhedron* ductHeaveS = new sf::Polyhedron("DuctHeaveStern_" + std::to_string(i), phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");
        sf::Polyhedron* ductHeaveB = new sf::Polyhedron("DuctHeaveBow_" + std::to_string(i), phy, sf::GetDataPath() + "duct_hydro.obj", sf::Scalar(1), sf::I4(), "Dummy", "black");

        sf::Cylinder* batteryCyl = new sf::Cylinder("BatteryCylinder_" + std::to_string(i), phy, 0.13, 0.6, sf::I4(), "Dummy", "manipulator");
        batteryCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(70));
        sf::Cylinder* portCyl = new sf::Cylinder("PortCylinder_" + std::to_string(i), phy, 0.13, 1.0, sf::I4(), "Dummy", "manipulator");
        portCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(20));
        sf::Cylinder* starboardCyl = new sf::Cylinder("StarboardCylinder_" + std::to_string(i), phy, 0.13, 1.0, sf::I4(), "Dummy", "manipulator");
        starboardCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(20));

        sf::Compound* vehicle = new sf::Compound("Vehicle_" + std::to_string(i), phy, hullB, sf::I4());
        vehicle->AddExternalPart(hullP, sf::Transform(sf::IQ(), sf::Vector3(0,-0.35,-0.7)));
        vehicle->AddExternalPart(hullS, sf::Transform(sf::IQ(), sf::Vector3(0,0.35,-0.7)));
        vehicle->AddExternalPart(vBarStern, sf::Transform(sf::Quaternion::getIdentity(), sf::Vector3(-0.25,0.0,-0.15)));
        vehicle->AddExternalPart(vBarBow, sf::Transform(sf::Quaternion::getIdentity(), sf::Vector3(0.30,0.0,-0.15)));
        vehicle->AddExternalPart(ductSway, sf::Transform(sf::Quaternion(M_PI_2,M_PI,0), sf::Vector3(-0.0137, 0.0307, -0.38)));
        vehicle->AddExternalPart(ductSurgeP, sf::Transform(sf::Quaternion(0,0,M_PI), sf::Vector3(-0.2807,-0.2587,-0.38)));
        vehicle->AddExternalPart(ductSurgeS, sf::Transform(sf::Quaternion(0,0,0), sf::Vector3(-0.2807,0.2587,-0.38)));
        vehicle->AddExternalPart(ductHeaveS, sf::Transform(sf::Quaternion(M_PI_2,-M_PI_2,0), sf::Vector3(-0.5337,0.0,-0.6747)));
        vehicle->AddExternalPart(ductHeaveB, sf::Transform(sf::Quaternion(-M_PI_2,-M_PI_2,0), sf::Vector3(0.5837,0.0,-0.6747)));
        vehicle->AddInternalPart(batteryCyl, sf::Transform(sf::Quaternion(0,M_PI_2,0), sf::Vector3(-0.1,0,0)));
        vehicle->AddInternalPart(portCyl, sf::Transform(sf::Quaternion(0,M_PI_2,0), sf::Vector3(0.0,-0.35,-0.7)));
        vehicle->AddInternalPart(starboardCyl, sf::Transform(sf::Quaternion(0,M_PI_2,0), sf::Vector3(0.0,0.35,-0.7)));
        vehicle->setDisplayInternalParts(false);

        // 为每个AUV创建唯一的名称
        std::string auv_name = "GIRONA500_" + std::to_string(i);
        std::string imu_name = "IMU_" + std::to_string(i);
        std::string press_name = "Pressure_" + std::to_string(i);

        // 🆕 为每个AUV创建独立的传感器实例
        sf::IMU* imu = new sf::IMU(imu_name);
        imu->setNoise(sf::V0(), sf::Vector3(0.05, 0.05, 0.1), 0.0, sf::Vector3(0.01, 0.01, 0.02));

        sf::Pressure* press = new sf::Pressure(press_name);
        press->setNoise(1.0);

        // 🆕 为每个AUV创建独立的推进器实例
        std::array<std::string, 5> thrusterNames = {
            "ThrusterSway_" + std::to_string(i),
            "ThrusterSurgePort_" + std::to_string(i),
            "ThrusterSurgeStarboard_" + std::to_string(i),
            "ThrusterHeaveStern_" + std::to_string(i),
            "ThrusterHeaveBow_" + std::to_string(i)
        };
        std::array<sf::Thruster*, 5> thrusters;
        std::shared_ptr<sf::Polyhedron> propeller = std::make_shared<sf::Polyhedron>("Propeller", phy, sf::GetDataPath() + "propeller.obj", sf::Scalar(1), sf::I4(), "Dummy", "propeller");
        for(size_t j=0; j<thrusterNames.size(); ++j)
        {
            std::shared_ptr<sf::MechanicalPI> rotorDynamics;
            rotorDynamics = std::make_shared<sf::MechanicalPI>(1.0, 10.0, 5.0, 5.0);
            std::shared_ptr<sf::FDThrust> thrustModel;
            thrustModel = std::make_shared<sf::FDThrust>(0.18, 0.48, 0.48, 0.05, true, getOcean()->getLiquid().density);
            thrusters[j] = new sf::Thruster(thrusterNames[j], propeller, rotorDynamics, thrustModel, 0.18, true,
                                             AUVConfig::THRUSTER_MAX_THRUST, true, true);
        }

        //Create AUV - 简化版，不带机械臂
        sf::Robot* auv = new sf::FeatherstoneRobot(auv_name, false);

        //Mechanical structure - 只有Vehicle主体
        std::vector<sf::SolidEntity*> noArm;
        auv->DefineLinks(vehicle, noArm);
        auv->BuildKinematicStructure();

        //Thrusters - 使用该AUV独立的推进器实例
        std::string link_name = "Vehicle_" + std::to_string(i);
        auv->AddLinkActuator(thrusters[0], link_name, sf::Transform(sf::Quaternion(M_PI_2,M_PI,0), sf::Vector3(-0.0137, 0.0307, -0.38)));
        auv->AddLinkActuator(thrusters[1], link_name, sf::Transform(sf::IQ(), sf::Vector3(-0.2807,-0.2587,-0.38)));
        auv->AddLinkActuator(thrusters[2], link_name, sf::Transform(sf::IQ(), sf::Vector3(-0.2807,0.2587,-0.38)));
        auv->AddLinkActuator(thrusters[3], link_name, sf::Transform(sf::Quaternion(0,-M_PI_2,0), sf::Vector3(-0.5337,0.0,-0.6747)));
        auv->AddLinkActuator(thrusters[4], link_name, sf::Transform(sf::Quaternion(0,-M_PI_2,0), sf::Vector3(0.5837,0.0,-0.6747)));

        //Sensors - 只添加IMU和压力传感器（使用独立实例）
        auv->AddLinkSensor(imu, link_name, sf::Transform(sf::IQ(), sf::Vector3(0,0,-0.7)));
        auv->AddLinkSensor(press, link_name, sf::Transform(sf::IQ(), sf::Vector3(0.6,0,-0.7)));

        // 🆕 计算AUV位置（方形阵列）
        // AUV0: (0, 0, depth)
        // AUV1: (0, spacing, depth)
        // AUV2: (spacing, 0, depth)
        // AUV3: (spacing, spacing, depth)
        double x = (i % 2) * AUVConfig::AUV_SPACING;
        double y = (i / 2) * AUVConfig::AUV_SPACING;
        double z = AUVConfig::INITIAL_DEPTH;

        // 添加机器人到场景
        AddRobot(auv, sf::Transform(sf::Quaternion(0,0,0), sf::Vector3(x, y, z)));

        // 保存AUV指针
        auv_robots_[i] = static_cast<sf::FeatherstoneRobot*>(auv);

        std::cout << "[DDPGTest] AUV" << i << " created at position ("
                  << x << ", " << y << ", " << z << ")" << std::endl;
    }

    std::cout << "[DDPGTest] Scenario built: " << num_aucs_ << " GIRONA500 AUVs (square formation, spacing="
              << AUVConfig::AUV_SPACING << "m)" << std::endl;

    // 训练模式：自动开始第一个episode（目标深度设为7m）
    StartEpisode(5.0);
#endif
}

void DDPGTestManager::SimulationStepCompleted(sf::Scalar timeStep)
{
    // 第一帧：初始化
    if (first_frame_)
    {
        last_depth_ = GetCurrentDepth(0);
        first_frame_ = false;
        return;
    }

    // ====== 随机扰动更新（OU过程）======
    if (perturbation_enabled_ && ocean_current_field_)
    {
        double h_vel = ou_horizontal_->step(timeStep);
        double v_vel = ou_vertical_->step(timeStep);
        ocean_current_field_->setVelocity(sf::Vector3(h_vel, 0.0, v_vel));
    }

    // 如果没有活跃的episode，不需要RL控制
    if (!IsEpisodeActive())
    {
        return;
    }

    // 🆕 多AUV模式：为每个AUV分别处理RL控制
    // 🔧 外层 try-catch 定位 std::length_error 根因
    try {
    for (size_t auv_id = 0; auv_id < num_aucs_; auv_id++) {
        // 🔧 添加边界检查，确保所有向量大小正确
        if (auv_id >= rl_envs_.size() || auv_id >= auv_robots_.size() ||
            auv_id >= last_actions_.size() || auv_id >= shared_actions_.size()) {
            std::cerr << "[ERROR] AUV" << auv_id << " out of bounds, skipping" << std::endl;
            continue;
        }

        // 🆕 课程学习：更新当前阶段的动态权重
        if (CalmWaterConfig::ENABLE_CURRICULUM) {
            size_t stage = GetCurrentStage();
            static size_t last_stage = 0;
            if (stage != last_stage && auv_id == 0) {
                auto w = CalmWaterConfig::GetStageWeights(stage);
                // ANSI颜色：\033[1;36m=青色加粗, \033[0m=重置
                std::cout << "\033[1;36m[CURRICULUM] Stage " << stage << " (Ep=" << GetEpisodeCount() << ")"
                          << " | depth_err=" << w.depth_error_weight
                          << " pitch=" << w.pitch_weight
                          << " smooth=" << w.smoothness_weight
                          << " energy=" << w.energy_weight
                          << " sigma=" << w.target_distance_sigma
                          << " tol=" << w.depth_tolerance
                          << " pitch_stab=" << w.pitch_stability_weight
                          << "\033[0m" << std::endl;
                last_stage = stage;
            }
            rl_envs_[auv_id]->set_current_weights(CalmWaterConfig::GetStageWeights(stage));
        }

        // 获取传感器数据（遵循Sim2Real原则）
        std::vector<double> imu_data = getIMUData(auv_id);  // [roll,pitch,yaw,ω,a]
        double current_depth = GetCurrentDepth(auv_id);

        // 从共享内存读取动作（如果没有新动作，使用上一次的动作）
        // 🔧 添加边界检查，防止访问未初始化的 last_actions_
        std::vector<double> action;
        if (last_actions_[auv_id].size() >= 2) {
            action = last_actions_[auv_id];  // 默认使用上次的动作
        } else {
            action.resize(2, 0.0);  // 安全默认值
        }
        bool read_success = ReadActionFromSharedMemory(action, auv_id);

        if (read_success)
        {
            // 成功读取新动作，更新last_action_
            last_actions_[auv_id] = action;
        }

        // ⚠️ 关键：应用动作到推进器
        SetThrusterAction(action, auv_id);

        // 执行RL步骤
        auto [state, reward, done, info] = rl_envs_[auv_id]->step(action, imu_data, current_depth);

        // 📊 记录Reward分解到CSV日志（每次step都记录）
        if (reward_log_enabled_)
        {
            const auto& reward_comp = rl_envs_[auv_id]->get_last_reward_components();

            // 获取目标深度（计算depth_error用）
            double target_depth = rl_envs_[auv_id]->get_target_depth();
            double depth_error = target_depth - current_depth;
            double pitch_deg = imu_data[1] * 180.0 / M_PI;

            // 生成时间戳
            auto now = std::chrono::system_clock::now();
            auto time_t = std::chrono::system_clock::to_time_t(now);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch()) % 1000;

            // 写入CSV行（多AUV模式：使用对应的文件）
            if (num_aucs_ > 1 && auv_id < reward_log_files_.size())
            {
                std::ofstream& log_file = reward_log_files_[auv_id];
                log_file << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S");
                log_file << '.' << std::setfill('0') << std::setw(3) << ms.count() << ",";
                log_file << rl_envs_[auv_id]->get_step_count() << ",";
                log_file << current_depth << ",";
                log_file << depth_error << ",";
                log_file << pitch_deg << ",";
                log_file << action[0] << ",";  // action_stern
                log_file << action[1] << ",";  // action_bow
                log_file << reward_comp.target_distance << ",";
                log_file << reward_comp.depth_stability << ",";
                log_file << reward_comp.pitch_stability << ",";
                log_file << reward_comp.depth_error << ",";
                log_file << reward_comp.smoothness << ",";
                log_file << reward_comp.energy << ",";
                log_file << reward_comp.pitch << ",";
                log_file << reward_comp.convergence << ",";
                log_file << reward_comp.total << ",";
                log_file << GetCurrentStage() << std::endl;

                // 每1000步刷新一次文件缓冲（避免频繁IO）
                if (rl_envs_[auv_id]->get_step_count() % 1000 == 0)
                {
                    log_file << std::flush;
                }
            }
            else if (num_aucs_ == 1)
            {
                // 单AUV模式：使用单一日志文件
                reward_log_file_ << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S");
                reward_log_file_ << '.' << std::setfill('0') << std::setw(3) << ms.count() << ",";
                reward_log_file_ << rl_envs_[auv_id]->get_step_count() << ",";
                reward_log_file_ << current_depth << ",";
                reward_log_file_ << depth_error << ",";
                reward_log_file_ << current_pitch_ << ",";  // pitch_deg
                reward_log_file_ << action[0] << ",";  // action_stern
                reward_log_file_ << action[1] << ",";  // action_bow
                reward_log_file_ << reward_comp.target_distance << ",";
                reward_log_file_ << reward_comp.depth_stability << ",";
                reward_log_file_ << reward_comp.pitch_stability << ",";
                reward_log_file_ << reward_comp.depth_error << ",";
                reward_log_file_ << reward_comp.smoothness << ",";
                reward_log_file_ << reward_comp.energy << ",";
                reward_log_file_ << reward_comp.pitch << ",";
                reward_log_file_ << reward_comp.convergence << ",";
                reward_log_file_ << reward_comp.total << ",";
                reward_log_file_ << GetCurrentStage() << std::endl;

                // 每1000步刷新一次文件缓冲（避免频繁IO）
                if (rl_envs_[auv_id]->get_step_count() % 1000 == 0)
                {
                    reward_log_file_ << std::flush;
                }
            }
        }

        // 🔄 降采样状态发布
        // 注意：状态发布在循环外部统一处理
    }

    // 🆕 多AUV状态发布：在循环外统一处理（所有AUV状态同步发布）
    ++state_publish_frame_count_;
    if (state_publish_frame_count_ >= AUVConfig::STATE_DOWNSAMPLE_FACTOR)
    {
        // 每5帧发布一次状态（50Hz）
        for (size_t auv_id = 0; auv_id < num_aucs_; auv_id++) {
            // 获取当前状态
            std::vector<double> imu_data = getIMUData(auv_id);
            double current_depth = GetCurrentDepth(auv_id);
            std::vector<double> state = rl_envs_[auv_id]->get_state();
            bool done = !rl_envs_[auv_id]->is_active();
            int32_t step = static_cast<int32_t>(rl_envs_[auv_id]->get_step_count());

            // 发布到共享内存（使用最后一个reward值）
            double reward = rl_envs_[auv_id]->get_last_reward_components().total;
            PublishToSharedMemory(state, reward, done, step, auv_id);
        }
        state_publish_frame_count_ = 0;
    }

    // 🆕 多AUV模式：检查每个AUV的episode是否结束
    for (size_t auv_id = 0; auv_id < num_aucs_; auv_id++) {
        // 获取当前状态
        std::vector<double> imu_data = getIMUData(auv_id);
        double current_depth = GetCurrentDepth(auv_id);
        std::vector<double> state = rl_envs_[auv_id]->get_state();

        // 检查是否done（通过step函数返回）
        // 注意：我们已经在上面调用过step，这里需要检查episode状态
        bool done = !rl_envs_[auv_id]->is_active();

        if (done)
        {
            double cumulative_reward = rl_envs_[auv_id]->get_cumulative_reward();
            int32_t steps = rl_envs_[auv_id]->get_step_count();
            size_t episode_num = rl_envs_[auv_id]->GetEpisodeCount();
            const std::string& terminal_info = rl_envs_[auv_id]->get_terminal_info();

            // ANSI颜色: \033[1;31m=红色加粗, \033[1;32m=绿色加粗, \033[0m=重置
            const char* color_start = (auv_id == 0) ? "\033[1;31m" : "";  // AUV0红色
            const char* color_end = (auv_id == 0) ? "\033[0m" : "";

            // 成功时用绿色
            bool is_success = terminal_info.find("[SUCCESS]") != std::string::npos;

            std::cout << "\n" << color_start << "========================================" << color_end << std::endl;
            std::cout << color_start << "[EPISODE] AUV" << auv_id << " | Episode #" << episode_num << color_end << std::endl;
            if (is_success) {
                std::cout << "\033[1;32m" << "[EPISODE] AUV" << auv_id << " | " << terminal_info << "\033[0m" << std::endl;
            } else {
                std::cout << color_start << "[EPISODE] AUV" << auv_id << " | " << terminal_info << color_end << std::endl;
            }
            std::cout << color_start << "[EPISODE] AUV" << auv_id << " | Cumulative reward: " << cumulative_reward << color_end << std::endl;
            std::cout << color_start << "[EPISODE] AUV" << auv_id << " | Steps: " << steps << color_end << std::endl;
            std::cout << color_start << "========================================" << color_end << std::endl;

            // 🆕 当AUV0完成episode时，重新评估OU概率（课程学习）
            if (auv_id == 0) {
                // 重置OU过程
                if (ou_horizontal_) ou_horizontal_->reset();
                if (ou_vertical_) ou_vertical_->reset();

                // 课程学习：概率性平静水域
                double ou_enable_prob = GetOUEnableProbability();
                std::random_device rd;
                std::mt19937 gen(rd());
                std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

                bool enable_ou = prob_dist(gen) < ou_enable_prob;

                size_t stage = GetCurrentStage();
                std::cout << "\033[1;31m[EPISODE] AUV0 Ep=" << episode_num << " | Stage=" << stage
                          << " | OU_prob=" << (ou_enable_prob * 100) << "%\033[0m" << std::endl;

                if (enable_ou) {
                    double intensity = GenerateRandomOUIntensity();
                    ou_horizontal_->setSigma(AUVConfig::OU_SIGMA_HORIZONTAL * intensity);
                    ou_vertical_->setSigma(AUVConfig::OU_SIGMA_VERTICAL * intensity);
                    EnableRandomPerturbation(true);
                    std::cout << "\033[1;31m[OU] ENABLED | Intensity=" << intensity << "\033[0m" << std::endl;
                } else {
                    EnableRandomPerturbation(false);
                    std::cout << "\033[1;31m[OU] DISABLED | Calm water\033[0m" << std::endl;
                }
            }

            // 🔧 添加边界检查，确保 auv_id 有效
            if (auv_id >= rl_envs_.size() || auv_id >= auv_robots_.size()) {
                std::cerr << "[ERROR] Invalid AUV ID " << auv_id << " for reset!" << std::endl;
                continue;
            }

            // 重置该AUV的episode
            rl_envs_[auv_id]->reset_episode();
            double target_depth = rl_envs_[auv_id]->get_target_depth();  // 保持相同目标深度
            double initial_depth = ResetAUVPhysics(auv_id);
            rl_envs_[auv_id]->reset(target_depth, initial_depth);

            // 🔧 重置 DDPGTestManager 的 last_actions_，与环境内部状态保持一致
            if (auv_id < last_actions_.size()) {
                last_actions_[auv_id].assign(2, 0.0);  // 重置为 [0, 0]
            }

            std::cout << "[EPISODE] AUV" << auv_id << " | Episode restarted" << std::endl;
        }
    }
    } catch (const std::length_error& e) {
        std::cerr << "\033[1;31m[FATAL] std::length_error: " << e.what() << "\033[0m" << std::endl;
        std::cerr << "  GetEpisodeCount()=" << GetEpisodeCount() << std::endl;
        std::cerr << "  num_aucs_=" << num_aucs_ << std::endl;
        std::cerr << "  rl_envs_.size()=" << rl_envs_.size() << std::endl;
        std::cerr << "  auv_robots_.size()=" << auv_robots_.size() << std::endl;
        std::cerr << "  last_actions_.size()=" << last_actions_.size() << std::endl;
        std::cerr << "  shared_actions_.size()=" << shared_actions_.size() << std::endl;
        std::cerr << "  shared_states_.size()=" << shared_states_.size() << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "\033[1;31m[FATAL] Exception: " << e.what() << "\033[0m" << std::endl;
        std::cerr << "  GetEpisodeCount()=" << GetEpisodeCount() << std::endl;
    }

    // 更新上一帧深度（用于UI显示，使用AUV0）
    last_depth_ = GetCurrentDepth(0);
}

double DDPGTestManager::GetCurrentDepth(size_t auv_id) const
{
    // 允许的例外：从Robot位置读取深度
    // 理由：真实深度计就是直接测量压力→深度
    if (auv_id >= auv_robots_.size())
    {
        std::cerr << "[DDPGTest] ERROR: Invalid AUV ID " << auv_id << " (max: " << auv_robots_.size() - 1 << ")" << std::endl;
        return 0.0;
    }

    sf::FeatherstoneRobot* robot = auv_robots_[auv_id];
    if (robot)
    {
        // 使用getTransform()获取机器人位置
        sf::Transform transform = robot->getTransform();
        sf::Vector3 pos = transform.getOrigin();
        // Z轴向下，Z越大表示越深
        return pos.z();
    }
    return 0.0;
}

double DDPGTestManager::GetCurrentPitch(size_t auv_id) const
{
    // 从IMU实时获取pitch（多AUV支持）
    std::vector<double> imu_data = getIMUData(auv_id);
    if (!imu_data.empty()) {
        return imu_data[1] * 180.0 / M_PI;  // pitch转度数
    }
    return current_pitch_;  // 备用：返回缓存的值（仅用于单AUV模式）
}

std::vector<double> DDPGTestManager::getIMUData(size_t auv_id) const
{
    // 遵循Sim2Real原则：从IMU传感器获取数据
    std::vector<double> imu_data(9, 0.0);

    if (auv_id >= auv_robots_.size())
    {
        std::cerr << "[DDPGTest] ERROR: Invalid AUV ID " << auv_id << " (max: " << auv_robots_.size() - 1 << ")" << std::endl;
        return imu_data;
    }

    sf::FeatherstoneRobot* robot = auv_robots_[auv_id];
    if (robot)
    {
        // 根据AUV ID构建IMU传感器名称
        std::string imu_name = "IMU_" + std::to_string(auv_id);
        sf::Sensor* sensor = robot->getSensor(imu_name);
        sf::IMU* imu = dynamic_cast<sf::IMU*>(sensor);
        if (imu)
        {
            // 🔧 只调用一次 getLastSample()，避免竞态条件（单AUV不崩溃，多AUV崩溃）
            sf::Sample sample = imu->getLastSample();
            if (sample.getNumOfDimensions() >= 9)
            {
                for (size_t i = 0; i < 9; ++i)
                {
                    imu_data[i] = sample.getValue(i);
                }
            }
        }
    }

    return imu_data;
}

void DDPGTestManager::SetThrusterAction(const std::vector<double>& action, size_t auv_id)
{
    if (action.size() != DDPGEnvironment::ACTION_DIM)
    {
        std::cerr << "[DDPGTest] Invalid action size: " << action.size()
                  << " (expected " << DDPGEnvironment::ACTION_DIM << ")" << std::endl;
        return;
    }

    if (auv_id >= auv_robots_.size())
    {
        std::cerr << "[DDPGTest] ERROR: Invalid AUV ID " << auv_id << " (max: " << auv_robots_.size() - 1 << ")" << std::endl;
        return;
    }

    // action: [stern, bow] 2维动作，独立控制两个垂直推进器
    double stern_setpoint = action[0];
    double bow_setpoint = action[1];

    // 应用浮力补偿
    double stern_compensated = AUVConfig::BUOYANCY_COMPENSATION + stern_setpoint;
    double bow_compensated = AUVConfig::BUOYANCY_COMPENSATION + bow_setpoint;

    // 限制范围到[-1, 1]
    stern_compensated = std::max(-1.0, std::min(1.0, stern_compensated));
    bow_compensated = std::max(-1.0, std::min(1.0, bow_compensated));

    // 应用到两个垂直推进器
    sf::FeatherstoneRobot* robot = auv_robots_[auv_id];
    std::string stern_name = "ThrusterHeaveStern_" + std::to_string(auv_id);
    std::string bow_name = "ThrusterHeaveBow_" + std::to_string(auv_id);
    sf::Thruster* thHeaveStern = dynamic_cast<sf::Thruster*>(robot->getActuator(stern_name));
    sf::Thruster* thHeaveBow = dynamic_cast<sf::Thruster*>(robot->getActuator(bow_name));

    if (thHeaveStern && thHeaveBow)
    {
        // 负号：正值表示向下推（增加深度）
        thHeaveStern->setSetpoint(-stern_compensated);
        thHeaveBow->setSetpoint(-bow_compensated);
    }
    else
    {
        std::cerr << "[DDPGTest] ERROR: Thrusters not found for AUV" << auv_id << "!" << std::endl;
    }
}

void DDPGTestManager::StartEpisode(double target_depth)
{
    size_t episode = GetEpisodeCount() + 1;
    size_t stage = GetCurrentStage();

    // 重置OU过程（每次episode重新开始）
    if (ou_horizontal_) ou_horizontal_->reset();
    if (ou_vertical_) ou_vertical_->reset();

    // 🆕 课程学习：概率性平静水域
    double ou_enable_prob = GetOUEnableProbability();
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

    bool enable_ou = prob_dist(gen) < ou_enable_prob;

    // 精简输出：第1行 - episode摘要（AUV0红色）
    std::cout << "\033[1;31m[EPISODE] Ep=" << episode << " | Stage=" << stage
              << " | Target=" << target_depth << "m | OU_prob=" << (ou_enable_prob * 100) << "%\033[0m" << std::endl;

    // 第2行 - OU状态（AUV0红色）
    if (enable_ou) {
        double intensity = GenerateRandomOUIntensity();
        ou_horizontal_->setSigma(AUVConfig::OU_SIGMA_HORIZONTAL * intensity);
        ou_vertical_->setSigma(AUVConfig::OU_SIGMA_VERTICAL * intensity);
        EnableRandomPerturbation(true);
        std::cout << "\033[1;31m[OU] ENABLED | Intensity=" << intensity << "\033[0m" << std::endl;
    } else {
        EnableRandomPerturbation(false);
        std::cout << "\033[1;31m[OU] DISABLED | Calm water\033[0m" << std::endl;
    }

    // 🆕 多AUV模式：为每个AUV重置物理状态和RL环境
    for (size_t i = 0; i < num_aucs_; i++) {
        double initial_depth = ResetAUVPhysics(i);
        rl_envs_[i]->reset(target_depth, initial_depth);
    }

}

void DDPGTestManager::ResetEpisode()
{
    // 清空所有AUV的推进器
    for (size_t i = 0; i < num_aucs_; i++) {
        rl_envs_[i]->reset_episode();

        sf::FeatherstoneRobot* robot = auv_robots_[i];
        if (robot) {
            std::string stern_name = "ThrusterHeaveStern_" + std::to_string(i);
            std::string bow_name = "ThrusterHeaveBow_" + std::to_string(i);
            sf::Thruster* thHeaveStern = dynamic_cast<sf::Thruster*>(robot->getActuator(stern_name));
            sf::Thruster* thHeaveBow = dynamic_cast<sf::Thruster*>(robot->getActuator(bow_name));

            if (thHeaveStern)
                thHeaveStern->setSetpoint(0.0);
            if (thHeaveBow)
                thHeaveBow->setSetpoint(0.0);
        }
    }

    std::cout << "[DDPGTest] Episode reset for all " << num_aucs_ << " AUVs" << std::endl;
}

double DDPGTestManager::ResetAUVPhysics(size_t auv_id)
{
    // 获取机器人
    sf::FeatherstoneRobot* robot = auv_robots_[auv_id];
    if (!robot)
    {
        std::cerr << "[DDPGTest] ERROR: GIRONA500 robot not found!" << std::endl;
        return GetCurrentDepth(auv_id);
    }

    // 生成随机深度（1~10m）
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> depth_dist(AUVConfig::INITIAL_DEPTH_MIN, AUVConfig::INITIAL_DEPTH_MAX);
    double new_depth = depth_dist(gen);

    // 先清空推进器，避免重置后立即受到推力
    std::string stern_name = "ThrusterHeaveStern_" + std::to_string(auv_id);
    std::string bow_name = "ThrusterHeaveBow_" + std::to_string(auv_id);
    sf::Thruster* thHeaveStern = dynamic_cast<sf::Thruster*>(robot->getActuator(stern_name));
    sf::Thruster* thHeaveBow = dynamic_cast<sf::Thruster*>(robot->getActuator(bow_name));
    if (thHeaveStern) thHeaveStern->setSetpoint(0.0);
    if (thHeaveBow) thHeaveBow->setSetpoint(0.0);

    // 获取当前位置（保留X, Y坐标，只改变Z）
    sf::Transform current_transform = robot->getTransform();
    sf::Vector3 current_pos = current_transform.getOrigin();

    // 设置新位置（Z轴向下为正，深度就是Z值）
    sf::Vector3 new_pos(current_pos.x(), current_pos.y(), new_depth);

    // 使用水平姿态（单位四元数），避免重置后立即触发倾斜终止条件
    sf::Quaternion level_rotation(0, 0, 0, 1);  // 单位四元数 = 无旋转
    sf::Transform new_transform(level_rotation, new_pos);

    // 调用 Respawn() 重生机器人到新位置
    robot->Respawn(this, new_transform);

    // 精简输出：一行搞定
    std::cout << "[RESET] AUV" << auv_id << " → depth=" << new_depth << "m (verified)" << std::endl;

    return new_depth;
}

// ============================================================================
// 随机扰动控制接口实现（OU过程）
// ============================================================================

void DDPGTestManager::EnableRandomPerturbation(bool enable)
{
    perturbation_enabled_ = enable;

    if (enable)
    {
        // 重置OU过程
        if (ou_horizontal_) ou_horizontal_->reset();
        if (ou_vertical_) ou_vertical_->reset();

        std::cout << "[DDPGTest] OU random perturbation ENABLED" << std::endl;
    }
    else
    {
        // 清零洋流
        if (ocean_current_field_)
            ocean_current_field_->setVelocity(sf::Vector3(0, 0, 0));

        std::cout << "[DDPGTest] OU random perturbation DISABLED" << std::endl;
    }
}

bool DDPGTestManager::IsRandomPerturbationEnabled() const
{
    return perturbation_enabled_;
}

void DDPGTestManager::GetCurrentPerturbation(double& horizontal, double& vertical) const
{
    horizontal = ou_horizontal_ ? ou_horizontal_->getState() : 0.0;
    vertical = ou_vertical_ ? ou_vertical_->getState() : 0.0;
}

// 🆕 课程学习：获取当前OU启用概率（基于episode数）
double DDPGTestManager::GetOUEnableProbability() const
{
    // 🆕 如果禁用课程学习，固定OU扰动概率为20%（最保守设置）
    if (!CalmWaterConfig::ENABLE_CURRICULUM) {
        return CalmWaterConfig::STAGE4_PROB;  // 20% - 最保守的平静水域概率
    }

    size_t total_episodes = GetEpisodeCount();

    if (total_episodes < CalmWaterConfig::STAGE1_EPISODES)
        return CalmWaterConfig::STAGE1_PROB;  // 50%
    else if (total_episodes < CalmWaterConfig::STAGE2_EPISODES)
        return CalmWaterConfig::STAGE2_PROB;  // 40%
    else if (total_episodes < CalmWaterConfig::STAGE3_EPISODES)
        return CalmWaterConfig::STAGE3_PROB;  // 30%
    else
        return CalmWaterConfig::STAGE4_PROB;  // 20%
}

// 🆕 课程学习：生成随机OU强度系数 [0, 1.0]
double DDPGTestManager::GenerateRandomOUIntensity() const
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(gen);
}

// 🆕 课程学习：获取当前课程阶段 (1-4)
size_t DDPGTestManager::GetCurrentStage() const
{
    size_t total_episodes = GetEpisodeCount();

    if (total_episodes < CalmWaterConfig::STAGE1_EPISODES)
        return 1;
    else if (total_episodes < CalmWaterConfig::STAGE2_EPISODES)
        return 2;
    else if (total_episodes < CalmWaterConfig::STAGE3_EPISODES)
        return 3;
    else
        return 4;
}

// 🆕 课程学习：获取指定阶段的动态权重配置
CalmWaterConfig::StageWeights CalmWaterConfig::GetStageWeights(size_t stage)
{
    switch (stage)
    {
        case 1: // Episode 0-20: 深度基础
            return {
                3.0,    // depth_error_weight
                0.5,    // pitch_weight
                0.0,    // smoothness_weight
                0.0,    // energy_weight
                5.0,    // pitch_reference
                0.2,    // depth_tolerance
                0.6,    // target_distance_sigma
                5.0,    // depth_stability_weight
                0.0,    // pitch_stability_weight
                5.0     // pitch_stability_threshold
            };
        case 2: // Episode 20-60: 深度巩固+引入pitch
            return {
                3.0,    // depth_error_weight
                0.6,    // pitch_weight
                0.0,    // smoothness_weight
                0.0,    // energy_weight
                4.0,    // pitch_reference
                0.15,    // depth_tolerance
                0.4,    // target_distance_sigma
                5.0,    // depth_stability_weight
                0.4,    // pitch_stability_weight
                7.0     // pitch_stability_threshold
            };
        case 3: // Episode 60-80: 姿态优化
            return {
                3.0,    // depth_error_weight
                0.8,    // pitch_weight
                0.0,    // smoothness_weight
                0.0,    // energy_weight
                3.0,    // pitch_reference
                0.1,   // depth_tolerance
                0.2,    // target_distance_sigma
                5.0,    // depth_stability_weight
                0.8,    // pitch_stability_weight
                5.0     // pitch_stability_threshold
            };
        case 4: // Episode 80+: 能效优化
            return {
                3.0,    // depth_error_weight
                0.8,    // pitch_weight
                2.0,    // smoothness_weight
                3.0,    // energy_weight
                3.0,    // pitch_reference
                0.1,    // depth_tolerance
                0.2,    // target_distance_sigma
                5.0,    // depth_stability_weight
                0.8,    // pitch_stability_weight
                3.0     // pitch_stability_threshold
            };
        default:
            return {
                3.0, 0.8, 0.8, 0.2, 3.0, 0.2, 0.2, 5.0, 0.1, 3.0
            };
    }
}

std::vector<double> DDPGTestManager::GetState() const
{
    // 返回第一个AUV的状态（用于兼容旧代码）
    return rl_envs_.empty() ? std::vector<double>() : rl_envs_[0]->get_state();
}

std::tuple<std::vector<double>, double, bool, std::string>
DDPGTestManager::StepRL(const std::vector<double>& action)
{
    // 使用第一个AUV（用于兼容旧代码）
    std::vector<double> imu_data = getIMUData(0);
    double current_depth = GetCurrentDepth(0);

    return rl_envs_.empty()
        ? std::make_tuple(std::vector<double>(), 0.0, true, std::string("No AUVs"))
        : rl_envs_[0]->step(action, imu_data, current_depth);
}

// ============================================================================
// 共享内存接口实现（替代ROS2）
// ============================================================================

void DDPGTestManager::InitSharedMemory()
{
    // 🆕 多AUV模式：为每个AUV创建独立的共享内存
    shared_states_.resize(num_aucs_);
    shared_actions_.resize(num_aucs_);
    shm_state_fds_.resize(num_aucs_);
    shm_action_fds_.resize(num_aucs_);
    last_actions_.resize(num_aucs_);

    for (size_t i = 0; i < num_aucs_; i++) {
        // 生成共享内存名称（每个AUV独立）
        std::string state_name = "/auv_state_shm_" + std::to_string(i);
        std::string action_name = "/auv_action_shm_" + std::to_string(i);

        // 创建或打开共享内存
        shm_state_fds_[i] = shm_open(state_name.c_str(), O_CREAT | O_RDWR, 0666);
        shm_action_fds_[i] = shm_open(action_name.c_str(), O_CREAT | O_RDWR, 0666);

        if (shm_state_fds_[i] == -1 || shm_action_fds_[i] == -1)
        {
            perror("[DDPGTest] shm_open failed");
            return;
        }

        // 设置共享内存大小
        ftruncate(shm_state_fds_[i], sizeof(SharedAUVState));
        ftruncate(shm_action_fds_[i], sizeof(SharedAUVAction));

        // 映射共享内存
        shared_states_[i] = static_cast<SharedAUVState*>(mmap(nullptr, sizeof(SharedAUVState),
                                                               PROT_READ | PROT_WRITE, MAP_SHARED, shm_state_fds_[i], 0));
        shared_actions_[i] = static_cast<SharedAUVAction*>(mmap(nullptr, sizeof(SharedAUVAction),
                                                                PROT_READ | PROT_WRITE, MAP_SHARED, shm_action_fds_[i], 0));

        if (shared_states_[i] == MAP_FAILED || shared_actions_[i] == MAP_FAILED)
        {
            perror("[DDPGTest] mmap failed");
            shared_states_[i] = nullptr;
            shared_actions_[i] = nullptr;
            return;
        }

        // 初始化共享内存
        std::memset(shared_states_[i], 0, sizeof(SharedAUVState));
        std::memset(shared_actions_[i], 0, sizeof(SharedAUVAction));

        // 设置auv_id
        shared_states_[i]->auv_id = static_cast<uint8_t>(i);
        shared_actions_[i]->auv_id = static_cast<uint8_t>(i);

        // 初始化last_action
        last_actions_[i].resize(DDPGEnvironment::ACTION_DIM, 0.0);

        std::cout << "[DDPGTest] Shared memory initialized for AUV" << i << std::endl;
        std::cout << "[DDPGTest]   State shm: " << state_name << std::endl;
        std::cout << "[DDPGTest]   Action shm: " << action_name << std::endl;
    }
}

void DDPGTestManager::PublishToSharedMemory(const std::vector<double>& state,
                                           double reward,
                                           bool done,
                                           int32_t episode_step,
                                           size_t auv_id)
{
    if (auv_id >= shared_states_.size() || !shared_states_[auv_id])
        return;

    // 写入状态到共享内存（7维）
    for (size_t i = 0; i < 7 && i < state.size(); ++i)
    {
        shared_states_[auv_id]->state[i] = state[i];
    }
    shared_states_[auv_id]->reward = reward;
    shared_states_[auv_id]->done = done;
    shared_states_[auv_id]->episode_step = episode_step;
    shared_states_[auv_id]->auv_id = static_cast<uint8_t>(auv_id);
}

bool DDPGTestManager::ReadActionFromSharedMemory(std::vector<double>& action, size_t auv_id)
{
    if (auv_id >= shared_actions_.size() || !shared_actions_[auv_id])
        return false;

    // 🆕 优先检查训练完成信号（方案B：任一AUV收到信号即停止）
    if (shared_actions_[auv_id]->training_complete)
    {
        // 使用static flag确保只执行一次（无论哪个AUV先收到信号）
        static bool stopped = false;
        if (!stopped)
        {
            stopped = true;

            std::cout << "\n" << std::string(70, '=') << std::endl;
            std::cout << "[TRAINING COMPLETE] Received signal from AUV" << auv_id << std::endl;
            std::cout << "[TRAINING COMPLETE] Training duration: "
                      << GetTrainingDuration() << " seconds" << std::endl;
            std::cout << "[TRAINING COMPLETE] Total episodes: " << GetEpisodeCount() << std::endl;
            std::cout << "[TRAINING COMPLETE] Closing CSV log files..." << std::endl;
            std::cout << std::string(70, '=') << std::endl;

            // 统一关闭CSV日志文件（单/多AUV共用逻辑）
            if (num_aucs_ > 1)
            {
                // 多AUV模式：关闭所有日志文件
                for (size_t i = 0; i < num_aucs_; i++) {
                    if (i < reward_log_files_.size() && reward_log_files_[i].is_open()) {
                        reward_log_files_[i].flush();
                        reward_log_files_[i].close();
                        std::cout << "[TRAINING COMPLETE] CSV log saved for AUV" << i
                                  << ": " << reward_log_filenames_[i] << std::endl;
                    }
                }
            }
            else
            {
                // 单AUV模式
                if (reward_log_file_.is_open())
                {
                    reward_log_file_.flush();
                    reward_log_file_.close();
                    std::cout << "[TRAINING COMPLETE] CSV log saved to: " << reward_log_filename_ << std::endl;
                }
            }

            // 停止物理仿真
            std::cout << "[TRAINING COMPLETE] Stopping physics simulation..." << std::endl;
            StopSimulation();
        }
        return false;  // 返回false表示没有读取到新动作，但已经处理了训练完成信号
    }

    // 检查是否有新动作
    if (!shared_actions_[auv_id]->ready)
        return false;

    // 读取2D动作 [stern, bow]
    action.resize(2);
    action[0] = shared_actions_[auv_id]->thrust[0];  // stern
    action[1] = shared_actions_[auv_id]->thrust[1];  // bow

    // 标记动作已应用
    shared_actions_[auv_id]->applied = true;
    shared_actions_[auv_id]->ready = false;

    return true;
}
