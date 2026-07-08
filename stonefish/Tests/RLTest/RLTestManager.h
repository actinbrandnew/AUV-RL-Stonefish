#ifndef __Stonefish__RLTestManager__
#define __Stonefish__RLTestManager__

#include <core/SimulationManager.h>
#include <entities/forcefields/Uniform.h>
#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <random>
#include <cmath>

// ============================================================================
// AUV配置常量 - 所有硬编码值应在此定义，便于维护和修改
// （必须在TestConfig之前定义，因为TestConfig使用AUVConfig中的常量）
// ============================================================================
struct AUVConfig
{
    // -------- 推进器参数 --------
    // static constexpr double THRUSTER_MAX_THRUST = 157.5;        // 原始值：最大推力 [N]（原105.0N的1.5倍）
    static constexpr double THRUSTER_MAX_THRUST = 210.0;        // 🆕 与DDPG对齐：最大推力 [N]（2.0×原始105.0N）
    static constexpr double THRUSTER_FORCE_SCALE = 2.0;          // 🆕 推力缩放因子（对应210N）

    // -------- AUV物理参数 --------
    static constexpr double AUV_MASS = 138.507;                  // AUV质量 [kg]
    static constexpr double GRAVITY = 9.81;                      // 重力加速度 [m/s²]
    static constexpr double WATER_DENSITY = 1000.0;              // 水密度 [kg/m³]

    // -------- 浮力补偿计算 --------
    // 净上浮力 = 浮力 - 重力
    // 浮力补偿值 × 最大推力 = 用于抵消净上浮力的推力
    // 原始实验：157.5 × 0.36 = 56.7 N（净上浮力）
    // 新推力210N，保持净上浮力不变：56.7 / 210.0 = 0.27
    // static constexpr double BUOYANCY_COMP_INIT = 0.36;          // 原始值：浮力补偿初始值（157.5N推力时调优）
    static constexpr double BUOYANCY_COMP_INIT = 0.27;          // 🆕 与210N推力对应的浮力补偿（保持净上浮力56.7N）
    static constexpr double BUOYANCY_COMP_MIN = 0.0;            // 浮力补偿最小值
    static constexpr double BUOYANCY_COMP_MAX = 0.8;            // 浮力补偿最大值
/* 无pitch环时的PID参数（仅深度控制）
    // -------- PID参数初始值（根据实验调优） --------
    static constexpr double PID_KP_UP_INIT = 0.5;              // 上升增益初始值（防止超调）
    static constexpr double PID_KP_DOWN_INIT = 0.5;             // 下降增益初始值（克服浮力）
    static constexpr double PID_KI_INIT = 0.1;                  // 积分增益初始值
    static constexpr double PID_KD_INIT = 0.9;                  // 微分增益初始值
*/

 // -------- PID参数初始值（根据实验调优） --------
    static constexpr double PID_KP_UP_INIT = 0.8;              // 上升增益初始值（防止超调）
    static constexpr double PID_KP_DOWN_INIT = 0.8;             // 下降增益初始值（克服浮力）
    static constexpr double PID_KI_INIT = 0.0;                  // 积分增益初始值
    static constexpr double PID_KD_INIT = 1.0;                  // 微分增益初始值

    // -------- PID参数范围 --------
    static constexpr double PID_KP_UP_MAX = 1.0;                // Kp_up滑块最大值
    static constexpr double PID_KP_DOWN_MAX = 1.5;              // Kp_down滑块最大值
    static constexpr double PID_KI_MAX = 0.5;                   // Ki滑块最大值
    static constexpr double PID_KD_MAX = 2.0;                   // Kd滑块最大值

    // -------- 姿态PD参数（pitch控制，无积分项）--------
    static constexpr double PITCH_KP_INIT = 0.1;                // pitch比例增益初始值（误差1度→输出0.1）
    static constexpr double PITCH_KD_INIT = 0.1;               // pitch微分增益初始值
    static constexpr double PITCH_KP_MAX = 0.5;                 // pitch Kp滑块最大值
    static constexpr double PITCH_KD_MAX = 1.0;                 // pitch Kd滑块最大值
    static constexpr double TARGET_PITCH_INIT = 0.0;            // 目标pitch初始值 [度]
    static constexpr double TARGET_PITCH_MAX = 30.0;            // 目标pitch最大值 [度]

    // -------- PID内部参数（抗饱和优化）--------
    static constexpr double PID_INTEGRAL_LIMIT_FACTOR = 0.5;    // I项最大贡献占输出范围的比例
    static constexpr double PID_SETPOINT_CHANGE_THRESHOLD = 0.5; // 目标变化阈值[m]，超过则重置积分
    static constexpr double PID_OUTPUT_MIN = -1.0;              // 输出下限
    static constexpr double PID_OUTPUT_MAX = 1.0;               // 输出上限

    // -------- 深度控制参数 --------
    static constexpr double TARGET_DEPTH_MIN = 0.0;             // 目标深度最小值 [m]
    static constexpr double TARGET_DEPTH_MAX = 15.0;            // 目标深度最大值 [m]
    static constexpr double TARGET_DEPTH_INIT = 5.0;            // 目标深度初始值 [m]
    static constexpr double INITIAL_DEPTH = 4.0;                // AUV初始深度 [m]

    // -------- RL对比测试参数 --------
    static constexpr double RL_TARGET_DEPTH = 5.0;              // RL对比目标深度 [m]
    static constexpr double RL_START_DEPTH = 7.0793;            // 起始深度 [m] (5 - (-2.0793))
    static constexpr double RL_CALM_SEAS_DURATION = 25.2;       // 平静海域时长 [s] (1260步/50Hz)
    static constexpr double RL_PERTURBED_SEAS_DURATION = 21.3;  // 扰动海域时长 [s] (1065步/50Hz)

    // -------- UI显示参数 --------
    static constexpr double DEPTH_ERROR_DISPLAY_RANGE = 2.0;    // 深度误差波形显示范围 [±m]
    static constexpr size_t WAVEFORM_TOTAL_FRAMES = 12000;      // 总帧数（3000点 × 4帧/点）
    static constexpr size_t WAVEFORM_SAMPLE_INTERVAL = 4;       // 采样间隔（每4帧记录1个点）
    static constexpr size_t WAVEFORM_DISPLAY_POINTS = 3000;     // 实际显示点数

    // -------- 数据记录参数 --------
    static constexpr double DEPTH_LOG_TOLERANCE = 1e-6;         // 深度计算容差

    // -------- 随机扰动参数（OU过程）--------
    static constexpr double OU_THETA = 0.5;              // 回归速度（越大回归均值越快）
    static constexpr double OU_MU = 0.0;                 // 长期均值（0=无偏扰动）
    static constexpr double OU_SIGMA_HORIZONTAL = 0.5;   // 水平扰动波动率 [m/s]
    static constexpr double OU_SIGMA_VERTICAL = 0.2;     // 垂直扰动波动率 [m/s]
    static constexpr double OU_CLIP_HORIZONTAL = 1.0;    // 水平扰动限幅 [m/s]
    static constexpr double OU_CLIP_VERTICAL = 0.4;      // 垂直扰动限幅 [m/s]
};

// ============================================================================
// 自动化测试模式配置（用于PID vs DDPG对比测试）
// ============================================================================
enum TestMode
{
    TEST_MODE_NONE = 0,                    // 正常调参模式（UI滑块可用）
    TEST_MODE_NO_CURRENT_7M = 1,           // 无洋流，目标深度7m（基准测试）
    TEST_MODE_NO_CURRENT_2M = 2,           // 无洋流，目标深度2m（浅水测试）
    TEST_MODE_OU_PERTURBATION_LARGE_7M = 3, // OU随机扰动（大波动），目标7m
    TEST_MODE_OU_PERTURBATION_SMALL_7M = 4, // OU随机扰动（小波动），目标7m
    TEST_MODE_RL_CALM_SEAS = 5,            // 🆕 RL对比-平静海域
    TEST_MODE_RL_PERTURBED_SEAS = 6         // 🆕 RL对比-扰动海域（强扰动）
};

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
        switch(mode)
        {
            case TEST_MODE_NO_CURRENT_7M:
                return {7.0, 0.0, 0.0, 20.0, false, 0.0, 0.0, 0, 0};
            case TEST_MODE_NO_CURRENT_2M:
                return {2.0, 0.0, 0.0, 20.0, false, 0.0, 0.0, 0, 0};
            case TEST_MODE_OU_PERTURBATION_LARGE_7M:
                // 大波动：使用当前AUVConfig中的OU参数
                return {7.0, 0.0, 0.0, 20.0, true,
                        AUVConfig::OU_SIGMA_HORIZONTAL,  // 0.5 m/s
                        AUVConfig::OU_SIGMA_VERTICAL,    // 0.2 m/s
                        42, 43};  // 固定种子
            case TEST_MODE_OU_PERTURBATION_SMALL_7M:
                // 小波动：减半的波动率
                return {7.0, 0.0, 0.0, 20.0, true,
                        AUVConfig::OU_SIGMA_HORIZONTAL / 2.0,  // 0.5 → 0.25 m/s
                        AUVConfig::OU_SIGMA_VERTICAL / 2.0,    // 0.2 → 0.1 m/s
                        44, 45}; // 不同种子（区别于大波动）
            case TEST_MODE_RL_CALM_SEAS:
                // 🆕 RL对比-平静海域：无扰动，目标5m
                return {AUVConfig::RL_TARGET_DEPTH, 0.0, 0.0,
                        AUVConfig::RL_CALM_SEAS_DURATION, false, 0.0, 0.0, 0, 0};
            case TEST_MODE_RL_PERTURBED_SEAS:
                // 🆕 RL对比-扰动海域：强扰动，目标5m
                return {AUVConfig::RL_TARGET_DEPTH, 0.0, 0.0,
                        AUVConfig::RL_PERTURBED_SEAS_DURATION, true,
                        AUVConfig::OU_SIGMA_HORIZONTAL/ 2.0,  // 0.5 m/s (强扰动)
                        AUVConfig::OU_SIGMA_VERTICAL/ 2.0,    // 0.2 m/s
                        42, 43};  // 与testmode3相同的种子
            default:
                return {5.0, 0.0, 0.0, 0.0, false, 0.0, 0.0, 0, 0};
        }
    }
};

// 🆕 设置此变量来选择测试模式（修改此值后重新编译）
// 0=正常调参模式，1~4=四种自动化测试模式
static constexpr TestMode CURRENT_TEST_MODE = TEST_MODE_RL_PERTURBED_SEAS;

// PID控制器类 - 用于深度控制（支持不对称增益+浮力补偿+抗饱和）
class PIDController
{
public:
    // 构造函数（支持不对称Kp）
    PIDController(double kp_up, double kp_down, double ki, double kd, double output_min, double output_max)
        : kp_up_(kp_up), kp_down_(kp_down), ki_(ki), kd_(kd),
          output_min_(output_min), output_max_(output_max),
          buoyancy_comp_(AUVConfig::BUOYANCY_COMP_INIT),
          integral_(0.0), last_error_(0.0), last_setpoint_(0.0), first_run_(true)
    {
        // kp_up: 上升增益（误差<0时使用，防止超调）
        // kp_down: 下降增益（误差>0时使用，克服浮力）
    }

    double compute(double setpoint, double measurement, double dt)
    {
        double error = setpoint - measurement;

        // 🆕 目标切换检测：目标变化超过阈值时重置积分
        if (std::abs(setpoint - last_setpoint_) > AUVConfig::PID_SETPOINT_CHANGE_THRESHOLD)
        {
            integral_ = 0.0;
            // 不重置first_run_，保留last_error_用于微分
        }
        last_setpoint_ = setpoint;

        // 不对称比例项：根据误差方向选择不同的Kp
        double kp_effective = (error >= 0) ? kp_down_ : kp_up_;
        p_term_ = kp_effective * error;

        // 微分项
        if (first_run_)
        {
            d_term_ = 0.0;
            std::cout << "[PID] First run, d_term=0" << std::endl;
        }
        else
        {
            double error_diff = error - last_error_;
            d_term_ = kd_ * error_diff / dt;
            // 每100次打印一次调试信息
            static int debug_cnt = 0;
            if (++debug_cnt >= 100) {
                std::cout << "[PID D-term] kd=" << kd_ << " error_diff=" << error_diff
                          << " dt=" << dt << " d_term=" << d_term_ << std::endl;
                debug_cnt = 0;
            }
        }
        last_error_ = error;
        first_run_ = false;
        
        // 🆕 条件积分：只在输出未饱和时累积
        // 先计算不含积分的临时输出
        double temp_output = p_term_ + d_term_ + buoyancy_comp_;

        // 只有当临时输出在限幅范围内时，才累积积分
        if (temp_output > output_min_ && temp_output < output_max_)
        {
            integral_ += error * dt;

            // 🆕 动态积分限幅：I项最大贡献不超过输出范围的50%
            double integral_limit = AUVConfig::PID_INTEGRAL_LIMIT_FACTOR / std::max(ki_, 0.001);
            integral_ = std::max(std::min(integral_, integral_limit), -integral_limit);
        }
        // 否则：输出已饱和，暂停积分累积（抗饱和）

        i_term_ = ki_ * integral_;

        

        // 计算输出 = P项 + I项 + D项 + 浮力补偿偏置
        double output = p_term_ + i_term_ + d_term_ + buoyancy_comp_;
        output = std::max(std::min(output, output_max_), output_min_);

        return output;
    }

    void reset()
    {
        integral_ = 0.0;
        last_error_ = 0.0;
        last_setpoint_ = 0.0;
        first_run_ = true;
    }

    // 设置PID参数
    void setKp(double kp) { kp_up_ = kp_down_ = kp; }
    void setKpUp(double kp_up) { kp_up_ = kp_up; }
    void setKpDown(double kp_down) { kp_down_ = kp_down; }
    void setKi(double ki) { ki_ = ki; }
    void setKd(double kd) { kd_ = kd; }

    // 设置浮力补偿偏置
    void setBuoyancyCompensation(double buoyancy_comp) { buoyancy_comp_ = buoyancy_comp; }

    // 获取PID参数
    double getKp() const { return (kp_up_ + kp_down_) / 2.0; }
    double getKpUp() const { return kp_up_; }
    double getKpDown() const { return kp_down_; }
    double getKi() const { return ki_; }
    double getKd() const { return kd_; }
    double getBuoyancyCompensation() const { return buoyancy_comp_; }

    // 获取PID各项的最新值
    double getLastError() const { return last_error_; }
    double getIntegral() const { return integral_; }
    double getP_Term() const { return p_term_; }
    double getI_Term() const { return i_term_; }
    double getD_Term() const { return d_term_; }

private:
    double kp_up_, kp_down_;
    double ki_, kd_;
    double output_min_, output_max_;
    double buoyancy_comp_;
    double integral_;
    double last_error_;
    double last_setpoint_;  // 🆕 用于检测目标切换
    bool first_run_;

    double p_term_, i_term_, d_term_;
};

// OU过程（Ornstein-Uhlenbeck）- 产生平滑的随机扰动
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

class RLTestManager : public sf::SimulationManager
{
public:
    RLTestManager(sf::Scalar stepsPerSecond);

    void BuildScenario();
    void SimulationStepCompleted(sf::Scalar timeStep);

    // PID深度控制接口
    void SetTargetDepth(double depth);
    double GetTargetDepth() const { return target_depth_; }  // 获取目标深度
    void EnablePIDControl(bool enable);
    double GetCurrentDepth() const;

    // PID参数调节接口（支持不对称增益）
    void SetPIDParams(double kp_up, double kp_down, double ki, double kd);
    void GetPIDParams(double& kp_up, double& kp_down, double& ki, double& kd) const;

    // 浮力补偿接口
    void SetBuoyancyCompensation(double buoyancy_comp);
    double GetBuoyancyCompensation() const;

    // 获取PID内部状态（用于显示）
    void GetPIDInternalState(double& p_term, double& i_term, double& d_term, double& integral) const;

    // 数据记录接口
    void EnableDataLogging(bool enable);

    // 🆕 洋流控制接口（用于PID vs DDPG对比测试）
    void SetCurrents(double horizontal_velocity, double vertical_velocity);  // 设置洋流速度[m/s]
    void EnableCurrents(bool enable);                                          // 启用/禁用洋流
    bool GetCurrentsEnabled() const;                                          // 获取洋流状态

    // 🆕 自动化测试接口（用于PID vs DDPG对比测试）
    void StartAutomatedTest(TestMode mode);                                   // 启动自动化测试
    bool IsAutomatedTestActive() const { return automated_test_active_; }    // 测试是否进行中

    // 🆕 随机扰动控制接口（OU过程）
    void EnableRandomPerturbation(bool enable);                              // 启用/禁用随机扰动
    bool IsRandomPerturbationEnabled() const;                                // 查询扰动状态
    void GetCurrentPerturbation(double& horizontal, double& vertical) const; // 获取当前扰动值

    // 🆕 姿态控制接口（pitch PD控制）
    void SetTargetPitch(double pitch);                                       // 设置目标pitch [度]
    double GetTargetPitch() const { return target_pitch_; }                  // 获取目标pitch
    double GetCurrentPitch() const;                                          // 获取当前pitch [度]
    void SetPitchPDParams(double kp, double kd);                             // 设置pitch PD参数
    void GetPitchPDParams(double& kp, double& kd) const;                     // 获取pitch PD参数

    // 🆕 获取控制输出（用于UI显示）
    void GetControlOutputs(double& depth_output, double& pitch_output) const;
    void GetThrusterValues(double& stern, double& bow) const;

    // 🆕 公开控制状态变量（供UI直接访问，避免频繁调用getter）
    double current_pitch_;                  // 当前pitch角度 [度]
    double depth_output_;                   // 深度环输出
    double pitch_output_;                   // 姿态环输出
    double thrust_stern_;                   // 尾部推进器推力
    double thrust_bow_;                     // 头部推进器推力

private:
    // 数据记录
    void LogStepData(double time, double depth, double depth_error,
                     double action_stern, double action_bow, double pitch);

    template <typename T>
    void PrintData(void* data, size_t length)
    {
        for (size_t i=0; i<length; ++i)
            std::cout << std::to_string(((T*)data)[i]) << ", ";
    }

    // PID控制相关
    PIDController* pid_controller_;
    double target_depth_;
    bool pid_enabled_;
    double last_depth_;
    sf::Scalar start_time_;

    // 数据记录
    std::ofstream data_log_;
    bool logging_enabled_;

    // 🆕 洋流控制
    sf::Uniform* ocean_current_field_;  // 可调节的洋流场

    // 🆕 自动化测试状态
    bool automated_test_active_;        // 自动化测试是否进行中
    TestMode automated_test_mode_;      // 当前测试模式
    double automated_test_start_time_;  // 测试开始时间
    double automated_test_duration_;    // 测试持续时间
    std::string automated_test_csv_filename_;  // CSV文件名

    // 🆕 随机扰动（OU过程）
    OUProcess* ou_horizontal_;          // 水平扰动
    OUProcess* ou_vertical_;            // 垂直扰动
    bool perturbation_enabled_;         // 扰动是否启用

    // 🆕 扰动数据记录
    std::ofstream perturbation_log_;
    std::string perturbation_csv_filename_;
    void LogPerturbationData(double time, double h_vel, double v_vel);

    // 🆕 姿态控制相关（pitch PD控制）
    double pitch_kp_;                       // pitch比例增益
    double pitch_kd_;                       // pitch微分增益
    double target_pitch_;                   // 目标pitch角度 [度]
    double last_pitch_error_;               // 上一次pitch误差（用于微分）
    bool pitch_first_run_;                  // pitch控制首次运行标志
};

#endif
