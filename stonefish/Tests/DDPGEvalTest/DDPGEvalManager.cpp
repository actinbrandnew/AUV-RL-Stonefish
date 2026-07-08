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
//  DDPGEvalManager.cpp
//  Stonefish
//
//  DDPG模型评估测试（纯推理模式）
//  Created by Assistant on 03/20/2026.
//

#include "DDPGEvalManager.h"

#include <core/FeatherstoneRobot.h>
#include <random>
#include <algorithm>
#include <cmath>
#include <thread>
#include <chrono>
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
#include <entities/forcefields/Uniform.h>
#include <utils/UnitSystem.h>
#include <core/NED.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// ============================================================================
// DDPGEvalManager 实现
// ============================================================================

DDPGEvalManager::DDPGEvalManager(sf::Scalar stepsPerSecond)
: SimulationManager(stepsPerSecond, sf::Solver::SI, sf::CollisionFilter::EXCLUSIVE),
  first_frame_(true),
  last_depth_(AUVConfig::EVAL_INITIAL_DEPTH),
  current_pitch_(0.0),
  target_depth_(7.0),
  last_action_(2, 0.0),  // 2维动作
  ocean_current_field_(nullptr),
  test_active_(false),
  test_mode_(TestMode::TEST_MODE_OU_PERTURBATION_LARGE_7M),
  test_start_time_(0.0),
  test_duration_(60.0),
  ou_horizontal_(nullptr),
  ou_vertical_(nullptr),
  shm_state_fd_(-1),
  shm_action_fd_(-1),
  shared_state_(nullptr),
  shared_action_(nullptr),
  state_publish_frame_count_(0)
{
    InitSharedMemory();
    std::cout << "[DDPGEval] Evaluation manager initialized" << std::endl;
}

DDPGEvalManager::~DDPGEvalManager()
{
    // 清理OU过程
    if (ou_horizontal_)
    {
        delete ou_horizontal_;
        ou_horizontal_ = nullptr;
    }
    if (ou_vertical_)
    {
        delete ou_vertical_;
        ou_vertical_ = nullptr;
    }

    // 清理共享内存
    if (shared_state_)
    {
        munmap(shared_state_, sizeof(SharedAUVState));
        shared_state_ = nullptr;
    }
    if (shared_action_)
    {
        munmap(shared_action_, sizeof(SharedAUVAction));
        shared_action_ = nullptr;
    }

    if (shm_state_fd_ != -1)
    {
        close(shm_state_fd_);
        shm_unlink(SHM_STATE_NAME);
    }
    if (shm_action_fd_ != -1)
    {
        close(shm_action_fd_);
        shm_unlink(SHM_ACTION_NAME);
    }

    // 关闭CSV文件
    if (test_data_log_.is_open())
    {
        test_data_log_.close();
        std::cout << "[DDPGEval] Test data saved to: " << test_csv_filename_ << std::endl;
    }

    // 关闭扰动CSV文件
    if (perturbation_log_.is_open())
    {
        perturbation_log_.close();
        std::cout << "[DDPGEval] Perturbation data saved to: " << perturbation_csv_filename_ << std::endl;
    }

    std::cout << "[DDPGEval] Cleanup complete" << std::endl;
}

void DDPGEvalManager::InitSharedMemory()
{
    // 创建共享内存
    shm_state_fd_ = shm_open(SHM_STATE_NAME, O_CREAT | O_RDWR, 0666);
    shm_action_fd_ = shm_open(SHM_ACTION_NAME, O_CREAT | O_RDWR, 0666);

    if (shm_state_fd_ == -1 || shm_action_fd_ == -1)
    {
        perror("[DDPGEval] shm_open failed");
        return;
    }

    // 设置大小
    ftruncate(shm_state_fd_, sizeof(SharedAUVState));
    ftruncate(shm_action_fd_, sizeof(SharedAUVAction));

    // 映射
    shared_state_ = static_cast<SharedAUVState*>(mmap(nullptr, sizeof(SharedAUVState),
                                                       PROT_READ | PROT_WRITE, MAP_SHARED, shm_state_fd_, 0));
    shared_action_ = static_cast<SharedAUVAction*>(mmap(nullptr, sizeof(SharedAUVAction),
                                                         PROT_READ | PROT_WRITE, MAP_SHARED, shm_action_fd_, 0));

    if (shared_state_ == MAP_FAILED || shared_action_ == MAP_FAILED)
    {
        perror("[DDPGEval] mmap failed");
        shared_state_ = nullptr;
        shared_action_ = nullptr;
        return;
    }

    // 初始化
    std::memset(shared_state_, 0, sizeof(SharedAUVState));
    std::memset(shared_action_, 0, sizeof(SharedAUVAction));

    std::cout << "[DDPGEval] Shared memory initialized" << std::endl;
}

void DDPGEvalManager::BuildScenario()
{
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
    EnableOcean(0.0);
    getOcean()->setWaterType(0.2);

    // 洋流力场
    ocean_current_field_ = new sf::Uniform(sf::Vector3(0, 0, 0));
    getOcean()->AddVelocityField(ocean_current_field_);
    getOcean()->EnableCurrents();

    getAtmosphere()->SetSunPosition(0.0, 60.0);
    getNED()->Init(41.77737, 3.03376, 0.0);

    sf::Terrain* seabed = new sf::Terrain("Seabed", sf::GetDataPath() + "terrain.png", 1.0, 1.0, 5.0, "Rock", "seabed", 5.f);
    AddStaticEntity(seabed, sf::Transform(sf::IQ(), sf::Vector3(0,0,15.0)));

    sf::Light* spot = new sf::Light("Spot", 0.02, 50.0, sf::Color::BlackBody(5000.0), 100.0);
    spot->AttachToWorld(sf::Transform(sf::Quaternion(0,0,M_PI/3.0), sf::Vector3(0.0,0.0,1.0)));
    AddActuator(spot);

    sf::Light* omni = new sf::Light("Omni", 0.02, sf::Color::BlackBody(5000.0), 10000.0);
    omni->AttachToWorld(sf::Transform(sf::Quaternion(0,0,M_PI/3.0), sf::Vector3(2.0,2.0,0.5)));
    AddActuator(omni);

    // AUV body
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

    // Internals
    sf::Cylinder* batteryCyl = new sf::Cylinder("BatteryCylinder", phy, 0.13, 0.6, sf::I4(), "Dummy", "manipulator");
    batteryCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(70));
    sf::Cylinder* portCyl = new sf::Cylinder("PortCylinder", phy, 0.13, 1.0, sf::I4(), "Dummy", "manipulator");
    portCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(20));
    sf::Cylinder* starboardCyl = new sf::Cylinder("StarboardCylinder", phy, 0.13, 1.0, sf::I4(), "Dummy", "manipulator");
    starboardCyl->ScalePhysicalPropertiesToArbitraryMass(sf::Scalar(20));

    // Build body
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

    // Thrusters
    std::array<std::string, 5> thrusterNames = {"ThrusterSway", "ThrusterSurgePort", "ThrusterSurgeStarboard", "ThrusterHeaveStern", "ThrusterHeaveBow"};
    std::array<sf::Thruster*, 5> thrusters;
    std::shared_ptr<sf::Polyhedron> propeller = std::make_shared<sf::Polyhedron>("Propeller", phy, sf::GetDataPath() + "propeller.obj", sf::Scalar(1), sf::I4(), "Dummy", "propeller");
    for(size_t i=0; i<thrusterNames.size(); ++i)
    {
        std::shared_ptr<sf::MechanicalPI> rotorDynamics = std::make_shared<sf::MechanicalPI>(1.0, 10.0, 5.0, 5.0);
        std::shared_ptr<sf::FDThrust> thrustModel = std::make_shared<sf::FDThrust>(0.18, 0.48, 0.48, 0.05, true, getOcean()->getLiquid().density);
        thrusters[i] = new sf::Thruster(thrusterNames[i], propeller, rotorDynamics, thrustModel, 0.18, true, 210.0, true, true);
    }

    // Sensors
    sf::IMU* imu = new sf::IMU("IMU");
    imu->setNoise(sf::V0(), sf::Vector3(0.05, 0.05, 0.1), 0.0, sf::Vector3(0.01, 0.01, 0.02));
    sf::Pressure* press = new sf::Pressure("Pressure");
    press->setNoise(1.0);

    // Robot
    sf::Robot* auv = new sf::FeatherstoneRobot("GIRONA500", false);
    std::vector<sf::SolidEntity*> noArm;
    auv->DefineLinks(vehicle, noArm);
    auv->BuildKinematicStructure();

    // Attach thrusters
    auv->AddLinkActuator(thrusters[0], "Vehicle", sf::Transform(sf::Quaternion(M_PI_2,M_PI,0), sf::Vector3(-0.0137, 0.0307, -0.38)));
    auv->AddLinkActuator(thrusters[1], "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(-0.2807,-0.2587,-0.38)));
    auv->AddLinkActuator(thrusters[2], "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(-0.2807,0.2587,-0.38)));
    auv->AddLinkActuator(thrusters[3], "Vehicle", sf::Transform(sf::Quaternion(0,-M_PI_2,0), sf::Vector3(-0.5337,0.0,-0.6747)));
    auv->AddLinkActuator(thrusters[4], "Vehicle", sf::Transform(sf::Quaternion(0,-M_PI_2,0), sf::Vector3(0.5837,0.0,-0.6747)));

    // Attach sensors
    auv->AddLinkSensor(imu, "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(0,0,-0.7)));
    auv->AddLinkSensor(press, "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(0.6,0,-0.7)));

    // Add robot at initial depth (使用 EVAL_INITIAL_DEPTH = 8m)
    AddRobot(auv, sf::Transform(sf::Quaternion(0,0,0), sf::Vector3(0.0,0.0,AUVConfig::EVAL_INITIAL_DEPTH)));

    std::cout << "[DDPGEval] Scenario built: GIRONA500 AUV at depth " << AUVConfig::EVAL_INITIAL_DEPTH << "m" << std::endl;

    // 启动测试
    TestMode mode = GetTestMode();
    StartTest(mode);
}

void DDPGEvalManager::StartTest(TestMode mode)
{
    test_config_ = TestConfig::GetConfig(mode);

    std::cout << "\n========================================" << std::endl;
    std::cout << "[DDPGEval] Starting evaluation test..." << std::endl;
    std::cout << "[DDPGEval] Mode: " << static_cast<int>(mode) << std::endl;

    // 检查环境变量
    const char* env_mode = std::getenv("DDPG_TEST_MODE");
    std::cout << "[DDPGEval] DDPG_TEST_MODE env: " << (env_mode ? env_mode : "(not set)") << std::endl;

    std::cout << "[DDPGEval] Target depth: " << test_config_.target_depth << " m" << std::endl;
    std::cout << "[DDPGEval] Use OU perturbation: " << (test_config_.use_ou_perturbation ? "YES" : "NO") << std::endl;
    if (test_config_.use_ou_perturbation)
    {
        std::cout << "[DDPGEval] OU sigma horizontal: " << test_config_.ou_sigma_horizontal << " m/s" << std::endl;
        std::cout << "[DDPGEval] OU sigma vertical: " << test_config_.ou_sigma_vertical << " m/s" << std::endl;
        std::cout << "[DDPGEval] OU seeds: " << test_config_.ou_seed_horizontal << ", " << test_config_.ou_seed_vertical << std::endl;
    }
    std::cout << "[DDPGEval] Duration: " << test_config_.duration << " s" << std::endl;

    // 警告：duration为0会导致测试立即结束
    if (test_config_.duration <= 0)
    {
        std::cout << "[DDPGEval] WARNING: Duration <= 0, test will end immediately!" << std::endl;
        std::cout << "[DDPGEval] Please set DDPG_TEST_MODE to 1-4 (not 0)" << std::endl;
    }

    std::cout << "[DDPGEval] Model path: " << GetModelPath() << std::endl;
    std::cout << "========================================\n" << std::endl;

    test_active_ = true;
    test_mode_ = mode;
    test_start_time_ = getSimulationTime();
    test_duration_ = test_config_.duration;
    target_depth_ = test_config_.target_depth;

    // 设置固定洋流（模式1-2）
    if (ocean_current_field_ && !test_config_.use_ou_perturbation)
    {
        ocean_current_field_->setVelocity(sf::Vector3(test_config_.horizontal_current, 0.0, test_config_.vertical_current));
        std::cout << "[DDPGEval] Fixed current set: (" << test_config_.horizontal_current << ", 0, " << test_config_.vertical_current << ") m/s" << std::endl;
    }

    // 初始化OU过程（模式3-4）
    if (test_config_.use_ou_perturbation)
    {
        // 创建OU过程（与RLTest保持一致）
        ou_horizontal_ = new OUProcess(0.5, 0.0, test_config_.ou_sigma_horizontal, -1.0, 1.0);
        ou_vertical_ = new OUProcess(0.5, 0.0, test_config_.ou_sigma_vertical, -0.4, 0.4);

        // 设置固定种子（与RLTest保持一致，确保对比实验相同）
        ou_horizontal_->setSeed(test_config_.ou_seed_horizontal);
        ou_vertical_->setSeed(test_config_.ou_seed_vertical);

        std::cout << "[DDPGEval] OU processes initialized with fixed seeds" << std::endl;
    }

    // 创建主CSV文件
    auto now = std::chrono::system_clock::now();
    auto now_time = std::chrono::system_clock::to_time_t(now);
    std::stringstream filename;
    filename << "/home/jacobi/ws/stonefish_ws/stonefish/Tests/DDPGEvalTest/TestData/"
             << "DDPG_Eval_Mode" << static_cast<int>(mode) << "_"
             << std::put_time(std::localtime(&now_time), "%Y%m%d_%H%M%S")
             << ".csv";
    test_csv_filename_ = filename.str();

    test_data_log_.open(test_csv_filename_);
    if (test_data_log_.is_open())
    {
        test_data_log_ << "time,depth,target_depth,action_stern,action_bow,pitch" << std::endl;
        std::cout << "[DDPGEval] CSV log started: " << test_csv_filename_ << std::endl;
    }
    else
    {
        std::cerr << "[DDPGEval] Failed to open CSV file: " << test_csv_filename_ << std::endl;
    }

    // 创建扰动CSV文件（如果使用OU扰动）
    if (test_config_.use_ou_perturbation)
    {
        std::stringstream pert_filename;
        pert_filename << "/home/jacobi/ws/stonefish_ws/stonefish/Tests/DDPGEvalTest/TestData/"
                      << "perturbation_Mode" << static_cast<int>(mode) << "_"
                      << std::put_time(std::localtime(&now_time), "%Y%m%d_%H%M%S")
                      << ".csv";
        perturbation_csv_filename_ = pert_filename.str();

        perturbation_log_.open(perturbation_csv_filename_);
        if (perturbation_log_.is_open())
        {
            perturbation_log_ << "time,horizontal_vel,vertical_vel" << std::endl;
            std::cout << "[DDPGEval] Perturbation log started: " << perturbation_csv_filename_ << std::endl;
        }
    }

    std::cout << "[DDPGEval] Test started!" << std::endl;
}

void DDPGEvalManager::SimulationStepCompleted(sf::Scalar timeStep)
{
    if (first_frame_)
    {
        last_depth_ = GetCurrentDepth();
        latest_depth_ = last_depth_;
        first_frame_ = false;
        return;
    }

    if (!test_active_)
        return;

    // ===== 步骤1: 传感器数据采集 (每step都执行) =====
    double current_depth = GetCurrentDepth();
    latest_imu_data_ = getIMUData();
    latest_depth_dot_ = (current_depth - latest_depth_) / timeStep;
    latest_depth_ = current_depth;

    // 更新pitch角度（用于UI显示）
    double pitch_rad = latest_imu_data_[1];  // IMU output: [roll, pitch, yaw, ...]
    current_pitch_ = pitch_rad * 180.0 / M_PI;  // 转换为度

    // 应用OU扰动（如果启用）
    if (test_config_.use_ou_perturbation && ou_horizontal_ && ou_vertical_)
    {
        double h_vel = ou_horizontal_->step(timeStep);
        double v_vel = ou_vertical_->step(timeStep);
        ocean_current_field_->setVelocity(sf::Vector3(h_vel, 0.0, v_vel));

        // 记录扰动数据
        double elapsed = getSimulationTime() - test_start_time_;
        LogPerturbationData(elapsed, h_vel, v_vel);
    }

    // ===== 步骤2: 降采样计数 =====
    ++state_publish_frame_count_;
    if (state_publish_frame_count_ < AUVConfig::STATE_DOWNSAMPLE_FACTOR)
    {
        // 不调用同步状态机，继续物理仿真
        // 但仍然使用最后的动作控制推进器
        SetThrusterAction(last_action_);
        return;
    }
    state_publish_frame_count_ = 0;

    // ===== 步骤2.5: 深度保护检查（优先于Python推理） =====
    if (current_depth < AUVConfig::DEPTH_SAFETY_MIN ||
        current_depth > AUVConfig::DEPTH_SAFETY_MAX)
    {
        // 深度超出安全范围，启用保护模式
        std::vector<double> rescue_action(2);

        if (current_depth < AUVConfig::DEPTH_SAFETY_MIN)
        {
            // 太浅了（< 1m）：使用最大向下推力
            rescue_action[0] = 1.0;   // stern full down
            rescue_action[1] = 1.0;   // bow full down
        }
        else  // current_depth > AUVConfig::DEPTH_SAFETY_MAX
        {
            // 太深了（> 10m）：使用最大向上推力
            rescue_action[0] = -1.0;  // stern full up
            rescue_action[1] = -1.0;  // bow full up
        }

        last_action_ = rescue_action;
        SetThrusterAction(rescue_action);

        // 记录保护模式激活（只在首次激活时打印）
        static bool protection_warned = false;
        if (!protection_warned)
        {
            std::cout << "[SAFETY] Depth protection activated! depth=" << current_depth
                      << "m (safe range: " << AUVConfig::DEPTH_SAFETY_MIN
                      << "~" << AUVConfig::DEPTH_SAFETY_MAX << "m)" << std::endl;
            protection_warned = true;
        }

        // 跳过 SyncStateMachine，不使用 Python 推理
        return;
    }

    // ===== 步骤3: 状态机同步 (每20ms调用) =====
    SyncStateMachine();

    // ===== 步骤4: 数据记录 =====
    double elapsed = getSimulationTime() - test_start_time_;
    double pitch = latest_imu_data_[1] * 180.0 / M_PI;
    LogTestData(elapsed, current_depth, last_action_, pitch);

    // ===== 步骤5: 检查测试结束 =====
    if (elapsed >= test_duration_)
    {
        std::cout << "\n========================================" << std::endl;
        std::cout << "[DDPGEval] Test completed!" << std::endl;
        std::cout << "[DDPGEval] Mode: " << static_cast<int>(test_mode_) << std::endl;
        std::cout << "[DDPGEval] Duration: " << test_duration_ << " s" << std::endl;
        std::cout << "[DDPGEval] Final depth: " << current_depth << " m" << std::endl;
        std::cout << "[DDPGEval] Target depth: " << target_depth_ << " m" << std::endl;
        std::cout << "[DDPGEval] Final error: " << (target_depth_ - current_depth) << " m" << std::endl;
        std::cout << "[DDPGEval] CSV saved to: " << test_csv_filename_ << std::endl;
        if (test_config_.use_ou_perturbation)
        {
            std::cout << "[DDPGEval] Perturbation CSV: " << perturbation_csv_filename_ << std::endl;
        }
        std::cout << "========================================\n" << std::endl;

        test_data_log_.close();
        if (perturbation_log_.is_open())
            perturbation_log_.close();
        test_active_ = false;

        // 通知Python端
        if (shared_action_)
        {
            shared_action_->training_complete = true;
        }

        StopSimulation();
    }

    last_depth_ = current_depth;
}

double DDPGEvalManager::GetCurrentDepth() const
{
    sf::Robot* robot = const_cast<DDPGEvalManager*>(this)->getRobot("GIRONA500");
    if (robot)
    {
        sf::SolidEntity* link = robot->getLink(0);
        if (link)
        {
            return link->getOTransform().getOrigin().z();
        }
    }
    return 0.0;
}

double DDPGEvalManager::GetCurrentPitch() const
{
    return current_pitch_;  // 直接返回存储的值（已是度数）
}

std::vector<double> DDPGEvalManager::getIMUData() const
{
    std::vector<double> imu_data(9, 0.0);
    sf::Robot* robot = const_cast<DDPGEvalManager*>(this)->getRobot("GIRONA500");
    if (robot)
    {
        sf::Sensor* sensor = robot->getSensor("IMU");
        sf::IMU* imu = dynamic_cast<sf::IMU*>(sensor);
        if (imu && imu->getLastSample().getNumOfDimensions() == 9)
        {
            sf::Sample sample = imu->getLastSample();
            for (size_t i = 0; i < 9; ++i)
            {
                imu_data[i] = sample.getValue(i);
            }
        }
    }
    return imu_data;
}

void DDPGEvalManager::SetThrusterAction(const std::vector<double>& action)
{
    if (action.size() < 2)
        return;

    // 2维动作空间: [stern, bow]
    double stern = std::max(-1.0, std::min(1.0, action[0]));
    double bow = std::max(-1.0, std::min(1.0, action[1]));

    sf::Thruster* thHeaveStern = dynamic_cast<sf::Thruster*>(getRobot("GIRONA500")->getActuator("ThrusterHeaveStern"));
    sf::Thruster* thHeaveBow = dynamic_cast<sf::Thruster*>(getRobot("GIRONA500")->getActuator("ThrusterHeaveBow"));

    if (thHeaveStern && thHeaveBow)
    {
        thHeaveStern->setSetpoint(-stern);  // 负号：推进器方向
        thHeaveBow->setSetpoint(-bow);
    }
}

void DDPGEvalManager::PublishToSharedMemory(const std::vector<double>& state, double reward, bool done, int32_t step)
{
    // 此函数已弃用，改用SyncStateMachine()进行同步
    // 保留空函数避免编译错误
}

bool DDPGEvalManager::ReadActionFromSharedMemory(std::vector<double>& action)
{
    // 此函数已弃用，改用SyncStateMachine()进行同步
    // 保留空函数避免编译错误
    return false;
}

void DDPGEvalManager::LogTestData(double time, double depth, const std::vector<double>& action, double pitch)
{
    if (test_data_log_.is_open())
    {
        double stern = action.size() >= 1 ? action[0] : 0.0;
        double bow = action.size() >= 2 ? action[1] : 0.0;

        test_data_log_ << std::fixed << std::setprecision(3)
                       << time << ","
                       << depth << ","
                       << target_depth_ << ","
                       << stern << ","
                       << bow << ","
                       << pitch << std::endl;
    }
}

void DDPGEvalManager::LogPerturbationData(double time, double horizontal_vel, double vertical_vel)
{
    if (perturbation_log_.is_open())
    {
        perturbation_log_ << std::fixed << std::setprecision(3)
                          << time << ","
                          << horizontal_vel << ","
                          << vertical_vel << std::endl;
    }
}

// ============================================================================
// 同步状态机实现
// ============================================================================

void DDPGEvalManager::SyncStateMachine()
{
    if (!shared_state_ || !shared_action_)
        return;

    switch (sync_state_)
    {
    case SyncState::IDLE:
        PublishLatestState();
        sync_state_ = SyncState::WAIT_ACK;
        break;

    case SyncState::WAIT_ACK:
        if (!shared_state_->ready || shared_state_->applied)
        {
            sync_state_ = SyncState::WAIT_ACTION;
        }
        break;

    case SyncState::WAIT_ACTION:
        if (shared_action_->ready)
        {
            // 读取动作
            last_action_[0] = shared_action_->thrust[0];  // stern
            last_action_[1] = shared_action_->thrust[1];  // bow
            shared_action_->applied = true;
            shared_action_->ready = false;

            // 立即执行动作
            SetThrusterAction(last_action_);

            // 记录执行时间
            last_action_time_ = std::chrono::steady_clock::now();

            // 等待20ms时间约束
            sync_state_ = SyncState::WAIT_TIME;
        }
        break;

    case SyncState::WAIT_TIME:
        if (CheckTimeConstraint())
        {
            sync_state_ = SyncState::IDLE;
        }
        break;
    }
}

void DDPGEvalManager::PublishLatestState()
{
    if (!shared_state_)
        return;

    // 构建状态（使用最新传感器数据）
    std::vector<double> state(7, 0.0);
    state[0] = latest_imu_data_[4];  // ω_y (IMU output index 4)
    state[1] = latest_imu_data_[8];  // a_z (IMU output index 8)
    state[2] = target_depth_ - latest_depth_;  // depth error
    state[3] = latest_depth_dot_;    // depth dot
    state[4] = latest_imu_data_[1];  // pitch (IMU output index 1)
    state[5] = last_action_.size() >= 2 ? last_action_[0] : 0.0;  // last_stern
    state[6] = last_action_.size() >= 2 ? last_action_[1] : 0.0;  // last_bow

    ++episode_step_;
    double reward = -std::abs(state[2]);

    // 写入共享内存
    for (size_t i = 0; i < 7; ++i)
        shared_state_->state[i] = state[i];
    shared_state_->reward = reward;
    shared_state_->done = false;
    shared_state_->episode_step = episode_step_;
    shared_state_->applied = false;
    shared_state_->ready = true;  // 通知Python

    // 首次连接日志
    if (!python_connected_)
    {
        std::cout << "[DDPGEval] Publishing initial state, waiting for Python..." << std::endl;
        python_connected_ = true;  // 标记为已连接，后续由状态机处理等待
    }
}

bool DDPGEvalManager::CheckTimeConstraint()
{
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        now - last_action_time_).count();
    return elapsed >= 20;  // 20ms
}
