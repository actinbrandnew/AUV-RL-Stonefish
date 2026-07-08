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
//  RLTestManager.cpp
//  Stonefish
//
//  Created by Patryk Cieslak on 04/03/2014.
//  Copyright(c) 2014-2025 Patryk Cieslak. All rights reserved.
//

#include "RLTestManager.h"

#include "RLTestApp.h"
#include <core/FeatherstoneRobot.h>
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

RLTestManager::RLTestManager(sf::Scalar stepsPerSecond)
: SimulationManager(stepsPerSecond, sf::Solver::SI, sf::CollisionFilter::EXCLUSIVE),
  pid_controller_(nullptr), target_depth_(5.0), pid_enabled_(false), last_depth_(0.0),
  start_time_(0.0), logging_enabled_(false), ocean_current_field_(nullptr),
  automated_test_active_(false), automated_test_mode_(TEST_MODE_NONE),
  automated_test_start_time_(0.0), automated_test_duration_(0.0),
  ou_horizontal_(nullptr), ou_vertical_(nullptr), perturbation_enabled_(false),
  // 姿态控制初始化
  pitch_kp_(AUVConfig::PITCH_KP_INIT), pitch_kd_(AUVConfig::PITCH_KD_INIT),
  target_pitch_(AUVConfig::TARGET_PITCH_INIT), current_pitch_(0.0),
  last_pitch_error_(0.0), pitch_first_run_(true),
  // 控制输出初始化
  depth_output_(0.0), pitch_output_(0.0),
  thrust_stern_(0.0), thrust_bow_(0.0)
{
    // 初始化PID控制器，使用AUVConfig中的配置常量
    // 推进器setpoint范围：[-1, 1]
    // 不对称Kp：上升时用小增益防超调，下降时用大增益克服浮力
    pid_controller_ = new PIDController(
        AUVConfig::PID_KP_UP_INIT,      // 上升增益
        AUVConfig::PID_KP_DOWN_INIT,    // 下降增益
        AUVConfig::PID_KI_INIT,         // 积分增益
        AUVConfig::PID_KD_INIT,         // 微分增益
        AUVConfig::PID_OUTPUT_MIN,      // 输出下限
        AUVConfig::PID_OUTPUT_MAX       // 输出上限
    );
}

void RLTestManager::BuildScenario()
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

    // 🆕 创建可调节的洋流场（参考DDPGTest实现）
    // 初始速度为0，可通过SetCurrents()动态修改
    ocean_current_field_ = new sf::Uniform(sf::Vector3(0, 0, 0));
    getOcean()->AddVelocityField(ocean_current_field_);
    getOcean()->EnableCurrents();

    std::cout << "[RLTest] Ocean current field initialized (use SetCurrents() to modify)" << std::endl;

    // 🆕 初始化OU过程（随机扰动）
    ou_horizontal_ = new OUProcess(
        AUVConfig::OU_THETA, AUVConfig::OU_MU, AUVConfig::OU_SIGMA_HORIZONTAL,
        -AUVConfig::OU_CLIP_HORIZONTAL, AUVConfig::OU_CLIP_HORIZONTAL);
    ou_vertical_ = new OUProcess(
        AUVConfig::OU_THETA, AUVConfig::OU_MU, AUVConfig::OU_SIGMA_VERTICAL,
        -AUVConfig::OU_CLIP_VERTICAL, AUVConfig::OU_CLIP_VERTICAL);

    std::cout << "[RLTest] OU perturbation initialized (disabled by default)" << std::endl;
    std::cout << "[RLTest]   Horizontal: sigma=" << AUVConfig::OU_SIGMA_HORIZONTAL
              << " m/s, clip=±" << AUVConfig::OU_CLIP_HORIZONTAL << " m/s" << std::endl;
    std::cout << "[RLTest]   Vertical:   sigma=" << AUVConfig::OU_SIGMA_VERTICAL
              << " m/s, clip=±" << AUVConfig::OU_CLIP_VERTICAL << " m/s" << std::endl;

    getAtmosphere()->SetSunPosition(0.0, 60.0);
    getNED()->Init(41.77737, 3.03376, 0.0);
    
    sf::Terrain* seabed = new sf::Terrain("Seabed", sf::GetDataPath() + "terrain.png", 1.0, 1.0, 5.0, "Rock", "seabed", 5.f);
    AddStaticEntity(seabed, sf::Transform(sf::IQ(), sf::Vector3(0,0,15.0)));
    sf::Obstacle* cyl = new sf::Obstacle("Cyl", 0.5, 5.0, sf::I4(), "Fiberglass", "seabed");
    AddStaticEntity(cyl, sf::Transform(sf::Quaternion(0,M_PI_2,0), sf::Vector3(6.0,2.0,5.0)));
	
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

    // 注意：机械臂已移除 - 只保留AUV主体用于深度控制
    // 这样简化了模型，专注于定深度控制任务

    //Create thrusters
    std::array<std::string, 5> thrusterNames = {"ThrusterSway", "ThrusterSurgePort", "ThrusterSurgeStarboard", "ThrusterHeaveStern", "ThrusterHeaveBow"}; 
    std::array<sf::Thruster*, 5> thrusters;
    std::shared_ptr<sf::Polyhedron> propeller = std::make_shared<sf::Polyhedron>("Propeller", phy, sf::GetDataPath() + "propeller.obj", sf::Scalar(1), sf::I4(), "Dummy", "propeller");
    for(size_t i=0; i<thrusterNames.size(); ++i)
    {
        std::shared_ptr<sf::MechanicalPI> rotorDynamics;
        rotorDynamics = std::make_shared<sf::MechanicalPI>(1.0, 10.0, 5.0, 5.0);
        std::shared_ptr<sf::FDThrust> thrustModel;
        thrustModel = std::make_shared<sf::FDThrust>(0.18, 0.48, 0.48, 0.05, true, getOcean()->getLiquid().density);
        // 使用配置常量设置推进器最大推力
        thrusters[i] = new sf::Thruster(thrusterNames[i], propeller, rotorDynamics, thrustModel, 0.18, true,
                                         AUVConfig::THRUSTER_MAX_THRUST, true, true);
    }

    //Create VBS
    //std::vector<std::string> vmeshes;
    //vmeshes.push_back(sf::GetDataPath() + "vbs_max.obj");
    //vmeshes.push_back(sf::GetDataPath() + "vbs_min.obj");
    //sf::VariableBuoyancy* vbs = new sf::VariableBuoyancy("VBS", vmeshes, 0.002);

    //Create sensors - 简化为只保留深度控制所需的传感器
    sf::IMU* imu = new sf::IMU("IMU");
    imu->setNoise(sf::V0(), sf::Vector3(0.05, 0.05, 0.1), 0.0, sf::Vector3(0.01, 0.01, 0.02));

    sf::Pressure* press = new sf::Pressure("Pressure");
    press->setNoise(1.0);

    // 注意：去除了DVL、GPS、罗盘和所有视觉传感器
    // 只保留IMU（提供加速度、角速度、姿态）和压力传感器（提供深度）
    // 这些是深度控制任务所需的最小传感器集合

    //Create AUV - 简化版，不带机械臂
    sf::Robot* auv = new sf::FeatherstoneRobot("GIRONA500", false);

    //Mechanical structure - 只有Vehicle主体
    std::vector<sf::SolidEntity*> noArm;
    auv->DefineLinks(vehicle, noArm);
    auv->BuildKinematicStructure();

    // 无关节电机（机械臂已移除）

    //Thrusters
    auv->AddLinkActuator(thrusters[0], "Vehicle", sf::Transform(sf::Quaternion(M_PI_2,M_PI,0), sf::Vector3(-0.0137, 0.0307, -0.38)));
    auv->AddLinkActuator(thrusters[1], "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(-0.2807,-0.2587,-0.38)));
    auv->AddLinkActuator(thrusters[2], "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(-0.2807,0.2587,-0.38)));
    auv->AddLinkActuator(thrusters[3], "Vehicle", sf::Transform(sf::Quaternion(0,-M_PI_2,0), sf::Vector3(-0.5337,0.0,-0.6747)));
    auv->AddLinkActuator(thrusters[4], "Vehicle", sf::Transform(sf::Quaternion(0,-M_PI_2,0), sf::Vector3(0.5837,0.0,-0.6747)));
    //auv->AddLinkActuator(vbs, "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(-0.5,0.0,0.0)));

    //Sensors - 只添加IMU和压力传感器
    auv->AddLinkSensor(imu, "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(0,0,-0.7)));
    auv->AddLinkSensor(press, "Vehicle", sf::Transform(sf::IQ(), sf::Vector3(0.6,0,-0.7)));

    // 🆕 初始位置：根据测试模式选择深度
    double initial_depth = AUVConfig::INITIAL_DEPTH;
    if (CURRENT_TEST_MODE == TEST_MODE_RL_CALM_SEAS ||
        CURRENT_TEST_MODE == TEST_MODE_RL_PERTURBED_SEAS)
    {
        initial_depth = AUVConfig::RL_START_DEPTH;  // 7.0793m
    }
    AddRobot(auv, sf::Transform(sf::Quaternion(0,0,0), sf::Vector3(0.0,0.0,initial_depth)));

    // 🆕 自动化测试模式：如果设置了测试模式，自动启动测试
    if (CURRENT_TEST_MODE != TEST_MODE_NONE)
    {
        std::cout << "\n========================================" << std::endl;
        std::cout << "[AUTO TEST] Automated test mode enabled!" << std::endl;
        std::cout << "[AUTO TEST] Mode: " << CURRENT_TEST_MODE << std::endl;
        std::cout << "========================================\n" << std::endl;
        StartAutomatedTest(CURRENT_TEST_MODE);
    }
#endif
} 

void RLTestManager::SimulationStepCompleted(sf::Scalar timeStep)
{
    // PID深度控制 + 姿态PD控制（串级控制）
    if (pid_enabled_)
    {
        // 获取当前深度
        double current_depth = GetCurrentDepth();

        // 🆕 从IMU获取当前pitch角度（度）
        current_pitch_ = GetCurrentPitch();

        // ====== 深度环PID计算 ======
        depth_output_ = pid_controller_->compute(target_depth_, current_depth, timeStep);

        // ====== 姿态环PD计算（pitch控制）======
        double pitch_error = target_pitch_ - current_pitch_;  // 误差 [度]
        double pitch_p = pitch_kp_ * pitch_error;

        double pitch_d = 0.0;
        if (!pitch_first_run_)
        {
            pitch_d = pitch_kd_ * (pitch_error - last_pitch_error_) / timeStep;
        }
        pitch_output_ = pitch_p + pitch_d;
        last_pitch_error_ = pitch_error;
        pitch_first_run_ = false;

        // ====== 推力分配 ======
        // 尾部推进器：深度输出 + 姿态差动（pitch正→尾部加推力→抬尾）
        // 头部推进器：深度输出 - 姿态差动（pitch正→头部减推力→抬尾）
        thrust_stern_ = std::max(-1.0, std::min(1.0, depth_output_ + pitch_output_));
        thrust_bow_   = std::max(-1.0, std::min(1.0, depth_output_ - pitch_output_));

        // 应用控制信号到垂直推进器
        sf::Thruster* thHeaveStern = dynamic_cast<sf::Thruster*>(getRobot("GIRONA500")->getActuator("ThrusterHeaveStern"));
        sf::Thruster* thHeaveBow = dynamic_cast<sf::Thruster*>(getRobot("GIRONA500")->getActuator("ThrusterHeaveBow"));

        if (thHeaveStern && thHeaveBow)
        {
            // 控制信号取反：正值表示向下推（增加深度）
            thHeaveStern->setSetpoint(-thrust_stern_);
            thHeaveBow->setSetpoint(-thrust_bow_);
        }

        // 记录数据
        if (logging_enabled_)
        {
            LogStepData(getSimulationTime(), current_depth, target_depth_ - current_depth,
                        thrust_stern_, thrust_bow_, current_pitch_);
        }

        last_depth_ = current_depth;
    }

    // ====== 随机扰动更新（OU过程）======
    if (perturbation_enabled_ && ocean_current_field_)
    {
        double h_vel = ou_horizontal_->step(timeStep);
        double v_vel = ou_vertical_->step(timeStep);
        ocean_current_field_->setVelocity(sf::Vector3(h_vel, 0.0, v_vel));

        // 记录扰动数据
        if (perturbation_log_.is_open())
        {
            LogPerturbationData(getSimulationTime(), h_vel, v_vel);
        }
    }

    // ====== 自动化测试逻辑 ======
    if (automated_test_active_)
    {
        double current_time = getSimulationTime();
        double elapsed = current_time - automated_test_start_time_;

        // 检查测试是否完成
        if (elapsed >= automated_test_duration_)
        {
            std::cout << "\n========================================" << std::endl;
            std::cout << "[AUTO TEST] Test completed!" << std::endl;
            std::cout << "[AUTO TEST] Mode: " << automated_test_mode_ << std::endl;
            std::cout << "[AUTO TEST] Duration: " << elapsed << " s" << std::endl;
            std::cout << "[AUTO TEST] CSV saved to: " << automated_test_csv_filename_ << std::endl;
            std::cout << "========================================\n" << std::endl;

            // 停止数据记录
            EnableDataLogging(false);

            // 停止测试
            automated_test_active_ = false;

            // 注意：不停止仿真，让用户可以继续观察
        }
    }
}

// 设置目标深度
void RLTestManager::SetTargetDepth(double depth)
{
    // 只在目标深度真正改变时才重置PID（阈值1cm）
    if (std::abs(depth - target_depth_) > 0.01)
    {
        target_depth_ = depth;
        pid_controller_->reset();
        std::cout << "[PID] Target depth changed to " << depth << "m, PID reset" << std::endl;
    }
}

// 启用/禁用PID控制
void RLTestManager::EnablePIDControl(bool enable)
{
    pid_enabled_ = enable;
    if (enable)
    {
        pid_controller_->reset();
    }
    else
    {
        // 禁用PID时，清空推进器的推力
        sf::Thruster* thHeaveStern = dynamic_cast<sf::Thruster*>(getRobot("GIRONA500")->getActuator("ThrusterHeaveStern"));
        sf::Thruster* thHeaveBow = dynamic_cast<sf::Thruster*>(getRobot("GIRONA500")->getActuator("ThrusterHeaveBow"));

        if (thHeaveStern)
            thHeaveStern->setSetpoint(0.0);
        if (thHeaveBow)
            thHeaveBow->setSetpoint(0.0);
    }
}

// 设置PID参数（支持不对称增益）
void RLTestManager::SetPIDParams(double kp_up, double kp_down, double ki, double kd)
{
    if (pid_controller_)
    {
        pid_controller_->setKpUp(kp_up);
        pid_controller_->setKpDown(kp_down);
        pid_controller_->setKi(ki);
        pid_controller_->setKd(kd);
    }
}

// 获取PID参数（不对称）
void RLTestManager::GetPIDParams(double& kp_up, double& kp_down, double& ki, double& kd) const
{
    if (pid_controller_)
    {
        kp_up = pid_controller_->getKpUp();
        kp_down = pid_controller_->getKpDown();
        ki = pid_controller_->getKi();
        kd = pid_controller_->getKd();
    }
}

// 设置浮力补偿
void RLTestManager::SetBuoyancyCompensation(double buoyancy_comp)
{
    if (pid_controller_)
    {
        pid_controller_->setBuoyancyCompensation(buoyancy_comp);
    }
}

// 获取浮力补偿
double RLTestManager::GetBuoyancyCompensation() const
{
    if (pid_controller_)
    {
        return pid_controller_->getBuoyancyCompensation();
    }
    return 0.0;
}

// 获取PID内部状态（用于显示）
void RLTestManager::GetPIDInternalState(double& p_term, double& i_term, double& d_term, double& integral) const
{
    if (pid_controller_)
    {
        p_term = pid_controller_->getP_Term();
        i_term = pid_controller_->getI_Term();
        d_term = pid_controller_->getD_Term();
        integral = pid_controller_->getIntegral();
    }
    else
    {
        p_term = i_term = d_term = integral = 0.0;
    }
}

// ====== 姿态控制接口实现（pitch PD控制）======

double RLTestManager::GetCurrentPitch() const
{
    // 从IMU传感器获取pitch角度（弧度），转换为度
    sf::Robot* robot = const_cast<RLTestManager*>(this)->getRobot("GIRONA500");
    if (robot)
    {
        sf::Sensor* sensor = robot->getSensor("IMU");
        sf::IMU* imu = dynamic_cast<sf::IMU*>(sensor);
        if (imu)
        {
            sf::Sample sample = imu->getLastSample();
            // 检查sample是否有效且有足够维度
            // IMU数据格式: [roll, pitch, yaw, ω_x, ω_y, ω_z, a_x, a_y, a_z]
            if (sample.getNumOfDimensions() >= 2)
            {
                double pitch_rad = sample.getValue(1);  // pitch在索引1
                return pitch_rad * 180.0 / M_PI;        // 转换为度
            }
        }
    }
    return 0.0;
}

void RLTestManager::SetTargetPitch(double pitch)
{
    // 只在目标pitch真正改变时才重置微分项（阈值0.1度）
    if (std::abs(pitch - target_pitch_) > 0.1)
    {
        target_pitch_ = pitch;
        pitch_first_run_ = true;
        std::cout << "[Pitch PD] Target pitch changed to " << pitch << "deg, D-term reset" << std::endl;
    }
}

void RLTestManager::SetPitchPDParams(double kp, double kd)
{
    pitch_kp_ = kp;
    pitch_kd_ = kd;
}

void RLTestManager::GetPitchPDParams(double& kp, double& kd) const
{
    kp = pitch_kp_;
    kd = pitch_kd_;
}

void RLTestManager::GetControlOutputs(double& depth_output, double& pitch_output) const
{
    depth_output = depth_output_;
    pitch_output = pitch_output_;
}

void RLTestManager::GetThrusterValues(double& stern, double& bow) const
{
    stern = thrust_stern_;
    bow = thrust_bow_;
}

// 获取当前深度
double RLTestManager::GetCurrentDepth() const
{
    // 从Robot的位置获取深度（Z坐标，负值表示在水下）
    sf::Robot* robot = const_cast<RLTestManager*>(this)->getRobot("GIRONA500");
    if (robot)
    {
        sf::SolidEntity* link = robot->getLink(0);
        if (link)
        {
            // 获取link的变换矩阵
            sf::Transform transform = link->getOTransform();
            sf::Vector3 pos = transform.getOrigin();
            // Z轴向下，Z=0表示水面，Z越大表示越深
            // 所以深度 = Z（正值表示在水下）
            return pos.z();
        }
    }
    return 0.0;
}

// 记录数据（简化版：只记录time, depth, action）
void RLTestManager::LogStepData(double time, double depth, double depth_error,
                                double action_stern, double action_bow, double pitch)
{
    if (data_log_.is_open())
    {
        // CSV格式：time, depth, depth_error, pitch_deg, action_stern, action_bow
        // 与RL训练数据格式一致，便于对比分析
        data_log_ << std::fixed << std::setprecision(4)
                  << time << ","
                  << depth << ","
                  << depth_error << ","
                  << pitch << ","
                  << action_stern << ","
                  << action_bow << std::endl;
    }
}

// 启用/禁用数据记录
void RLTestManager::EnableDataLogging(bool enable)
{
    if (enable && !logging_enabled_)
    {
        // 生成带时间戳和测试模式的文件名
        auto now = std::chrono::system_clock::now();
        auto now_time = std::chrono::system_clock::to_time_t(now);

        // 确定测试模式字符串
        std::string mode_str;
        if (automated_test_active_)
        {
            mode_str = "Testmode" + std::to_string(static_cast<int>(automated_test_mode_));
        }
        else
        {
            mode_str = "Manual";
        }

        // 生成完整路径：stonefish/Tests/RLTest/TestData/TestmodeX_YYYYMMDD_HHMMSS.csv
        std::stringstream filepath;
        filepath << "/home/jacobi/ws/stonefish_ws/stonefish/Tests/RLTest/TestData/"
                 << mode_str << "_"
                 << std::put_time(std::localtime(&now_time), "%Y%m%d_%H%M%S")
                 << ".csv";

        automated_test_csv_filename_ = filepath.str();

        data_log_.open(automated_test_csv_filename_);
        if (data_log_.is_open())
        {
            // CSV头：时间、深度、动作（控制信号）
            data_log_ << "time,depth,action,pitch" << std::endl;
            logging_enabled_ = true;
            start_time_ = getSimulationTime();
            std::cout << "[RLTest] Data logging started. File: " << automated_test_csv_filename_ << std::endl;
        }
        else
        {
            std::cerr << "[RLTest] Failed to open log file: " << automated_test_csv_filename_ << std::endl;
        }
    }
    else if (!enable && logging_enabled_)
    {
        data_log_.close();
        logging_enabled_ = false;
        std::cout << "[RLTest] Data logging stopped." << std::endl;
    }
}

// ====== 洋流控制接口实现 ======

// 启用/禁用洋流
void RLTestManager::EnableCurrents(bool enable)
{
    if (enable)
    {
        getOcean()->EnableCurrents();
        std::cout << "[RLTest] Currents ENABLED" << std::endl;
    }
    else
    {
        getOcean()->DisableCurrents();
        std::cout << "[RLTest] Currents DISABLED" << std::endl;
    }
}

// 获取洋流状态（简化版本：假设洋流总是可用）
bool RLTestManager::GetCurrentsEnabled() const
{
    // Ocean类没有提供查询接口，返回true表示洋流系统可用
    return true;
}

// 设置洋流速度 [m/s]（参考DDPGTest实现）
// horizontal_velocity: 水平洋流速度（正值=X方向）
// vertical_velocity: 垂直洋流速度（正值=下沉/Z方向，负值=上浮）
void RLTestManager::SetCurrents(double horizontal_velocity, double vertical_velocity)
{
    if (!ocean_current_field_)
    {
        std::cerr << "[RLTest] ERROR: Ocean current field not initialized!" << std::endl;
        return;
    }

    // 设置洋流速度
    ocean_current_field_->setVelocity(sf::Vector3(horizontal_velocity, 0.0, vertical_velocity));

    std::cout << "[RLTest] Currents set: H=" << horizontal_velocity << " m/s, V=" << vertical_velocity << " m/s";

    if (vertical_velocity > 0.01)
        std::cout << " (Downward)" << std::endl;
    else if (vertical_velocity < -0.01)
        std::cout << " (Upward)" << std::endl;
    else
        std::cout << std::endl;
}

// ====== 自动化测试接口实现 ======

// 启动自动化测试
void RLTestManager::StartAutomatedTest(TestMode mode)
{
    // 获取测试配置
    TestConfig config = TestConfig::GetConfig(mode);

    std::cout << "\n========================================" << std::endl;
    std::cout << "[AUTO TEST] Starting automated test..." << std::endl;
    std::cout << "[AUTO TEST] Mode: " << mode << std::endl;
    std::cout << "[AUTO TEST] Target depth: " << config.target_depth << " m" << std::endl;
    std::cout << "[AUTO TEST] Horizontal current: " << config.horizontal_current << " m/s" << std::endl;
    std::cout << "[AUTO TEST] Vertical current: " << config.vertical_current << " m/s" << std::endl;
    std::cout << "[AUTO TEST] Duration: " << config.duration << " s" << std::endl;
    std::cout << "========================================\n" << std::endl;

    // 🆕 确保PID参数使用AUVConfig常量（与UI模式一致）
    SetPIDParams(
        AUVConfig::PID_KP_UP_INIT,
        AUVConfig::PID_KP_DOWN_INIT,
        AUVConfig::PID_KI_INIT,
        AUVConfig::PID_KD_INIT
    );
    SetBuoyancyCompensation(AUVConfig::BUOYANCY_COMP_INIT);

    std::cout << "[AUTO TEST] PID params: Kp_up=" << AUVConfig::PID_KP_UP_INIT
              << ", Kp_down=" << AUVConfig::PID_KP_DOWN_INIT
              << ", Ki=" << AUVConfig::PID_KI_INIT
              << ", Kd=" << AUVConfig::PID_KD_INIT
              << ", Buoyancy=" << AUVConfig::BUOYANCY_COMP_INIT << std::endl;

    // 🆕 根据配置选择扰动模式
    if (config.use_ou_perturbation)
    {
        // 测试模式3和4：使用OU随机扰动
        std::cout << "[AUTO TEST] Using OU random perturbation" << std::endl;
        std::cout << "[AUTO TEST] OU sigma: H=" << config.ou_sigma_horizontal
                  << ", V=" << config.ou_sigma_vertical << " m/s" << std::endl;

        if (ou_horizontal_) {
            ou_horizontal_->setSigma(config.ou_sigma_horizontal);
            ou_horizontal_->setSeed(config.ou_seed_horizontal);
            std::cout << "[AUTO TEST] OU horizontal: sigma=" << config.ou_sigma_horizontal
                      << ", seed=" << config.ou_seed_horizontal << std::endl;
        }
        if (ou_vertical_) {
            ou_vertical_->setSigma(config.ou_sigma_vertical);
            ou_vertical_->setSeed(config.ou_seed_vertical);
            std::cout << "[AUTO TEST] OU vertical: sigma=" << config.ou_sigma_vertical
                      << ", seed=" << config.ou_seed_vertical << std::endl;
        }

        // 启用随机扰动
        EnableRandomPerturbation(true);
    }
    else
    {
        // 测试模式1和2：使用固定洋流（或无洋流）
        SetCurrents(config.horizontal_current, config.vertical_current);
        EnableCurrents(true);
        std::cout << "[AUTO TEST] Using fixed currents: H=" << config.horizontal_current
                  << ", V=" << config.vertical_current << " m/s" << std::endl;
    }

    // 设置目标深度
    SetTargetDepth(config.target_depth);

    // 启用PID控制
    EnablePIDControl(true);

    // 🆕 先设置测试状态，再启动数据记录（否则文件名会是Manual）
    automated_test_active_ = true;
    automated_test_mode_ = mode;
    automated_test_start_time_ = getSimulationTime();
    automated_test_duration_ = config.duration;

    // 启动数据记录（此时automated_test_active_已为true，文件名会包含Testmode）
    EnableDataLogging(true);

    std::cout << "[AUTO TEST] Test started! Logging to: " << automated_test_csv_filename_ << std::endl;
}

// ====== 随机扰动控制接口实现 ======

void RLTestManager::EnableRandomPerturbation(bool enable)
{
    perturbation_enabled_ = enable;

    if (enable)
    {
        // 重置OU过程
        if (ou_horizontal_) ou_horizontal_->reset();
        if (ou_vertical_) ou_vertical_->reset();

        // 创建CSV文件（带时间戳和测试模式）
        auto now = std::chrono::system_clock::now();
        auto now_time = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << "/home/jacobi/ws/stonefish_ws/stonefish/Tests/RLTest/TestData/perturbation_"
           << std::put_time(std::localtime(&now_time), "%Y%m%d_%H%M%S");

        // 添加测试模式标识
        if (automated_test_active_)
        {
            ss << "_mode" << static_cast<int>(automated_test_mode_);
        }
        else
        {
            ss << "_manual";
        }
        ss << ".csv";

        perturbation_csv_filename_ = ss.str();
        perturbation_log_.open(perturbation_csv_filename_);
        perturbation_log_ << "time,horizontal_velocity,vertical_velocity\n";

        std::cout << "[RLTest] Random perturbation ENABLED (OU process)" << std::endl;
        std::cout << "[RLTest] Logging to: " << perturbation_csv_filename_ << std::endl;
    }
    else
    {
        // 禁用时归零洋流
        if (ocean_current_field_)
            ocean_current_field_->setVelocity(sf::Vector3(0, 0, 0));

        // 关闭CSV文件
        if (perturbation_log_.is_open())
        {
            perturbation_log_.close();
            std::cout << "[RLTest] Perturbation log saved: " << perturbation_csv_filename_ << std::endl;
        }

        std::cout << "[RLTest] Random perturbation DISABLED" << std::endl;
    }
}

bool RLTestManager::IsRandomPerturbationEnabled() const
{
    return perturbation_enabled_;
}

void RLTestManager::GetCurrentPerturbation(double& horizontal, double& vertical) const
{
    horizontal = ou_horizontal_ ? ou_horizontal_->getState() : 0.0;
    vertical = ou_vertical_ ? ou_vertical_->getState() : 0.0;
}

void RLTestManager::LogPerturbationData(double time, double h_vel, double v_vel)
{
    perturbation_log_ << std::fixed << std::setprecision(4)
                      << time << "," << h_vel << "," << v_vel << "\n";
}
