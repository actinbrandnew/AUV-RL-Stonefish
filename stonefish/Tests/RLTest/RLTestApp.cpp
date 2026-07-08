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
//  RLTestApp.cpp
//  Stonefish
//
//  Created by Patryk Cieslak on 03/03/2014.
//  Copyright (c) 2014-2025 Patryk Cieslak. All rights reserved.
//

#include "RLTestApp.h"

#include <actuators/Thruster.h>
#include <core/Robot.h>
#include <sensors/scalar/IMU.h>
#include <sensors/scalar/Pressure.h>
#include <graphics/IMGUI.h>
#include <core/Console.h>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <vector>

RLTestApp::RLTestApp(std::string dataDirPath, sf::RenderSettings s, sf::HelperSettings h, RLTestManager* sim)
    : sf::GraphicalSimulationApp("RLTest", dataDirPath, s, h, static_cast<sf::SimulationManager*>(sim)),
      target_depth_(AUVConfig::TARGET_DEPTH_INIT),
      pid_enabled_(false), logging_enabled_(false),
      kp_up_(AUVConfig::PID_KP_UP_INIT),
      kp_down_(AUVConfig::PID_KP_DOWN_INIT),
      ki_(AUVConfig::PID_KI_INIT),
      kd_(AUVConfig::PID_KD_INIT),
      buoyancy_comp_(AUVConfig::BUOYANCY_COMP_INIT),
      current_depth_(0), depth_error_(0),
      cycle_count_(0), frame_counter_(0),
      perturbation_enabled_(false),
      // 🆕 姿态控制初始化
      target_pitch_(AUVConfig::TARGET_PITCH_INIT),
      pitch_kp_(AUVConfig::PITCH_KP_INIT),
      pitch_kd_(AUVConfig::PITCH_KD_INIT),
      current_pitch_(0),
      depth_output_(0), pitch_output_(0),
      thrust_stern_(0), thrust_bow_(0)
{
    // 预分配历史数据空间（3000个点）
    depth_error_history_.reserve(AUVConfig::WAVEFORM_DISPLAY_POINTS);
}

void RLTestApp::DoHUD()
{
    // 首先调用基类的DoHUD()，绘制左上角的面板（DEBUG、SUN、OCEAN等）
    GraphicalSimulationApp::DoHUD();

    RLTestManager* simManager = static_cast<RLTestManager*>(getSimulationManager());

    // 🆕 自动化测试模式：禁用UI控制，显示测试状态
    if (simManager->IsAutomatedTestActive())
    {
        int windowW = getWindowWidth();
        int windowH = getWindowHeight();

        // 显示测试状态面板
        float panelX = windowW - 320.f;
        float panelY = 10.f;
        getGUI()->DoPanel(panelX, panelY, 310.f, 200.f);
        panelY += 5.f;

        getGUI()->DoLabel(panelX + 5.f, panelY, "AUTOMATED TEST MODE");
        panelY += 25.f;

        getGUI()->DoLabel(panelX + 5.f, panelY, "UI controls disabled");
        panelY += 20.f;

        double current_time = getSimulationManager()->getSimulationTime();
        getGUI()->DoLabel(panelX + 5.f, panelY, (std::string("Time: ") + std::to_string(current_time) + " s").c_str());
        panelY += 20.f;

        double current_depth = simManager->GetCurrentDepth();
        getGUI()->DoLabel(panelX + 5.f, panelY, (std::string("Depth: ") + std::to_string(current_depth) + " m").c_str());
        panelY += 20.f;

        // 显示目标深度和洋流信息
        getGUI()->DoLabel(panelX + 5.f, panelY, "Test configuration:");
        panelY += 20.f;
        getGUI()->DoLabel(panelX + 5.f, panelY, (std::string("Target: ") + std::to_string(simManager->GetTargetDepth()) + " m").c_str());

        // 获取当前测试模式（通过反射或者直接访问）
        // 这里简化处理，直接显示提示
        return;  // 跳过正常UI控制面板
    }

    // 获取窗口尺寸
    int windowW = getWindowWidth();
    int windowH = getWindowHeight();

    // ====== 右侧控制面板 ======
    float panelX = windowW - 220.f;  // 距离右边缘220像素
    float panelY = 10.f;

    // 绘制自定义面板背景
    getGUI()->DoPanel(panelX, panelY, 210.f, 820.f);
    panelY += 5.f;

    // 面板标题
    getGUI()->DoLabel(panelX + 5.f, panelY, "AUV PID CONTROL");
    panelY += 20.f;

    // ====== 深度控制UI ======
    sf::Uid id;
    id.owner = 20;

    // 目标深度滑块
    id.item = 0;
    target_depth_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f,
                                      sf::Scalar(AUVConfig::TARGET_DEPTH_MIN),
                                      sf::Scalar(AUVConfig::TARGET_DEPTH_MAX),
                                      target_depth_, "Target Depth [m]");
    panelY += 45.f;

    // PID启用按钮
    id.item = 1;
    bool pid_clicked = getGUI()->DoButton(id, panelX + 5.f, panelY, 200.f, 30.f,
                                          pid_enabled_ ? "Disable PID" : "Enable PID");
    panelY += 35.f;

    if (pid_clicked)
    {
        pid_enabled_ = !pid_enabled_;
        simManager->SetTargetDepth(target_depth_);
        simManager->EnablePIDControl(pid_enabled_);
    }
    else if (pid_enabled_ && !simManager->IsAutomatedTestActive())
    {
        // 实时更新目标深度（仅当不在自动化测试运行时）
        simManager->SetTargetDepth(target_depth_);
    }

    // ====== PID参数调节滑块 ======
    // 始终显示PID滑块（不管PID是否启用），方便调节
    {
        // PID标题
        getGUI()->DoLabel(panelX + 5.f, panelY, "PID PARAMETERS");
        panelY += 20.f;

        id.owner = 30;  // 使用新的owner ID

        // Kp_down滑块（下降增益，克服浮力）
        id.item = 0;
        kp_down_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f, sf::Scalar(0),
                                      sf::Scalar(AUVConfig::PID_KP_DOWN_MAX), kp_down_, "Kp_down");
        panelY += 45.f;

        // Kp_up滑块（上升增益，防止超调）
        id.item = 1;
        kp_up_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f, sf::Scalar(0),
                                    sf::Scalar(AUVConfig::PID_KP_UP_MAX), kp_up_, "Kp_up");
        panelY += 45.f;

        // Ki滑块
        id.item = 2;
        ki_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f, sf::Scalar(0),
                                 sf::Scalar(AUVConfig::PID_KI_MAX), ki_, "Ki");
        panelY += 45.f;

        // Kd滑块
        id.item = 3;
        kd_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f, sf::Scalar(0),
                                 sf::Scalar(AUVConfig::PID_KD_MAX), kd_, "Kd");
        panelY += 45.f;

        // 浮力补偿滑块
        id.item = 4;
        buoyancy_comp_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f,
                                           sf::Scalar(AUVConfig::BUOYANCY_COMP_MIN),
                                           sf::Scalar(AUVConfig::BUOYANCY_COMP_MAX),
                                           buoyancy_comp_, "Buoyancy Comp");
        panelY += 45.f;

        // 实时更新PID参数和浮力补偿
        simManager->SetPIDParams(kp_up_, kp_down_, ki_, kd_);
        simManager->SetBuoyancyCompensation(buoyancy_comp_);

        // 显示当前PID参数值（分两行避免超出面板宽度）
        std::stringstream ss;
        ss << "Kup=" << std::fixed << std::setprecision(2) << kp_up_
           << " Kdn=" << kp_down_ << " Bc=" << buoyancy_comp_;
        getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
        panelY += 15.f;

        ss.str("");
        ss << "Ki=" << ki_ << " Kd=" << kd_;
        getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
        panelY += 20.f;

        // 显示PID内部状态（P、I、D项和积分值）
        if (pid_enabled_)
        {
            double p_term, i_term, d_term, integral;
            simManager->GetPIDInternalState(p_term, i_term, d_term, integral);

            // 第一行：P和I项
            ss.str("");
            ss << "P:" << std::setprecision(2) << p_term
               << " I:" << i_term
               << " Int:" << integral;
            getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
            panelY += 15.f;

            // 第二行：D项单独显示，最大精度
            ss.str("");
            ss << "D:" << std::setprecision(10) << d_term;
            getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
            panelY += 20.f;
        }
    }

    // ====== 姿态PD控制滑块 ======
    {
        getGUI()->DoLabel(panelX + 5.f, panelY, "PITCH PD CONTROL");
        panelY += 20.f;

        id.owner = 40;  // 姿态控制owner ID

        // Target Pitch滑块
        id.item = 0;
        target_pitch_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f,
                                           sf::Scalar(-AUVConfig::TARGET_PITCH_MAX),
                                           sf::Scalar(AUVConfig::TARGET_PITCH_MAX),
                                           target_pitch_, "Target Pitch [deg]");
        panelY += 45.f;

        // Pitch Kp滑块
        id.item = 1;
        pitch_kp_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f, sf::Scalar(0),
                                       sf::Scalar(AUVConfig::PITCH_KP_MAX), pitch_kp_, "Pitch Kp");
        panelY += 45.f;

        // Pitch Kd滑块
        id.item = 2;
        pitch_kd_ = getGUI()->DoSlider(id, panelX + 5.f, panelY, 200.f, sf::Scalar(0),
                                       sf::Scalar(AUVConfig::PITCH_KD_MAX), pitch_kd_, "Pitch Kd");
        panelY += 45.f;

        // 实时更新姿态PD参数
        simManager->SetTargetPitch(target_pitch_);
        simManager->SetPitchPDParams(pitch_kp_, pitch_kd_);
    }

    // 数据记录按钮
    id.owner = 20;
    id.item = 2;
    bool log_clicked = getGUI()->DoButton(id, panelX + 5.f, panelY, 200.f, 30.f,
                                          logging_enabled_ ? "Stop Recording" : "Start Recording");
    panelY += 35.f;

    if (log_clicked)
    {
        logging_enabled_ = !logging_enabled_;
        simManager->EnableDataLogging(logging_enabled_);
    }

    // 🆕 随机扰动按钮
    id.item = 3;
    bool perturb_clicked = getGUI()->DoButton(id, panelX + 5.f, panelY, 200.f, 30.f,
        perturbation_enabled_ ? "Stop Perturbation" : "Start Perturbation");
    panelY += 35.f;

    if (perturb_clicked)
    {
        perturbation_enabled_ = !perturbation_enabled_;
        simManager->EnableRandomPerturbation(perturbation_enabled_);
    }

    // 显示扰动状态
    if (perturbation_enabled_)
    {
        double h_vel, v_vel;
        simManager->GetCurrentPerturbation(h_vel, v_vel);
        std::stringstream perturb_ss;
        perturb_ss << "Perturb: H=" << std::fixed << std::setprecision(2) << h_vel
           << " V=" << v_vel << " m/s";
        getGUI()->DoLabel(panelX + 5.f, panelY, perturb_ss.str().c_str(), glm::vec4(1.f, 0.5f, 0.f, 1.f));
    }
    else
    {
        getGUI()->DoLabel(panelX + 5.f, panelY, "Perturbation: OFF", glm::vec4(0.5f, 0.5f, 0.5f, 1.f));
    }
    panelY += 20.f;

    // 显示当前状态
    current_depth_ = simManager->GetCurrentDepth();
    depth_error_ = target_depth_ - current_depth_;

    // 记录深度误差历史（用于波形绘制）
    frame_counter_++;
    if (frame_counter_ % AUVConfig::WAVEFORM_SAMPLE_INTERVAL == 0)
    {
        depth_error_history_.push_back(depth_error_);

        if (depth_error_history_.size() >= AUVConfig::WAVEFORM_DISPLAY_POINTS)
        {
            depth_error_history_.clear();
            cycle_count_++;
        }
    }

    std::stringstream ss;
    ss << "Depth: " << std::fixed << std::setprecision(2) << current_depth_ << " m";
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    ss.str("");
    ss << "Target: " << std::fixed << std::setprecision(2) << target_depth_ << " m";
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    ss.str("");
    ss << "Error: " << std::fixed << std::setprecision(3) << depth_error_ << " m";
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 🆕 显示姿态信息（从RLTestManager获取缓存的值）
    current_pitch_ = simManager->current_pitch_;  // 直接访问public成员
    ss.str("");
    ss << "Pitch:" << std::showpos << std::fixed << std::setprecision(1) << current_pitch_
       << " Tgt:" << target_pitch_ << "°";
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 🆕 显示控制输出（PID启用时）
    if (pid_enabled_)
    {
        // 直接访问RLTestManager的public成员
        depth_output_ = simManager->depth_output_;
        pitch_output_ = simManager->pitch_output_;
        thrust_stern_ = simManager->thrust_stern_;
        thrust_bow_ = simManager->thrust_bow_;

        ss.str("");
        ss << "D_out:" << std::showpos << std::setprecision(2) << depth_output_
           << " P_out:" << pitch_output_;
        getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
        panelY += 20.f;

        ss.str("");
        ss << "Stern:" << std::showpos << std::setprecision(2) << thrust_stern_
           << " Bow:" << thrust_bow_;
        getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
        panelY += 20.f;
    }

    // 显示记录状态
    if (logging_enabled_)
    {
        getGUI()->DoLabel(panelX + 5.f, panelY, "Recording: ON", glm::vec4(1.f, 0.f, 0.f, 1.f));
    }
    else
    {
        getGUI()->DoLabel(panelX + 5.f, panelY, "Recording: OFF", glm::vec4(0.5f, 0.5f, 0.5f, 1.f));
    }

    // ====== 右下角深度误差波形图 ======
    //DrawDepthErrorWaveform(windowW, windowH);
}

// 绘制深度误差波形（简洁版）
void RLTestApp::DrawDepthErrorWaveform(int windowW, int windowH)
{
    // 波形图区域
    float graphX = windowW - 420.f;
    float graphY = windowH - 250.f;
    float graphW = 400.f;
    float graphH = 200.f;

    getGUI()->DoPanel(graphX, graphY, graphW, graphH);

    // 标题
    std::stringstream title;
    title << "Depth Error [±" << AUVConfig::DEPTH_ERROR_DISPLAY_RANGE << "m]";
    getGUI()->DoLabel(graphX + 5.f, graphY + 5.f, title.str());

    if (depth_error_history_.empty()) return;

    // 固定坐标轴：±2m
    const int numRows = 41;    // 垂直分辨率
    const int numCols = 150;   // 水平分辨率（3000个点压缩到150列）
    const float graphTop = graphY + 25.f;
    const float graphLeft = graphX + 10.f;
    const float rowHeight = 4.0f;
    const int zeroRow = numRows / 2;

    // 初始化网格
    std::vector<std::string> grid(numRows, std::string(numCols, ' '));

    // 绘制坐标轴
    for (int col = 0; col < numCols; ++col) grid[zeroRow][col] = '-';  // 零线

    // 绘制波形点（每个数据点直接映射，无插值）
    for (size_t i = 0; i < depth_error_history_.size(); ++i)
    {
        // 横坐标：将0-3000个点映射到0-149列
        int col = int(i * float(numCols - 1) / float(AUVConfig::WAVEFORM_DISPLAY_POINTS - 1));
        if (col >= numCols) col = numCols - 1;

        // 纵坐标：将±2m映射到0-40行
        float val = depth_error_history_[i];
        float range = AUVConfig::DEPTH_ERROR_DISPLAY_RANGE;
        val = std::max(-range, std::min(range, val));
        int row = zeroRow - int((val / range) * float(numRows));
        row = std::max(0, std::min(numRows - 1, row));

        grid[row][col] = '*';  // 像素点
    }

    // 输出网格
    for (int row = 0; row < numRows; ++row)
        getGUI()->DoLabel(graphLeft, graphTop + row * rowHeight, grid[row]);

    // Y轴标签
    getGUI()->DoLabel(graphX + 320.f, graphTop, "+2.0");
    getGUI()->DoLabel(graphX + 320.f, graphTop + zeroRow * rowHeight - 2.f, "0.0");
    getGUI()->DoLabel(graphX + 320.f, graphTop + (numRows - 1) * rowHeight, "-2.0");

    // 统计信息
    float infoY = graphY + graphH - 35.f;
    auto minmax = std::minmax_element(depth_error_history_.begin(), depth_error_history_.end());
    float actualMin = *minmax.first;
    float actualMax = *minmax.second;

    std::stringstream ss;
    ss << "Err:" << std::fixed << std::setprecision(3) << depth_error_history_.back();
    getGUI()->DoLabel(graphX + 10.f, infoY, ss.str());

    ss.str("");
    ss << "Max:" << std::setprecision(2) << actualMax
       << " Min:" << actualMin
       << " N:" << depth_error_history_.size();
    getGUI()->DoLabel(graphX + 10.f, infoY + 15.f, ss.str());
}
