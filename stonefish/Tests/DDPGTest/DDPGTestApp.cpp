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
//  DDPGTestApp.cpp
//  Stonefish
//
//  Deep Deterministic Policy Gradient (DDPG) Reinforcement Learning Test
//  Created by Assistant on 03/02/2025.
//  Copyright(c) 2025. All rights reserved.
//

#include "DDPGTestApp.h"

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

DDPGTestApp::DDPGTestApp(std::string dataDirPath, sf::RenderSettings s, sf::HelperSettings h, DDPGTestManager* sim)
    : GraphicalSimulationApp("DDPGTest", dataDirPath, s, h, sim),
      surge_(0), yaw_(0), heave_(0),
      current_depth_(0), depth_error_(0)
{
}

void DDPGTestApp::DoHUD()
{
    // 首先调用基类的DoHUD()，绘制左上角的面板
    GraphicalSimulationApp::DoHUD();

    DDPGTestManager* simManager = static_cast<DDPGTestManager*>(getSimulationManager());

    // 获取窗口尺寸
    int windowW = getWindowWidth();
    int windowH = getWindowHeight();

    // ====== 右侧控制面板 ======
    float panelX = windowW - 220.f;
    float panelY = 10.f;

    // 绘制自定义面板（增加高度以容纳pitch显示）
    getGUI()->DoPanel(panelX, panelY, 210.f, 270.f);
    panelY += 5.f;

    // 面板标题
    getGUI()->DoLabel(panelX + 5.f, panelY, "RL TRAINING STATUS");
    panelY += 20.f;

    // ⚠️ Surge和Yaw滑块已删除：深度控制训练不需要这些控制
    // ⚠️ Reset Episode按钮已删除：训练时程序自动管理episode

    // 显示当前状态
    current_depth_ = simManager->GetCurrentDepth();
    // episode_step_从环境获取（如果可用）
    // episode_step_ = simManager->get_step_count();

    std::stringstream ss;
    ss << "Depth: " << std::fixed << std::setprecision(2) << current_depth_ << " m";
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 显示Pitch角度
    double pitch_deg = simManager->GetCurrentPitch();
    ss.str("");
    ss << "Pitch: " << std::fixed << std::setprecision(1) << pitch_deg << " deg";
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 显示训练时长
    double duration = simManager->GetTrainingDuration();
    int minutes = static_cast<int>(duration) / 60;
    int seconds = static_cast<int>(duration) % 60;
    ss.str("");
    ss << "Time: " << minutes << ":" << std::setfill('0') << std::setw(2) << seconds;
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 显示Episode计数
    ss.str("");
    ss << "Episode: " << simManager->GetEpisodeCount();
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 显示当前Step
    ss.str("");
    ss << "Step: " << simManager->GetEpisodeStep();
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 显示累积Reward
    ss.str("");
    ss << "Reward: " << std::fixed << std::setprecision(2) << simManager->GetCumulativeReward();
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 说明
    panelY += 10.f;
    getGUI()->DoLabel(panelX + 5.f, panelY, "Episodes auto-reset");
    panelY += 20.f;
    getGUI()->DoLabel(panelX + 5.f, panelY, "Do NOT use controls");
}
