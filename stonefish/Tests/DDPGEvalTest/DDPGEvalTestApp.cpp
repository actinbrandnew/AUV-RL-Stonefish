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
//  DDPGEvalTestApp.cpp
//  Stonefish
//
//  DDPG模型评估测试应用
//  Created by Assistant on 03/20/2026.
//

#include "DDPGEvalTestApp.h"
#include "DDPGEvalManager.h"

#include <graphics/IMGUI.h>
#include <iomanip>
#include <sstream>

DDPGEvalTestApp::DDPGEvalTestApp(const std::string& dataDirPath,
                                 const sf::RenderSettings& s,
                                 const sf::HelperSettings& h,
                                 sf::SimulationManager* sim)
    : GraphicalSimulationApp("DDPGEvalTest", dataDirPath, s, h, sim)
{
}

DDPGEvalTestApp::~DDPGEvalTestApp()
{
}

void DDPGEvalTestApp::DoHUD()
{
    // 首先调用基类的DoHUD()，绘制左上角的面板
    GraphicalSimulationApp::DoHUD();

    DDPGEvalManager* simManager = static_cast<DDPGEvalManager*>(getSimulationManager());

    int windowW = getWindowWidth();
    int windowH = getWindowHeight();

    // 右侧面板（增加高度以容纳pitch显示）
    float panelX = windowW - 220.f;
    float panelY = 10.f;

    getGUI()->DoPanel(panelX, panelY, 210.f, 220.f);
    panelY += 5.f;

    // 面板标题
    getGUI()->DoLabel(panelX + 5.f, panelY, "DDPG EVALUATION");
    panelY += 25.f;

    // 显示当前深度
    double current_depth = simManager->GetCurrentDepth();
    std::stringstream ss;
    ss << "Depth: " << std::fixed << std::setprecision(2) << current_depth << " m";
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 显示Pitch角度
    double pitch_deg = simManager->GetCurrentPitch();
    ss.str("");
    ss << "Pitch: " << std::fixed << std::setprecision(1) << pitch_deg << " deg";
    getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
    panelY += 20.f;

    // 显示测试时间
    if (simManager->IsTestActive())
    {
        double test_time = simManager->GetTestTime();
        ss.str("");
        ss << "Test Time: " << std::fixed << std::setprecision(1) << test_time << " s";
        getGUI()->DoLabel(panelX + 5.f, panelY, ss.str());
        panelY += 20.f;
    }

    // 说明
    panelY += 10.f;
    getGUI()->DoLabel(panelX + 5.f, panelY, "Pure inference mode");
    panelY += 20.f;
    getGUI()->DoLabel(panelX + 5.f, panelY, "No training involved");
}
