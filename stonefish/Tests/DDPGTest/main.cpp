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
//  main.cpp
//  DDPGTest
//
//  Deep Deterministic Policy Gradient (DDPG) Reinforcement Learning Test
//  Created by Assistant on 03/02/2025.
//  Copyright(c) 2025. All rights reserved.
//

#include "DDPGTestApp.h"
#include "DDPGTestManager.h"
#include <cfenv>

int main(int argc, const char * argv[])
{
    //feenableexcept(FE_ALL_EXCEPT & ~FE_INEXACT);
    //feenableexcept(FE_INVALID | FE_OVERFLOW);

    // 渲染设置 - 降低质量以节省GPU资源用于训练
    sf::RenderSettings s;
    s.windowW = 1200;     // 窗口宽度1200
    s.windowH = 900;      // 窗口高度900
    s.aa = sf::RenderQuality::LOW;           // 抗锯齿：低
    s.shadows = sf::RenderQuality::LOW;      // 阴影：低
    s.ao = sf::RenderQuality::LOW;           // 环境光遮蔽：低
    s.atmosphere = sf::RenderQuality::LOW;   // 大气：低
    s.ocean = sf::RenderQuality::MEDIUM;     // 海洋：中等（保持基本视觉效果）
    s.ssr = sf::RenderQuality::LOW;          // 屏幕空间反射：低
    s.verticalSync = false;                  // 禁用垂直同步以获得更高帧率

    sf::HelperSettings h;
    h.showFluidDynamics = false;  // 不显示流体动力学（节省性能）
    h.showCoordSys = false;
    h.showBulletDebugInfo = false;
    h.showSensors = false;        // 不显示传感器（节省性能）
    h.showActuators = false;      // 不显示执行器（节省性能）
    h.showForces = false;

    // 仿真设置：100Hz物理步长（AUVConfig中定义）
    DDPGTestManager simulationManager(100.0);  // 每秒100步 = 100Hz
    simulationManager.setRealtimeFactor(1.0);  // 实时仿真
    DDPGTestApp app(std::string(DATA_DIR_PATH), s, h, &simulationManager);
    app.Run();

    return 0;
}
