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
//  Stonefish
//
//  DDPG模型评估测试入口
//  Created by Assistant on 03/20/2026.
//

#include "DDPGEvalTestApp.h"
#include "DDPGEvalManager.h"

int main(int argc, const char * argv[])
{
    // 渲染设置 - 与DDPGTest保持一致
    sf::RenderSettings s;
    s.windowW = 1200;
    s.windowH = 900;
    s.aa = sf::RenderQuality::LOW;
    s.shadows = sf::RenderQuality::LOW;
    s.ao = sf::RenderQuality::LOW;
    s.atmosphere = sf::RenderQuality::LOW;
    s.ocean = sf::RenderQuality::MEDIUM;
    s.ssr = sf::RenderQuality::LOW;
    s.verticalSync = false;

    sf::HelperSettings h;
    h.showFluidDynamics = false;
    h.showCoordSys = false;
    h.showBulletDebugInfo = false;
    h.showSensors = false;
    h.showActuators = false;
    h.showForces = false;

    // 仿真设置：100Hz物理步长
    DDPGEvalManager simulationManager(100.0);
    simulationManager.setRealtimeFactor(1.0);

    DDPGEvalTestApp app(std::string(DATA_DIR_PATH), s, h, &simulationManager);
    app.Run();

    return 0;
}
