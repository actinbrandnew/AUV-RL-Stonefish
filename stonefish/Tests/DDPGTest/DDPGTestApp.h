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
//  DDPGTestApp.h
//  Stonefish
//
//  Deep Deterministic Policy Gradient (DDPG) Reinforcement Learning Test
//  Created by Assistant on 03/02/2025.
//  Copyright(c) 2025. All rights reserved.
//

#ifndef __Stonefish__DDPGTestApp__
#define __Stonefish__DDPGTestApp__

#include <core/GraphicalSimulationApp.h>
#include "DDPGTestManager.h"

class DDPGTestApp : public sf::GraphicalSimulationApp
{
public:
    DDPGTestApp(std::string dataDirPath, sf::RenderSettings s, sf::HelperSettings h, DDPGTestManager* sim);

    void DoHUD();

private:
    // 手动控制
    sf::Scalar surge_;
    sf::Scalar yaw_;
    sf::Scalar heave_;  // 垂直推进器手动控制

    // RL环境状态显示
    sf::Scalar current_depth_;
    sf::Scalar depth_error_;
};

#endif
