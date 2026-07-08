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
*/

//
//  DDPGEvalTestApp.h
//  Stonefish
//
//  DDPG模型评估测试应用
//

#ifndef __Stonefish__DDPGEvalTestApp__
#define __Stonefish__DDPGEvalTestApp__

#include <core/GraphicalSimulationApp.h>

class DDPGEvalTestApp : public sf::GraphicalSimulationApp
{
public:
    DDPGEvalTestApp(const std::string& dataPath,
                    const sf::RenderSettings& s,
                    const sf::HelperSettings& h,
                    sf::SimulationManager* sim);
    ~DDPGEvalTestApp();

    void DoHUD();
};

#endif
