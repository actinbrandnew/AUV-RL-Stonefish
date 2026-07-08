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
//  RLTestApp.h
//  Stonefish
//
//  Created by Patryk Cieslak on 03/03/2014.
//  Copyright (c) 2014-2025 Patryk Cieslak. All rights reserved.
//

#ifndef __Stonefish__RLTestApp__
#define __Stonefish__RLTestApp__

#include <core/GraphicalSimulationApp.h>
#include "RLTestManager.h"

class RLTestApp : public sf::GraphicalSimulationApp
{
public:
    RLTestApp(std::string dataDirPath, sf::RenderSettings s, sf::HelperSettings h, RLTestManager* sim);

    void DoHUD();

private:
    void DrawDepthErrorWaveform(int windowW, int windowH);

    // 深度控制
    sf::Scalar target_depth_;
    bool pid_enabled_;
    bool logging_enabled_;  // 数据记录开关

    // PID参数（不对称）
    sf::Scalar kp_up_, kp_down_, ki_, kd_;

    // 浮力补偿
    sf::Scalar buoyancy_comp_;

    // 显示当前深度
    sf::Scalar current_depth_;
    sf::Scalar depth_error_;

    // 深度误差历史数据（用于绘图）
    std::vector<float> depth_error_history_;
    size_t cycle_count_;  // 周期计数器
    size_t frame_counter_; // 帧计数器（用于采样）

    // 🆕 随机扰动控制
    bool perturbation_enabled_;

    // 🆕 姿态控制（pitch PD）
    sf::Scalar target_pitch_;      // 目标pitch角度 [度]
    sf::Scalar pitch_kp_, pitch_kd_;  // pitch PD参数
    sf::Scalar current_pitch_;     // 当前pitch角度 [度]

    // 🆕 控制输出显示
    sf::Scalar depth_output_;      // 深度环输出
    sf::Scalar pitch_output_;      // 姿态环输出
    sf::Scalar thrust_stern_;      // 尾部推进器
    sf::Scalar thrust_bow_;        // 头部推进器
};

#endif
