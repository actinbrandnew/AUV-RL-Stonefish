# AUV-RL-Stonefish

**A ROS2 bridge between high-fidelity underwater simulation and reinforcement learning for AUV/UUV motion-control training.**

**AUV-RL-Stonefish** connects the Stonefish underwater simulator with Stable-Baselines3 through ROS2, providing a clean simulation-to-training framework for autonomous underwater vehicle control research.

![Water disturbance visualization](assets/1.png)

## 中文

### 项目简介

AUV-RL-Stonefish 是一个面向 AUV/UUV 运动控制训练的仿真-强化学习框架。项目通过 ROS2 将高保真的水下物理仿真平台 Stonefish 与 Stable-Baselines3 强化学习框架连接起来，使 C++ 仿真端与 Python 训练端解耦。

该框架可用于搭建水下机器人控制任务、采集仿真交互数据、训练强化学习控制器，并支持扩展到不同 AUV/UUV 模型、控制目标和强化学习算法。

### 主要贡献

- 通过 ROS2 打通 Stonefish 高保真水下仿真与 Stable-Baselines3 强化学习训练流程。
- 将 C++ 物理仿真端与 Python 算法训练端解耦，便于独立开发、调试和扩展。
- 支持多 AUV 并行训练场景，提高强化学习数据采样效率。
- 提供面向 AUV/UUV 运动控制任务的可扩展训练框架。

### 场景展示

下图展示了训练场景中的水流扰动可视化：

![Water disturbance visualization](assets/1.png)

下图展示了 4 个 AUV 同时进行训练的仿真场景：

![Multi-AUV parallel training scene](assets/2.png)

### 仓库结构

```text
AUV-RL-Stonefish/
├── stonefish/      # C++ 水下仿真、物理计算和渲染平台
├── ros2_ws/        # ROS2 通信桥接与 Python 强化学习训练代码
├── assets/         # README 展示图片
├── README.md
└── .gitignore
```

### 快速开始

Stonefish 仿真端需要支持 C++20 `<format>` 的编译器。Ubuntu 22.04 下建议使用 `clang++-17` 和 `libc++`：

```bash
cd stonefish
mkdir -p build
cd build
cmake .. -DBUILD_TESTS=ON \
    -DCMAKE_CXX_COMPILER=clang++-17 \
    -DCMAKE_C_COMPILER=clang-17 \
    -DCMAKE_CXX_FLAGS="-stdlib=libc++ -I/usr/lib/llvm-17/include/c++/v1" \
    -DCMAKE_EXE_LINKER_FLAGS="-lc++ -lc++abi"
make -j$(nproc)
```

ROS2 与 Python 训练端建议在 Python 3.10 环境下运行：

```bash
cd ros2_ws
~/miniconda3/bin/conda run -n uuv colcon build --packages-select auv_msgs auv_bridge --symlink-install
```

### 说明

本仓库是项目整理后的初代发布版本，重点保留仿真平台、ROS2 通信接口和强化学习训练框架。中间训练模型、原始日志、论文分析数据和构建产物未包含在仓库中。

---

## English

### Overview

AUV-RL-Stonefish is a simulation-to-reinforcement-learning framework for AUV/UUV motion-control training. It connects the high-fidelity underwater simulator Stonefish with Stable-Baselines3 through ROS2, decoupling the C++ physics simulation side from the Python reinforcement-learning side.

The framework can be used to build underwater robot control tasks, collect simulation interaction data, train RL controllers, and extend experiments to different AUV/UUV models, control objectives, and reinforcement-learning algorithms.

### Contributions

- Connected the high-fidelity Stonefish underwater simulator with Stable-Baselines3 through ROS2.
- Decoupled the C++ simulation side from the Python reinforcement-learning side for easier development and debugging.
- Supported parallel multi-AUV training scenes to improve sampling efficiency.
- Provided an extensible framework for AUV/UUV motion-control training tasks.

### Demo Scenes

Water disturbance visualization in the training scene:

![Water disturbance visualization](assets/1.png)

Multi-AUV training scene with four vehicles running simultaneously:

![Multi-AUV parallel training scene](assets/2.png)

### Repository Structure

```text
AUV-RL-Stonefish/
├── stonefish/      # C++ underwater simulation, physics, and rendering platform
├── ros2_ws/        # ROS2 bridge and Python reinforcement-learning training code
├── assets/         # Images used by this README
├── README.md
└── .gitignore
```

### Quick Start

The Stonefish side requires a compiler with C++20 `<format>` support. On Ubuntu 22.04, `clang++-17` with `libc++` is recommended:

```bash
cd stonefish
mkdir -p build
cd build
cmake .. -DBUILD_TESTS=ON \
    -DCMAKE_CXX_COMPILER=clang++-17 \
    -DCMAKE_C_COMPILER=clang-17 \
    -DCMAKE_CXX_FLAGS="-stdlib=libc++ -I/usr/lib/llvm-17/include/c++/v1" \
    -DCMAKE_EXE_LINKER_FLAGS="-lc++ -lc++abi"
make -j$(nproc)
```

The ROS2 and Python training side should be built and run in a Python 3.10 environment:

```bash
cd ros2_ws
~/miniconda3/bin/conda run -n uuv colcon build --packages-select auv_msgs auv_bridge --symlink-install
```

### Notes

This repository is a clean initial release of the project. It focuses on the simulation platform, ROS2 communication bridge, and reinforcement-learning training framework. Intermediate checkpoints, raw logs, paper analysis data, and build artifacts are intentionally excluded.

## License

This project contains modified Stonefish-based simulation code. Please check the upstream Stonefish license before redistribution or commercial use.
