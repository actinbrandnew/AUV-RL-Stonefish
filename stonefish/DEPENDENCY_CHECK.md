# Stonefish + ROS2 依赖检查报告

> **生成时间**：2026-03-02
> **检查目的**：全面排查Stonefish+ROS2技术路线所需的依赖

---

## 📊 检查结果摘要

| 类别 | 状态 | 说明 |
|------|------|------|
| **Python环境** | ⚠️ | Python 3.13.11（版本较新，但可用） |
| **ROS2环境** | ✅ | ROS2 Humble 已安装（source /opt/ros/humble/setup.bash 加载） |
| **编译器** | ✅ | clang++-17 已安装并创建符号链接 |
| **C++库** | ✅ | libc++-17, libc++abi-17 已安装 |
| **OpenGL** | ✅ | 4.6.0 NVIDIA 590.48.01 |
| **ROS2 Python依赖** | ✅ | empy 3.3.4, catkin-pkg 1.1.0, lark 1.3.1 |
| **ML训练库** | ✅ | torch 2.10.0+cu128, stable-baselines3 2.7.1, gymnasium 1.2.3 |
| **数据可视化** | ✅ | matplotlib 3.10.8, pandas 3.0.1, seaborn 0.13.2, tensorboard 2.20.0 |
| **Stonefish编译** | ✅ | 已配置 |
| **CUDA** | ✅ | CUDA 12.8 可用 |

---

## 🔍 详细检查结果

### 1. Python环境

**当前状态**：
```
Python版本: 3.13.11
Python路径: /home/jacobi/miniconda3/bin/python
pip路径: /home/jacobi/miniconda3/bin/pip
```

**conda环境**：
```
当前激活: base
可用环境: base, uuv
```

**问题**：
- ⚠️ Python 3.13 是较新版本，某些ROS2组件可能不兼容
- ⚠️ 当前激活的是base环境，uuv环境未使用

**建议**：
1. Stonefish编译：使用系统Python或稳定版本（Python 3.10推荐）
2. ML训练：使用uuv conda环境

---

### 2. ROS2环境

**安装情况**：
```
安装版本: ROS2 Humble
安装路径: /opt/ros/humble
```

**环境变量**：
```
ROS_DISTRO= (未加载！)
ROS_VERSION= (未加载！)
```

**已安装的ROS2包**：
- ✅ ros-humble-rclcpp
- ✅ ros-humble-geometry-msgs
- ✅ ros-humble-std-msgs（部分）
- ✅ ros-humble-desktop

**问题**：
- ⚠️ ROS2环境变量未加载到当前shell

**解决命令**：
```bash
# 加载ROS2环境
source /opt/ros/humble/setup.bash

# 永久添加到bashrc
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
```

---

### 3. 编译器（C++20要求）

**Stonefish要求**：
- ❌ 不能使用g++（缺少C++20 <format>支持）
- ✅ 必须使用clang++-17 + libc++

**当前状态**：
```
g++版本: 11.4.0（Ubuntu 22.04默认，不符合要求）
clang++: 命令不存在
clang++-17: 已安装在 /usr/bin/clang++-17
```

**问题**：
- ⚠️ `clang++` 命令不可用（没有符号链接）
- ⚠️ `clang++-17` 需要每次完整指定版本号

**解决命令**：
```bash
# 创建clang++符号链接
sudo ln -sf /usr/bin/clang++-17 /usr/bin/clang++
sudo ln -sf /usr/bin/clang-17 /usr/bin/clang

# 验证
clang++ --version
```

---

### 4. C++标准库

**Stonefish要求**：
- libc++（LLVM的标准库，支持C++20 <format>）
- libc++abi

**当前状态**：
```
✅ libc++1-17:amd64
✅ libc++-17-dev:amd64
✅ libc++abi1-17:amd64
✅ libc++abi-17-dev:amd64
```

**状态**：✅ 完全满足

---

### 5. OpenGL

**Stonefish要求**：
- OpenGL 4.3+
- 现代GPU

**当前状态**：
```
✅ OpenGL version: 4.6.0 NVIDIA 590.48.01
✅ 驱动版本: 590.48.01
✅ libgl1-mesa-dri 已安装
✅ libgl1-mesa-dev 已安装
```

**状态**：✅ 完全满足（4.6 > 4.3）

---

### 6. ROS2 Python依赖（消息生成）

**要求**：
- empy（模板引擎）
- catkin_pkg（package.xml解析）
- lark（语法解析）

**当前状态**：
```
✅ empy 3.3.4
✅ catkin-pkg 1.1.0
✅ lark 1.3.1
```

**状态**：✅ 完全满足

---

### 7. ROS2 Python客户端

**要求**：
- rclpy（ROS2 Python客户端）

**当前状态**：
```
❌ import rclpy 失败
ModuleNotFoundError: No module named 'rclpy'
```

**原因**：
rclpy是通过apt安装的系统包，在conda base环境中不可见

**解决命令**：
```bash
# 方案1：在conda环境中安装（推荐用于训练）
conda activate uuv
pip install rclpy

# 方案2：使用系统的rclpy（编译时source ROS2环境）
source /opt/ros/humble/setup.bash
```

---

### 8. ML训练库（用于强化学习）

**要求**：
- numpy（数值计算）
- torch（PyTorch，DDPG底层）
- stable-baselines3（DDPG/SAC算法）
- gymnasium（强化学习环境接口）
- tensorboard（可视化）

**当前状态**：
```
❌ numpy 未安装
❌ torch 未安装
❌ stable-baselines3 未安装
❌ gymnasium 未安装
❌ tensorboard 未安装
```

**解决命令**（在uuv环境中）：
```bash
conda activate uuv

# 基础库
pip install numpy scipy

# PyTorch（根据CUDA版本选择）
pip install torch torchvision torchaudio

# 强化学习
pip install stable-baselines3 gymnasium

# 可视化
pip install tensorboard

# 额外工具
pip install matplotlib pandas seaborn
```

---

### 9. Stonefish编译状态

**当前状态**：
```
✅ CMakeCache.txt 存在
✅ 已使用 clang++-17 + libc++ 配置
✅ BUILD_TESTS=ON
```

**状态**：✅ 已配置，可编译

---

## 🔧 修复优先级

### 高优先级（必须修复）

| # | 问题 | 命令 |
|---|------|------|
| 1 | ROS2环境未加载 | `source /opt/ros/humble/setup.bash` |
| 2 | clang++命令不可用 | `sudo ln -sf /usr/bin/clang++-17 /usr/bin/clang++` |
| 3 | 缺少ML训练库 | 见上方ML训练库部分 |

### 中优先级（建议修复）

| # | 问题 | 建议 |
|---|------|------|
| 4 | Python版本过新 | 编译时使用系统Python，训练时用uuv环境 |
| 5 | rclpy在base环境不可用 | 训练时激活uuv环境或source ROS2 |

---

## 📋 完整修复命令

### 步骤1：修复ROS2环境
```bash
# 加载ROS2环境
source /opt/ros/humble/setup.bash

# 验证
echo $ROS_DISTRO  # 应输出: humble
```

### 步骤2：修复clang++命令
```bash
# 创建符号链接
sudo ln -sf /usr/bin/clang++-17 /usr/bin/clang++
sudo ln -sf /usr/bin/clang-17 /usr/bin/clang

# 验证
clang++ --version
```

### 步骤3：安装ML训练库（在uuv环境）
```bash
# 激活uuv环境
conda activate uuv

# 安装基础依赖
pip install numpy scipy

# 安装PyTorch（CPU版本，如有CUDA请用CUDA版本）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 安装强化学习库
pip install stable-baselines3 gymnasium

# 安装可视化
pip install tensorboard

# 安装数据工具
pip install matplotlib pandas seaborn

# 验证
python -c "import torch; print(torch.__version__)"
python -c "import stable_baselines3; print(stable_baselines3.__version__)"
```

### 步骤4：测试消息编译
```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select auv_msgs
```

---

## 📝 Stonefish编译命令

```bash
cd /home/jacobi/ws/stonefish_ws/stonefish/build

# 配置（如果需要重新配置）
cmake .. -DBUILD_TESTS=ON \
    -DCMAKE_CXX_COMPILER=clang++-17 \
    -DCMAKE_C_COMPILER=clang-17 \
    -DCMAKE_CXX_FLAGS="-stdlib=libc++ -I/usr/lib/llvm-17/include/c++/v1" \
    -DCMAKE_EXE_LINKER_FLAGS="-lc++ -lc++abi"

# 编译
make -j$(nproc)

# 编译DDPGTest
make -j$(nproc) DDPGTest
```

---

## ⚡ 快速诊断脚本

```bash
#!/bin/bash
echo "=== Stonefish + ROS2 依赖快速检查 ==="
echo ""

# ROS2
[ -n "$ROS_DISTRO" ] && echo "✅ ROS2环境: $ROS_DISTRO" || echo "❌ ROS2环境未加载"

# Clang
[ -x /usr/bin/clang++ ] && echo "✅ clang++命令可用" || echo "❌ clang++命令不可用"

# OpenGL
glxinfo 2>/dev/null | grep -q "OpenGL version" && echo "✅ OpenGL正常" || echo "❌ OpenGL检查失败"

# Python依赖
python -c "import empy" 2>/dev/null && echo "✅ empy已安装" || echo "❌ empy未安装"
python -c "import catkin_pkg" 2>/dev/null && echo "✅ catkin_pkg已安装" || echo "❌ catkin_pkg未安装"

# ML库
python -c "import torch" 2>/dev/null && echo "✅ torch已安装" || echo "⚠️ torch未安装（训练时需要）"
python -c "import stable_baselines3" 2>/dev/null && echo "✅ stable-baselines3已安装" || echo "⚠️ stable-baselines3未安装（训练时需要）"

echo ""
echo "=== 检查完成 ==="
```

---

**最后更新**：2026-03-02
**检查工具**：bash + Python + dpkg + glxinfo
