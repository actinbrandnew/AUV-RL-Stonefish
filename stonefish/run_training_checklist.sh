#!/bin/bash
# DDPG训练前验证脚本
# 检查所有组件是否准备就绪

echo "======================================"
echo "DDPG训练前验证清单"
echo "======================================"
echo

# 1. 检查DDPGTest可执行文件
echo "[1/5] 检查DDPGTest可执行文件..."
DDPGTEST_PATH="/home/jacobi/ws/stonefish_ws/stonefish/build/Tests/DDPGTest"
if [ -f "$DDPGTEST_PATH" ]; then
    echo "✓ DDPGTest可执行文件存在: $DDPGTEST_PATH"
    ls -lh "$DDPGTEST_PATH"
else
    echo "✗ DDPGTest可执行文件不存在!"
    echo "  请先编译: cd ~/ws/stonefish_ws/stonefish/build && make DDPGTest"
    exit 1
fi
echo

# 2. 检查ROS2 Bridge
echo "[2/5] 检查ROS2 Bridge..."
source ~/ros2_ws/install/setup.bash
if ros2 interface list | grep -q "auv_msgs"; then
    echo "✓ ROS2消息类型已安装: auv_msgs"
else
    echo "✗ ROS2消息类型未找到!"
    echo "  请先编译: cd ~/ros2_ws && colcon build --packages-select auv_msgs auv_bridge"
    exit 1
fi

if ros2 node list 2>/dev/null | grep -q "/bridge_node"; then
    echo "⚠ Bridge节点已在运行（PID: $(pgrep -f bridge_node)）"
else
    echo "✓ Bridge节点未运行（正常）"
fi
echo

# 3. 检查Python环境
echo "[3/5] 检查Python环境（uuv conda环境）..."
if ~/miniconda3/bin/conda env list | grep -q "^uuv "; then
    echo "✓ Conda环境 'uuv' 存在"

    # 检查依赖包
    echo "  检查依赖包..."
    ~/miniconda3/bin/conda run -n uuv python -c "
import sys
packages = ['gymnasium', 'stable_baselines3', 'torch', 'numpy', 'matplotlib', 'pandas']
missing = []
for pkg in packages:
    try:
        __import__(pkg)
        print(f'  ✓ {pkg}')
    except ImportError:
        print(f'  ✗ {pkg} (未安装)')
        missing.append(pkg)
if missing:
    print(f'缺少的包: {missing}')
    sys.exit(1)
"
else
    echo "✗ Conda环境 'uuv' 不存在!"
    echo "  请创建: conda create -n uuv python=3.10"
    exit 1
fi
echo

# 4. 检查配置文件
echo "[4/5] 检查配置参数..."
echo "  AUV配置:"
grep -E "THRUSTER_MAX_THRUST|INITIAL_DEPTH_MAX" /home/jacobi/ws/stonefish_ws/stonefish/Tests/DDPGTest/DDPGTestManager.h | grep "constexpr"
echo

# 5. 检查训练脚本
echo "[5/5] 检查训练脚本..."
TRAINING_SCRIPT="/home/jacobi/ros2_ws/src/auv_training/auv_training/ddpg_node.py"
if [ -f "$TRAINING_SCRIPT" ]; then
    echo "✓ 训练脚本存在: $TRAINING_SCRIPT"
    echo "  快速验证配置:"
    grep -E "total_timesteps|learning_rate|batch_size|noise_type" "$TRAINING_SCRIPT" | grep "=" | head -5
else
    echo "✗ 训练脚本不存在!"
    exit 1
fi
echo

echo "======================================"
echo "✓ 所有检查通过！"
echo "======================================"
echo
echo "开始训练步骤："
echo "1. 启动DDPGTest:"
echo "   cd ~/ws/stonefish_ws/stonefish/build/Tests/"
echo "   ./DDPGTest"
echo
echo "2. 启动Bridge（新终端）:"
echo "   source ~/ros2_ws/install/setup.bash"
echo "   ~/ros2_ws/install/auv_bridge/lib/auv_bridge/bridge_node &"
echo
echo "3. 启动训练（新终端）:"
echo "   source ~/ros2_ws/install/setup.bash"
echo "   export LD_LIBRARY_PATH=\$HOME/ros2_ws/install/auv_msgs/lib:\$LD_LIBRARY_PATH"
echo "   ~/miniconda3/bin/conda run -n uuv python ~/ros2_ws/src/auv_training/auv_training/ddpg_node.py"
echo
echo "4. 监控训练（可选）:"
echo "   tensorboard --logdir=~/ros2_ws/src/auv_training/tensorboard/ddpg_logs"
echo
echo "5. 分析reward日志（训练后）:"
echo "   ~/miniconda3/bin/conda run -n uuv python ~/ros2_ws/src/auv_training/plot_reward_log.py reward_log_*.csv"
echo
