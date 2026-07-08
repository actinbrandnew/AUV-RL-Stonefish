#!/bin/bash
################################################################################
# AUV DDPG训练脚本 - 集成启动/继续训练功能
# 功能：
#   1. 清理旧进程和共享内存
#   2. 启动DDPGTest仿真（终端1）
#   3. 启动Python训练（终端2）- 可选择新训练或继续训练
#   4. 训练完成后自动清理
################################################################################

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}  AUV DDPG训练系统${NC}"
echo -e "${BLUE}======================================${NC}"
echo ""

# 步骤1：清理旧进程和共享内存
echo -e "${YELLOW}[步骤1] 清理旧进程和共享内存...${NC}"
pkill -9 DDPGTest 2>/dev/null || true
pkill -9 bridge_node 2>/dev/null || true
pkill -9 ddpg_node 2>/dev/null || true
pkill -9 ddpg_training_node 2>/dev/null || true
pkill -9 ddpg_resume_training_node 2>/dev/null || true
pkill -f resume_training_temp.py 2>/dev/null || true
rm -f /dev/shm/auv_* 2>/dev/null || true
sleep 1
echo -e "${GREEN}✓ 清理完成${NC}"
echo ""

# 步骤1.5：选择AUV数量（新增）
echo -e "${YELLOW}[步骤1.5] 选择AUV数量（多AUV并行加速训练）${NC}"
echo "  1. 单AUV训练（默认，向后兼容）"
echo "  2. 4个AUV并行训练（加速4倍）"
echo ""
read -p "请选择模式 (1/2, 默认1): " NUM_AUVS_CHOICE
NUM_AUVS_CHOICE=${NUM_AUVS_CHOICE:-1}

if [ "$NUM_AUVS_CHOICE" = "2" ]; then
    NUM_AUVS=4
    echo -e "${GREEN}✓ 选择: 4个AUV并行训练${NC}"
else
    NUM_AUVS=1
    echo -e "${GREEN}✓ 选择: 单AUV训练${NC}"
fi
echo ""

# 步骤2：选择训练模式
echo -e "${YELLOW}[步骤2] 选择训练模式${NC}"
echo "  1. 新训练（从头开始）"
echo "  2. 继续训练（从checkpoint恢复）"
echo ""
read -p "请选择模式 (1/2): " MODE

if [ "$MODE" = "1" ]; then
    echo -e "${GREEN}✓ 选择: 新训练${NC}"
    TRAINING_MODE="new"
    CHECKPOINT_PATH=""
    ADDITIONAL_STEPS=50000
elif [ "$MODE" = "2" ]; then
    echo -e "${GREEN}✓ 选择: 继续训练${NC}"
    TRAINING_MODE="resume"

    # 列出可用的checkpoint
    echo ""
    echo -e "${YELLOW}[查找可用的checkpoint]${NC}"
    CHECKPOINT_DIR=~/ros2_ws/src/auv_training/models

    if [ ! -d "$CHECKPOINT_DIR" ]; then
        echo -e "${RED}✗ checkpoint目录不存在${NC}"
        exit 1
    fi

    # 查找所有checkpoint（包括子目录）
    echo "可用的checkpoint:"
    echo ""
    find $CHECKPOINT_DIR -name "*.zip" -type f 2>/dev/null | sort -r | head -20
    echo ""

    read -p "请输入checkpoint路径（例如：models/ddpg_checkpoint_20260312/ddpg_model_10000_steps.zip）: " CHECKPOINT_INPUT

    # 🔧 处理checkpoint路径（支持相对路径和绝对路径）
    if [ -f "$CHECKPOINT_INPUT" ]; then
        # 直接路径（相对或绝对）
        CHECKPOINT_PATH="$CHECKPOINT_INPUT"
    elif [ -f "$CHECKPOINT_DIR/$CHECKPOINT_INPUT" ]; then
        # 相对于models目录的路径
        CHECKPOINT_PATH="$CHECKPOINT_DIR/$CHECKPOINT_INPUT"
    else
        # 尝试展开~和相对路径
        CHECKPOINT_PATH=$(eval echo "$CHECKPOINT_INPUT")
    fi

    # 验证文件是否存在
    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo -e "${RED}✗ checkpoint文件不存在: $CHECKPOINT_PATH${NC}"
        exit 1
    fi

    # 转换为绝对路径
    CHECKPOINT_PATH=$(realpath "$CHECKPOINT_PATH")
    echo -e "${GREEN}✓ Checkpoint路径: $CHECKPOINT_PATH${NC}"

    # 配置继续训练参数
    read -p "继续训练的步数（默认50000）: " ADDITIONAL_STEPS
    ADDITIONAL_STEPS=${ADDITIONAL_STEPS:-50000}

    read -p "修改学习率（直接回车保持原值）: " NEW_LR
else
    echo -e "${RED}✗ 无效的选择${NC}"
    exit 1
fi

echo ""

# 步骤2.5：生成训练时间戳（新增）
echo -e "${YELLOW}[步骤2.5] 生成训练时间戳...${NC}"
TRAINING_TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
# 🔧 修复：使用绝对路径，确保子shell能访问
MODEL_SAVE_PATH="$HOME/ros2_ws/src/auv_training/models/ddpg_checkpoint_${TRAINING_TIMESTAMP}"
echo "  训练时间戳: ${TRAINING_TIMESTAMP}"
echo "  模型保存路径: ${MODEL_SAVE_PATH}"
echo ""

# 🔧 修复：导出环境变量，让子shell（gnome-terminal）能访问
export TRAINING_TIMESTAMP
export MODEL_SAVE_PATH
export NUM_AUVS  # 🆕 多AUV支持

# 步骤3：启动DDPGTest仿真（终端1）
echo -e "${YELLOW}[步骤3] 启动DDPGTest仿真（终端1）...${NC}"
gnome-terminal --title="DDPGTest仿真" -- bash -c '
    echo "==================================="
    echo "  DDPGTest仿真"
    echo "==================================="
    echo ""
    echo "训练时间戳: $TRAINING_TIMESTAMP"
    echo "模型保存路径: $MODEL_SAVE_PATH"
    echo "AUV数量: $NUM_AUVS"
    echo "正在启动Stonefish仿真..."
    echo ""

    # 🔧 修复：使用export的环境变量
    export DDPG_MODEL_PATH="$MODEL_SAVE_PATH"
    export DDPG_TIMESTAMP="$TRAINING_TIMESTAMP"
    export NUM_AUVS="$NUM_AUVS"  # 🆕 多AUV支持

    # 🐛 DEBUG：验证环境变量
    echo "[C++ STARTUP] DDPG_MODEL_PATH=$DDPG_MODEL_PATH"
    echo "[C++ STARTUP] DDPG_TIMESTAMP=$DDPG_TIMESTAMP"
    echo "[C++ STARTUP] NUM_AUVS=$NUM_AUVS"

    cd ~/ws/stonefish_ws/stonefish/build/Tests
    ./DDPGTest

    echo ""
    echo "仿真已停止"
    read -p "按回车键关闭此窗口..."
'

echo -e "${GREEN}✓ DDPGTest仿真已启动（终端1）${NC}"
echo ""
echo -e "${YELLOW}等待仿真初始化（8秒）...${NC}"
sleep 8

# 步骤4：启动ROS2 Bridge（终端2）
echo -e "${YELLOW}[步骤4] 启动ROS2 Bridge（终端2）...${NC}"
gnome-terminal --title="ROS2 Bridge" -- bash -c '
    echo "==================================="
    echo "  ROS2 Bridge窗口"
    echo "==================================="
    echo ""
    source ~/ros2_ws/install/setup.bash
    echo "ROS2环境已加载"
    echo "启动Bridge节点..."
    echo ""
    ~/ros2_ws/install/auv_bridge/lib/auv_bridge/bridge_node
    echo ""
    echo "Bridge已结束，按回车键关闭窗口..."
    read
'
echo -e "${GREEN}✓ ROS2 Bridge已启动（终端2）${NC}"
echo ""
echo -e "${YELLOW}等待Bridge初始化（2秒）...${NC}"
sleep 2

# 步骤5：启动Python训练（终端3）
echo -e "${YELLOW}[步骤5] 启动Python训练（终端3）...${NC}"

if [ "$TRAINING_MODE" = "new" ]; then
    # 新训练
    gnome-terminal --title="Python训练" -- bash -c '
        echo "==================================="
        echo "  Python训练节点（新训练）"
        echo "==================================="
        echo ""
        echo "训练配置:"
        echo "  模式: 新训练"
        echo "  AUV数量: '$NUM_AUVS'"
        echo "  总步数: 120000"
        echo "  学习率: 0.0001"
        echo "  Batch size: 512 (2x)"
        echo "  Buffer size: 100000 (10x)"
        echo "  Tau: 0.01 (2x)"
        echo "  Train freq: 10, Gradient steps: 10"
        echo "  噪声: OU(std=0.2, dt=0.1)"
        echo ""
        echo "正在启动训练..."
        echo ""

        cd ~/ros2_ws/src/auv_training
        source ~/ros2_ws/install/setup.bash
        export PYTHONPATH=$HOME/ros2_ws/src/auv_training:$PYTHONPATH
        export PYTHONUNBUFFERED=1

        # 🔧 修复：使用export的环境变量
        export DDPG_MODEL_PATH="$MODEL_SAVE_PATH"
        export DDPG_TIMESTAMP="$TRAINING_TIMESTAMP"
        export NUM_AUVS="$NUM_AUVS"  # 🆕 多AUV支持

        # 🐛 DEBUG：验证环境变量
        echo "[PYTHON STARTUP] DDPG_MODEL_PATH=$DDPG_MODEL_PATH"
        echo "[PYTHON STARTUP] DDPG_TIMESTAMP=$DDPG_TIMESTAMP"
        echo "[PYTHON STARTUP] NUM_AUVS=$NUM_AUVS"

        ~/miniconda3/bin/conda run -n uuv --no-capture-output python -u auv_training/ddpg_node.py

        echo ""
        echo "训练已完成！"
        read -p "按回车键关闭此窗口..."
    '
else
    # 继续训练 - 创建独立Python文件（完全复刻ddpg_node.py结构）
    RESUME_SCRIPT=~/ros2_ws/src/auv_training/ddpg_resume_node.py

    cat > $RESUME_SCRIPT << 'PYTHON_SCRIPT'
#!/usr/bin/env python3
"""
DDPG继续训练节点
从checkpoint恢复并继续训练 - 完全复刻ddpg_node.py的结构
"""

import os
import sys
import time
import numpy as np

import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

import rclpy
from rclpy.node import Node
from auv_training.gym_env import make_env


class DDPGResumeTrainingNode:
    """DDPG继续训练的ROS2节点"""

    def __init__(self, node: Node, checkpoint_path: str, total_timesteps: int, new_lr: float = None):
        self.node = node
        self.checkpoint_path = checkpoint_path
        self.total_timesteps = total_timesteps
        self.new_lr = new_lr

        self.max_episode_steps = 5000  # 与ddpg_node.py保持一致（2026-04-11激进配置）
        self.tensorboard_log = "./tensorboard/ddpg_resume_logs"

        # 训练时间戳（用于命名模型和日志）
        from datetime import datetime
        self.training_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 模型保存路径（包含时间戳）
        self.model_save_path = f"./models/ddpg_checkpoint_{self.training_timestamp}"

        # 模型和环境
        self.env = None
        self.model = None

        self.node.get_logger().info("="*60)
        self.node.get_logger().info("DDPG Resume Training Node initialized")
        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Checkpoint: {self.checkpoint_path}")
        self.node.get_logger().info(f"Additional timesteps: {self.total_timesteps}")
        self.node.get_logger().info(f"Training timestamp: {self.training_timestamp}")
        self.node.get_logger().info(f"Model save path: {self.model_save_path}")
        if self.new_lr:
            self.node.get_logger().info(f"New learning rate: {self.new_lr}")
        self.node.get_logger().info("="*60)

    def setup_environment(self):
        """设置Gymnasium环境（与ddpg_node.py完全一致）"""
        self.node.get_logger().info("Setting up Gymnasium environment...")

        # 创建环境
        self.env = make_env(self.node, max_episode_steps=self.max_episode_steps)

        self.node.get_logger().info("Waiting for ROS2 callbacks to receive initial state...")
        time.sleep(2.0)  # ⚠️ 关键：等待2秒让ROS2接收状态（与ddpg_node.py一致）

        self.node.get_logger().info(f"Environment created. Observation space: {self.env.observation_space}")
        self.node.get_logger().info(f"Environment created. Action space: {self.env.action_space}")

    def load_model(self):
        """从checkpoint加载模型（唯一的区别）"""
        self.node.get_logger().info(f"Loading model from checkpoint: {self.checkpoint_path}")

        # 1. 加载模型
        self.model = DDPG.load(self.checkpoint_path)

        # 2. 查找并加载VecNormalize归一化统计量
        import glob
        checkpoint_dir = os.path.dirname(self.checkpoint_path)
        vecnormalize_pattern = os.path.join(checkpoint_dir, "vecnormalize_*.pkl")
        vecnormalize_files = glob.glob(vecnormalize_pattern)

        if vecnormalize_files:
            vecnormalize_path = vecnormalize_files[0]
            self.node.get_logger().info(f"Loading VecNormalize from: {vecnormalize_path}")

            from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

            # 用VecNormalize包装环境
            vec_env = DummyVecEnv([lambda: self.env])
            self.env = VecNormalize.load(vecnormalize_path, vec_env)
            self.node.get_logger().info("VecNormalize loaded successfully")
        else:
            self.node.get_logger().warning(f"VecNormalize not found in {checkpoint_dir}, continuing without normalization")

        # 3. 如果需要修改学习率（正确方法：修改optimizer的学习率）
        if self.new_lr is not None:
            self.node.get_logger().info(f"Updating learning rate: {self.new_lr}")

            # 方法1：直接修改optimizer的学习率
            for param_group in self.model.actor.optimizer.param_groups:
                param_group['lr'] = self.new_lr
            for param_group in self.model.critic.optimizer.param_groups:
                param_group['lr'] = self.new_lr

            # 方法2：同时更新模型属性（SB3内部使用）
            self.model.learning_rate = self.new_lr

        # 4. 设置环境
        self.model.set_env(self.env)

        self.node.get_logger().info("Model loaded successfully")

    def train(self):
        """继续训练模型"""
        print("\n" + "="*60, flush=True)
        print("Starting DDPG resume training...", flush=True)
        print("="*60, flush=True)
        print(f"Checkpoint: {self.checkpoint_path}", flush=True)
        print(f"Additional timesteps: {self.total_timesteps}", flush=True)
        print("="*60 + "\n", flush=True)

        self.node.get_logger().info("="*60)
        self.node.get_logger().info("Starting DDPG resume training...")
        self.node.get_logger().info("="*60)

        # 🆕 创建自定义回调来记录rollout指标（解决TensorBoard不更新的问题）
        from stable_baselines3.common.callbacks import BaseCallback

        class ResumeTrainingCallback(BaseCallback):
            def __init__(self, verbose=0):
                super().__init__(verbose)
                self.ep_rewards = []
                self.ep_lengths = []

            def _on_step(self) -> bool:
                # 从环境中获取episode统计
                if hasattr(self.model, 'env') and hasattr(self.model.env, 'get_attr'):
                    try:
                        # 获取reward和length统计
                        if 'episode_reward' in self.model.env.get_attr():
                            ep_reward = self.model.env.get_attr('episode_reward')[0]
                            self.ep_rewards.append(ep_reward)
                        if 'episode_length' in self.model.env.get_attr():
                            ep_length = self.model.env.get_attr('episode_length')[0]
                            self.ep_lengths.append(ep_length)
                    except:
                        pass

                # 每1000步记录一次到TensorBoard
                if self.n_calls % 1000 == 0 and len(self.ep_rewards) > 0:
                    import numpy as np
                    self.logger.record('rollout/ep_rew_mean', np.mean(self.ep_rewards[-100:]))
                    self.logger.record('rollout/ep_len_mean', np.mean(self.ep_lengths[-100:]))
                    self.ep_rewards = []
                    self.ep_lengths = []

                return True

        resume_callback = ResumeTrainingCallback()

        # 开始训练（reset_num_timesteps=False保持步数计数）
        start_time = time.time()

        self.model.learn(
            total_timesteps=self.total_timesteps,
            reset_num_timesteps=False,  # 重要：不重置步数计数器
            progress_bar=True,
            callback=resume_callback  # 🆕 添加自定义回调
        )

        # 训练完成
        training_time = time.time() - start_time

        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Resume training completed in {training_time/60:.1f} minutes")
        self.node.get_logger().info("="*60)

        # 保存最终模型
        self.save_model()

    def save_model(self):
        """保存训练好的模型"""
        # 确保目录存在
        os.makedirs(self.model_save_path, exist_ok=True)

        # 保存最终模型（文件名包含时间戳）
        final_model_path = os.path.join(self.model_save_path, f"ddpg_model_final_{self.training_timestamp}")
        self.model.save(final_model_path)

        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Final model saved to: {final_model_path}")
        self.node.get_logger().info(f"TensorBoard logs: {self.tensorboard_log}")
        self.node.get_logger().info("="*60)

        # 🆕 发送训练完成信号给C++端（与ddpg_node.py一致）
        if hasattr(self.model, 'env') and hasattr(self.model.env, 'envs'):
            env = self.model.env.envs[0].unwrapped
            if hasattr(env, 'send_training_complete'):
                env.send_training_complete()
                self.node.get_logger().info("[TRAINING COMPLETE] Signal sent to C++ simulation")
                # ⏱️ 等待消息传递给C++端
                import time
                time.sleep(1.0)
                self.node.get_logger().info("[TRAINING COMPLETE] Waiting for C++ to stop...")


def main(args=None):
    """主函数（与ddpg_node.py完全一致）"""
    import threading

    # 从环境变量获取参数
    checkpoint_path = os.environ.get('CHECKPOINT_PATH', '')
    total_timesteps = int(os.environ.get('TOTAL_TIMESTEPS', '50000'))
    new_lr_str = os.environ.get('NEW_LR', '')
    new_lr = float(new_lr_str) if new_lr_str else None

    if not checkpoint_path:
        print("ERROR: CHECKPOINT_PATH environment variable not set!", flush=True)
        sys.exit(1)

    # 初始化ROS2
    rclpy.init(args=args)

    # 创建ROS2节点
    ros_node = rclpy.create_node('ddpg_resume_training_node')

    # 🔧 关键：同时使用print和logger，确保输出可见
    print("="*60, flush=True)
    print("DDPG Resume Training Node Starting...", flush=True)
    print("="*60, flush=True)
    ros_node.get_logger().info("DDPG Resume Training Node Starting...")

    # 创建训练包装器
    training_node = DDPGResumeTrainingNode(ros_node, checkpoint_path, total_timesteps, new_lr)

    # 创建executor并在单独线程中spin（必须在创建环境之前）
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(ros_node)

    def spin_executor():
        executor.spin()

    spin_thread = threading.Thread(target=spin_executor, daemon=True)
    spin_thread.start()

    ros_node.get_logger().info("ROS2 executor spinning in background thread")

    # 等待executor开始spin
    time.sleep(1.0)

    # 设置环境（现在executor已经在spin了）
    training_node.setup_environment()

    # 加载模型（唯一的区别）
    training_node.load_model()

    # 训练（executor已经在后台线程中spin）
    training_node.train()

    # 清理
    executor.shutdown()
    ros_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
PYTHON_SCRIPT

    # 设置执行权限
    chmod +x $RESUME_SCRIPT

    # 启动训练（完全遵循start_training_gnome.sh的模式 - 不使用conda run）
    gnome-terminal --title="Python训练" -- bash -c "
        echo '==================================='
        echo '  Python训练节点（继续训练）'
        echo '==================================='
        echo ''
        echo '训练配置:'
        echo '  模式: 继续训练'
        echo '  Checkpoint: $CHECKPOINT_PATH'
        echo '  新训练会话步数: $ADDITIONAL_STEPS'
        echo ''
        echo '正在启动训练...'
        echo ''

        cd ~/ros2_ws/src/auv_training

        # ⚠️ 关键：与start_training_gnome.sh完全一致的环境设置
        source ~/ros2_ws/install/setup.bash
        export PYTHONPATH=\$HOME/ros2_ws/src/auv_training:\$PYTHONPATH
        export PYTHONUNBUFFERED=1

        # 导出参数到环境变量（供Python脚本读取）
        export CHECKPOINT_PATH='$CHECKPOINT_PATH'
        export TOTAL_TIMESTEPS='$ADDITIONAL_STEPS'
        export NEW_LR='${NEW_LR:-}'

        # ⚠️ 关键：直接运行Python脚本，不使用conda run（避免环境变量继承问题）
        ~/miniconda3/envs/uuv/bin/python -u ddpg_resume_node.py

        echo ''
        echo '训练已完成！'
        echo '清理临时脚本...'
        rm -f $RESUME_SCRIPT
        read -p '按回车键关闭此窗口...'
    "
fi

echo -e "${GREEN}✓ Python训练已启动（终端3）${NC}"
echo ""

# 步骤6：训练监控信息
echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}  训练已启动${NC}"
echo -e "${BLUE}======================================${NC}"
echo ""
echo -e "${YELLOW}训练配置:${NC}"
echo "  • AUV数量: ${NUM_AUVS}"
echo "  • 训练模式: $TRAINING_MODE"
echo ""
echo -e "${YELLOW}已打开的终端窗口：${NC}"
echo "  1. [DDPGTest仿真]  - C++调试信息"
echo "  2. [ROS2 Bridge]    - Bridge通信状态"
echo "  3. [Python训练]     - 训练进度和调试信息"
echo ""
echo -e "${YELLOW}监控提示:${NC}"
echo "  • DDPGTest仿真窗口: 查看仿真状态和C++调试信息"
echo "  • ROS2 Bridge窗口: 查看通信状态"
echo "  • Python训练窗口: 查看训练进度和Python调试信息"
echo ""
echo -e "${YELLOW}预期行为:${NC}"
echo "  • Python端训练$ADDITIONAL_STEPS步后停止"
echo "  • C++端检测到训练完成后:"
echo "    - 关闭CSV日志文件"
echo "    - 停止物理仿真"
echo "    - UI停止更新"
echo ""
echo -e "${YELLOW}文件保存位置:${NC}"
echo "  • CSV日志: ~/ws/stonefish_ws/stonefish/build/Tests/reward_log_YYYYMMDD_HHMMSS.csv"
if [ "$TRAINING_MODE" = "new" ]; then
    echo "  • 模型checkpoint: ~/ros2_ws/src/auv_training/models/ddpg_checkpoint_YYYYMMDD_HHMMSS/"
else
    echo "  • 最终模型: ~/ros2_ws/src/auv_training/models/ddpg_final.zip"
fi
echo "  • TensorBoard日志: ~/ros2_ws/src/auv_training/tensorboard/"
echo ""
echo -e "${GREEN}训练完成后，请关闭三个终端窗口${NC}"
echo ""
