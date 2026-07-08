#!/bin/bash
################################################################################
# AUV SAC训练脚本 - 集成启动/继续训练功能
# 功能：
#   1. 清理旧进程和共享内存
#   2. 启动DDPGTest仿真（终端1）- C++端与DDPG/TD3/SAC通用
#   3. 启动Python训练（终端2）- 可选择新训练或继续训练
#   4. 训练完成后自动清理
#
# 注意：SAC使用C++端与DDPG相同的接口（状态空间、动作空间、奖励函数）
################################################################################

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}  AUV SAC训练系统${NC}"
echo -e "${BLUE}======================================${NC}"
echo ""

# 步骤1：清理旧进程和共享内存
echo -e "${YELLOW}[步骤1] 清理旧进程和共享内存...${NC}"
pkill -9 DDPGTest 2>/dev/null || true
pkill -9 bridge_node 2>/dev/null || true
pkill -f sac_node 2>/dev/null || true
pkill -f sac_training_node 2>/dev/null || true
pkill -f sac_resume_training_node 2>/dev/null || true
pkill -f td3_node 2>/dev/null || true
pkill -f td3_training_node 2>/dev/null || true
pkill -f td3_resume_training_node 2>/dev/null || true
pkill -f ddpg_node 2>/dev/null || true
pkill -f ddpg_training_node 2>/dev/null || true
pkill -f resume_training_temp.py 2>/dev/null || true
rm -f /dev/shm/auv_* 2>/dev/null || true
sleep 1
echo -e "${GREEN}✓ 清理完成${NC}"
echo ""

# 步骤1.5：选择AUV数量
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
    ADDITIONAL_STEPS=600000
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
    find $CHECKPOINT_DIR -name "*sac*.zip" -type f 2>/dev/null | sort -r | head -20
    echo ""

    read -p "请输入checkpoint路径: " CHECKPOINT_INPUT

    # 处理checkpoint路径
    if [ -f "$CHECKPOINT_INPUT" ]; then
        CHECKPOINT_PATH="$CHECKPOINT_INPUT"
    elif [ -f "$CHECKPOINT_DIR/$CHECKPOINT_INPUT" ]; then
        CHECKPOINT_PATH="$CHECKPOINT_DIR/$CHECKPOINT_INPUT"
    else
        CHECKPOINT_PATH=$(eval echo "$CHECKPOINT_INPUT")
    fi

    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo -e "${RED}✗ checkpoint文件不存在: $CHECKPOINT_PATH${NC}"
        exit 1
    fi

    CHECKPOINT_PATH=$(realpath "$CHECKPOINT_PATH")
    echo -e "${GREEN}✓ Checkpoint路径: $CHECKPOINT_PATH${NC}"

    read -p "继续训练的步数（默认600000）: " ADDITIONAL_STEPS
    ADDITIONAL_STEPS=${ADDITIONAL_STEPS:-600000}

    read -p "修改学习率（直接回车保持原值）: " NEW_LR
else
    echo -e "${RED}✗ 无效的选择${NC}"
    exit 1
fi

echo ""

# 步骤2.5：生成训练时间戳
echo -e "${YELLOW}[步骤2.5] 生成训练时间戳...${NC}"
TRAINING_TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MODEL_SAVE_PATH="$HOME/ros2_ws/src/auv_training/models/sac_checkpoint_${TRAINING_TIMESTAMP}"
echo "  训练时间戳: ${TRAINING_TIMESTAMP}"
echo "  模型保存路径: ${MODEL_SAVE_PATH}"
echo ""

# 导出环境变量
export TRAINING_TIMESTAMP
export MODEL_SAVE_PATH
export NUM_AUVS

# 步骤3：启动DDPGTest仿真（终端1）- C++端通用
echo -e "${YELLOW}[步骤3] 启动DDPGTest仿真（终端1）...${NC}"
gnome-terminal --title="DDPGTest仿真" -- bash -c '
    echo "==================================="
    echo "  DDPGTest仿真 (SAC训练)"
    echo "==================================="
    echo ""
    echo "训练时间戳: $TRAINING_TIMESTAMP"
    echo "模型保存路径: $MODEL_SAVE_PATH"
    echo "AUV数量: $NUM_AUVS"
    echo "正在启动Stonefish仿真..."
    echo ""

    export DDPG_MODEL_PATH="$MODEL_SAVE_PATH"
    export DDPG_TIMESTAMP="$TRAINING_TIMESTAMP"
    export NUM_AUVS="$NUM_AUVS"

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
        echo "  Python训练节点（SAC新训练）"
        echo "==================================="
        echo ""
        echo "训练配置:"
        echo "  算法: SAC (Soft Actor-Critic)"
        echo "  模式: 新训练"
        echo "  AUV数量: '$NUM_AUVS'"
        echo "  总步数: 600000"
        echo "  学习率: 0.0001"
        echo "  Batch size: 512"
        echo "  Buffer size: 300000"
        echo "  Entropy coef: auto (自动温度调节)"
        echo "  Twin Q: 2个Q网络"
        echo ""
        echo "正在启动训练..."
        echo ""

        cd ~/ros2_ws/src/auv_training
        source ~/ros2_ws/install/setup.bash
        export PYTHONPATH=$HOME/ros2_ws/src/auv_training:$PYTHONPATH
        export PYTHONUNBUFFERED=1

        export SAC_MODEL_PATH="$MODEL_SAVE_PATH"
        export SAC_TIMESTAMP="$TRAINING_TIMESTAMP"
        export NUM_AUVS="$NUM_AUVS"

        echo "[PYTHON STARTUP] SAC_MODEL_PATH=$SAC_MODEL_PATH"
        echo "[PYTHON STARTUP] SAC_TIMESTAMP=$SAC_TIMESTAMP"
        echo "[PYTHON STARTUP] NUM_AUVS=$NUM_AUVS"

        ~/miniconda3/bin/conda run -n uuv --no-capture-output python -u auv_training/sac_node.py

        echo ""
        echo "训练已完成！"
        read -p "按回车键关闭此窗口..."
    '
else
    # 继续训练 - 创建独立Python文件
    RESUME_SCRIPT=~/ros2_ws/src/auv_training/sac_resume_node.py

    cat > $RESUME_SCRIPT << 'PYTHON_SCRIPT'
#!/usr/bin/env python3
"""
SAC继续训练节点
从checkpoint恢复并继续训练
"""

import os
import sys
import time
import numpy as np

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

import rclpy
from rclpy.node import Node
from auv_training.gym_env import AUVGymEnv
from auv_msgs.msg import AUVAction


class SACResumeTrainingNode:
    """SAC继续训练的ROS2节点"""

    def __init__(self, node: Node, checkpoint_path: str, total_timesteps: int, new_lr: float = None):
        self.node = node
        self.checkpoint_path = checkpoint_path
        self.total_timesteps = total_timesteps
        self.new_lr = new_lr

        self.num_aucs = int(os.environ.get('NUM_AUVS', '1'))
        self.max_episode_steps = 2500

        from datetime import datetime
        self.training_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_save_path = f"./models/sac_checkpoint_{self.training_timestamp}"
        self.tensorboard_log = "./tensorboard/sac_resume_logs"

        self.env = None
        self.model = None

        self.node.get_logger().info("="*60)
        self.node.get_logger().info("SAC Resume Training Node initialized")
        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Checkpoint: {self.checkpoint_path}")
        self.node.get_logger().info(f"Additional timesteps: {self.total_timesteps}")
        if self.new_lr:
            self.node.get_logger().info(f"New learning rate: {self.new_lr}")
        self.node.get_logger().info("="*60)

        # 创建训练完成信号publisher
        self.action_pub = self.node.create_publisher(AUVAction, '/auv_action', 10)

    def setup_environment(self):
        """设置Gymnasium环境"""
        self.node.get_logger().info("Setting up Gymnasium environment...")

        if self.num_aucs > 1:
            max_episode_steps = self.max_episode_steps

            def make_env_factory(auv_id, max_steps):
                def _init():
                    return AUVGymEnv(node=None, max_episode_steps=max_steps, auv_id=auv_id)
                return _init

            env_fns = [make_env_factory(i, max_episode_steps) for i in range(self.num_aucs)]

            self.node.get_logger().info("Waiting for ROS2 callbacks...")
            time.sleep(2.0)

            vec_env = SubprocVecEnv(env_fns, start_method='spawn')
            self.node.get_logger().info(f"SubprocVecEnv created with {self.num_aucs} environments")
        else:
            self.node.get_logger().info("Single AUV mode...")
            base_env = AUVGymEnv(self.node, max_episode_steps=self.max_episode_steps, auv_id=0)
            self.node.get_logger().info("Waiting for ROS2 callbacks...")
            time.sleep(2.0)
            vec_env = DummyVecEnv([lambda: base_env])

        from stable_baselines3.common.vec_env import VecMonitor
        vec_env = VecMonitor(vec_env)

        self.env = vec_env

        self.node.get_logger().info(f"Environment created. Observation space: {self.env.observation_space}")
        self.node.get_logger().info(f"Environment created. Action space: {self.env.action_space}")

    def load_model(self):
        """从checkpoint加载模型"""
        self.node.get_logger().info(f"Loading model from checkpoint: {self.checkpoint_path}")

        # 1. 加载模型
        self.model = SAC.load(self.checkpoint_path)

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
            self.node.get_logger().warning(f"VecNormalize not found in {checkpoint_dir}")

        # 3. 如果需要修改学习率
        if self.new_lr is not None:
            self.node.get_logger().info(f"Updating learning rate: {self.new_lr}")
            for param_group in self.model.actor.optimizer.param_groups:
                param_group['lr'] = self.new_lr
            for param_group in self.model.critic.optimizer.param_groups:
                param_group['lr'] = self.new_lr
            self.model.learning_rate = self.new_lr

        # 4. 设置环境
        self.model.set_env(self.env)

        self.node.get_logger().info("Model loaded successfully")

    def train(self):
        """继续训练模型"""
        print("\n" + "="*60, flush=True)
        print("Starting SAC resume training...", flush=True)
        print("="*60, flush=True)
        print(f"Checkpoint: {self.checkpoint_path}", flush=True)
        print(f"Additional timesteps: {self.total_timesteps}", flush=True)
        print("="*60 + "\n", flush=True)

        self.node.get_logger().info("="*60)
        self.node.get_logger().info("Starting SAC resume training...")
        self.node.get_logger().info("="*60)

        # 创建checkpoint回调
        checkpoint_callback = CheckpointCallback(
            save_freq=20000,
            save_path=self.model_save_path,
            name_prefix=f"sac_model_{self.training_timestamp}",
            verbose=1
        )

        start_time = time.time()

        self.model.learn(
            total_timesteps=self.total_timesteps,
            reset_num_timesteps=False,
            callback=checkpoint_callback,
            log_interval=2,
            tb_log_name="SAC",
            progress_bar=True
        )

        training_time = time.time() - start_time

        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Resume training completed in {training_time/60:.1f} minutes")
        self.node.get_logger().info("="*60)

        self.save_model()

    def save_model(self):
        """保存训练好的模型"""
        os.makedirs(self.model_save_path, exist_ok=True)

        final_model_path = os.path.join(self.model_save_path, f"sac_model_final_{self.training_timestamp}")
        self.model.save(final_model_path)

        # 保存VecNormalize统计量
        import glob
        checkpoint_dir = os.path.dirname(self.checkpoint_path)
        vecnormalize_files = glob.glob(os.path.join(checkpoint_dir, "vecnormalize_*.pkl"))
        if vecnormalize_files:
            vec_normalize_path = os.path.join(self.model_save_path, f"vecnormalize_{self.training_timestamp}.pkl")
            import shutil
            shutil.copy(vecnormalize_files[0], vec_normalize_path)
            self.node.get_logger().info(f"VecNormalize stats saved to: {vec_normalize_path}")

        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Final model saved to: {final_model_path}")
        self.node.get_logger().info("="*60)

        # 发送训练完成信号
        if self.num_aucs == 1:
            try:
                if hasattr(self.model, 'env') and hasattr(self.model.env, 'envs'):
                    env = self.model.env
                    while hasattr(env, 'venv') or hasattr(env, 'envs'):
                        if hasattr(env, 'venv'):
                            env = env.venv
                        elif hasattr(env, 'envs'):
                            env = env.envs[0]
                        else:
                            break
                    if hasattr(env, 'unwrapped'):
                        env = env.unwrapped
                    if hasattr(env, 'send_training_complete'):
                        env.send_training_complete()
                        self.node.get_logger().info("[TRAINING COMPLETE] Signal sent to C++")
                        time.sleep(1.0)
            except Exception as e:
                self.node.get_logger().warning(f"Failed to send training complete signal: {e}")
        else:
            self.node.get_logger().info("[TRAINING COMPLETE] Sending signals to C++...")
            for auv_id in range(self.num_aucs):
                msg = AUVAction()
                msg.thrust = [0.0, 0.0]
                msg.training_complete = True
                msg.auv_id = auv_id
                self.action_pub.publish(msg)
            time.sleep(1.0)


def main(args=None):
    """主函数"""
    import threading

    checkpoint_path = os.environ.get('CHECKPOINT_PATH', '')
    total_timesteps = int(os.environ.get('TOTAL_TIMESTEPS', '600000'))
    new_lr_str = os.environ.get('NEW_LR', '')
    new_lr = float(new_lr_str) if new_lr_str else None

    if not checkpoint_path:
        print("ERROR: CHECKPOINT_PATH environment variable not set!", flush=True)
        sys.exit(1)

    rclpy.init(args=args)

    ros_node = rclpy.create_node('sac_resume_training_node')

    print("="*60, flush=True)
    print("SAC Resume Training Node Starting...", flush=True)
    print("="*60, flush=True)
    ros_node.get_logger().info("SAC Resume Training Node Starting...")

    training_node = SACResumeTrainingNode(ros_node, checkpoint_path, total_timesteps, new_lr)

    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(ros_node)

    def spin_executor():
        executor.spin()

    spin_thread = threading.Thread(target=spin_executor, daemon=True)
    spin_thread.start()

    ros_node.get_logger().info("ROS2 executor spinning in background thread")

    time.sleep(1.0)

    training_node.setup_environment()
    training_node.load_model()
    training_node.train()

    executor.shutdown()
    ros_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
PYTHON_SCRIPT

    chmod +x $RESUME_SCRIPT

    gnome-terminal --title="Python训练" -- bash -c "
        echo '==================================='
        echo '  Python训练节点（SAC继续训练）'
        echo '==================================='
        echo ''
        echo '训练配置:'
        echo '  算法: SAC'
        echo '  模式: 继续训练'
        echo '  Checkpoint: $CHECKPOINT_PATH'
        echo '  新训练会话步数: $ADDITIONAL_STEPS'
        echo ''
        echo '正在启动训练...'
        echo ''

        cd ~/ros2_ws/src/auv_training
        source ~/ros2_ws/install/setup.bash
        export PYTHONPATH=\$HOME/ros2_ws/src/auv_training:\$PYTHONPATH
        export PYTHONUNBUFFERED=1

        export CHECKPOINT_PATH='$CHECKPOINT_PATH'
        export TOTAL_TIMESTEPS='$ADDITIONAL_STEPS'
        export NEW_LR='${NEW_LR:-}'

        ~/miniconda3/bin/conda run -n uuv --no-capture-output python -u sac_resume_node.py

        echo ''
        echo '训练已完成！'
        rm -f $RESUME_SCRIPT
        read -p '按回车键关闭此窗口...'
    "
fi

echo -e "${GREEN}✓ Python训练已启动（终端3）${NC}"
echo ""

# 步骤6：训练监控信息
echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}  SAC训练已启动${NC}"
echo -e "${BLUE}======================================${NC}"
echo ""
echo -e "${YELLOW}训练配置:${NC}"
echo "  • 算法: SAC (Soft Actor-Critic)"
echo "  • AUV数量: ${NUM_AUVS}"
echo "  • 训练模式: $TRAINING_MODE"
echo ""
echo -e "${YELLOW}SAC核心特性:${NC}"
echo "  • Maximum Entropy Policy (最大化熵策略)"
echo "  • Twin Q Networks (2个Q网络，取min)"
echo "  • Automatic Temperature (自动温度调节)"
echo "  • 随机策略，自带探索（无需action_noise)"
echo ""
echo -e "${YELLOW}已打开的终端窗口：${NC}"
echo "  1. [DDPGTest仿真]  - C++调试信息"
echo "  2. [ROS2 Bridge]    - Bridge通信状态"
echo "  3. [Python训练]     - SAC训练进度"
echo ""
echo -e "${YELLOW}文件保存位置:${NC}"
echo "  • CSV日志: ~/ws/stonefish_ws/stonefish/build/Tests/reward_log_YYYYMMDD_HHMMSS.csv"
if [ "$TRAINING_MODE" = "new" ]; then
    echo "  • 模型checkpoint: ~/ros2_ws/src/auv_training/models/sac_checkpoint_YYYYMMDD_HHMMSS/"
else
    echo "  • 最终模型: ~/ros2_ws/src/auv_training/models/sac_final.zip"
fi
echo "  • TensorBoard日志: ~/ros2_ws/src/auv_training/tensorboard/sac_logs/"
echo ""
echo -e "${GREEN}训练完成后，请关闭三个终端窗口${NC}"
echo ""
