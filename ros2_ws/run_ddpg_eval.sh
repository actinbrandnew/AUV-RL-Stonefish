#!/bin/bash
################################################################################
# DDPG模型测试脚本（纯共享内存模式）
# 功能：
#   1. 清理旧进程和共享内存
#   2. 选择测试模式和模型
#   3. 启动DDPGEvalTest仿真（终端1）
#   4. 启动Python推理节点（终端2）- 纯共享内存通信，无需ROS2 Bridge
################################################################################

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}  DDPG模型测试系统${NC}"
echo -e "${BLUE}======================================${NC}"
echo ""

# 步骤1：清理旧进程和共享内存
echo -e "${YELLOW}[步骤1] 清理旧进程和共享内存...${NC}"
pkill -9 DDPGEvalTest 2>/dev/null || true
pkill -9 DDPGTest 2>/dev/null || true
pkill -9 bridge_node 2>/dev/null || true
pkill -9 ddpg_test_node 2>/dev/null || true
pkill -9 ddpg_eval_node 2>/dev/null || true
rm -f /dev/shm/auv_* 2>/dev/null || true
sleep 1
echo -e "${GREEN}✓ 清理完成${NC}"
echo ""

# 步骤2：选择模型
echo -e "${YELLOW}[步骤2] 选择测试模型${NC}"
echo ""
echo "可用的DDPG模型:"
MODEL_DIR=~/ros2_ws/src/auv_training/models/ddpg_checkpoint_20260419_155408
find $MODEL_DIR -name "*.zip" -type f 2>/dev/null | sort -r | head -10
echo ""

DEFAULT_MODEL="$MODEL_DIR/ddpg_model_final.zip"
read -p "请输入模型路径（默认：$DEFAULT_MODEL）: " MODEL_PATH
MODEL_PATH=${MODEL_PATH:-$DEFAULT_MODEL}
MODEL_PATH=$(eval echo $MODEL_PATH)  # 展开~

if [ ! -f "$MODEL_PATH" ]; then
    echo -e "${RED}✗ 模型文件不存在: $MODEL_PATH${NC}"
    exit 1
fi
echo -e "${GREEN}✓ 模型: $MODEL_PATH${NC}"
echo ""

# 步骤2.5：查找VecNormalize归一化文件（智能匹配）
MODEL_DIR=$(dirname "$MODEL_PATH")
MODEL_NAME=$(basename "$MODEL_PATH" .zip)

# 提取日期前缀（格式：YYYYMMDD）
DATE_PREFIX=$(echo "$MODEL_NAME" | grep -oE '[0-9]{8}' | head -1)

VEC_NORMALIZE_PATH=""

# 尝试1：直接在模型目录下查找vecnormalize*.pkl
VEC_CANDIDATES=$(ls "$MODEL_DIR"/vecnormalize*.pkl 2>/dev/null | head -1)
if [ -n "$VEC_CANDIDATES" ]; then
    VEC_NORMALIZE_PATH="$VEC_CANDIDATES"
fi

# 尝试2：使用日期前缀模糊匹配checkpoint目录
if [ -z "$VEC_NORMALIZE_PATH" ] && [ -n "$DATE_PREFIX" ]; then
    MODELS_ROOT=~/ros2_ws/src/auv_training/models
    CHECKPOINT_DIR=$(find "$MODELS_ROOT" -type d -name "ddpg_checkpoint_${DATE_PREFIX}*" 2>/dev/null | sort -r | head -1)
    if [ -n "$CHECKPOINT_DIR" ]; then
        VEC_CANDIDATES=$(ls "$CHECKPOINT_DIR"/vecnormalize*.pkl 2>/dev/null | head -1)
        if [ -n "$VEC_CANDIDATES" ]; then
            VEC_NORMALIZE_PATH="$VEC_CANDIDATES"
        fi
    fi
fi

# 尝试3：其他命名模式
if [ -z "$VEC_NORMALIZE_PATH" ]; then
    for pattern in "vecnormalize_${MODEL_NAME}.pkl" "vecnormalize.pkl" "${MODEL_NAME}_vecnormalize.pkl"; do
        candidate="${MODEL_DIR}/${pattern}"
        if [ -f "$candidate" ]; then
            VEC_NORMALIZE_PATH="$candidate"
            break
        fi
    done
fi

if [ -n "$VEC_NORMALIZE_PATH" ]; then
    echo -e "${GREEN}✓ VecNormalize: $VEC_NORMALIZE_PATH${NC}"
else
    echo -e "${YELLOW}⚠ 未找到VecNormalize文件，模型可能未使用归一化${NC}"
    echo -e "${YELLOW}  训练时请确保保存了vecnormalize_*.pkl文件${NC}"
fi
echo ""

# 步骤3：选择测试模式
echo -e "${YELLOW}[步骤3] 选择测试模式${NC}"
echo "  1. 无洋流，目标深度7m"
echo "  2. 无洋流，目标深度2m"
echo "  3. 大扰动，目标深度7m"
echo "  4. 小扰动，目标深度7m"
echo ""
read -p "请选择测试模式 (1-4，默认1): " TEST_MODE
TEST_MODE=${TEST_MODE:-1}
echo -e "${GREEN}✓ 测试模式: $TEST_MODE${NC}"
echo ""

# 步骤4：设置测试时长
read -p "测试时长（秒，默认60）: " TEST_DURATION
TEST_DURATION=${TEST_DURATION:-60}
echo -e "${GREEN}✓ 测试时长: ${TEST_DURATION}s${NC}"
echo ""

# 步骤5：创建测试数据目录
DATA_DIR=~/ws/stonefish_ws/stonefish/Tests/DDPGEvalTest/TestData
mkdir -p $DATA_DIR
echo -e "${GREEN}✓ 数据目录: $DATA_DIR${NC}"
echo ""

# 步骤6：创建Python推理脚本
EVAL_SCRIPT=~/ros2_ws/src/auv_training/ddpg_eval_node.py

cat > $EVAL_SCRIPT << 'PYTHON_SCRIPT'
#!/usr/bin/env python3
"""
DDPG推理测试节点
加载训练好的模型，执行纯推理测试
"""

import os
import sys
import time
import numpy as np

import rclpy
from rclpy.node import Node
from stable_baselines3 import DDPG

# 共享内存
import mmap
import struct
import ctypes

SHM_STATE_NAME = "/auv_state_shm"
SHM_ACTION_NAME = "/auv_action_shm"

class SharedAUVState(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_double * 7),   # 7维状态空间
        ("reward", ctypes.c_double),
        ("done", ctypes.c_bool),
        ("episode_step", ctypes.c_int32),
        ("ready", ctypes.c_bool),      # C++设置：新状态就绪
        ("applied", ctypes.c_bool),    # Python设置：已读取状态
    ]

class SharedAUVAction(ctypes.Structure):
    _fields_ = [
        ("thrust", ctypes.c_double * 2),  # 2维动作空间 [stern, bow]
        ("ready", ctypes.c_bool),
        ("applied", ctypes.c_bool),
        ("training_complete", ctypes.c_bool),
    ]


class StateNormalizer:
    """从VecNormalize.pkl加载并应用状态归一化"""
    def __init__(self, pkl_path):
        import pickle
        with open(pkl_path, 'rb') as f:
            vec_norm = pickle.load(f)
        # VecNormalize对象存储统计量在obs_rms中
        self.mean = np.array(vec_norm.obs_rms.mean)
        self.var = np.array(vec_norm.obs_rms.var)
        self.epsilon = 1e-8
        self.clip = 10.0
        print(f"StateNormalizer loaded from: {pkl_path}", flush=True)
        print(f"  Mean: {self.mean}", flush=True)
        print(f"  Var: {self.var}", flush=True)

    def normalize(self, obs):
        """归一化状态: z = (obs - mean) / sqrt(var + eps)"""
        normalized = (obs - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(normalized, -self.clip, self.clip)


class DDPGEvalNode:
    """DDPG推理测试节点"""

    def __init__(self, model_path: str, vec_normalize_path: str, test_duration: float):
        self.model_path = model_path
        self.vec_normalize_path = vec_normalize_path
        self.test_duration = test_duration
        self.model = None
        self.normalizer = None  # 归一化器

        # 共享内存
        self.shm_state = None
        self.shm_action = None
        self.shared_state = None
        self.shared_action = None

        # 测试统计
        self.step_count = 0
        self.start_time = None
        self.running = True

        print("="*60, flush=True)
        print("DDPG Evaluation Node", flush=True)
        print("="*60, flush=True)
        print(f"Model: {self.model_path}", flush=True)
        print(f"VecNormalize: {self.vec_normalize_path}", flush=True)
        print(f"Test duration: {self.test_duration}s", flush=True)
        print("="*60, flush=True)

    def setup_shared_memory(self):
        """初始化共享内存"""
        print("Setting up shared memory...", flush=True)

        # 打开共享内存
        state_fd = os.open("/dev/shm/auv_state_shm", os.O_RDWR)
        action_fd = os.open("/dev/shm/auv_action_shm", os.O_RDWR)

        # 映射
        self.shm_state = mmap.mmap(state_fd, ctypes.sizeof(SharedAUVState))
        self.shm_action = mmap.mmap(action_fd, ctypes.sizeof(SharedAUVAction))

        self.shared_state = SharedAUVState.from_buffer(self.shm_state)
        self.shared_action = SharedAUVAction.from_buffer(self.shm_action)

        print("Shared memory initialized", flush=True)

    def load_model(self):
        """加载训练好的模型和归一化器"""
        print(f"Loading model from: {self.model_path}", flush=True)
        self.model = DDPG.load(self.model_path)
        print("Model loaded successfully", flush=True)

        # 加载归一化器
        if self.vec_normalize_path and os.path.exists(self.vec_normalize_path):
            self.normalizer = StateNormalizer(self.vec_normalize_path)
            print("State normalizer loaded - observations will be normalized", flush=True)
        else:
            print("WARNING: VecNormalize not found, using raw observations!", flush=True)
            print(f"  Expected path: {self.vec_normalize_path}", flush=True)

    def run(self):
        """运行推理循环（纯共享内存，使用ready/applied同步）"""
        print("\n" + "="*60, flush=True)
        print("Starting evaluation (pure shared memory)...", flush=True)
        print("="*60 + "\n", flush=True)

        self.start_time = time.time()

        # 等待C++端发布第一个状态
        print("Waiting for initial state from C++...", flush=True)
        timeout = 10.0
        wait_start = time.time()
        while not self.shared_state.ready and (time.time() - wait_start) < timeout:
            time.sleep(0.01)
        if not self.shared_state.ready:
            print("WARNING: Timeout waiting for initial state", flush=True)
        else:
            print(f"Initial state received: episode_step={self.shared_state.episode_step}", flush=True)

            # 读取初始状态
            state = np.array([self.shared_state.state[i] for i in range(7)])

            # 确认已读取
            self.shared_state.applied = True
            self.shared_state.ready = False
            self.shm_state.flush()

            # 立即进行推理并发布第一个动作
            if self.normalizer:
                state_for_model = self.normalizer.normalize(state)
            else:
                state_for_model = state

            action, _ = self.model.predict(state_for_model, deterministic=True)

            # 发布动作
            self.shared_action.thrust[0] = float(action[0])
            self.shared_action.thrust[1] = float(action[1]) if len(action) > 1 else float(action[0])
            self.shared_action.applied = False
            self.shared_action.ready = True
            self.shm_action.flush()

            self.step_count += 1
            self.last_state = state

        # 主循环
        while self.running:
            elapsed = time.time() - self.start_time

            # 检查测试结束
            if elapsed >= self.test_duration:
                print(f"\nTest duration ({self.test_duration}s) reached", flush=True)
                break

            # 同步1: 等待新状态（ready=True）
            if not self.shared_state.ready:
                time.sleep(0.001)
                continue

            # 读取状态（7维）
            state = np.array([self.shared_state.state[i] for i in range(7)])
            current_step = self.shared_state.episode_step

            # 同步2: 通知C++已读取状态
            self.shared_state.applied = True
            self.shared_state.ready = False
            self.shm_state.flush()

            # 归一化状态（如果加载了归一化器）
            if self.normalizer:
                state_for_model = self.normalizer.normalize(state)
            else:
                state_for_model = state

            # 推理
            action, _ = self.model.predict(state_for_model, deterministic=True)

            # 同步3: 等待上一个动作被C++读取（ready=False）
            while self.shared_action.ready:
                time.sleep(0.001)

            # 写入新动作（2维）
            self.shared_action.thrust[0] = float(action[0])  # stern
            self.shared_action.thrust[1] = float(action[1]) if len(action) > 1 else float(action[0])  # bow
            self.shared_action.applied = False
            self.shared_action.ready = True
            self.shm_action.flush()

            self.step_count += 1

            # 每1秒打印一次状态
            if self.step_count % 20 == 0:
                depth_error = state[2]  # 索引2是深度误差
                print(f"[{elapsed:.1f}s] py_step={self.step_count} episode_step={current_step} "
                      f"depth_err={depth_error:.3f}m stern={action[0]:.3f} bow={action[1] if len(action) > 1 else action[0]:.3f}", flush=True)

        # 测试完成
        print("\n" + "="*60, flush=True)
        print("Evaluation completed!", flush=True)
        print(f"Total steps: {self.step_count}", flush=True)
        print(f"Duration: {elapsed:.1f}s", flush=True)
        print("="*60, flush=True)

        # 通知C++端
        self.shared_action.training_complete = True
        time.sleep(0.5)


def main():
    # 从环境变量获取参数
    model_path = os.environ.get('MODEL_PATH', '')
    vec_normalize_path = os.environ.get('VEC_NORMALIZE_PATH', '')
    test_duration = float(os.environ.get('TEST_DURATION', '60'))

    if not model_path:
        print("ERROR: MODEL_PATH environment variable not set!", flush=True)
        sys.exit(1)

    # 自动推断vec_normalize路径（如果未指定）
    if not vec_normalize_path and model_path:
        # 尝试与模型同目录的vecnormalize文件
        model_dir = os.path.dirname(model_path)
        model_name = os.path.basename(model_path).replace('.zip', '')
        possible_paths = [
            os.path.join(model_dir, f"vecnormalize_{model_name}.pkl"),
            os.path.join(model_dir, "vecnormalize.pkl"),
            model_path.replace('.zip', '_vecnormalize.pkl'),
        ]
        for path in possible_paths:
            if os.path.exists(path):
                vec_normalize_path = path
                print(f"Auto-detected VecNormalize: {path}", flush=True)
                break

    # 创建推理节点
    eval_node = DDPGEvalNode(model_path, vec_normalize_path, test_duration)

    # 设置共享内存
    eval_node.setup_shared_memory()

    # 加载模型
    eval_node.load_model()

    # 运行推理
    eval_node.run()


if __name__ == '__main__':
    main()
PYTHON_SCRIPT

chmod +x $EVAL_SCRIPT
echo -e "${GREEN}✓ Python推理脚本已创建${NC}"
echo ""

# 步骤7：启动DDPGEvalTest仿真（终端1）
echo -e "${YELLOW}[步骤7] 启动DDPGEvalTest仿真（终端1）...${NC}"
gnome-terminal --title="DDPGEvalTest仿真" -- bash -c '
    echo "==================================="
    echo "  DDPGEvalTest仿真（测试模式）"
    echo "==================================="
    echo ""
    echo "测试配置:"
    echo "  模式: '$TEST_MODE'"
    echo "  模型: '$MODEL_PATH'"
    echo "  时长: '$TEST_DURATION's"
    echo ""
    echo "正在启动Stonefish仿真..."
    echo ""

    # 设置环境变量（C++端会读取）
    export DDPG_TEST_MODE='$TEST_MODE'
    export DDPG_MODEL_PATH='$MODEL_PATH'

    cd ~/ws/stonefish_ws/stonefish/build/Tests
    ./DDPGEvalTest

    echo ""
    echo "仿真已停止"
    read -p "按回车键关闭此窗口..."
'

echo -e "${GREEN}✓ DDPGEvalTest仿真已启动（终端1）${NC}"
echo ""
echo -e "${YELLOW}等待仿真初始化（2秒）...${NC}"
sleep 1

# 步骤8：启动Python推理节点（终端2）
# 注意：纯共享内存模式，不需要ROS2 Bridge！
echo -e "${YELLOW}[步骤8] 启动Python推理节点（终端2）...${NC}"
gnome-terminal --title="Python推理" -- bash -c "
    echo '==================================='
    echo '  Python推理节点（纯共享内存）'
    echo '==================================='
    echo ''
    echo '测试配置:'
    echo '  模型: $MODEL_PATH'
    echo '  时长: ${TEST_DURATION}s'
    echo '  通信: 纯共享内存（无ROS2）'
    echo ''
    echo '正在启动推理...'
    echo ''

    cd ~/ros2_ws/src/auv_training

    # 环境设置（纯共享内存模式，不需要ROS2）
    export PYTHONPATH=\$HOME/ros2_ws/src/auv_training:\$PYTHONPATH
    export PYTHONUNBUFFERED=1

    # 导出参数
    export MODEL_PATH='$MODEL_PATH'
    export VEC_NORMALIZE_PATH='$VEC_NORMALIZE_PATH'
    export TEST_DURATION='$TEST_DURATION'

    # 运行推理节点
    ~/miniconda3/envs/uuv/bin/python -u ddpg_eval_node.py

    echo ''
    echo '测试已完成！'
    echo '清理临时脚本...'
    rm -f $EVAL_SCRIPT
    read -p '按回车键关闭此窗口...'
"

echo -e "${GREEN}✓ Python推理节点已启动（终端2）${NC}"
echo ""

# 步骤9：测试信息
echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}  测试已启动（纯共享内存模式）${NC}"
echo -e "${BLUE}======================================${NC}"
echo ""
echo -e "${YELLOW}已打开的终端窗口：${NC}"
echo "  1. [DDPGEvalTest仿真]  - C++仿真"
echo "  2. [Python推理]        - DDPG推理（共享内存）"
echo ""
echo -e "${YELLOW}测试模式:${NC}"
case $TEST_MODE in
    1) echo "  无洋流，目标深度7m" ;;
    2) echo "  无洋流，目标深度2m" ;;
    3) echo "  大扰动，目标深度7m" ;;
    4) echo "  小扰动，目标深度7m" ;;
esac
echo ""
echo -e "${YELLOW}预期行为:${NC}"
echo "  • 测试运行${TEST_DURATION}秒后自动停止"
echo "  • 数据保存到: $DATA_DIR/DDPG_Eval_Mode${TEST_MODE}_{timestamp}.csv"
echo ""
echo -e "${GREEN}测试完成后，请关闭两个终端窗口${NC}"
echo ""
