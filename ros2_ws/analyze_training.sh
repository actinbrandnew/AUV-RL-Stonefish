#!/bin/bash
################################################################################
# 自动化训练数据分析脚本
# 功能：
# 1. 查找最新的训练日志
# 2. 分析VecNormalize归一化统计量
# 3. 运行Python分析脚本
# 4. 生成可视化图表
# 5. 创建训练报告
################################################################################

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}  自动化训练数据分析${NC}"
echo -e "${BLUE}======================================${NC}"
echo ""

# 步骤1：查找最新的训练日志（优先AUV0，兼容单AUV模式）
echo -e "${YELLOW}[步骤1] 查找最新的训练日志...${NC}"
REWARD_LOG_DIR=~/ws/stonefish_ws/stonefish/build/Tests
# 优先选择AUV0的CSV（多AUV训练）
LATEST_LOG=$(ls -t $REWARD_LOG_DIR/reward_log_*auv0*.csv 2>/dev/null | head -1)
# 降级：找不到就选任意最新的（单AUV兼容）
if [ -z "$LATEST_LOG" ]; then
    LATEST_LOG=$(ls -t $REWARD_LOG_DIR/reward_log_*.csv 2>/dev/null | head -1)
fi

if [ -z "$LATEST_LOG" ]; then
    echo -e "${RED}✗ 未找到训练日志文件${NC}"
    exit 1
fi

# 提取时间戳（格式：reward_log_20260312_154656.csv → 20260312_154656）
LOG_TIMESTAMP=$(basename "$LATEST_LOG" .csv | sed 's/reward_log_//')

# 提取日期部分（YYYYMMDD）用于模糊匹配
DATE_PREFIX=$(echo $LOG_TIMESTAMP | cut -d'_' -f1)

echo -e "${GREEN}✓ 找到最新日志: $(basename $LATEST_LOG)${NC}"
echo "  文件大小: $(du -h $LATEST_LOG | cut -f1)"
echo "  行数: $(wc -l < $LATEST_LOG)"
echo "  训练时间戳: $LOG_TIMESTAMP"
echo "  日期前缀: $DATE_PREFIX (用于模糊匹配)"
echo ""

# 查找对应的模型文件（模糊匹配：同一天内最新的）
echo -e "${YELLOW}[检查] 查找对应的模型文件...${NC}"
MODEL_DIR=~/ros2_ws/src/auv_training/models

# 查找同一天内创建的模型目录，按时间排序取最新的
LATEST_MODEL_DIR=$(find $MODEL_DIR -type d -name "ddpg_checkpoint_${DATE_PREFIX}*" 2>/dev/null | sort -r | head -1)

if [ -n "$LATEST_MODEL_DIR" ]; then
    MODEL_TIMESTAMP=$(basename "$LATEST_MODEL_DIR" | sed 's/ddpg_checkpoint_//')
    echo -e "${GREEN}✓ 找到对应的模型目录:${NC}"
    echo "  - $(basename $LATEST_MODEL_DIR)"
    echo "  模型时间戳: $MODEL_TIMESTAMP (日志: $LOG_TIMESTAMP)"

    # 列出目录中的模型文件
    echo "  模型文件:"
    ls -lh "$LATEST_MODEL_DIR"/*.zip 2>/dev/null | awk '{print "    - " $9 " (" $5 ")"}'
else
    echo -e "${YELLOW}⚠ 未找到对应的模型目录（日期前缀: $DATE_PREFIX）${NC}"
fi
echo ""

# 步骤2：查找并分析VecNormalize文件（在模型目录下）
echo -e "${YELLOW}[步骤2] 查找VecNormalize归一化文件...${NC}"
VEC_NORMALIZE_PATH=""

# 直接在模型目录下查找vecnormalize*.pkl
if [ -n "$LATEST_MODEL_DIR" ]; then
    VEC_NORMALIZE_PATH=$(ls "$LATEST_MODEL_DIR"/vecnormalize*.pkl 2>/dev/null | head -1)
fi

if [ -n "$VEC_NORMALIZE_PATH" ]; then
    echo -e "${GREEN}✓ 找到VecNormalize文件: $(basename $VEC_NORMALIZE_PATH)${NC}"
    echo ""

    # 使用Python分析pkl文件
    echo -e "${YELLOW}[分析] 解析归一化统计量...${NC}"

    # 创建临时Python脚本
    ANALYZE_PKL_SCRIPT="/tmp/analyze_vecnormalize_$$.py"
    cat > "$ANALYZE_PKL_SCRIPT" << 'PYEOF'
import pickle
import numpy as np
import sys

pkl_path = sys.argv[1] if len(sys.argv) > 1 else None

if pkl_path is None:
    print("ERROR: No pkl file path provided")
    sys.exit(1)

try:
    with open(pkl_path, 'rb') as f:
        vec_norm = pickle.load(f)

    # VecNormalize对象统计量存储在obs_rms.__dict__中
    # 直接访问__dict__避免触发property递归
    obs_rms_dict = vec_norm.obs_rms.__dict__
    mean = np.array(obs_rms_dict['mean'])
    var = np.array(obs_rms_dict['var'])
    std = np.sqrt(var)
    clip_obs = getattr(vec_norm, 'clip_obs', 10.0)
    num_updates = obs_rms_dict.get('count', 'N/A')

    state_names = ['omega_y (rad/s)', 'a_z (m/s^2)', 'depth_error (m)', 'depth_dot (m/s)',
                   'pitch (rad)', 'last_stern', 'last_bow']

    print("="*70)
    print("VecNormalize Statistics")
    print("="*70)
    print(f"File: {pkl_path}")
    print(f"Training steps: {num_updates}")
    print(f"Clip threshold: {clip_obs}")
    print("")
    print("State Dimension Statistics:")
    print("-"*70)
    print(f"{'Idx':<4} {'Name':<20} {'Mean':>12} {'Std':>12} {'Var':>12}")
    print("-"*70)

    for i, name in enumerate(state_names):
        if i < len(mean):
            print(f"[{i}]  {name:<18} {mean[i]:>+12.4f} {std[i]:>12.4f} {var[i]:>12.4f}")

    print("-"*70)
    print("")
    print("Normalization Assessment:")
    print("  - After normalization, all dims should be: mean~0, std~1")
    print(f"  - Mean range: [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"  - Std range:  [{std.min():.4f}, {std.max():.4f}]")

    # Check for abnormal dimensions
    abnormal_dims = []
    for i, (m, s) in enumerate(zip(mean, std)):
        if abs(m) > 1.0 or s < 0.1 or s > 10.0:
            abnormal_dims.append(i)

    if abnormal_dims:
        print(f"  [!] WARNING: Abnormal dimensions: {abnormal_dims}")
        for idx in abnormal_dims:
            print(f"       [{idx}] mean={mean[idx]:.4f}, std={std[idx]:.4f}")
    else:
        print("  [OK] All dimensions normalized correctly")
    print("="*70)

except Exception as e:
    print(f"ERROR: Failed to analyze pkl file: {e}")
    sys.exit(1)
PYEOF

    # 执行分析脚本
    ~/miniconda3/bin/conda run -n uuv python "$ANALYZE_PKL_SCRIPT" "$VEC_NORMALIZE_PATH"

    # 清理临时文件
    rm -f "$ANALYZE_PKL_SCRIPT"

    echo ""
else
    echo -e "${YELLOW}⚠ 未找到VecNormalize文件（模型可能未使用归一化训练）${NC}"
    echo "  训练时请确保使用了VecNormalize包装器"
    echo ""
fi

# 步骤3：提取训练元数据
echo -e "${YELLOW}[步骤3] 提取训练元数据...${NC}"
START_TIME=$(head -2 $LATEST_LOG | tail -1 | cut -d',' -f1)
END_TIME=$(tail -1 $LATEST_LOG | cut -d',' -f1)
TOTAL_STEPS=$(wc -l < $LATEST_LOG)

echo "  开始时间: $START_TIME"
echo "  结束时间: $END_TIME"
echo "  总步数: $TOTAL_STEPS"
echo ""

# 步骤4：运行Python分析
echo -e "${YELLOW}[步骤4] 运行数据分析...${NC}"
ANALYSIS_DIR=~/ros2_ws/src/auv_training
cd $ANALYSIS_DIR

# 检查分析脚本是否存在
if [ ! -f "analyze_current_training.py" ]; then
    echo -e "${RED}✗ 分析脚本不存在: analyze_current_training.py${NC}"
    exit 1
fi

# 更新分析脚本中的日志路径
sed -i "s|REWARD_LOG_PATH = .*|REWARD_LOG_PATH = \"$LATEST_LOG\"|g" analyze_current_training.py

# 运行分析
~/miniconda3/bin/conda run -n uuv python analyze_current_training.py

if [ $? -ne 0 ]; then
    echo -e "${RED}✗ 分析失败${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 分析完成${NC}"
echo ""

# 步骤5：整理输出文件
echo -e "${YELLOW}[步骤5] 整理输出文件...${NC}"
CSV_BASENAME=$(basename "$LATEST_LOG" .csv)
PLOT_DIR=~/ros2_ws/src/auv_training/plot/$CSV_BASENAME

if [ -d "$PLOT_DIR" ]; then
    echo "输出目录: $PLOT_DIR"
    echo ""
    echo "生成的可视化文件:"
    ls -lh $PLOT_DIR/*.png 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
    echo ""
    echo "统计文件:"
    ls -lh $PLOT_DIR/*.txt 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
    ls -lh $PLOT_DIR/*.json 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
else
    echo -e "${RED}✗ 输出目录不存在: $PLOT_DIR${NC}"
fi
echo ""

# 步骤6：生成训练报告
echo -e "${YELLOW}[步骤6] 生成训练报告...${NC}"
REPORT_FILE=$PLOT_DIR/TRAINING_REPORT.md

cat > $REPORT_FILE << EOF
# DDPG训练报告

**生成时间**: $(date '+%Y-%m-%d %H:%M:%S')

## 训练信息

- **日志文件**: $(basename $LATEST_LOG)
- **开始时间**: $START_TIME
- **结束时间**: $END_TIME
- **总步数**: $TOTAL_STEPS
- **日志大小**: $(du -h $LATEST_LOG | cut -f1)

## 性能指标

### 奖励统计
$(tail -n +2 $LATEST_LOG | awk -F',' '{sum+=$11; sumsq+=$11*$11; if(NR==1){min=$11; max=$11}; if($11<min){min=$11}; if($11>max){max=$11}} END {mean=sum/NR; std=sqrt(sumsq/NR - mean*mean); printf "- 平均奖励: %.3f\n- 标准差: %.3f\n- 最小值: %.3f\n- 最大值: %.3f", mean, std, min, max}')

### 深度控制性能
$(tail -n +2 $LATEST_LOG | awk -F',' '{sum+=($4<0?-$4:$4); if(NR==1){min=($4<0?-$4:$4); max=($4<0?-$4:$4)}; if(($4<0?-$4:$4)<min){min=($4<0?-$4:$4)}; if(($4<0?-$4:$4)>max){max=($4<0?-$4:$4)}} END {mean=sum/NR; printf "- 平均误差: %.3f m\n- 最小误差: %.3f m\n- 最大误差: %.3f m", mean, min, max}')

### 收敛性能
$(tail -n +2 $LATEST_LOG | awk -F',' '{
    error = ($4<0?-$4:$4)
    if(error < 0.1) count_01++
    if(error < 0.5) count_05++
    if(error < 1.0) count_10++
    total++
} END {
    printf "- 误差 < 0.1m: %.1f%%\n- 误差 < 0.5m: %.1f%%\n- 误差 < 1.0m: %.1f%%", \
    (count_01/total)*100, (count_05/total)*100, (count_10/total)*100
}')

## 可视化文件

$(ls $PLOT_DIR/*.png 2>/dev/null | xargs -I {} echo "- [{}]({})")


---

*报告由自动化脚本生成*
EOF

echo -e "${GREEN}✓ 训练报告已生成: $REPORT_FILE${NC}"
echo ""

# 步骤7：显示摘要
echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}  分析完成！${NC}"
echo -e "${BLUE}======================================${NC}"
echo ""
echo "生成的文件:"
echo "  - 可视化图表: $PLOT_DIR/*.png"
echo "  - 统计数据: $PLOT_DIR/training_stats.json"
echo "  - 训练报告: $REPORT_FILE"
echo ""
echo "查看可视化图表:"
echo "  cd $PLOT_DIR && eog *.png"
echo ""
echo "查看训练报告:"
echo "  cat $REPORT_FILE | less"
echo ""
