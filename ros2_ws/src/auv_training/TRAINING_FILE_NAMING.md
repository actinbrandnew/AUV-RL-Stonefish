# 训练文件命名规范 - 时间戳统一

## 修改概述

所有训练相关的文件（CSV日志、模型checkpoint、可视化图表）现在都使用**统一的时间戳**格式：`YYYYMMDD_HHMMSS`

## 文件命名格式

### 1. C++端：奖励日志CSV

**位置**: `~/ws/stonefish_ws/stonefish/build/Tests/`

**格式**: `reward_log_YYYYMMDD_HHMMSS.csv`

**示例**:
```
reward_log_20260312_154656.csv
```

**生成时机**: DDPGTest启动时自动创建

---

### 2. Python端：模型Checkpoint

**位置**: `~/ros2_ws/src/auv_training/models/`

**文件夹**: `ddpg_checkpoint_YYYYMMDD_HHMMSS/`

**checkpoint文件**: `ddpg_model_YYYYMMDD_HHMMSS_NNNNN_steps.zip`

**最终模型**: `ddpg_model_final_YYYYMMDD_HHMMSS.zip`

**示例**:
```
models/
├── ddpg_checkpoint_20260312_154656/
│   ├── ddpg_model_20260312_154656_10000_steps.zip
│   ├── ddpg_model_20260312_154656_20000_steps.zip
│   ├── ddpg_model_20260312_154656_30000_steps.zip
│   ├── ddpg_model_20260312_154656_40000_steps.zip
│   ├── ddpg_model_20260312_154656_50000_steps.zip
│   └── ddpg_model_final_20260312_154656.zip
```

**生成时机**:
- Checkpoint: 每10000步自动保存
- 最终模型: 训练结束时保存

---

### 3. Python端：TensorBoard日志

**位置**: `~/ros2_ws/src/auv_training/tensorboard/`

**文件夹**: `ddpg_logs_YYYYMMDD_HHMMSS/`

**示例**:
```
tensorboard/
├── ddpg_logs_20260312_154656/
│   └── DDPG_1/
│       └── events.out.tfevents...
```

**查看方法**:
```bash
tensorboard --logdir ~/ros2_ws/src/auv_training/tensorboard/ddpg_logs_20260312_154656
```

---

### 4. 分析脚本：可视化输出

**位置**: `~/ros2_ws/src/auv_training/plot/`

**文件夹**: `YYYYMMDD_HHMMSS/` (与CSV文件名对应)

**示例**:
```
plot/
├── 20260312_154656/
│   ├── training_overview.png
│   ├── reward_components.png
│   ├── performance_distribution.png
│   ├── time_series_detail.png
│   ├── training_summary.txt
│   └── training_stats.json
└── TRAINING_REPORT.md  # 最新一次训练的报告
```

**生成时机**: 运行 `./analyze_training.sh` 时自动创建

---

## 对应关系示例

假设一次训练开始于 **2026-03-12 15:46:56**：

| 文件类型 | 路径 | 时间戳 |
|---------|------|--------|
| CSV日志 | `reward_log_20260312_154656.csv` | 20260312_154656 |
| 模型文件夹 | `ddpg_checkpoint_20260312_154656/` | 20260312_154656 |
| Checkpoint | `ddpg_model_20260312_154656_10000_steps.zip` | 20260312_154656 |
| 最终模型 | `ddpg_model_final_20260312_154656.zip` | 20260312_154656 |
| TensorBoard | `ddpg_logs_20260312_154656/` | 20260312_154656 |
| 可视化 | `plot/20260312_154656/` | 20260312_154656 |

---

## 使用流程

### 1. 启动训练

```bash
cd ~/ros2_ws
./start_training_gnome.sh
```

**自动生成**:
- CSV日志：`reward_log_20260312_154656.csv`
- 模型文件夹：`models/ddpg_checkpoint_20260312_154656/`
- TensorBoard：`tensorboard/ddpg_logs_20260312_154656/`

### 2. 训练过程中

每10000步自动保存checkpoint:
```
ddpg_model_20260312_154656_10000_steps.zip
ddpg_model_20260312_154656_20000_steps.zip
...
```

### 3. 训练结束后分析

```bash
cd ~/ros2_ws
./analyze_training.sh
```

**自动完成**:
1. 找到最新的CSV日志：`reward_log_20260312_154656.csv`
2. 创建对应的可视化文件夹：`plot/20260312_154656/`
3. 生成图表和报告

### 4. 继续训练

```bash
cd ~/ros2_ws
./resume_training.sh
```

**交互式选择**:
1. 列出所有可用的checkpoint
2. 选择要继续的checkpoint（例如：`ddpg_model_20260312_154656_50000_steps.zip`）
3. 设置继续训练步数
4. 开始继续训练

**注意**: 继续训练会使用**相同的时间戳**，新的checkpoint会保存在同一个文件夹中。

---

## 文件清理建议

训练一段时间后，会有很多文件占用磁盘空间。建议定期清理：

### 保留策略

**保留**:
- 最新的3-5次训练的完整数据
- 性能最好的模型checkpoint
- 对应的可视化结果

**删除**:
- 早期失败的训练尝试
- 重复的checkpoint（只保留最终模型）
- 旧的TensorBoard日志

### 清理脚本示例

```bash
#!/bin/bash
# 清理旧的训练数据

# 列出所有训练文件夹
echo "所有训练会话:"
ls -lt ~/ros2_ws/src/auv_training/models/ | grep ddpg_checkpoint

echo ""
echo "要删除的训练会话（输入时间戳，例如 20260301_120000）:"
read SESSION_TIMESTAMP

if [ ! -z "$SESSION_TIMESTAMP" ]; then
    echo "将删除以下文件:"
    echo "  - models/ddpg_checkpoint_$SESSION_TIMESTAMP"
    echo "  - tensorboard/ddpg_logs_$SESSION_TIMESTAMP"
    echo "  - plot/$SESSION_TIMESTAMP"
    echo "  - reward_log_$SESSION_TIMESTAMP.csv"

    read -p "确认删除? (y/n): " CONFIRM

    if [ "$CONFIRM" = "y" ]; then
        rm -rf ~/ros2_ws/src/auv_training/models/ddpg_checkpoint_$SESSION_TIMESTAMP
        rm -rf ~/ros2_ws/src/auv_training/tensorboard/ddpg_logs_$SESSION_TIMESTAMP
        rm -rf ~/ros2_ws/src/auv_training/plot/$SESSION_TIMESTAMP
        rm -f ~/ws/stonefish_ws/stonefish/build/Tests/reward_log_$SESSION_TIMESTAMP.csv
        echo "✓ 清理完成"
    fi
fi
```

---

## 修改的文件列表

### Python端
- `ddpg_node.py`: 添加 `training_timestamp`，修改checkpoint命名

### Shell脚本
- `analyze_training.sh`: 自动匹配CSV时间戳，创建对应的可视化文件夹
- `resume_training.sh`: 支持选择带时间戳的checkpoint继续训练

---

## 优势

1. **可追溯性**: 每次训练的所有文件都有统一的时间戳，便于查找和分析
2. **自动化**: 无需手动记录，脚本自动匹配对应文件
3. **多版本管理**: 可以同时保存多次训练的结果，互不干扰
4. **易于清理**: 根据时间戳可以快速定位和删除旧的训练数据

---

## 注意事项

1. **时间戳来源**: 所有时间戳都来自训练开始时的系统时间
2. **时区**: 使用本地时区（非UTC）
3. **跨天训练**: 如果训练跨越午夜，时间戳仍是开始时间
4. **磁盘空间**: 每次训练约占用100-500MB（取决于checkpoint数量）

---

*最后更新: 2026-03-12*
