# 训练步数计数说明

## 问题背景

继续训练（Resume Training）时出现超时错误：
```
RuntimeError: Timeout: No state received from DDPTest after reset
```

**根本原因**：
- C++端的`total_training_steps_`从0开始计数
- 当达到`MAX_TRAINING_STEPS = 50000`时停止
- Python端继续训练时，期望训练50000步
- C++端在达到50000步后立即停止，不再发布状态
- Python端调用`reset()`时超时

## 解决方案

**核心概念**：**每次训练都是独立的训练会话（Training Session）**

### 训练会话定义

每个训练会话都有独立的步数计数，从0开始：

```
训练会话1（新训练）:
  - 起始步数: 0
  - 结束步数: 50000
  - C++计数: 0 → 50000
  - Python步数: 0 → 50000

训练会话2（继续训练，加载checkpoint）:
  - 起始步数: 0（新会话）
  - 结束步数: 50000
  - C++计数: 0 → 50000（重新开始）
  - Python步数: 0 → 50000（但模型权重已学习）
```

### 关键配置

**C++端**（`DDPGTestManager.h`）：
```cpp
static constexpr size_t MAX_TRAINING_STEPS = 50000;  // 每个训练会话的步数
```

**Python端**（`ddpg_node.py`）：
```python
self.total_timesteps = 50000  # 每个训练会话的步数
```

**继续训练**（`resume_training.sh`）：
```python
total_timesteps = 50000  # 新训练会话的步数
reset_num_timesteps = False  # 保持模型内部的步数计数
```

### 用户理解

**新训练**：
- "我要训练50000步"
- C++从0开始计数，到50000停止

**继续训练**：
- "我要继续训练50000步" = "我要开始一个新的50000步训练会话"
- C++从0开始计数，到50000停止
- 但模型权重已加载，继续学习

## 技术细节

### C++端行为

```cpp
void SimulationStepCompleted(sf::Scalar timeStep)
{
    // 训练完成检查
    if (training_completed_)
    {
        return;  // 停止所有操作
    }

    // 增加步数计数器
    total_training_steps_++;

    // 检查是否达到最大步数
    if (total_training_steps_ >= AUVConfig::MAX_TRAINING_STEPS)
    {
        training_completed_ = true;

        // 关闭CSV文件
        if (reward_log_file_.is_open())
        {
            reward_log_file_.close();
        }

        // 停止物理仿真
        StopSimulation();

        return;  // 停止后续处理
    }

    // 正常仿真流程...
}
```

### Python端行为

**新训练**：
```python
model = DDPG("MlpPolicy", env, ...)
model.learn(total_timesteps=50000)
# 模型从随机权重开始训练50000步
```

**继续训练**：
```python
model = DDPG.load("checkpoint.zip")
model.set_env(env)
model.learn(total_timesteps=50000, reset_num_timesteps=False)
# 模型从已学习的权重继续训练50000步
# reset_num_timesteps=False 保持模型内部的步数计数（用于学习率衰减等）
```

### Stable-Baselines3的步数概念

**注意**：Stable-Baselines3有两个步数概念：

1. **训练会话步数**（`total_timesteps`）：
   - 每次调用`learn()`的步数
   - 控制训练何时停止

2. **模型内部步数**（`model.num_timesteps`）：
   - 模型自创建以来的总步数
   - 用于学习率衰减、探索率衰减等
   - `reset_num_timesteps=False` 保持此计数

**我们的设计**：
- 训练会话步数：每次都是50000（C++端控制）
- 模型内部步数：继续累加（Python端控制）

## 优点

1. **简单直观**：
   - 每次训练会话都是独立的
   - 不需要复杂的步数传递

2. **灵活**：
   - 可以自由控制每轮训练的步数
   - C++端配置统一（始终50000）

3. **符合Stable-Baselines3设计**：
   - 每次调用`learn()`都是独立的训练会话
   - 模型权重持续学习

4. **调试友好**：
   - 每个CSV日志文件对应一个训练会话
   - 易于分析每次训练的效果

## 文件管理

**CSV日志文件**：
```
reward_log_20260312_154656.csv  # 训练会话1: 0-50000步
reward_log_20260312_170230.csv  # 训练会话2: 0-50000步
reward_log_20260312_183045.csv  # 训练会话3: 0-50000步
```

**模型checkpoint**：
```
models/ddpg_checkpoint_20260312/ddpg_model_10000_steps.zip
models/ddpg_checkpoint_20260312/ddpg_model_20000_steps.zip
...
models/ddpg_checkpoint_20260312/ddpg_model_final.zip
```

**分析对应关系**：
- CSV文件名的时间戳与训练会话开始时间对应
- 模型checkpoint文件名包含步数（训练会话内的步数）

## 示例流程

### 第一次训练

```bash
cd ~/ros2_ws
bash resume_training.sh

# 选择: 1. 新训练
# C++端: 0 → 50000步
# Python端: 0 → 50000步
# 输出: reward_log_20260312_154656.csv
# 保存: models/ddpg_checkpoint_20260312/ddpg_model_final.zip
```

### 继续训练

```bash
cd ~/ros2_ws
bash resume_training.sh

# 选择: 2. 继续训练
# Checkpoint: models/ddpg_checkpoint_20260312/ddpg_model_final.zip
# 继续训练步数: 50000
# C++端: 0 → 50000步（新会话）
# Python端: 0 → 50000步（但模型权重已学习）
# 输出: reward_log_20260312_170230.csv
# 保存: models/ddpg_final.zip
```

### 分析训练效果

```bash
cd ~/ros2_ws
bash analyze_training.sh

# 选择要分析的CSV文件
# 生成可视化图表和报告
```

---

**设计时间**: 2026-03-12
**设计原则**: 每次训练都是独立的训练会话，从0开始重新计数
