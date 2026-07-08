# 强化学习教学记录 (RL Tutorials)

> **说明**：本文档记录AUV深度控制项目中的强化学习相关教学内容，包括算法原理、模型调参、训练技巧等。

**最后更新**：2026-04-19

---

## 📚 目录

1. [状态空间与归一化](#1-状态空间与归一化)
2. [DDPG训练日志解读](#2-ddpg训练日志解读)
3. [Actor/Critic Loss分析](#3-actorcritic-loss分析)
4. [学习率调度](#4-学习率调度)
5. [Actor Loss持续变负与Critic Loss波动分析](#5-actor-loss持续变负与critic-loss波动分析)

---

## 1. 状态空间与归一化

### 1.1 VecNormalize警告解读

**问题现象**：
```
Normalization Assessment:
- Mean range: [-9.6733, 0.1330]
- Std range:  [0.0038, 1.7235]
[!] WARNING: Abnormal dimensions: [1, 3]
     [1] mean=-9.6733, std=0.5365  (a_z: z轴加速度)
     [3] mean=-0.0001, std=0.0038  (depth_dot: 深度差分)
```

### 1.2 问题分析

#### 维度[1] a_z (z轴加速度)

**现象**：mean=-9.6733, std=0.5365

**原因**：这是**重力加速度**！
- IMU测量的是总加速度 = 重力 + 运动加速度
- AUV悬停时：a_z ≈ -g = -9.81 m/s²
- std=0.54说明运动微弱（大部分时间悬停）

**结论**：✅ 正常现象，不是bug

#### 维度[3] depth_dot (深度差分)

**现象**：mean=-0.0001, std=0.0038

**原因**：物理帧之间的深度变化很小
- 100Hz频率，每10ms一帧
- 0.5m/s速度 → 10ms内移动0.005m
- std=0.0038是正常的物理现象

**结论**：✅ 正常现象，但数据变化太小可能影响学习

### 1.3 解决方案

**方案**：给depth_dot放大1000倍

```cpp
// DDPGTestManager.cpp
state[3] = (current_depth - last_depth_) * 1000.0;
```

**效果**：
- 修改前：std=0.0038 → 归一化困难
- 修改后：std≈3.8 → 容易归一化

**注意事项**：
- ⚠️ 修改后旧模型失效（状态空间变化）
- ⚠️ 需要重新训练

---

## 2. DDPG训练日志解读

### 2.1 日志格式

```
---------------------------------
| rollout/           |          |
|    success_rate    | 0.43     |
| time/              |          |
|    episodes        | 100      |
|    fps             | 38       |
|    time_elapsed    | 1200     |
|    total_timesteps | 166366   |
| train/             |          |
|    actor_loss      | 48.8     |
|    critic_loss     | 63.6     |
|    learning_rate   | 0.0001   |
|    n_updates       | 166260   |
---------------------------------
```

### 2.2 指标详解

#### rollout/ - Rollout（数据收集阶段）

| 指标 | 含义 | 计算方式 |
|------|------|----------|
| `success_rate` | Episode成功率 | 成功到达目标的episodes / 总episodes |

**示例**：success_rate=0.43 → 43%的episode成功到达目标深度±0.3m并保持800步

#### time/ - 时间统计

| 指标 | 含义 | 说明 |
|------|------|------|
| `episodes` | 已完成的episode数量 | 累计值 |
| `fps` | 每秒训练步数 | total_timesteps / time_elapsed |
| `time_elapsed` | 已训练时长（秒） | 墙上时间 |
| `total_timesteps` | 总训练步数 | 累计值 |

**示例**：fps=38 → 38步/秒（较慢，受物理仿真限制）

#### train/ - 训练统计

| 指标 | 含义 | 说明 |
|------|------|------|
| `actor_loss` | Actor网络损失 | 策略优化程度 |
| `critic_loss` | Critic网络损失 | 价值估计准确度 |
| `learning_rate` | 当前学习率 | 优化器参数 |
| `n_updates` | 网络更新次数 | 累计值 |

### 2.3 如何判断训练效果

#### ✅ 好的信号

| 现象 | 说明 |
|------|------|
| `success_rate`上升 | 越来越多episode成功 |
| `ep_rew_mean`上升（TensorBoard） | 累积奖励增加（最关键！）|
| `actor_loss`下降 | 策略稳定 |

#### ❌ 坏的信号

| 现象 | 说明 |
|------|------|
| `success_rate`长期<0.1 | 始终学不会 |
| `ep_rew_mean`不上升 | 没有学习效果 |
| `fps`过低(<10) | 仿真有瓶颈 |

---

## 3. Actor/Critic Loss分析

### 3.1 DDPG数学原理

#### Actor Loss（策略损失）

**公式**：
```
L_actor = -Q(s, π_φ(s))
```

**含义**：最大化 Q 值（负号因为是梯度上升）

**直观理解**：
1. Actor 选择动作 a = π(s)
2. Critic 评估这个动作：Q(s, a)
3. 如果 Q 高 → 损失小 → 保持这个动作
4. 如果 Q 低 → 损失大 → 调整策略

#### Critic Loss（价值损失）

**公式**：
```
L_critic = (Q_θ(s,a) - y)²

其中：
y = r + γ · Q_θ'(s', π_φ'(s'))  # TD目标
```

**含义**：预测值与目标值的差距

**直观理解**：
1. Critic 预测：这个状态-动作值多少
2. 计算目标：真实值 = 即时奖励 + 折扣后的未来值
3. 差距越小 → Critic 越准确

### 3.2 Loss曲线解读

#### 健康的训练曲线

```
初期 → 中期 → 后期

actor_loss:
┌────┐
│    │  高且波动（探索期）
│ \  │
│  \ │  开始下降（学习期）
│   \│
│    └─────────  稳定低值（收敛期）

critic_loss:
┌────┐
│    │  高（预测不准）
│    │
│ \  │  快速下降
│  \ │
│   └┼───────  缓慢下降并稳定
```

#### 异常情况诊断

| 现象 | 诊断 | 解决方案 |
|------|------|----------|
| Loss一直不下降 | 学习率太小/网络容量不足 | 增大学习率/增加网络层数 |
| Loss剧烈振荡 | 学习率太大/探索不足 | 降低学习率/增加噪声 |
| Actor下降但Critic不降 | 策略改善但评估不准 | 检查奖励函数 |
| Loss下降但reward不升 | 过拟合/局部最优 | 增加探索/调整奖励 |

### 3.3 关键结论

**⚠️ Loss ≠ 性能！**

- Loss 只反映网络拟合程度
- **Reward 才反映任务完成度**
- 判断训练效果应该优先看：
  1. `rollout/ep_rew_mean`（最重要）
  2. `rollout/success_rate`
  3. Loss趋势（辅助）

---

## 4. 学习率调度

### 4.1 为什么需要学习率衰减？

**问题**：长训练（如300k步）中，固定学习率会导致：
- **前期**：学习率太大 → 策略震荡，难收敛
- **后期**：学习率仍大 → 破坏已学到的策略，无法精细优化

**解决**：线性衰减学习率
```
初期(0-100k):  0.0001 → 快速探索
中期(100k-200k): 0.00005 → 稳定收敛
后期(200k-300k): 0.00001 → 精细优化
```

### 4.2 Stable-Baselines3实现方法

#### ❌ 错误方法

```python
# 错误：schedulers模块不存在！
from stable_baselines3.common.schedulers import LinearSchedule  # ❌

schedule = LinearSchedule(...)  # ❌
```

#### ✅ 正确方法

SB3的 `learning_rate` 参数支持 **callable 函数**：

```python
def lr_schedule(progress_remaining: float) -> float:
    """
    线性学习率调度

    Args:
        progress_remaining: 从1.0递减到0.0
            - 1.0 = 训练开始
            - 0.0 = 训练结束

    Returns:
        当前学习率
    """
    initial_lr = 0.0001
    final_lr = 0.00001
    return final_lr + (initial_lr - final_lr) * progress_remaining

model = DDPG(
    "MlpPolicy",
    env,
    learning_rate=lr_schedule,  # ✅ 传入callable
    ...
)
```

### 4.3 调度曲线示例

| Progress | Learning Rate | 说明 |
|----------|---------------|------|
| 1.0 (开始) | 0.000100 | 快速探索 |
| 0.75 | 0.000077 | |
| 0.50 (中期) | 0.000055 | 稳定收敛 |
| 0.25 | 0.000033 | |
| 0.0 (结束) | 0.000010 | 精细优化 |

### 4.4 调试技巧

**验证调度是否生效**：
```python
# 在TensorBoard中检查
# train/learning_rate 应该随时间下降
```

**调试代码**：
```python
# 打印实际学习率
def lr_schedule(progress_remaining: float) -> float:
    lr = final_lr + (initial_lr - final_lr) * progress_remaining
    if int((1.0 - progress_remaining) * total_timesteps) % 10000 == 0:
        print(f"Step {int((1.0-progress)*total_timesteps)}: lr={lr:.6f}")
    return lr
```

### 4.5 常见问题

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 学习率不衰减 | callable写错，返回常量 | 检查函数返回值 |
| 训练不稳定 | 衰减太快（如0.1×） | 减小衰减幅度（0.3×） |
| 后期性能下降 | 最终学习率还是太大 | 降低final_lr（如0.00001→0.000001） |

---

## 5. Actor Loss持续变负与Critic Loss波动分析

### 5.1 问题现象

训练过程中观察到：
- `ep_rew_mean`：持续增大（7000-8000）
- `success_rate`：持续增大
- `actor_loss`：从 +300 持续降到 -1300（越来越负）
- `critic_loss`：大波动，有增大迹象

### 5.2 Actor Loss 为什么会持续变负？

**公式回顾**：
```
actor_loss = -Q(s, π(s))
```

**趋势分析**：
```
训练初期：策略差 → Q值低（约-300） → actor_loss ≈ +300
训练后期：策略好 → Q值高（约+1300） → actor_loss ≈ -1300
```

Actor loss 变负 = Q值增大 = Critic认为Actor的动作越来越好。**这是DDPG的正常行为。**

### 5.3 如何判断是"正常变负"还是"Q值过估计"？

**关键：对比 Q值 与 实际折扣回报**

```
已知：
  ep_rew_mean = 7500（1000步episode，每步平均reward ≈ 7.5）
  γ = 0.99

计算折扣回报：
  R_discounted = 7.5 × Σ(0.99^t, t=0..999)
              = 7.5 × (1 - 0.99^1000) / (1 - 0.99)
              = 7.5 × ~100
              ≈ 750

批次平均Q值（均匀采样各时刻状态）：
  mean_Q ≈ 750 / 2 ≈ 375（粗略估计）
```

**判断标准**：

| 情况 | Q值 vs 折扣回报 | 判断 |
|------|----------------|------|
| Q ≈ 折扣回报 | 375 vs 375 | ✅ 正常 |
| Q ≈ 2-3× 折扣回报 | 1300 vs 375 | ⚠️ 轻度过估计（可接受） |
| Q >> 折扣回报 | 5000 vs 375 | ❌ 严重过估计（需干预） |

**当前情况**：Q ≈ 1300，折扣回报 ≈ 375-750。Q值偏高但与 ep_rew_mean=7500 的量级一致，**属于正常范围**。

### 5.4 Critic Loss 波动增大的原因

Critic loss = Bellman误差 `(Q(s,a) - (r + γQ(s',a'))))²`

波动增大的常见原因（按可能性排序）：

1. **课程学习导致reward结构变化**
   - 每次阶段切换，reward权重改变
   - Critic需要重新适应新的reward分布
   - 这是当前项目最可能的原因

2. **非平稳性（Non-stationarity）**
   - Actor策略在变 → target Q分布跟着变
   - Critic在追一个移动目标

3. **Replay buffer经验多样性增加**
   - 训练越久，经验越多样
   - 更难用一个函数精确拟合所有经验

4. **DDPG固有的Q值过估计倾向**
   - DDPG已知会overestimate Q值
   - TD3（Twin Delayed DDPG）专门解决此问题

### 5.5 什么时候需要担心？

**✅ 正常信号（不用担心）**：
- Reward持续增长
- 成功率持续增长
- Actor loss稳定变负（与reward增长同步）
- Critic loss有波动但量级可控

**❌ 危险信号（需要干预）**：
- Reward开始下降，但Q值继续增长 → 过估计泡沫
- Critic loss爆炸式增长（量级翻倍） → 训练不稳定
- 性能突然崩溃 → Q泡沫破裂

### 5.6 如果确实出现过估计的干预措施

| 措施 | 方法 | 适用场景 |
|------|------|----------|
| 降低critic学习率 | `critic_lr` 减半 | Critic学习过快 |
| 梯度裁剪 | `gradient_clip` 参数 | 防止梯度爆炸 |
| 换TD3算法 | SB3内置，API几乎相同 | 长期解决方案 |
| 减小batch_size | 降低单次更新影响 | 轻度过估计 |

### 5.7 核心结论

> **判断训练效果看 reward，不要只看 loss。** 只要 `ep_rew_mean` 和 `success_rate` 持续增长，Actor loss变负和Critic loss波动都是DDPG的正常训练特征。课程学习阶段Critic loss波动尤为常见。

---

## 📌 内容索引

| 主题 | 更新时间 | 相关文件 |
|------|---------|---------|
| VecNormalize警告解读 | 2026-04-11 | gym_env.py, DDPGTestManager.cpp |
| depth_dot放大1000倍 | 2026-04-11 | DDPGTestManager.cpp |
| DDPG训练日志解读 | 2026-04-11 | ddpg_node.py, TensorBoard |
| Actor/Critic Loss分析 | 2026-04-11 | ddpg_node.py, Stable-Baselines3 |
| 学习率调度（callable方式） | 2026-04-12 | ddpg_node.py, RL_TUTORIALS.md |
| Actor Loss变负与Q值分析 | 2026-04-19 | ddpg_node.py, TensorBoard |

---

**参考文档**：
- CLAUDE.md - 项目工作规范
- PROJECT_PROGRESS.md - 项目进度记录
- Stable-Baselines3文档：https://stable-baselines3.readthedocs.io/
