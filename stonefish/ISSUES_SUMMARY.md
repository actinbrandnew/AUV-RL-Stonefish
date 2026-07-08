# 待解决问题分析

## 问题1：浮力补偿逻辑缺失 🚨

### 问题描述
AUV在入水后应该有持续的浮力补偿（推进器持续工作），但当前DDPGTest实现中**没有应用浮力补偿**。

### AUV物理特性
```
AUV质量 = 138.507 kg
重力 = 138.507 × 9.81 = 1358.75 N
浮力 ≈ 1445.25 N
净上浮力 = 1445.25 - 1358.75 = 86.5 N
```

**结果**：AUV会自然上浮到水面，需要持续的下潜推力来抵消浮力。

### 当前实现问题

**文件**：`Tests/DDPGTest/DDPGTestManager.cpp` 第708-710行

```cpp
// 当前实现（错误）：
thHeaveStern->setSetpoint(-setpoint);  // action直接应用，无浮力补偿
thHeaveBow->setSetpoint(-setpoint);
```

**问题**：
- 当`action=0`时，推进器推力为0
- AUV会因为浮力自然上浮
- 智能体必须学习"持续施加正向推力才能保持深度"

### 正确的浮力补偿逻辑

**浮力补偿计算**：
```
浮力补偿 = 净上浮力 / 最大推力
        = 86.5N / 157.5N
        ≈ 0.549
```

**应该的实现**：
```cpp
// 正确实现：
double buoyancy_comp = 0.549;  // 浮力补偿
double compensated_action = buoyancy_comp + setpoint;  // 在补偿基础上加减

// 应用补偿后的动作
thHeaveStern->setSetpoint(-compensated_action);
thHeaveBow->setSetpoint(-compensated_action);
```

**含义**：
- `action=0` → 实际推力 = 0.549（抵消浮力，悬停）
- `action=+0.5` → 实际推力 = 1.049（下潜，抵消浮力+额外推力）
- `action=-0.5` → 实际推力 = 0.049（上浮，推力减弱）

### 为什么这很重要？

1. **符合真实AUV**：真实AUV的控制器也是基于浮力补偿
2. **简化学习任务**：智能体不需要学习"必须持续推力"，只需学习"在补偿基础上微调"
3. **Sim2Real**：真实部署时，浮力补偿是标准做法

### 测试方案

创建测试脚本验证：
1. AUV入水后，action=0时应保持当前深度（不上浮）
2. action=+0.5时应下潜
3. action=-0.5时应上浮

---

## 问题2：奖励权重过于单一 ⚖️

### 当前问题

**训练结果分析**：
```
reward_depth:     -2.984 (99.5%) ← 占绝对主导
reward_smooth:    -0.001 (0.0%)  ← 几乎无影响
reward_energy:    -0.010 (0.3%)  ← 影响太小
reward_attitude:  -0.002 (0.1%)  ← 用户要求删除
```

**影响**：
- 智能体几乎只优化深度误差
- 忽略动作平滑性和能量效率
- 可能出现剧烈的推进器抖动（虽然实际没出现）

### 当前权重配置

**文件**：`Tests/DDPGTest/DDPGTestManager.cpp`

```cpp
// 当前权重
const double w_depth = 1.0;
const double w_smooth = 0.1;     // 太小！
const double w_energy = 0.05;    // 太小！
const double w_attitude = 0.2;   // 用户要求删除
```

### 建议的新权重

**方案1：平衡权重（推荐）**
```cpp
const double w_depth = 1.0;      // 保持深度为主要目标
const double w_smooth = 0.5;      // 增大5倍，鼓励平滑
const double w_energy = 0.2;      // 增大4倍，鼓励节能
const double w_attitude = 0.0;    // 删除姿态项（用户要求）
```

**预期贡献度**：
```
reward_depth:    ~60-70%
reward_smooth:   ~20-25%
reward_energy:   ~10-15%
reward_attitude: 删除
```

**方案2：激进权重（如果需要更强的平滑性）**
```cpp
const double w_depth = 1.0;
const double w_smooth = 1.0;      // 与深度同等重要
const double w_energy = 0.5;
const double w_attitude = 0.0;
```

### 需要修改的位置

**文件**：`Tests/DDPGTest/DDPGTestManager.cpp`

1. **第363-366行**（权重定义）
2. **第385-395行**（奖励计算，删除attitude部分）

### 为什么删除姿态项？

1. **姿态已完美**：训练数据表明0.0%姿态惩罚
2. **深度控制任务**：不需要强调姿态（roll/pitch）
3. **简化奖励**：减少不必要的复杂性

---

## 实施计划

### 优先级1：修复浮力补偿 🔴

**文件**：`Tests/DDPGTest/DDPGTestManager.cpp`

**修改位置**：第708-710行

**修改前**：
```cpp
thHeaveStern->setSetpoint(-setpoint);
thHeaveBow->setSetpoint(-setpoint);
```

**修改后**：
```cpp
// 添加浮力补偿
double buoyancy_comp = 0.549;  // 从AUVConfig获取常量
double compensated_action = buoyancy_comp + setpoint;

thHeaveStern->setSetpoint(-compensated_action);
thHeaveBow->setSetpoint(-compensated_action);
```

**添加到AUVConfig.h**：
```cpp
// -------- 浮力补偿参数 --------
static constexpr double NET_BUOYANCY_FORCE = 86.5;           // 净上浮力 [N]
static constexpr double BUOYANCY_COMPENSATION =
    NET_BUOYANCY_FORCE / THRUSTER_MAX_THRUST;               // ≈ 0.549
```

### 优先级2：调整奖励权重 🟡

**文件**：`Tests/DDPGTest/DDPGTestManager.cpp`

**修改位置**：
1. 第363-366行（权重定义）
2. 第385-395行（奖励计算）

**修改内容**：
```cpp
// 修改权重
const double w_depth = 1.0;      // 保持不变
const double w_smooth = 0.5;      // 0.1 → 0.5
const double w_energy = 0.2;      // 0.05 → 0.2
const double w_attitude = 0.0;    // 0.2 → 0.0（删除）

// 删除姿态惩罚计算（第385-395行）
// 计算姿态惩罚（如果roll或pitch超过阈值）
// double roll = ...;
// double pitch = ...;
// double attitude_penalty = ...;
//
// if (abs(roll) > MAX_ROLL_PITCH_DEG || abs(pitch) > MAX_ROLL_PITCH_DEG)
//     reward_attitude = w_attitude * attitude_penalty;
// else
//     reward_attitude = 0.0;
```

**简化的奖励计算**：
```cpp
double reward_depth = w_depth * r_depth;
double reward_smooth = w_smooth * r_smoothness;
double reward_energy = w_energy * r_energy;
double reward_total = reward_depth + reward_smooth + reward_energy;
// 删除 reward_attitude
```

---

## 验证测试

修改后需要重新训练50000步，对比结果：

| 指标 | 修改前 | 修改后（预期） |
|------|--------|----------------|
| 平均深度误差 | 2.873m | < 1.0m |
| reward_depth贡献 | 99.5% | 60-70% |
| reward_smooth贡献 | 0.0% | 20-25% |
| reward_energy贡献 | 0.3% | 10-15% |
| 训练收敛速度 | 慢 | 更快 |

---

**创建时间**：2026-03-09
**状态**：待实施
