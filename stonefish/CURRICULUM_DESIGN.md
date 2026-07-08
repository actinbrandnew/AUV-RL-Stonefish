# 课程学习动态权重设计方案

**设计日期**: 2026-04-18  
**设计目标**: 分阶段训练AUV深度控制，从基础深度控制到精细多目标优化

---

## 📊 设计概述

### 核心思想

通过**动态调整奖励权重**，让AUV逐步学习多个控制目标：

1. **Stage 1**: 专注深度控制（到达→保持→精度）
2. **Stage 2-3**: 引入姿态控制，在深度稳定基础上学习pitch
3. **Stage 4**: 加入能效优化（平滑度+功耗）

### 为什么分阶段？

从训练数据分析发现的问题：
- **直接训练多目标**：Agent学会用大pitch(8.37°)快速下潜，牺牲姿态
- **固定权重困境**：
  - pitch权重太小 → 忽略姿态
  - pitch权重太大 → 无法优先学习深度
  - 所有权重都大 → 学习信号混乱

**解决方案**：课程学习 — 先学会深度，再学姿态，最后优化能效

---

## 🎯 4阶段详细配置

### Stage 1: 深度控制基础 (Episode 0-50)

**训练目标**: 学会到达目标深度、保持深度、提高精度

| 参数 | 值 | 说明 |
|------|-----|------|
| **环境难度** |
| OU启用概率 | 0% | 平静水域，无扰动 |
| OU强度 | 0.0× | 无扰动 |
| **奖励权重** |
| DEPTH_ERROR_WEIGHT | 6.0 | ⬆️ 大权重，强制学习深度 |
| TARGET_DISTANCE_MAX | 10.0 | 高奖励峰值 |
| TARGET_DISTANCE_SIGMA | 0.4 | ⬆️ 宽松sigma，远距离也有信号 |
| DEPTH_STABILITY_WEIGHT | 5.0 | 保持高权重 |
| PITCH_WEIGHT | 0.0 | ❌ 完全关闭 |
| PITCH_STABILITY_WEIGHT | 0.0 | ❌ 完全关闭 |
| SMOOTHNESS_WEIGHT | 0.0 | ❌ 关闭 |
| ENERGY_WEIGHT | 0.0 | ❌ 关闭 |

**预期效果**:
- Agent只能通过深度控制获得reward
- 没有pitch干扰，可以大胆探索
- 成功标准: \|error\| < 0.5m (80%时间)

**设计原理**:
```
目标奖励 = 10 × exp(-error²/0.4²)
- error=0.5m → reward≈4.5
- error=1.0m → reward≈1.7
- error=2.0m → reward≈0.04

深度惩罚 = -6.0 × \|error\|
- error=0.5m → penalty=-3.0
- error=1.0m → penalty=-6.0

净效果(error=0.5m): 4.5 - 3.0 = +1.5 (正向奖励) ✓
```

---

### Stage 2: 姿态控制引入 (Episode 50-120)

**训练目标**: 在深度控制稳定基础上，开始学习姿态控制

| 参数 | 值 | 说明 |
|------|-----|------|
| **环境难度** |
| OU启用概率 | 30% | 轻微扰动 |
| OU强度 | 0.3× | 弱强度 |
| **奖励权重** |
| DEPTH_ERROR_WEIGHT | 5.0 | ⬇️ 略降，但仍是主要目标 |
| TARGET_DISTANCE_SIGMA | 0.3 | ⬇️ 收紧sigma |
| DEPTH_STABILITY_WEIGHT | 3.0 | ⬇️ 降低 |
| PITCH_WEIGHT | 0.5 | ✅ 引入pitch惩罚 |
| PITCH_STABILITY_WEIGHT | 0.2 | ✅ 引入pitch stability |
| PITCH_STABILITY_THRESHOLD | 5.0° | 5°内给予奖励 |
| SMOOTHNESS_WEIGHT | 0.0 | 仍关闭 |
| ENERGY_WEIGHT | 0.0 | 仍关闭 |

**预期效果**:
- 深度权重仍占主导(5.0)，不会遗忘
- 小pitch权重(0.5)让Agent开始关注姿态
- 弱OU扰动(30%)让Agent初步适应环境变化
- 成功标准: \|error\| < 0.5m AND \|pitch\| < 10°

**设计原理**:
```
深度惩罚: -5.0 × 0.5 = -2.5
Pitch惩罚: -0.5 × (8°/5°)² × 8² ≈ -1.0

深度仍是主要惩罚源，不会因为引入pitch而遗忘深度控制
```

---

### Stage 3: 姿态精细控制 (Episode 120-200)

**训练目标**: 强扰动下保持深度稳定+姿态稳定

| 参数 | 值 | 说明 |
|------|-----|------|
| **环境难度** |
| OU启用概率 | 60% | 大部分时间有扰动 |
| OU强度 | 0.7× | 中等强度 |
| **奖励权重** |
| DEPTH_ERROR_WEIGHT | 4.0 | ⬇️ 继续降低 |
| TARGET_DISTANCE_SIGMA | 0.25 | ⬇️ 进一步收紧 |
| DEPTH_STABILITY_WEIGHT | 2.0 | ⬇️ |
| PITCH_WEIGHT | 1.5 | ⬆️ 3倍增加 |
| PITCH_STABILITY_WEIGHT | 0.5 | ⬆️ 鼓励姿态稳定 |
| PITCH_STABILITY_THRESHOLD | 3.0° | ⬇️ 更严格 |
| SMOOTHNESS_WEIGHT | 0.1 | ✅ 轻度引入 |
| ENERGY_WEIGHT | 0.0 | 仍关闭 |

**预期效果**:
- 深度和pitch权重接近平衡(4.0 vs 1.5)
- 强OU扰动(60%)迫使Agent学习鲁棒控制
- 轻微平滑度(0.1)减少动作抖动
- 成功标准: \|error\| < 0.3m AND \|pitch\| < 5°

---

### Stage 4: 能效优化 (Episode 200+)

**训练目标**: 动作平滑 + 低功耗 + 高精度

| 参数 | 值 | 说明 |
|------|-----|------|
| **环境难度** |
| OU启用概率 | 50% | 适中扰动 |
| OU强度 | 1.0× | 满强度 |
| **奖励权重** |
| DEPTH_ERROR_WEIGHT | 3.0 | ⬇️ 达到标准水平 |
| TARGET_DISTANCE_SIGMA | 0.15 | ⬇️ 精细控制(0.1m精度) |
| DEPTH_STABILITY_WEIGHT | 1.0 | ⬇️ |
| PITCH_WEIGHT | 2.0 | ⬆️ 强制姿态稳定 |
| PITCH_STABILITY_WEIGHT | 0.3 | 略降 |
| PITCH_STABILITY_THRESHOLD | 2.0° | ⬇️ 2°内给奖励 |
| SMOOTHNESS_WEIGHT | 0.5 | ⬆️ 鼓励平滑动作 |
| ENERGY_WEIGHT | 0.1 | ✅ 引入能耗意识 |

**预期效果**:
- 所有目标平衡：深度(3.0) + pitch(2.0) + 平滑(0.5) + 能耗(0.1)
- Sigma=0.15要求0.1m精度控制
- Pitch阈值2°，达到精细控制
- 成功标准: \|error\| < 0.1m AND \|pitch\| < 3°

---

## 🔧 实现方案

### 数据结构设计

```cpp
struct CurriculumStageConfig
{
    // Episode边界
    size_t episode_end;
    
    // OU扰动配置
    double ou_enable_probability;
    double ou_sigma_multiplier;
    
    // 动态权重
    double depth_error_weight;
    double target_distance_max;
    double target_distance_sigma;
    double depth_stability_weight;
    double pitch_weight;
    double pitch_stability_weight;
    double pitch_stability_threshold;
    double smoothness_weight;
    double energy_weight;
};
```

### 关键函数

```cpp
// 1. 获取当前阶段配置
CurriculumStageConfig get_curriculum_config(size_t episode_count);

// 2. 在compute_reward()中使用动态权重
double DDPGEnvironment::compute_reward(...) {
    auto config = get_curriculum_config(episode_count_);
    // 使用config中的权重计算reward
}

// 3. 在StartEpisode()中应用OU配置
void DDPGTestManager::StartEpisode(double target_depth) {
    auto config = get_curriculum_config(GetEpisodeCount());
    // 应用config中的OU参数
}
```

---

## 📈 权重变化曲线

```
权重
 |
 | 深度权重 ████████████████
 | 
 | Pitch权重            ████████
 |
 | 平滑权重                    ████
 |
 +------------------------------------→ Episode
  0        50    120   200     ↑
  Stage1   Stage2 Stage3 Stage4
```

---

## 🎯 预期训练效果

### 各阶段成功标准

| 阶段 | 深度误差 | Pitch | 说明 |
|------|---------|-------|------|
| Stage 1 | < 0.5m (80%) | 不关心 | 深度基础 |
| Stage 2 | < 0.5m | < 10° | 引入姿态 |
| Stage 3 | < 0.3m | < 5° | 精细控制 |
| Stage 4 | < 0.1m | < 3° | 最终目标 |

### 与当前训练对比

| 指标 | 当前训练 | Stage 4目标 |
|------|---------|------------|
| 深度误差 | 0.69m | 0.1m |
| 平均Pitch | 8.37° | 3° |
| Pitch>10°占比 | 47.4% | <5% |

---

## ⚠️ 注意事项

### 1. 避免灾难性遗忘

**问题**: 阶段切换时，Agent可能遗忘之前学到的技能

**解决方案**:
- 权重渐进变化，不要突变
- 保持depth_error权重始终>=3.0（基础不丢）
- 每个阶段都包含完整的reward计算（只是权重不同）

### 2. Episode边界设置

**当前配置**:
- STAGE1_EPISODES = 20
- STAGE2_EPISODES = 60
- STAGE3_EPISODES = 80

**建议修改**:
- STAGE1_EPISODES = 50  ← 给足够时间学会深度
- STAGE2_EPISODES = 120 ← 给时间适应pitch
- STAGE3_EPISODES = 200 ← 强扰动下巩固

**总训练量估算**:
- 每episode约1000步
- 200 episodes = 200,000步
- 约30-40分钟训练时间

### 3. 监控指标

每个阶段结束时检查：
1. 深度误差是否达标
2. Pitch是否在控制范围内
3. Reward是否收敛
4. 是否有异常行为（如pitch震荡）

---

## 📋 实现检查清单

### C++端修改

- [ ] 添加`CurriculumStageConfig`结构体
- [ ] 实现`get_curriculum_config()`函数
- [ ] 修改`compute_reward()`使用动态权重
- [ ] 修改`StartEpisode()`应用动态OU配置
- [ ] 添加阶段切换日志输出

### Python端修改

- [ ] 更新`ddpg_node.py`中的`total_timesteps`（至少200,000）
- [ ] 确认训练时长足够（约40分钟）

### 测试验证

- [ ] Stage 1测试：验证深度控制学习
- [ ] Stage 2测试：验证pitch引入不影响深度
- [ ] Stage 3测试：验证强扰动下性能
- [ ] Stage 4测试：验证最终精度达标

---

## 🔄 备选方案

### 方案A: 更激进的权重变化

如果Stage 1收敛太快，可以：
- STAGE1_EPISODES = 30（缩短）
- 深度权重从6.0降到5.0

### 方案B: 更保守的权重变化

如果Stage 2遗忘深度控制：
- 延长STAGE2_EPISODES到150
- 保持depth_error_weight=5.0不变

### 方案C: 增加中间阶段

如果3阶段过渡不平滑：
- 在Stage 2和3之间增加Stage 2.5
- 权重取中间值

---

## 📚 参考文献

1. **课程学习经典论文**:
   - "Curriculum Learning" (Bengio et al., 2009)
   - "Teaching a Deep RL Agent" (Narvekar et al., 2020)

2. **RL多目标优化**:
   - "Multi-Objective Reinforcement Learning" (Roijers et al., 2013)
   - "Reward Shaping" (Ng et al., 1999)

3. **项目历史记录**:
   - `PROJECT_PROGRESS.md` 阶段17：课程学习框架实现
   - 训练数据分析：reward_log_20260418_180810_auv0.csv

---

**设计者**: Claude  
**审核**: 待用户批准  
**版本**: v1.0
