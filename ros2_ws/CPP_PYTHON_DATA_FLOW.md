# C++ 与 Python 数据交互详解

## 架构概览

```
┌─────────────────────────────────────────────────────────────────────┐
│                      DDPG 训练系统架构                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────────┐         ┌──────────────────┐                │
│  │   C++ 仿真节点    │         │  Python 训练节点 │                │
│  │  (DDPGTest)      │◄────────┤  (ddpg_node.py)  │                │
│  │                  │  ROS2   │                  │                │
│  │  - Stonefish物理 │  桥接   │  - Stable-Baselines3                │
│  │  - 传感器仿真     │         │  - DDPG算法        │                │
│  │  - Reward计算    │         │  - 神经网络更新    │                │
│  └──────────────────┘         └──────────────────┘                │
│                                                                     │
│  ┌──────────────────────────────────────────────────────┐          │
│  │            共享内存 (POSIX Shared Memory)            │          │
│  ├──────────────────────────────────────────────────────┤          │
│  │  /auv_state_shm  →  C++ → Python (状态数据)         │          │
│  │  /auv_action_shm  →  Python → C++ (动作数据)        │          │
│  └──────────────────────────────────────────────────────┘          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## 数据流详解

### 1. 物理频率 vs 控制频率

```
┌─────────────────────────────────────────────────────────────────────┐
│                          时间轴                                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  物理步 (100Hz):  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│  控制步 (20Hz):   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│                                                                     │
│  Frame:        0    1    2    3    4    5    6    7    8    9     │
│  物理步:       ●    ●    ●    ●    ●    ●    ●    ●    ●    ●     │
│  控制步:       ●         │         │         │         │          │
│               StatePub  │         │         │         │          │
│                        StatePub  │         │         │          │
│                                 ActionApp  StatePub  │          │
│                                            │         │          │
│                                            ActionApp StatePub    │
│                                                      │          │
│                                                      ActionApp  │
│                                                                     │
│  每5个物理步 = 1个控制步 (100Hz / 5 = 20Hz)                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 2. 单步交互时序图

```
┌─────────────────────────────────────────────────────────────────────┐
│                         单步交互时序                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  C++ (DDPGTest)              时间           Python (ddpg_node)     │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 1. 物理仿真步 (每10ms一次)                                   │  │
│  │    SimulationStepCompleted() 被调用                           │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 2. 读取传感器数据                                             │  │
│  │    - IMU: 角速度 + 加速度 + 姿态                              │  │
│  │    - Pressure: 深度                                           │  │
│  │    imu_data = getIMUData()                                    │  │
│  │    current_depth = GetCurrentDepth()                          │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 3. 从共享内存读取动作                                         │  │
│  │    ReadActionFromSharedMemory(action)                         │  │
│  │    如果有新动作 → 更新 last_action_                           │  │
│  │    否则使用上次的动作                                         │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 4. 应用动作到推进器                                           │  │
│  │    SetThrusterAction(action)                                  │  │
│  │    - 浮力补偿计算                                             │  │
│  │    - thHeaveStern->setSetpoint(-setpoint)                     │  │
│  │    - thHeaveBow->setSetpoint(-setpoint)                       │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 5. 执行RL环境步                                               │  │
│  │    auto [state, reward, done, info] =                         │  │
│  │        rl_env_->step(action, imu_data, current_depth)         │  │
│  │                                                              │  │
│  │    这里计算reward:                                            │  │
│  │    - depth_error = target_depth - current_depth               │  │
│  │    - reward_depth = 分段线性惩罚                               │  │
│  │    - reward_smooth = -|action - last_action|                  │  │
│  │    - reward_energy = -action²                                 │  │
│  │    - reward_attitude = 姿态惩罚                                │  │
│  │    - reward_total = sum(所有组件)                             │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 6. 写入状态到共享内存 (每5步一次，即20Hz)                     │  │
│  │    if (state_publish_frame_count_ >= 5) {                     │  │
│  │        PublishToSharedMemory(state, reward, done, episode_step)│
│  │    }                                                          │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       │ ──────────────────── 共享内存 ─────────────────────────   │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 7. Python gym_env.step() 等待新状态                           │  │
│  │    while (self.episode_step <= current_step_before_action):  │  │
│  │        time.sleep(0.01)  # 阻塞等待                           │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 8. 返回状态给Stable-Baselines3                                │  │
│  │    return state, reward, done, truncated, info               │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 9. DDPG算法计算新动作                                         │  │
│  │    action, _states = model.predict(state, deterministic=True)│  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 10. 发布动作到ROS2                                           │  │
│  │     msg = AUVAction()                                         │  │
│  │     msg.vertical_thrust = float(action[0])                   │  │
│  │     self.action_pub.publish(msg)                             │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ 11. Bridge节点接收并转发到共享内存                           │  │
│  │     shared_action_->vertical_thrust = msg->vertical_thrust   │  │
│  │     shared_action_->ready = true                             │  │
│  └──────────────────────────────────────────────────────────────┘  │
│       │                                                            │
│       │ ──────────────────── 共享内存 ─────────────────────────   │
│       │                                                            │
│       ▼                                                            │
│  回到步骤3 (循环继续...)                                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## 3. 共享内存结构

### /auv_state_shm (C++ → Python)

```cpp
struct SharedAUVState {
    double state[9];         // 9维状态空间
    double reward;           // 奖励值
    bool done;               // Episode结束标志
    int32_t episode_step;    // 当前步数
    bool training_complete;  // 训练完成信号 (未使用，保留在state结构中)
};
```

**state[9] 详细内容**:
- `state[0-2]`: 角速度 [ω_x, ω_y, ω_z] (rad/s)
- `state[3-5]`: 线加速度 [a_x, a_y, a_z] (m/s²)
- `state[6]`: 深度误差 (target_depth - current_depth) (m)
- `state[7]`: 深度变化率 (depth_dot) (m/s)
- `state[8]`: 上次动作 (last_action) [-1, 1]

### /auv_action_shm (Python → C++)

```cpp
struct SharedAUVAction {
    double vertical_thrust;  // 垂直推力 [-1, 1]
    bool ready;              // 新动作可用标志
    bool applied;            // 动作已被应用
    bool training_complete;  // 🆕 训练完成信号
};
```

## 4. 关键时序说明

### 为什么不是"每5帧执行一次"？

实际上 **C++每帧都执行**，但：
- **状态发布**: 每5帧发布一次 (20Hz)
- **动作应用**: 每帧都应用，但如果没新动作就用上次的
- **Python step**: 等待C++发布新状态后立即返回

### Python 的 "等待" 机制

```python
def step(self, action):
    # 发布动作
    msg = AUVAction()
    msg.vertical_thrust = float(action[0])
    self.action_pub.publish(msg)

    # 记录当前步数
    current_step_before_action = self.episode_step

    # 阻塞等待C++推进步数
    while (self.episode_step <= current_step_before_action):
        time.sleep(0.01)

    # 从共享内存读取新状态
    # ...

    return state, reward, done, truncated, info
```

### C++ 的 "降采样" 机制

```cpp
void DDPGTestManager::SimulationStepCompleted(sf::Scalar timeStep)
{
    // ... 每帧都执行 ...

    // 执行RL环境步 (每帧都计算reward)
    auto [state, reward, done, info] = rl_env_->step(action, imu_data, current_depth);

    // 但只在每5帧发布状态
    ++state_publish_frame_count_;
    if (state_publish_frame_count_ >= STATE_DOWNSAMPLE_FACTOR) {
        PublishToSharedMemory(state, reward, done, episode_step);
        state_publish_frame_count_ = 0;
    }
}
```

## 5. Reward 计算流程

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Reward 计算流程                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  C++端 (DDPGEnvironment::step)                                     │
│                                                                     │
│  1. 深度误差奖励                                                   │
│     error = target_depth - current_depth                           │
│     if (|error| < 1.0):                                            │
│         reward_depth = -2.0 * |error|  // 加倍权重                 │
│     else:                                                          │
│         reward_depth = -1.0 * |error|                             │
│                                                                     │
│  2. 动作平滑性奖励                                                 │
│     reward_smooth = -|action - last_action| * 0.5                  │
│                                                                     │
│  3. 能量消耗奖励                                                   │
│     reward_energy = -action² * 0.3                                 │
│                                                                     │
│  4. 姿态惩罚奖励                                                   │
│     if (|roll| > 20° or |pitch| > 20°):                            │
│         reward_attitude = -10.0                                    │
│     else:                                                          │
│         reward_attitude = 0.0                                      │
│                                                                     │
│  5. 终端奖励                                                       │
│     if (成功: |error|<0.1m 持续250步):                             │
│         reward_total += +800.0                                     │
│     elif (失败: |roll|>30° or |pitch|>30°):                       │
│         reward_total += -1600.0                                    │
│     elif (越界: depth<0.5m or depth>15m):                          │
│         reward_total += -200.0                                     │
│                                                                     │
│  6. 总奖励                                                         │
│     reward_total = reward_depth + reward_smooth +                  │
│                    reward_energy + reward_attitude + 终端奖励      │
│                                                                     │
│  7. 写入CSV日志                                                    │
│     timestamp, episode_step, depth, depth_error, action,           │
│     reward_depth, reward_smooth, reward_energy,                    │
│     reward_attitude, reward_convergence, reward_total              │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## 6. 训练完成信号流程

```
┌─────────────────────────────────────────────────────────────────────┐
│                    训练完成信号流程                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Python端                                                          │
│  ───────────────────────────────────────────────────────────────   │
│  ddpg_node.py::save_model()                                        │
│    │                                                               │
│    ├─→ self.model.save(final_model_path)                          │
│    │                                                               │
│    └─→ env.send_training_complete()                                │
│            │                                                       │
│            ├─→ msg = AUVAction()                                   │
│            ├─→ msg.vertical_thrust = 0.0                           │
│            ├─→ msg.training_complete = True  ⬅️ 设置标志           │
│            └─→ self.action_pub.publish(msg)  ROS2发布              │
│                     │                                              │
│                     ▼                                              │
│  ───────────────────────────────────────────────────────────────   │
│  Bridge节点 (bridge_node.cpp)                                      │
│  ───────────────────────────────────────────────────────────────   │
│  ActionCallback(msg)                                               │
│    │                                                               │
│    ├─→ if (msg->training_complete):                               │
│    │       shared_action_->training_complete = True  ⬅️ 写入共享内存 │
│    │                                                               │
│  ───────────────────────────────────────────────────────────────   │
│  共享内存 (/auv_action_shm)                                        │
│  ───────────────────────────────────────────────────────────────   │
│  shared_action_->training_complete = true                          │
│                     │                                              │
│                     ▼                                              │
│  ───────────────────────────────────────────────────────────────   │
│  C++端 (DDPGTest)                                                   │
│  ───────────────────────────────────────────────────────────────   │
│  SimulationStepCompleted()                                         │
│    │                                                               │
│    └─→ ReadActionFromSharedMemory(action)                         │
│            │                                                       │
│            ├─→ if (shared_action_->training_complete): ⬅️ 读取共享内存│
│            │       关闭CSV日志                                     │
│            │       StopSimulation() ⬅️ 停止仿真                    │
│            │       return false                                    │
│                                                                     │
│  ✓ 仿真结束，窗口关闭                                              │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## 7. 总结

### 关键数据流

1. **每10ms (100Hz)**: C++执行一步物理仿真
2. **每50ms (20Hz)**: C++发布状态到共享内存
3. **立即**: Python等待并读取新状态
4. **立即**: Python计算并发布新动作
5. **下一帧**: C++应用新动作

### 共享内存 vs ROS2

- **共享内存**: 高效IPC，用于实时数据传输
- **ROS2**: 标准化接口，用于桥接不同语言节点

### Python不控制物理

- C++独立运行物理引擎
- Python只提供决策（动作）
- Python训练完成后，C++自动停止
