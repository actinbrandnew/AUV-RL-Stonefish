# AUV DDPG训练项目 - 代码架构与运行流程

## 📋 项目概述

这是一个基于**Stable-Baselines3 DDPG算法**的AUV（自主水下机器人）深度控制强化学习训练系统，使用**Stonefish物理仿真**作为环境。

**关键特点**：
- C++物理仿真 (Stonefish) + Python训练 (Stable-Baselines3)
- 共享内存通信 (高性能)
- Sim2Real设计原则 (只使用传感器数据)
- 自动Episode管理

---

## 🏗️ 代码架构

### 文件组织

```
stonefish/Tests/DDPGTest/          # C++仿真端
├── main.cpp                       # 📍 程序入口
├── DDPGTestApp.h/.cpp            # 应用程序框架（GUI显示）
├── DDPGTestManager.h/.cpp        # ⭐ 核心仿真管理器
└── DDPGTestManager.h (内部类)
    └── DDPGEnvironment          # RL环境逻辑（奖励、状态、episode）

ros2_ws/src/auv_training/         # Python训练端
├── auv_training/
│   ├── ddpg_node.py             # 📍 Python训练节点入口
│   └── gym_env.py               # Gymnasium环境封装
└── start_training_gnome.sh      # 启动脚本

通信: 共享内存 (/dev/shm/auv_state_shm, /dev/shm/auv_action_shm)
```

---

## 🔄 完整运行流程

### 阶段1：启动C++仿真

```
📍 入口点: stonefish/Tests/DDPGTest/main.cpp
    ↓
main() [Line 31-63]
    ├─ 配置渲染设置 (降低质量以节省GPU)
    ├─ 创建 DDPGTestManager(100.0)  # 100Hz物理步长
    ├─ 创建 DDPGTestApp
    └─ app.Run()  ────────────────→ 启动主循环
        ↓
    DDPGTestApp::DoHUD()  # 每帧调用，显示GUI
```

### 阶段2：构建仿真场景

```
DDPGTestManager 构造函数
    ↓
InitSharedMemory()  # 创建共享内存
    ├─ shm_open("/auv_state_shm", O_CREAT | O_RDWR)
    ├─ shm_open("/auv_action_shm", O_CREAT | O_RDWR)
    └─ mmap() 映射到进程地址空间
    ↓
InitRewardLog()  # 创建CSV日志文件
    ├─ reward_log_YYYYMMDD_HHMMSS.csv
    └─ 写入表头
    ↓
BuildScenario() [Line 398-536]
    ├─ 创建海洋环境 (Ocean)
    ├─ 创建GIRONA500 AUV机器人
    │   ├─ 添加5个推进器 (Thruster)
    │   ├─ 添加IMU传感器 (9维数据)
    │   └─ 添加压力传感器 (深度)
    ├─ 创建DDPGEnvironment实例
    ├─ AddRobot(auv, transform)  # 添加到物理世界
    └─ StartEpisode(5.0)         # 启动第一个episode
        ↓
    DDPGEnvironment::reset(target=5.0, depth=4.0)
        ├─ 设置目标深度 5.0m
        ├─ 设置初始深度 4.0m
        └─ 初始化状态变量
```

### 阶段3：启动Python训练

```bash
./start_training_gnome.sh
    ├─ [终端1] ./DDPGTest           # C++仿真已运行
    ├─ [终端2] bridge_node          # ROS2桥接（可选）
    └─ [终端3] ddpg_node.py         # 📍 Python训练入口
        ↓
```

```
📍 Python入口: ros2_ws/src/auv_training/auv_training/ddpg_node.py
    ↓
main() [Line 255-265]
    ├─ 初始化 ROS2 节点
    ├─ 创建 DDPGTrainingNode
    ├─ node.setup_environment()    # 创建Gym环境
    │   └─ make_env(node)
    │       └─ AUVGymEnv(node)     # gym_env.py
    │           ├─ 订阅 /auv_state topic (ROS2)
    │           └─ 发布 /auv_action topic (ROS2)
    ├─ node.create_model()         # 创建DDPG模型
    │   └─ DDPG("MlpPolicy", env, learning_rate=0.0005, ...)
    └─ node.train()                # 开始训练
        ↓
    model.learn(total_timesteps=50000, callback=[...])
        ↓
    [内部训练循环]
        ├─ env.reset()             # 重置环境
        │   └─ 返回初始观察 state
        ├─ model.predict(state)    # 策略网络推理
        │   └─ 输出动作 action
        └─ env.step(action)        # 执行动作
            ↓
            [详见阶段5]
```

### 阶段4：C++主仿真循环 (每一步)

```
DDPGTestApp::Run()  [继承自GraphicalSimulationApp]
    ↓
    每帧调用 LoopInternal()
        ↓
        SimulationManager->StepSimulation()  # Stonefish框架
            ↓
            [物理引擎步进] 100Hz
                ├─ 更新刚体位置 (Bullet Physics)
                ├─ 计算浮力、阻力
                ├─ 更新传感器数据
                └─ 更新推进器推力
            ↓
            SimulationStepCompleted(timeStep)  ⭐ 每步调用
                ↓ [详细流程见下一节]
```

### 阶段5：单步RL交互 (SimulationStepCompleted)

```
⭐ 核心函数: DDPGTestManager::SimulationStepCompleted() [Line 549-697]

每一物理步 (100Hz) 执行：
    ↓
[1] 获取传感器数据 (遵循Sim2Real)
    ├─ getIMUData()       → [roll,pitch,yaw,ω_x,ω_y,ω_z,a_x,a_y,a_z]
    └─ GetCurrentDepth()  → 当前深度
    ↓
[2] 从共享内存读取Python动作
    ├─ ReadActionFromSharedMemory(action)
    │   └─ 读取 /dev/shm/auv_action_shm
    │       └─ 如果有新动作: 更新 last_action_
    └─ 如果没有新动作: 使用 last_action_ (保持控制)
    ↓
[3] 应用动作到推进器
    ├─ SetThrusterAction(action)  [Line 747-795]
    │   ├─ 读取 action[0] ∈ [-1, 1]
    │   ├─ 添加浮力补偿: compensated = action[0] + 0.0
    │   └─ 设置推进器推力
    │       ├─ HeaveStern (尾部垂直推进器)
    │       └─ HeaveBow (头部垂直推进器)
    ↓
[4] 执行RL环境步骤
    ├─ rl_env_->step(action, imu_data, current_depth)  [Line 121-180]
    │   ├─ extract_state_from_imu()  → 9维状态
    │   │   ├─ state[0-2]: ω_x, ω_y, ω_z        (角速度)
    │   │   ├─ state[3-5]: a_x, a_y, a_z        (线加速度)
    │   │   ├─ state[6]:   depth_error          (目标-当前)
    │   │   ├─ state[7]:   depth_dot            (深度差分)
    │   │   └─ state[8]:   last_action          (动作记忆)
    │   ├─ compute_reward(depth_error, action, imu_data)  [Line 191-244]
    │   │   ├─ r_depth = -weight × error²       (平方惩罚)
    │   │   ├─ r_milestone = +10/+5/+2/+0.5     (阶段性奖励)
    │   │   ├─ r_smooth = -weight × |action_diff|
    │   │   └─ r_energy = -weight × action²
    │   ├─ check_termination(imu_data)          [Line 246-279]
    │   │   ├─ 宽限期检查 (前10步不终止)
    │   │   ├─ 深度边界 (0.9~10.9m)
    │   │   └─ 姿态检查 (roll/pitch < 30°)
    │   └─ 返回 (state, reward, done, info)
    ↓
[5] 记录数据到CSV日志 (每次step)
    ├─ reward_log_file << timestamp, step, depth, error, action, ...
    │   ├─ reward_depth
    │   ├─ reward_smooth
    │   ├─ reward_energy
    │   ├─ reward_attitude
    │   ├─ reward_milestone
    │   └─ reward_total
    └─ 每1000步刷新一次文件缓冲
    ↓
[6] 发布状态到共享内存 (降采样: 100Hz → 20Hz)
    ├─ if (frame_count % 5 == 0):  # 每5帧发布一次
    └─ PublishToSharedMemory(state, reward, done, episode_step)
        └─ 写入 /dev/shm/auv_state_shm
            ├─ state[9]      # 9维状态向量
            ├─ reward        # 奖励值
            ├─ done          # episode结束标志
            └─ episode_step  # 当前步数
    ↓
[7] Episode管理
    if (done):
        ├─ 打印episode统计信息
        ├─ rl_env_->reset_episode()
        └─ StartEpisode(5.0)  # 自动启动新episode
            ├─ 重置AUV物理状态 (随机深度1~10m)
            │   └─ ResetAUVPhysics()  [Line 901-937]
            │       └─ robot->Respawn(this, new_transform)
            └─ rl_env_->reset(target=5.0, depth=random_depth)
```

### 阶段6：Python端接收状态并执行下一步

```
AUVGymEnv::step(action)  [gym_env.py Line 134-192]
    ↓
[1] 发布动作到ROS2 (当前版本仍使用ROS2，可改为共享内存)
    ├─ msg = AUVAction()
    ├─ msg.vertical_thrust = action[0]
    └─ action_pub.publish(msg)  # 发布到 /auv_action topic
    ↓
[2] 等待新状态 (超时1秒)
    ├─ 监听 episode_step 递增
    └─ 等待 state_callback 被调用
    ↓
[3] state_callback(msg: AUVState)  [ROS2订阅回调]
    ├─ self.current_state = msg.state[9]      # 9维状态
    ├─ self.current_reward = msg.reward
    ├─ self.current_done = msg.done
    └─ self.episode_step += 1
    ↓
[4] 返回 (state, reward, done, truncated, info)
    ↓
    [回到 Stable-Baselines3 训练循环]
    ├─ 存储经验到回放缓冲区 (Replay Buffer)
    ├─ 每1步更新一次网络 (train_freq=1)
    │   ├─ 从缓冲区采样 batch_size=256 个经验
    │   ├─ 计算 critic 损失并更新
    │   └─ 计算 actor 损失并更新
    ├─ 每10000步保存checkpoint
    └─ TensorBoard记录训练指标
```

---

## 🔀 数据流图

```
┌─────────────────────────────────────────────────────────────┐
│                      Python训练端                           │
│  Stable-Baselines3 DDPG                                     │
│  ├─ Policy Network (Actor):   state → action               │
│  ├─ Q-Network (Critic):     state, action → Q-value        │
│  └─ Replay Buffer:          存储(s,a,r,s',done)经验         │
└─────────────────────────────────────────────────────────────┘
         │                              ▲
         │ action[0] ∈ [-1,1]            │ state[9]
         │ (20Hz)                        │ (20Hz)
         ↓                              │
┌─────────────────────────────────────────────────────────────┐
│                    共享内存通信层                            │
│  /dev/shm/auv_action_shm  ←─ Python写入, C++读取            │
│  /dev/shm/auv_state_shm   ←─ C++写入, Python读取            │
└─────────────────────────────────────────────────────────────┘
         ▲                              │
         │ action                        │ state, reward, done
         │ (100Hz)                       │ (100Hz → 20Hz降采样)
         │                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      C++仿真端                              │
│  Stonefish Physics Engine (100Hz)                          │
│  ├─ Bullet Physics: 碰撞检测、刚体动力学                    │
│  ├─ 水动力学模型: 浮力、阻力、附加质量                      │
│  └─ 传感器仿真: IMU、压力传感器                              │
│                                                             │
│  DDPGTestManager::SimulationStepCompleted()                 │
│  ├─ 读取 action → 设置推进器推力                             │
│  ├─ 物理步进 → 更新AUV位置、姿态                             │
│  ├─ 读取传感器 → 计算9维state                               │
│  ├─ compute_reward() → 计算奖励                             │
│  ├─ check_termination() → 检查episode结束                   │
│  └─ 写入 state, reward, done 到共享内存                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔑 关键函数调用关系

### 初始化流程

```
main()
└─ DDPGTestManager(100.0)  # 构造函数
   ├─ InitSharedMemory()         # 创建共享内存
   ├─ InitRewardLog()            # 创建CSV日志
   └─ BuildScenario()            # 构建仿真场景
      ├─ Ocean* ocean = new Ocean(...)
      ├─ FeatherstoneRobot* auv = new FeatherstoneRobot(...)
      │   └─ 添加传感器、推进器
      ├─ AddRobot(auv, transform)
      └─ StartEpisode(5.0)
         └─ DDPGEnvironment::reset(5.0, 4.0)
```

### 单步仿真循环 (100Hz)

```
SimulationStepCompleted(timeStep)
├─ getIMUData()              # 从IMU传感器读取
├─ GetCurrentDepth()         # 从Robot位置读取
├─ ReadActionFromSharedMemory(action)  # 读取Python动作
├─ SetThrusterAction(action) # 应用到推进器
├─ rl_env_->step(action, imu_data, depth)
│  ├─ extract_state_from_imu()     # 提取9维状态
│  ├─ compute_reward()             # 计算奖励
│  │  ├─ 深度误差平方惩罚
│  │  ├─ 阶段性里程碑奖励
│  │  ├─ 动作平滑度惩罚
│  │  └─ 能量消耗惩罚
│  └─ check_termination()          # 检查episode结束
├─ 记录CSV日志
└─ PublishToSharedMemory(state, reward, done)  # 发布给Python
```

### Python训练循环

```
ddpg_node.py: main()
└─ DDPGTrainingNode.train()
   └─ model.learn()
      └─ [内部循环]
         ├─ env.reset()
         │  └─ AUVGymEnv.reset()
         │     └─ 等待接收初始state
         ├─ model.predict(state)
         │  └─ Actor网络: state → action
         └─ env.step(action)
            └─ AUVGymEnv.step(action)
               ├─ 发布action到共享内存
               ├─ 等待新state (监听episode_step递增)
               └─ 返回 (state, reward, done, truncated, info)
```

---

## 📊 关键数据结构

### 状态空间 (9维)

```cpp
// DDPGTestManager.h Line 148-155
static constexpr size_t STATE_DIM = 9;
// [0-2] 角速度 [ω_x, ω_y, ω_z]          从IMU获取
// [3-5] 线加速度 [a_x, a_y, a_z]         从IMU获取
// [6]   深度误差 (target - current)      计算得到
// [7]   深度差分 (depth_dot)             计算得到
// [8]   前一个动作                       记忆变量
```

### 动作空间 (1维)

```cpp
// DDPGTestManager.h Line 158-159
static constexpr size_t ACTION_DIM = 1;
// action[0] ∈ [-1, 1]
//   -1.0 → 最大向上推力 (-157.5N)
//    0.0 → 悬停
//   +1.0 → 最大向下推力 (+157.5N)
```

### 奖励函数

```cpp
// DDPGTestManager.cpp Line 191-244
reward = r_depth          // 深度误差平方惩罚: -weight × error²
       + r_milestone      // 阶段性奖励: +10/+5/+2/+0.5
       + r_smooth         // 平滑度惩罚: -weight × |action_diff|
       + r_energy         // 能量惩罚: -weight × action²
       + r_attitude;      // 姿态惩罚: 0.0 (已删除)
```

### 共享内存结构

```cpp
// DDPGTestManager.h Line 64-77
struct SharedAUVState {
    double state[9];      // 9维状态空间
    double reward;        // 奖励值
    bool done;            // Episode结束标志
    int32_t episode_step; // 当前步数
};

struct SharedAUVAction {
    double vertical_thrust;  // 垂直推力 [-1, 1]
    bool ready;             // 新动作可用标志
    bool applied;           // 动作已被应用
};
```

---

## ⏱️ 时序图

```
时间轴 (每秒100个仿真步，每5步发布一次状态)

C++ @ 0ms:  读取action_0, 设置推进器, 物理步进
C++ @ 0ms:  计算state_0, reward_0, 发布到共享内存
Python @ 0ms:  收到state_0, 计算action_1, 发布到共享内存

C++ @ 10ms: 读取action_1, 设置推进器, 物理步进
C++ @ 10ms: 计算state_1, reward_1, [不发布，降采样中]
C++ @ 20ms: 读取action_1, 设置推进器, 物理步进
C++ @ 20ms: 计算state_2, reward_2, [不发布，降采样中]
C++ @ 30ms: 读取action_1, 设置推进器, 物理步进
C++ @ 30ms: 计算state_3, reward_3, [不发布，降采样中]
C++ @ 40ms: 读取action_1, 设置推进器, 物理步进
C++ @ 40ms: 计算state_4, reward_4, 发布到共享内存 (降采样50Hz)
Python @ 40ms: 收到state_4, 计算action_2, 发布到共享内存
...

实际降采样比例: 100Hz → 20Hz (每5步发布1次)
```

---

## 🚀 启动顺序

1. **终端1** (C++仿真)
   ```bash
   cd ~/ws/stonefish_ws/stonefish/build/Tests/
   ./DDPGTest
   ```
   - 创建共享内存
   - 初始化仿真场景
   - 启动物理循环 (100Hz)

2. **终端2** (ROS2 Bridge，可选)
   ```bash
   source ~/ros2_ws/install/setup.bash
   ~/ros2_ws/install/auv_bridge/lib/auv_bridge/bridge_node
   ```
   - 桥接共享内存 ↔ ROS2 topics

3. **终端3** (Python训练)
   ```bash
   source ~/ros2_ws/install/setup.bash
   cd ~/ros2_ws/src/auv_training
   ~/miniconda3/bin/conda run -n uuv python auv_training/ddpg_node.py
   ```
   - 连接到共享内存
   - 创建DDPG模型
   - 开始训练循环 (20Hz)

---

## 📁 日志文件

### CSV日志 (C++生成)
```
~/ws/stonefish_ws/stonefish/build/Tests/reward_log_YYYYMMDD_HHMMSS.csv
列: timestamp, episode_step, depth, depth_error, action,
    reward_depth, reward_smooth, reward_energy,
    reward_attitude, reward_milestone, reward_total
```

### TensorBoard日志 (Python生成)
```
~/ros2_ws/src/auv_training/tensorboard/ddpg_logs/DDPG_1/
查看: tensorboard --logdir ~/ros2_ws/src/auv_training/tensorboard/ddpg_logs
```

### Checkpoint模型
```
~/ros2_ws/src/auv_training/models/ddpg_checkpoint/ddpg_model_10000_steps.zip
```

---

## 🔧 关键配置参数

### C++端 (DDPGTestManager.h)
```cpp
// 物理参数
THRUSTER_MAX_THRUST = 157.5 N    // 最大推力
BUOYANCY_COMPENSATION = 0.0     // 浮力补偿

// Episode参数
MAX_EPISODE_STEPS = 10000       // 最大步数
DEPTH_TOLERANCE = 0.1 m         // 目标容差
TERMINATION_GRACE_PERIOD = 10   // 宽限期步数

// 奖励权重
REWARD_DEPTH_ERROR_WEIGHT = 1.0
REWARD_SMOOTHNESS_WEIGHT = 1.0
REWARD_ENERGY_WEIGHT = 0.1
```

### Python端 (ddpg_node.py)
```python
# 训练参数
total_timesteps = 50000
learning_rate = 0.0005         # v2.0增大5倍
batch_size = 256
buffer_size = 500000
gamma = 0.99
tau = 0.001

# 探索噪声
noise_std = 0.1  # OU噪声标准差
noise_dt = 0.05  # OU噪声时间步长
```

---

## 🎯 从代码修改到生效的路径

### 修改学习率
```
ros2_ws/src/auv_training/auv_training/ddpg_node.py (Line 30)
    learning_rate = 0.0005
        ↓
重启Python训练节点即可生效
```

### 修改浮力补偿
```
stonefish/Tests/DDPGTest/DDPGTestManager.h (Line 94)
    BUOYANCY_COMPENSATION = 0.0
        ↓
重新编译DDPGTest
make DDPGTest
        ↓
重启C++仿真节点
```

### 修改奖励函数
```
stonefish/Tests/DDPGTest/DDPGTestManager.cpp (Line 191-244)
    compute_reward()
        ↓
重新编译DDPGTest
        ↓
重启C++仿真节点
```

---

## 🐛 常见问题排查

### 问题1: Python找不到auv_msgs
**原因**: 未source ROS2环境
**解决**: 在启动脚本中添加 `source ~/ros2_ws/install/setup.bash`

### 问题2: AUV位置重置不生效
**原因**: 直接修改link transform会被物理引擎覆盖
**解决**: 使用 `robot->Respawn()` 方法重置位置

### 问题3: raw_action一直为0
**原因**: 可能是共享内存通信失败，或Python未正确接收state
**解决**: 检查共享内存权限，确认Python端能看到episode_step递增

---

希望这份文档能帮助你快速理解项目架构！🚀
