# AUV状态消息
# 用于从C++仿真节点发送到Python训练节点

# RL状态空间（7维）
# [0]   ω_y           y轴角速度       rad/s
# [1]   a_z           z轴线加速度     m/s²
# [2]   深度误差      (target - depth) m
# [3]   深度差分      (depth_dot)     m/s
# [4]   pitch         俯仰角          rad
# [5]   last_stern    上一时刻尾部推进器动作 [-1, 1]
# [6]   last_bow      上一时刻头部推进器动作 [-1, 1]
float64[7] state

# RL训练所需
float64 reward                 # 当前步骤的奖励
bool done                      # Episode是否结束

# 多AUV支持
uint8 auv_id                   # AUV标识符（0-255）
