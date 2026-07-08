# AUV控制动作消息
# 用于从Python训练节点发送到C++仿真节点

float64[2] thrust              # 2维推进器控制 [stern, bow] [-1, 1]
bool training_complete         # 训练完成信号（Python → C++）

# 多AUV支持
uint8 auv_id                   # AUV标识符（0-255）