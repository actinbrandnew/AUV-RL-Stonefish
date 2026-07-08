"""
ROS2 Gym环境封装
用于将ROS2消息封装为Gymnasium环境
"""

import gymnasium as gym
import numpy as np
import threading
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from auv_msgs.msg import AUVState, AUVAction
from auv_msgs.srv import EpisodeControl


class AUVGymEnv(gym.Env):
    """
    AUV深度控制的Gymnasium环境
    通过ROS2消息与仿真节点通信
    """

    def __init__(self, node: Node = None, max_episode_steps: int = 1000, auv_id: int = 0):
        super().__init__()

        self.max_episode_steps = max_episode_steps
        self.auv_id = auv_id  # 🆕 AUV标识符（多AUV支持）

        # 🆕 延迟节点创建：不立即创建ROS2 node（避免pickle失败）
        # 只记录是否需要拥有node，实际创建留到reset()中
        self.owned_node = (node is None)
        self.node = None

        # 🆕 ROS2接口延迟初始化标志（需要在setup_ros_interfaces()之前定义）
        self._ros_initialized = False
        self._executor = None
        self._spin_thread = None

        # ROS2接口（延迟初始化）
        self.state_sub = None
        self.action_pub = None
        self.episode_client = None

        # 🆕 如果提供了node（单AUV模式），立即初始化ROS2接口
        if node is not None:
            self.node = node
            self.setup_ros_interfaces()
            self.node.get_logger().info("AUVGymEnv initialized (single AUV mode)")
        # 多AUV模式：完全不创建任何ROS2对象，留到reset()中创建

        # 状态变量
        self.current_state = None
        self.current_reward = 0.0
        self.current_done = False
        self.episode_step = 0
        # 🆕 移除self.lock（SubprocVecEnv中每个环境在独立进程中，不需要锁）

        # 7维状态空间
        # [0]   ω_y           y轴角速度
        # [1]   a_z           z轴线加速度
        # [2]   深度误差
        # [3]   深度差分
        # [4]   pitch         俯仰角 [rad]
        # [5]   last_stern    上一时刻尾部推进器动作
        # [6]   last_bow      上一时刻头部推进器动作
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(7,),
            dtype=np.float64
        )

        # 2维动作空间 [stern, bow] [-1, 1]
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float64
        )

        # 状态缓存（用于计算depth_dot）
        self.last_depth = 0.0

        # 🆕 延迟初始化ROS2接口（在子进程spawn后的第一次reset时调用）
        # 这样可以避免序列化ROS2对象（Subscription/Publisher不可pickle）

    def setup_ros_interfaces(self):
        """设置ROS2订阅、发布和服务客户端"""
        if self._ros_initialized:
            return  # 避免重复初始化

        # 订阅AUV状态
        self.state_sub = self.node.create_subscription(
            AUVState,
            '/auv_state',
            self.state_callback,
            10
        )

        # 发布AUV动作
        self.action_pub = self.node.create_publisher(
            AUVAction,
            '/auv_action',
            10
        )

        # Episode控制服务客户端
        self.episode_client = self.node.create_client(
            EpisodeControl,
            '/episode_control'
        )

        self._ros_initialized = True
        print(f"[AUV{self.auv_id}] ROS2 interfaces initialized")

    def state_callback(self, msg: AUVState):
        """收到AUV状态消息的回调"""
        # 🆕 多AUV支持：只处理匹配当前环境auv_id的消息
        if msg.auv_id != self.auv_id:
            return

        # 直接使用仿真节点计算的7维状态
        self.current_state = np.array(msg.state, dtype=np.float64)

        # 保存奖励
        self.current_reward = msg.reward
        self.current_done = msg.done

        self.episode_step += 1

    def reset(self, seed=None, options=None):
        """重置episode

        注意：DDPGTest会自动管理episode边界（done信号），不需要外部服务调用。
        这个函数只是重置环境内部计数器，返回当前观察到的状态。
        """
        # 🆕 延迟创建ROS2节点（多AUV模式：在子进程spawn后创建）
        if self.node is None and self.owned_node:
            import rclpy
            # 子进程中需要重新初始化ROS2
            if not rclpy.ok():
                rclpy.init(args=None)
            self.node = rclpy.create_node(f'auv_gym_env_{self.auv_id}')
            print(f"[AUV{self.auv_id}] Created standalone ROS2 node in reset()")

        # 🆕 延迟初始化ROS2接口（在子进程spawn后的第一次调用时执行）
        if not self._ros_initialized:
            self.setup_ros_interfaces()

            # 🆕 启动ROS2 executor线程（多AUV模式：子进程需要独立的executor）
            if self.owned_node and self._executor is None:
                self._executor = MultiThreadedExecutor()
                self._executor.add_node(self.node)

                def spin_executor():
                    self._executor.spin()

                self._spin_thread = threading.Thread(target=spin_executor, daemon=True)
                self._spin_thread.start()
                print(f"[AUV{self.auv_id}] ROS2 executor spinning in background thread")

            # 等待ROS2订阅器建立连接
            import time
            time.sleep(0.5)

        # ⚠️ 不调用episode控制服务（DDPGTest内部自动管理episode）

        # 重置状态变量
        self.episode_step = 0
        self.last_depth = 0.0

        # 获取当前状态（如果还没有收到，等待一下）
        import time
        timeout = 3.0  # 给足够的时间让DDPGTest发布状态
        start_time = time.time()
        while self.current_state is None and (time.time() - start_time) < timeout:
            # rclpy.spin_once()不可用，直接等待callback被调用
            time.sleep(0.01)

        if self.current_state is None:
            raise RuntimeError("Timeout: No state received from DDPTest after reset")

        # 🆕 使用print代替logger（避免在ROS2初始化前调用）
        print(f"[AUV{self.auv_id}] Environment reset. Initial state: depth_error={self.current_state[2]:.3f}")

        # 返回 (observation, info) - 符合gymnasium API
        observation = np.array(self.current_state, dtype=np.float64)
        info = {}
        return observation, info

    def step(self, action):
        """执行一步动作"""
        # 限制动作范围
        action = np.clip(action, -1.0, 1.0)

        # 🐛 DEBUG: 打印动作信息（每1000步打印一次，避免刷屏）
        if not hasattr(self, '_step_count'):
            self._step_count = 0
        if self._step_count % 1000 == 0 or self._step_count < 10:
            print(f"[PYTHON_STEP] step={self._step_count} | stern={action[0]:.6f} | bow={action[1]:.6f}")
        self._step_count += 1

        # 记录当前step数，用于检测新状态
        current_step_before_action = self.episode_step

        # 清除当前状态，强制等待新状态（避免返回旧状态）
        self.current_state = None

        # 发布动作到ROS2节点（2D动作）
        msg = AUVAction()
        msg.thrust[0] = float(action[0])  # stern
        msg.thrust[1] = float(action[1])  # bow
        msg.auv_id = self.auv_id  # 🆕 设置AUV标识符
        self.action_pub.publish(msg)

        # 等待新状态更新（检测episode_step递增）
        import time
        timeout = 3.0  # 3秒超时（给C++时间完成episode重置）
        start_time = time.time()
        while (self.episode_step <= current_step_before_action) and (time.time() - start_time) < timeout:
            time.sleep(0.01)

        if self.episode_step <= current_step_before_action:
            raise TimeoutError(f"No new state received after action (current_step={self.episode_step})")

        # 复制当前状态（避免在后续处理中被修改）
        state = np.array(self.current_state, dtype=np.float64)
        reward = self.current_reward
        done = self.current_done

        # 🐛 DEBUG: 打印接收到的状态信息（每1000步或前10步）
        if self._step_count % 1000 == 0 or self._step_count <= 10:
            print(f"[PYTHON_STATE] step={self._step_count} | "
                  f"depth_error={state[2]:.3f} | depth_dot={state[3]:.3f} | "
                  f"pitch={state[4]:.3f} | reward={reward:.3f} | done={done}")

        # 检查episode步数
        truncated = self.episode_step >= self.max_episode_steps

        info = {
            'episode_step': self.episode_step,
            'is_success': done and not truncated
        }

        return state, reward, done, truncated, info

    def close(self):
        """清理资源"""
        # 🆕 清理自己创建的ROS2节点和executor（如果已创建）
        if hasattr(self, 'owned_node') and self.owned_node and self.node is not None:
            # 先停止executor（注意：shutdown会阻塞直到所有callback完成）
            if self._executor is not None:
                try:
                    # ⚠️ 关键：先shutdown再join，避免spin线程访问已销毁的context
                    self._executor.shutdown()
                    self._executor = None
                except Exception as e:
                    print(f"[AUV{self.auv_id}] Warning: Executor shutdown failed: {e}")

            # 等待spin线程结束（由于是daemon线程，会随主进程退出）
            if self._spin_thread is not None and self._spin_thread.is_alive():
                self._spin_thread.join(timeout=0.5)
                self._spin_thread = None

            # 销毁节点
            try:
                self.node.destroy_node()
                self.node = None
            except Exception as e:
                print(f"[AUV{self.auv_id}] Warning: Node destruction failed: {e}")

            # ⚠️ 注意：不调用rclpy.shutdown()，因为这是子进程，context由父进程管理
        print(f"[AUV{self.auv_id}] Environment closed")

    def send_training_complete(self):
        """发送训练完成信号给C++端"""
        msg = AUVAction()
        msg.thrust[0] = 0.0  # stern
        msg.thrust[1] = 0.0  # bow
        msg.training_complete = True  # 设置训练完成标志
        msg.auv_id = self.auv_id  # 🆕 设置AUV标识符
        self.action_pub.publish(msg)
        self.node.get_logger().info(f"[TRAINING COMPLETE] Sent training_complete signal to C++ (AUV{self.auv_id})")


def make_env(node: Node, max_episode_steps: int = 1000, auv_id: int = 0):
    """环境工厂函数"""
    return AUVGymEnv(node, max_episode_steps, auv_id)
