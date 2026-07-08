"""
TD3训练节点
使用Stable-Baselines3 TD3算法训练AUV深度控制

TD3 (Twin Delayed Deep Deterministic Policy Gradient) 是DDPG的改进版本：
1. Clipped Double Q-Learning: 使用两个Critic网络，取Q值较小者（解决过估计）
2. Delayed Policy Update: 策略更新频率低于Critic（policy_delay=2）
3. Target Policy Smoothing: 目标动作添加平滑噪声（减少方差）

参考论文: "Addressing Function Approximation Error in Actor-Critic Methods"
"""

import os
import sys
import time
import numpy as np

import gymnasium as gym
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise

import rclpy
from rclpy.node import Node
from auv_training.gym_env import AUVGymEnv
from auv_msgs.msg import AUVAction


class TD3TrainingNode:
    """TD3训练的ROS2节点"""

    def __init__(self, node: Node):
        self.node = node

        # 多AUV支持：读取NUM_AUVS环境变量（默认1）
        self.num_aucs = int(os.environ.get('NUM_AUVS', '1'))
        self.node.get_logger().info(f"Multi-AUV mode: {self.num_aucs} AUV(s)")

        # ===== 训练配置 =====
        self.total_timesteps = 600000           # 总训练步数（与DDPG一致便于对比）
        self.max_episode_steps = 2500          # 每episode最大状态接收次数
        self.learning_rate = 0.0003            # 学习率（提高3倍加快学习）
        self.batch_size = 512                  # 批次大小
        self.buffer_size = 300000              # 经验回放缓冲区
        self.gamma = 0.99                      # 折扣因子
        self.tau = 0.01                        # 软更新系数

        # ===== TD3特定参数（已调整） =====
        # 2026-04-19调整：针对AUV深度控制任务优化
        # 1. policy_delay=1: 策略更频繁更新（原值2导致学习过慢）
        # 2. target_policy_noise=0.05: 降低噪声（原值0.2导致不稳定）
        # 3. target_noise_clip=0.1: 配套降低裁剪范围
        self.policy_delay = 2                  # 延迟策略更新（=1等同DDPG频率）
        self.target_policy_noise = 0.05        # 目标策略噪声标准差（降低）
        self.target_noise_clip = 0.1           # 噪声裁剪范围（降低）

        # 训练频率设置
        self.train_freq = 10                   # 每10步训练一次
        self.gradient_steps = 10               # 每次训练10次梯度更新

        # ===== 探索噪声参数（与DDPG一致） =====
        # 🔧 修复：TD3的target_policy_noise只用于target计算，不影响实际action输出
        # 必须添加action_noise才能进行有效探索
        self.noise_std = 0.2                   # 初始噪声标准差
        self.final_noise_std = 0.01            # 最终噪声标准差
        self.noise_dt = 0.1                    # OU噪声时间步长

        # 训练时间戳
        from datetime import datetime
        env_timestamp = os.environ.get('TD3_TIMESTAMP')
        env_model_path = os.environ.get('TD3_MODEL_PATH')

        if env_timestamp and env_model_path:
            # 使用环境变量（与C++端同步）
            self.training_timestamp = env_timestamp
            self.model_save_path = env_model_path
            self.node.get_logger().info(f"Using timestamp from environment: {self.training_timestamp}")
        else:
            # 自己生成新的时间戳
            self.training_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.model_save_path = f"./models/td3_checkpoint_{self.training_timestamp}"
            self.node.get_logger().info(f"Generated new timestamp: {self.training_timestamp}")

        self.tensorboard_log = f"./tensorboard/td3_logs/TD3_{self.training_timestamp}"

        # 设置环境变量，让C++端知道模型保存路径
        os.environ['TD3_MODEL_PATH'] = self.model_save_path
        os.environ['TD3_TIMESTAMP'] = self.training_timestamp

        self.node.get_logger().info("="*60)
        self.node.get_logger().info("TD3 Training Node initialized (2026-04-19)")
        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Number of AUVs: {self.num_aucs}")
        self.node.get_logger().info(f"Total timesteps: {self.total_timesteps}")
        self.node.get_logger().info(f"Learning rate: {self.learning_rate}")
        self.node.get_logger().info(f"Batch size: {self.batch_size}")
        self.node.get_logger().info(f"Buffer size: {self.buffer_size}")
        self.node.get_logger().info(f"Policy delay: {self.policy_delay} (Critic更新{self.policy_delay}次才更新Actor)")
        self.node.get_logger().info(f"Target policy noise: {self.target_policy_noise} (std)")
        self.node.get_logger().info(f"Target noise clip: {self.target_noise_clip}")
        self.node.get_logger().info(f"Action noise: OU(std={self.noise_std}, dt={self.noise_dt})")
        self.node.get_logger().info("="*60)

        # 创建训练完成信号publisher
        self.action_pub = self.node.create_publisher(AUVAction, '/auv_action', 10)

        # 模型和环境
        self.env = None
        self.vec_normalize = None
        self.model = None

    def setup_environment(self):
        """设置Gymnasium环境（带VecMonitor追踪和VecNormalize归一化）"""
        self.node.get_logger().info("Setting up Gymnasium environment...")

        # 多AUV支持：创建多个环境实例
        if self.num_aucs > 1:
            self.node.get_logger().info(f"Creating {self.num_aucs} parallel environments (SubprocVecEnv)...")

            max_episode_steps = self.max_episode_steps

            def make_env_factory(auv_id, max_steps):
                """环境工厂函数（闭包只捕获简单类型）"""
                def _init():
                    return AUVGymEnv(node=None, max_episode_steps=max_steps, auv_id=auv_id)
                return _init

            env_fns = [make_env_factory(i, max_episode_steps) for i in range(self.num_aucs)]

            # 等待ROS2初始化
            self.node.get_logger().info("Waiting for ROS2 callbacks to receive initial state...")
            time.sleep(2.0)

            # 使用SubprocVecEnv实现真正的并行
            vec_env = SubprocVecEnv(env_fns, start_method='spawn')
            self.node.get_logger().info(f"SubprocVecEnv created with {self.num_aucs} environments")
        else:
            # 单AUV模式（向后兼容）
            self.node.get_logger().info("Single AUV mode (DummyVecEnv)...")
            base_env = AUVGymEnv(self.node, max_episode_steps=self.max_episode_steps, auv_id=0)

            self.node.get_logger().info("Waiting for ROS2 callbacks to receive initial state...")
            time.sleep(2.0)

            vec_env = DummyVecEnv([lambda: base_env])

        # 添加VecMonitor包装器（追踪episode统计）
        from stable_baselines3.common.vec_env import VecMonitor
        vec_env = VecMonitor(vec_env)

        # 添加VecNormalize归一化包装器
        self.vec_normalize = VecNormalize(
            vec_env,
            norm_obs=True,       # 启用状态归一化
            norm_reward=False,   # 不归一化奖励
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=self.gamma
        )

        # 设置最终环境
        self.env = self.vec_normalize

        self.node.get_logger().info(f"Environment created with VecMonitor + VecNormalize.")
        self.node.get_logger().info(f"Observation space: {self.env.observation_space}")
        self.node.get_logger().info(f"Action space: {self.env.action_space}")
        self.node.get_logger().info(f"Number of parallel environments: {self.num_aucs}")

    def create_model(self):
        """创建TD3模型"""
        self.node.get_logger().info("Creating TD3 model...")

        # 学习率调度：保持恒定（与DDPG一致）
        initial_lr = self.learning_rate
        final_lr = self.learning_rate  # 不衰减

        def lr_schedule(progress_remaining: float) -> float:
            """学习率调度：恒定"""
            return final_lr + (initial_lr - final_lr) * progress_remaining

        self.node.get_logger().info(f"Learning rate: {initial_lr:.6f} (constant)")

        # 🔧 修复：添加OU噪声进行探索（与DDPG一致）
        # TD3的target_policy_noise只用于计算target Q值，不影响实际action输出
        # 必须添加action_noise才能让agent探索环境
        n_actions = self.env.action_space.shape[0]
        action_noise = OrnsteinUhlenbeckActionNoise(
            mean=np.zeros(n_actions),
            sigma=self.noise_std,
            dt=self.noise_dt
        )

        self.model = TD3(
            "MlpPolicy",
            self.env,
            learning_rate=lr_schedule,
            buffer_size=self.buffer_size,
            batch_size=self.batch_size,
            gamma=self.gamma,
            tau=self.tau,
            train_freq=self.train_freq,
            gradient_steps=self.gradient_steps,
            # ===== TD3核心参数 =====
            policy_delay=self.policy_delay,           # 延迟策略更新
            target_policy_noise=self.target_policy_noise,  # 目标策略噪声
            target_noise_clip=self.target_noise_clip,      # 噪声裁剪
            # ======================
            action_noise=action_noise,             # 🔧 添加OU探索噪声
            verbose=1,
            tensorboard_log=self.tensorboard_log,
            policy_kwargs=None
        )

        self.node.get_logger().info("TD3 model created successfully")
        self.node.get_logger().info(f"Policy network: MlpPolicy (default)")
        self.node.get_logger().info(f"TD3 features:")
        self.node.get_logger().info(f"  - Clipped Double Q-Learning (2 Critic networks)")
        self.node.get_logger().info(f"  - Delayed Policy Update (delay={self.policy_delay})")
        self.node.get_logger().info(f"  - Target Policy Smoothing (noise={self.target_policy_noise}, clip={self.target_noise_clip})")
        self.node.get_logger().info(f"  - Action Noise: OU(std={self.noise_std}, dt={self.noise_dt})")  # 🔧 新增

    def train(self):
        """训练模型"""
        self.node.get_logger().info("="*60)
        self.node.get_logger().info("Starting TD3 training...")
        self.node.get_logger().info(f"Total timesteps: {self.total_timesteps}")
        self.node.get_logger().info("="*60)

        # 创建checkpoint回调（每20000步保存一次）
        checkpoint_callback = CheckpointCallback(
            save_freq=20000,
            save_path=self.model_save_path,
            name_prefix=f"td3_model_{self.training_timestamp}",
            verbose=1
        )

        # 创建训练进度回调（带噪声衰减）
        progress_callback = TD3TrainingProgressCallback(
            verbose=1,
            initial_noise_std=self.noise_std,
            final_noise_std=self.final_noise_std,
            total_timesteps=self.total_timesteps
        )

        # 组合回调
        callbacks = [checkpoint_callback, progress_callback]

        # 开始训练
        start_time = time.time()

        self.model.learn(
            total_timesteps=self.total_timesteps,
            callback=callbacks,
            log_interval=2,
            tb_log_name="TD3",
            progress_bar=True
        )

        # 训练完成
        training_time = time.time() - start_time

        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Training completed in {training_time/60:.1f} minutes")
        self.node.get_logger().info("="*60)

        # 保存最终模型
        self.save_model()

        # 关闭环境
        if hasattr(self.model, 'env'):
            self.node.get_logger().info("[CLEANUP] Closing environments...")
            try:
                self.model.env.close()
                self.node.get_logger().info("[CLEANUP] Environments closed successfully")
            except Exception as e:
                self.node.get_logger().warning(f"[CLEANUP] Failed to close environments: {e}")

    def save_training_config(self):
        """保存训练配置到txt文件"""
        config_path = os.path.join(self.model_save_path, f"training_config_{self.training_timestamp}.txt")

        with open(config_path, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("TD3 Training Configuration\n")
            f.write("=" * 50 + "\n")
            f.write(f"Timestamp: {self.training_timestamp}\n")
            f.write(f"Training ID: {self.training_timestamp}\n\n")

            f.write("----- Training Parameters -----\n")
            f.write(f"total_timesteps: {self.total_timesteps}\n")
            f.write(f"max_episode_steps: {self.max_episode_steps}\n")
            f.write(f"learning_rate: {self.learning_rate}\n")
            f.write(f"batch_size: {self.batch_size}\n")
            f.write(f"buffer_size: {self.buffer_size}\n")
            f.write(f"gamma: {self.gamma}\n")
            f.write(f"tau: {self.tau}\n")
            f.write(f"train_freq: {self.train_freq}\n")
            f.write(f"gradient_steps: {self.gradient_steps}\n\n")

            f.write("----- TD3 Specific Parameters -----\n")
            f.write(f"policy_delay: {self.policy_delay}\n")
            f.write(f"target_policy_noise: {self.target_policy_noise}\n")
            f.write(f"target_noise_clip: {self.target_noise_clip}\n\n")

            f.write("----- Exploration Parameters -----\n")
            f.write(f"noise_type: OrnsteinUhlenbeck\n")
            f.write(f"noise_std_initial: {self.noise_std}\n")
            f.write(f"noise_std_final: {self.final_noise_std}\n")
            f.write(f"noise_dt: {self.noise_dt}\n\n")

            f.write("----- Network Architecture -----\n")
            f.write(f"policy: MlpPolicy\n")
            f.write(f"hidden_layers: [256, 256]\n")
            f.write(f"critic_networks: 2 (clipped double Q-learning)\n\n")

            f.write("----- Paths -----\n")
            f.write(f"model_save_path: {self.model_save_path}\n")
            f.write(f"tensorboard_log: {self.tensorboard_log}\n\n")

            f.write("-" * 40 + "\n")
            f.write("Generated by: td3_node.py\n")
            f.write("=" * 50 + "\n")

        self.node.get_logger().info(f"Training config saved to: {config_path}")

    def save_model(self):
        """保存训练好的模型和归一化统计量"""
        # 确保目录存在
        os.makedirs(self.model_save_path, exist_ok=True)

        # 1. 保存训练配置
        self.save_training_config()

        # 2. 保存模型（文件名包含时间戳）
        final_model_path = os.path.join(self.model_save_path, f"td3_model_final_{self.training_timestamp}")
        self.model.save(final_model_path)

        # 3. 保存VecNormalize归一化统计量
        vec_normalize_path = os.path.join(self.model_save_path, f"vecnormalize_{self.training_timestamp}.pkl")
        self.vec_normalize.save(vec_normalize_path)

        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Final model saved to: {final_model_path}")
        self.node.get_logger().info(f"VecNormalize stats saved to: {vec_normalize_path}")
        self.node.get_logger().info(f"Checkpoints saved to: {self.model_save_path}")
        self.node.get_logger().info(f"TensorBoard logs: {self.tensorboard_log}")
        self.node.get_logger().info("="*60)
        self.node.get_logger().info("⚠️  IMPORTANT: When testing, you MUST load both:")
        self.node.get_logger().info(f"   - Model: {final_model_path}.zip")
        self.node.get_logger().info(f"   - VecNormalize: {vec_normalize_path}")
        self.node.get_logger().info("="*60)

        # 发送训练完成信号给C++端
        if self.num_aucs == 1:
            # 单AUV模式：通过环境对象发送
            try:
                if hasattr(self.model, 'env') and hasattr(self.model.env, 'envs'):
                    env = self.model.env
                    while hasattr(env, 'venv') or hasattr(env, 'envs'):
                        if hasattr(env, 'venv'):
                            env = env.venv
                        elif hasattr(env, 'envs'):
                            env = env.envs[0]
                        else:
                            break
                    if hasattr(env, 'unwrapped'):
                        env = env.unwrapped
                    if hasattr(env, 'send_training_complete'):
                        env.send_training_complete()
                        self.node.get_logger().info("[TRAINING COMPLETE] Signal sent to C++ simulation")
                        time.sleep(1.0)
                        self.node.get_logger().info("[TRAINING COMPLETE] Waiting for C++ to stop...")
            except Exception as e:
                self.node.get_logger().warning(f"Failed to send training complete signal: {e}")
        else:
            # 多AUV模式：通过ROS2话题直接发送
            self.node.get_logger().info("[TRAINING COMPLETE] Sending training complete signals to C++...")
            for auv_id in range(self.num_aucs):
                msg = AUVAction()
                msg.thrust = [0.0, 0.0]
                msg.training_complete = True
                msg.auv_id = auv_id
                self.action_pub.publish(msg)
                self.node.get_logger().info(f"[TRAINING COMPLETE] Signal sent for AUV{auv_id}")
            time.sleep(1.0)
            self.node.get_logger().info("[TRAINING COMPLETE] Waiting for C++ to stop...")


class TD3TrainingProgressCallback(BaseCallback):
    """TD3训练进度回调 + 噪声衰减"""

    def __init__(self, verbose: int = 1, initial_noise_std: float = 0.2, final_noise_std: float = 0.01, total_timesteps: int = 600000):
        super().__init__(verbose)

        # 🔧 噪声衰减参数
        self.initial_noise_std = initial_noise_std
        self.final_noise_std = final_noise_std
        self.total_timesteps = total_timesteps
        self.current_noise_std = initial_noise_std

        # 跟踪上次打印时的episode数量
        self.last_printed_ep_count = 0

    def _on_step(self) -> bool:
        # 🔧 噪声衰减：线性衰减从initial到final
        progress = min(1.0, self.num_timesteps / self.total_timesteps)
        new_noise_std = self.initial_noise_std - (self.initial_noise_std - self.final_noise_std) * progress

        # 更新模型的噪声参数
        if hasattr(self.model, 'action_noise') and hasattr(self.model.action_noise, 'sigma'):
            self.model.action_noise.sigma = new_noise_std
            self.current_noise_std = new_noise_std

        # 进度显示
        if self.n_calls % 5000 == 0 and self.n_calls > 0:
            print(f"[PROGRESS] {progress*100:.1f}% | step={self.n_calls}/{self.total_timesteps} | noise_std={self.current_noise_std:.4f}")

        # Episode追踪
        if self.n_calls % 1000 == 0 and self.n_calls > 0:
            if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
                print(f"[EPISODE_TRACKER] step={self.n_calls} | episodes_completed={len(self.model.ep_info_buffer)}")
            else:
                print(f"[EPISODE_TRACKER] step={self.n_calls} | WARNING: no episodes completed yet!")

        return True

    def _on_rollout_end(self) -> None:
        """Rollout结束时的回调 - 记录episode统计到TensorBoard"""
        if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
            # deque转换为list后再切片
            recent_episodes = list(self.model.ep_info_buffer)[-100:]
            if len(recent_episodes) > 0:
                ep_rewards = [ep_info['r'] for ep_info in recent_episodes if 'r' in ep_info]
                ep_lengths = [ep_info['l'] for ep_info in recent_episodes if 'l' in ep_info]

                if ep_rewards and ep_lengths:
                    avg_reward = np.mean(ep_rewards)
                    avg_length = np.mean(ep_lengths)

                    # 记录到 TensorBoard
                    self.logger.record("rollout/ep_rew_mean", avg_reward)
                    self.logger.record("rollout/ep_len_mean", avg_length)

                    # 打印
                    current_ep_count = len(self.model.ep_info_buffer)
                    if self.verbose > 0 and current_ep_count > self.last_printed_ep_count:
                        print(f"[ROLLOUT_END] Total episodes: {current_ep_count} | "
                              f"Avg Reward: {avg_reward:.3f} | Avg Length: {avg_length:.1f}")
                        self.last_printed_ep_count = current_ep_count


def main(args=None):
    """主函数"""
    import threading

    # 初始化ROS2
    rclpy.init(args=args)

    # 创建ROS2节点
    ros_node = rclpy.create_node('td3_training_node')

    print("="*60, flush=True)
    print("TD3 Training Node Starting...", flush=True)
    print("="*60, flush=True)
    ros_node.get_logger().info("TD3 Training Node Starting...")

    # 创建训练包装器
    training_node = TD3TrainingNode(ros_node)

    # 创建executor并在单独线程中spin
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(ros_node)

    def spin_executor():
        executor.spin()

    spin_thread = threading.Thread(target=spin_executor, daemon=True)
    spin_thread.start()

    ros_node.get_logger().info("ROS2 executor spinning in background thread")

    # 等待executor开始spin
    time.sleep(1.0)

    # 设置环境
    training_node.setup_environment()

    # 创建模型
    training_node.create_model()

    # 训练
    training_node.train()

    # 清理
    executor.shutdown()
    ros_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
