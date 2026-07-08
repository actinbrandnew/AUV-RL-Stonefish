"""
SAC训练节点
使用Stable-Baselines3 SAC算法训练AUV深度控制

SAC (Soft Actor-Critic) 是目前最先进的连续控制算法之一：
1. 最大熵策略：在优化奖励的同时最大化策略熵（增强探索）
2. 双Q网络：使用两个Q网络，取较小值（解决过估计）
3. 自动温度调节：自动调整熵系数（无需手动调参）

参考论文: "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning"
"""

import os
import sys
import time
import numpy as np

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

import rclpy
from rclpy.node import Node
from auv_training.gym_env import AUVGymEnv
from auv_msgs.msg import AUVAction


class SACTrainingNode:
    """SAC训练的ROS2节点"""

    def __init__(self, node: Node):
        self.node = node

        # 多AUV支持：读取NUM_AUVS环境变量（默认1）
        self.num_aucs = int(os.environ.get('NUM_AUVS', '1'))
        self.node.get_logger().info(f"Multi-AUV mode: {self.num_aucs} AUV(s)")

        # ===== 训练配置 =====
        self.total_timesteps = 600000           # 总训练步数（与DDPG/TD3一致）
        self.max_episode_steps = 2500          # 每episode最大状态接收次数
        self.learning_rate = 0.0001            # 学习率（SAC通常用较小的lr）
        self.batch_size = 512                  # 批次大小
        self.buffer_size = 300000              # 经验回放缓冲区
        self.gamma = 0.99                      # 折扣因子
        self.tau = 0.01                        # 软更新系数

        # ===== SAC特定参数 =====
        # SAC的核心特性：
        # 1. ent_coef: 熵系数（自动调节，不需要手动设置）
        # 2. target_entropy: 目标熵值（自动设置为-dim(action_space)）
        # 3. SAC使用随机策略，自带探索，不需要额外的action_noise
        self.ent_coef = "auto"                 # 熵系数（auto表示自动调节）

        # 训练频率设置
        self.train_freq = 10                   # 每10步训练一次
        self.gradient_steps = 10               # 每次训练10次梯度更新

        # 训练时间戳
        from datetime import datetime
        env_timestamp = os.environ.get('SAC_TIMESTAMP')
        env_model_path = os.environ.get('SAC_MODEL_PATH')

        if env_timestamp and env_model_path:
            # 使用环境变量（与C++端同步）
            self.training_timestamp = env_timestamp
            self.model_save_path = env_model_path
            self.node.get_logger().info(f"Using timestamp from environment: {self.training_timestamp}")
        else:
            # 自己生成新的时间戳
            self.training_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.model_save_path = f"./models/sac_checkpoint_{self.training_timestamp}"
            self.node.get_logger().info(f"Generated new timestamp: {self.training_timestamp}")

        self.tensorboard_log = f"./tensorboard/sac_logs/SAC_{self.training_timestamp}"

        # 设置环境变量，让C++端知道模型保存路径
        os.environ['SAC_MODEL_PATH'] = self.model_save_path
        os.environ['SAC_TIMESTAMP'] = self.training_timestamp

        self.node.get_logger().info("="*60)
        self.node.get_logger().info("SAC Training Node initialized (2026-04-19)")
        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Number of AUVs: {self.num_aucs}")
        self.node.get_logger().info(f"Total timesteps: {self.total_timesteps}")
        self.node.get_logger().info(f"Learning rate: {self.learning_rate}")
        self.node.get_logger().info(f"Batch size: {self.batch_size}")
        self.node.get_logger().info(f"Buffer size: {self.buffer_size}")
        self.node.get_logger().info(f"Ent coef: {self.ent_coef} (自动温度调节)")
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
        """创建SAC模型"""
        self.node.get_logger().info("Creating SAC model...")

        # 学习率调度：保持恒定（与DDPG/TD3一致）
        initial_lr = self.learning_rate
        final_lr = self.learning_rate  # 不衰减

        def lr_schedule(progress_remaining: float) -> float:
            """学习率调度：恒定"""
            return final_lr + (initial_lr - final_lr) * progress_remaining

        self.node.get_logger().info(f"Learning rate: {initial_lr:.6f} (constant)")

        # SAC不需要action_noise，因为它使用随机策略，自带探索能力
        n_actions = self.env.action_space.shape[0]

        self.model = SAC(
            "MlpPolicy",
            self.env,
            learning_rate=lr_schedule,
            buffer_size=self.buffer_size,
            batch_size=self.batch_size,
            gamma=self.gamma,
            tau=self.tau,
            train_freq=self.train_freq,
            gradient_steps=self.gradient_steps,
            # ===== SAC核心参数 =====
            use_sde=False,                  # 不使用状态依赖探索（SAC自带探索）
            ent_coef=self.ent_coef,         # 熵系数（auto=自动调节）
            # target_entropy不设置，让SAC自动计算为-dim(action_space)
            # ======================
            verbose=1,
            tensorboard_log=self.tensorboard_log,
            policy_kwargs=None
        )

        self.node.get_logger().info("SAC model created successfully")
        self.node.get_logger().info(f"Policy network: MlpPolicy (default)")
        self.node.get_logger().info(f"SAC features:")
        self.node.get_logger().info(f"  - Maximum Entropy Policy (自动探索)")
        self.node.get_logger().info(f"  - Twin Q Networks (2 Q networks, 取min)")
        self.node.get_logger().info(f"  - Automatic Temperature (ent_coef={self.ent_coef})")

    def train(self):
        """训练模型"""
        self.node.get_logger().info("="*60)
        self.node.get_logger().info("Starting SAC training...")
        self.node.get_logger().info(f"Total timesteps: {self.total_timesteps}")
        self.node.get_logger().info("="*60)

        # 创建checkpoint回调（每20000步保存一次）
        checkpoint_callback = CheckpointCallback(
            save_freq=20000,
            save_path=self.model_save_path,
            name_prefix=f"sac_model_{self.training_timestamp}",
            verbose=1
        )

        # 创建训练进度回调
        progress_callback = SATrainingProgressCallback(
            verbose=1,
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
            tb_log_name="SAC",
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
            f.write("SAC Training Configuration\n")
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

            f.write("----- SAC Specific Parameters -----\n")
            f.write(f"ent_coef: {self.ent_coef} (auto=自动调节)\n")
            f.write(f"target_entropy: auto (=-dim(action_space))\n\n")

            f.write("----- Network Architecture -----\n")
            f.write(f"policy: MlpPolicy\n")
            f.write(f"hidden_layers: [256, 256]\n")
            f.write(f"q_networks: 2 (twin Q-learning)\n")
            f.write(f"policy_network: 1 (stochastic policy)\n\n")

            f.write("----- Paths -----\n")
            f.write(f"model_save_path: {self.model_save_path}\n")
            f.write(f"tensorboard_log: {self.tensorboard_log}\n\n")

            f.write("-" * 40 + "\n")
            f.write("Generated by: sac_node.py\n")
            f.write("=" * 50 + "\n")

        self.node.get_logger().info(f"Training config saved to: {config_path}")

    def save_model(self):
        """保存训练好的模型和归一化统计量"""
        # 确保目录存在
        os.makedirs(self.model_save_path, exist_ok=True)

        # 1. 保存训练配置
        self.save_training_config()

        # 2. 保存模型（文件名包含时间戳）
        final_model_path = os.path.join(self.model_save_path, f"sac_model_final_{self.training_timestamp}")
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


class SATrainingProgressCallback(BaseCallback):
    """SAC训练进度回调"""

    def __init__(self, verbose: int = 1, total_timesteps: int = 600000):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.last_printed_ep_count = 0

    def _on_step(self) -> bool:
        # 进度显示
        if self.n_calls % 5000 == 0 and self.n_calls > 0:
            progress = min(1.0, self.n_calls / self.total_timesteps)
            print(f"[PROGRESS] {progress*100:.1f}% | step={self.n_calls}/{self.total_timesteps}")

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
    ros_node = rclpy.create_node('sac_training_node')

    print("="*60, flush=True)
    print("SAC Training Node Starting...", flush=True)
    print("="*60, flush=True)
    ros_node.get_logger().info("SAC Training Node Starting...")

    # 创建训练包装器
    training_node = SACTrainingNode(ros_node)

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
