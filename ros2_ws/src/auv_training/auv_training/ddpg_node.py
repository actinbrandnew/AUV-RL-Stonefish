"""
DDPG训练节点
使用Stable-Baselines3 DDPG算法训练AUV深度控制
"""

import os
import sys
import time
import numpy as np

import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

# 🆕 学习率调度：使用callable函数（SB3标准方式）

import rclpy
from rclpy.node import Node
from auv_training.gym_env import AUVGymEnv
from auv_msgs.msg import AUVAction


class DDPGTrainingNode:
    """DDPG训练的ROS2节点"""

    def __init__(self, node: Node):
        self.node = node

        # 🆕 多AUV支持：读取NUM_AUVS环境变量（默认1，保持向后兼容）
        self.num_aucs = int(os.environ.get('NUM_AUVS', '1'))
        self.node.get_logger().info(f"Multi-AUV mode: {self.num_aucs} AUV(s)")

        # ===== 训练配置（2026-04-11 激进型优化） =====
        self.total_timesteps = 600000           # 总训练步数
        # 注意：这里的步数是Python接收状态的次数（不是C++的物理步数）
        # C++: 5000物理步/episode (100Hz)，降采样因子=2 → 2500次状态发布/episode (50Hz)
        self.max_episode_steps = 2500          # 每episode最大状态接收次数 = 5000物理步 / 2
        self.learning_rate = 0.0001            # 学习率
        self.batch_size = 512                  # 批次大小（翻倍，加速训练）
        self.buffer_size = 300000              # 经验回放缓冲区
        self.gamma = 0.99                      # 折扣因子
        self.tau = 0.01                        # 软更新系数（加倍，加快收敛）
        self.train_freq = 10                   # 每10步训练一次（降低频率，减少相关性）
        self.gradient_steps = 10               # 每次训练10次梯度更新（补偿频率降低）

        # 🔧 探索噪声参数（随训练衰减：0.2 → 0.01）
        # 增大初始噪声，提高训练前期的探索性
        # action范围是[-1, 1]，噪声0.2意味着20%的探索范围
        self.noise_std = 0.2                   # 初始噪声标准差（从0.1提高到0.3）
        self.final_noise_std = 0.01            # 最终噪声标准差
        self.noise_dt = 0.1                    # OU噪声时间步长（从0.05提高到0.1，噪声变化更快）

        # 训练时间戳（用于命名模型和日志）
        # 🆕 优先使用环境变量（从resume_training.sh传递），否则自己生成
        from datetime import datetime
        env_timestamp = os.environ.get('DDPG_TIMESTAMP')
        env_model_path = os.environ.get('DDPG_MODEL_PATH')

        if env_timestamp and env_model_path:
            # 使用环境变量（与C++端同步）
            self.training_timestamp = env_timestamp
            self.model_save_path = env_model_path
            self.node.get_logger().info(f"Using timestamp from environment: {self.training_timestamp}")
        else:
            # 自己生成新的时间戳
            self.training_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.model_save_path = f"./models/ddpg_checkpoint_{self.training_timestamp}"
            self.node.get_logger().info(f"Generated new timestamp: {self.training_timestamp}")

        self.tensorboard_log = f"./tensorboard/ddpg_logs/DDPG_{self.training_timestamp}"

        # 🆕 设置环境变量，让C++端知道模型保存路径（用于保存C++参数配置）
        os.environ['DDPG_MODEL_PATH'] = self.model_save_path
        os.environ['DDPG_TIMESTAMP'] = self.training_timestamp

        self.node.get_logger().info(f"Training timestamp: {self.training_timestamp}")
        self.node.get_logger().info(f"Model save path: {self.model_save_path}")

        # 模型和环境
        self.env = None
        self.vec_normalize = None  # 归一化包装器
        self.model = None

        self.node.get_logger().info("="*60)
        self.node.get_logger().info("DDPG Training Node initialized (Aggressive Config - 2026-04-11)")
        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Number of AUVs: {self.num_aucs}")
        self.node.get_logger().info(f"Total timesteps: {self.total_timesteps}")
        self.node.get_logger().info(f"Max episode steps: {self.max_episode_steps}")
        self.node.get_logger().info(f"Learning rate: {self.learning_rate}")
        self.node.get_logger().info(f"Batch size: {self.batch_size} (doubled for speed)")
        self.node.get_logger().info(f"Buffer size: {self.buffer_size} (10x expanded)")
        self.node.get_logger().info(f"Tau (soft update): {self.tau} (doubled for faster convergence)")
        self.node.get_logger().info(f"Train freq: {self.train_freq}, Gradient steps: {self.gradient_steps}")
        self.node.get_logger().info(f"Noise: OU(std={self.noise_std}, dt={self.noise_dt})")
        self.node.get_logger().info("="*60)

        # 🆕 创建训练完成信号publisher（用于通知C++端停止CSV记录）
        self.action_pub = self.node.create_publisher(AUVAction, '/auv_action', 10)

    def setup_environment(self):
        """设置Gymnasium环境（带VecMonitor追踪和VecNormalize归一化）"""
        self.node.get_logger().info("Setting up Gymnasium environment...")

        # 🆕 多AUV支持：创建多个环境实例
        if self.num_aucs > 1:
            self.node.get_logger().info(f"Creating {self.num_aucs} parallel environments (SubprocVecEnv)...")

            # 🆕 提取max_episode_steps作为局部变量，避免闭包捕获self
            max_episode_steps = self.max_episode_steps

            def make_env_factory(auv_id, max_steps):
                """环境工厂函数（闭包只捕获简单类型）"""
                def _init():
                    # 🆕 不传递node，让子进程创建自己的ROS2节点
                    return AUVGymEnv(node=None, max_episode_steps=max_steps, auv_id=auv_id)
                return _init

            # 创建多个环境（传入max_episode_steps参数）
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

        # 🔧 添加VecMonitor包装器（追踪episode统计，修复ep_info_buffer为空的问题）
        from stable_baselines3.common.vec_env import VecMonitor
        vec_env = VecMonitor(vec_env)

        # 添加VecNormalize归一化包装器（关键！）
        self.vec_normalize = VecNormalize(
            vec_env,
            norm_obs=True,       # 启用状态归一化
            norm_reward=False,   # 不归一化奖励（深度控制任务不需要）
            clip_obs=10.0,       # 裁剪归一化后的异常值
            clip_reward=10.0,    # 奖励裁剪（如果norm_reward=True时生效）
            gamma=self.gamma     # 折扣因子（用于奖励归一化计算）
        )

        # 设置最终环境
        self.env = self.vec_normalize

        self.node.get_logger().info(f"Environment created with VecMonitor + VecNormalize.")
        self.node.get_logger().info(f"Observation space: {self.env.observation_space}")
        self.node.get_logger().info(f"Action space: {self.env.action_space}")
        self.node.get_logger().info(f"Number of parallel environments: {self.num_aucs}")
        self.node.get_logger().info("VecMonitor will track episode rewards/lengths")
        self.node.get_logger().info("VecNormalize will update mean/var during training")

    def create_model(self):
        """创建DDPG模型"""
        self.node.get_logger().info("Creating DDPG model with quick validation config...")

        # 🆕 学习率调度：线性衰减（用于300k长训练）
        # 从0.0001衰减到0.00001（10%），避免后期训练不稳定
        # 使用callable函数：progress_remaining从1.0递减到0.0
        initial_lr = self.learning_rate          # 0.0001
        final_lr = self.learning_rate * 1      # 0.0001 暂时没有设置衰减，保持稳定训练

        def lr_schedule(progress_remaining: float) -> float:
            """线性学习率调度：progress_remaining从1.0→0.0"""
            # 当progress=1.0时（开始）：返回initial_lr
            # 当progress=0.0时（结束）：返回final_lr
            return final_lr + (initial_lr - final_lr) * progress_remaining

        self.node.get_logger().info(f"Learning rate schedule: {initial_lr:.6f} → {final_lr:.6f} over {self.total_timesteps} steps")

        # Ornstein-Uhlenbeck噪声（时间相关，更平滑）
        n_actions = self.env.action_space.shape[0]
        action_noise = OrnsteinUhlenbeckActionNoise(
            mean=np.zeros(n_actions),
            sigma=self.noise_std,
            dt=self.noise_dt
        )

        self.model = DDPG(
            "MlpPolicy",                      # 默认网络结构（256×2层）
            self.env,                         # 直接使用环境
            learning_rate=lr_schedule,        # 🆕 使用callable函数
            buffer_size=self.buffer_size,
            batch_size=self.batch_size,
            gamma=self.gamma,
            tau=self.tau,                     # 软更新系数（稳定训练）
            train_freq=self.train_freq,       # 训练频率
            gradient_steps=self.gradient_steps,  # 梯度更新步数
            action_noise=action_noise,
            verbose=1,
            tensorboard_log=self.tensorboard_log,
            policy_kwargs=None                # 使用默认网络结构
            # 注意：gymnasium 1.2.3不支持monitor_wrapper参数
        )

        self.node.get_logger().info("DDPG model created successfully")
        self.node.get_logger().info(f"Policy network: MlpPolicy (default)")
        self.node.get_logger().info(f"Action noise: Ornstein-Uhlenbeck(std={self.noise_std}, dt={self.noise_dt})")

    def train(self):
        """训练模型"""
        # 移除重复的print输出，只保留logger
        self.node.get_logger().info("="*60)
        self.node.get_logger().info("Starting DDPG training...")
        self.node.get_logger().info(f"Total timesteps: {self.total_timesteps}")
        self.node.get_logger().info("="*60)

        # 创建checkpoint回调（每20000步保存一次，文件名包含时间戳）
        checkpoint_callback = CheckpointCallback(
            save_freq=20000,
            save_path=self.model_save_path,
            name_prefix=f"ddpg_model_{self.training_timestamp}",  # 包含时间戳
            verbose=1
        )

        # 创建训练进度回调（带噪声衰减）
        progress_callback = TrainingProgressCallback(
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
            log_interval=2,            # 每2次更新打印一次
            tb_log_name="DDPG",
            progress_bar=True            # 显示进度条
        )

        # 训练完成
        training_time = time.time() - start_time

        self.node.get_logger().info("="*60)
        self.node.get_logger().info(f"Training completed in {training_time/60:.1f} minutes")
        self.node.get_logger().info("="*60)

        # 保存最终模型
        self.save_model()

        # 🆕 关闭环境（在rclpy.shutdown()之前）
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
            f.write("DDPG Training Configuration\n")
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

            f.write("----- Exploration Parameters -----\n")
            f.write(f"noise_type: OrnsteinUhlenbeck\n")
            f.write(f"noise_std_initial: {self.noise_std}\n")
            f.write(f"noise_std_final: {self.final_noise_std}\n")
            f.write(f"noise_dt: {self.noise_dt}\n\n")

            f.write("----- Network Architecture -----\n")
            f.write(f"policy: MlpPolicy\n")
            f.write(f"hidden_layers: [256, 256]\n\n")

            f.write("----- Paths -----\n")
            f.write(f"model_save_path: {self.model_save_path}\n")
            f.write(f"tensorboard_log: {self.tensorboard_log}\n\n")

            f.write("-" * 40 + "\n")
            f.write("Generated by: ddpg_node.py\n")
            f.write("=" * 50 + "\n")

        self.node.get_logger().info(f"Training config saved to: {config_path}")

    def save_model(self):
        """保存训练好的模型和归一化统计量"""
        # 确保目录存在
        os.makedirs(self.model_save_path, exist_ok=True)

        # 1. 保存训练配置（新增）
        self.save_training_config()

        # 2. 保存模型（文件名包含时间戳）
        final_model_path = os.path.join(self.model_save_path, f"ddpg_model_final_{self.training_timestamp}")
        self.model.save(final_model_path)

        # 3. 保存VecNormalize归一化统计量（关键！测试时必须加载）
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

        # 🆕 发送训练完成信号给C++端
        if self.num_aucs == 1:
            # 单AUV模式：通过环境对象发送（保持原有方式）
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
            # 多AUV模式：通过ROS2话题直接发送（避免SubprocVecEnv环境访问卡住）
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


class TrainingProgressCallback(BaseCallback):
    """训练进度回调 + 噪声衰减"""

    def __init__(self, verbose: int = 1, initial_noise_std: float = 0.1, final_noise_std: float = 0.01, total_timesteps: int = 80000):
        super().__init__(verbose)

        # 🔧 噪声衰减参数
        self.initial_noise_std = initial_noise_std
        self.final_noise_std = final_noise_std
        self.total_timesteps = total_timesteps
        self.current_noise_std = initial_noise_std

        # 🆕 跟踪上次打印时的episode数量（避免重复打印）
        self.last_printed_ep_count = 0

    def _on_step(self) -> bool:
        # 🔧 噪声衰减：线性衰减从initial到final
        progress = min(1.0, self.num_timesteps / self.total_timesteps)
        new_noise_std = self.initial_noise_std - (self.initial_noise_std - self.final_noise_std) * progress

        # 更新模型的噪声参数
        if hasattr(self.model, 'action_noise') and hasattr(self.model.action_noise, 'sigma'):
            self.model.action_noise.sigma = new_noise_std
            self.current_noise_std = new_noise_std

        # 🔧 VecMonitor会自动填充ep_info_buffer，用于TensorBoard记录
        # _on_rollout_end中会自动记录到TensorBoard

        # 🐛 DEBUG: 显示训练进度
        if self.n_calls % 5000 == 0 and self.n_calls > 0:
            print(f"[PROGRESS] {progress*100:.1f}% | step={self.n_calls}/{self.total_timesteps} | noise_std={self.current_noise_std:.4f}")

        # 🐛 DEBUG: 每1000步检查ep_info_buffer状态
        if self.n_calls % 1000 == 0 and self.n_calls > 0:
            if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
                print(f"[EPISODE_TRACKER] step={self.n_calls} | episodes_completed={len(self.model.ep_info_buffer)}")
            else:
                print(f"[EPISODE_TRACKER] step={self.n_calls} | WARNING: no episodes completed yet!")

        # 必须返回True才能继续训练！返回False会中止训练
        return True

    def _on_rollout_end(self) -> None:
        """Rollout结束时的回调 - 记录episode统计到TensorBoard"""
        # VecMonitor会自动填充ep_info_buffer（这是一个deque）
        if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
            # deque转换为list后再切片（修复：deque不支持切片操作）
            recent_episodes = list(self.model.ep_info_buffer)[-100:]  # 最近100个episode
            if len(recent_episodes) > 0:
                ep_rewards = [ep_info['r'] for ep_info in recent_episodes if 'r' in ep_info]
                ep_lengths = [ep_info['l'] for ep_info in recent_episodes if 'l' in ep_info]

                if ep_rewards and ep_lengths:
                    avg_reward = np.mean(ep_rewards)
                    avg_length = np.mean(ep_lengths)

                    # ✅ 记录到 TensorBoard（关键！）
                    self.logger.record("rollout/ep_rew_mean", avg_reward)
                    self.logger.record("rollout/ep_len_mean", avg_length)

                    # 🐛 只在episode数量变化时打印（避免重复打印相同内容）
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
    ros_node = rclpy.create_node('ddpg_training_node')

    # 🔧 关键：同时使用print和logger，确保输出可见
    print("="*60, flush=True)
    print("DDPG Training Node Starting...", flush=True)
    print("="*60, flush=True)
    ros_node.get_logger().info("DDPG Training Node Starting...")

    # 创建训练包装器
    training_node = DDPGTrainingNode(ros_node)

    # 创建executor并在单独线程中spin（必须在创建环境之前）
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(ros_node)

    def spin_executor():
        executor.spin()

    spin_thread = threading.Thread(target=spin_executor, daemon=True)
    spin_thread.start()

    ros_node.get_logger().info("ROS2 executor spinning in background thread")

    # 等待executor开始spin
    import time
    time.sleep(1.0)

    # 设置环境（现在executor已经在spin了）
    training_node.setup_environment()

    # 创建模型
    training_node.create_model()

    # 训练（executor已经在后台线程中spin）
    training_node.train()

    # 清理
    executor.shutdown()
    ros_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
