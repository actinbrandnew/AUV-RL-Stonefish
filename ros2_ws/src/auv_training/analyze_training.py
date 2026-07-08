#!/usr/bin/env python3
"""分析DDPG训练结果"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("DDPG训练结果分析")
print("="*60)

# 1. 分析最新的奖励日志CSV
print("\n[1] 查找最新的奖励日志...")
csv_files = sorted(Path("/home/jacobi/ws/stonefish_ws/stonefish/build/Tests").glob("reward_log_*.csv"))

if csv_files:
    latest_csv = csv_files[-1]
    print(f"✓ 找到: {latest_csv.name}")

    # 读取CSV
    df = pd.read_csv(latest_csv)
    print(f"  数据行数: {len(df)}")
    print(f"  列: {list(df.columns)}")

    if len(df) > 0:
        print(f"\n[2] 奖励统计:")
        reward_col = 'reward_total' if 'reward_total' in df.columns else 'reward'
        print(f"  平均奖励: {df[reward_col].mean():.3f}")
        print(f"  最大奖励: {df[reward_col].max():.3f}")
        print(f"  最小奖励: {df[reward_col].min():.3f}")
        print(f"  标准差: {df[reward_col].std():.3f}")

        print(f"\n[3] 深度误差统计:")
        if 'depth_error' in df.columns:
            print(f"  平均误差: {df['depth_error'].abs().mean():.3f} m")
            print(f"  最小误差: {df['depth_error'].abs().min():.3f} m")
            print(f"  最大误差: {df['depth_error'].abs().max():.3f} m")

        # 绘制奖励曲线
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # 奖励曲线（移动平均）
        reward_col = 'reward_total' if 'reward_total' in df.columns else 'reward'
        window = min(100, len(df) // 10)
        if window > 1:
            df['reward_ma'] = df[reward_col].rolling(window=window).mean()
            axes[0].plot(df.index, df[reward_col], alpha=0.3, label='Raw Reward', color='blue')
            axes[0].plot(df.index, df['reward_ma'], label=f'Moving Average (window={window})', color='red', linewidth=2)
        else:
            axes[0].plot(df.index, df[reward_col], label='Reward', color='blue')

        axes[0].set_xlabel('Step')
        axes[0].set_ylabel('Reward')
        axes[0].set_title('DDPG Training Reward Curve')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 深度误差曲线
        if 'depth_error' in df.columns:
            window = min(100, len(df) // 10)
            if window > 1:
                df['depth_error_ma'] = df['depth_error'].abs().rolling(window=window).mean()
                axes[1].plot(df.index, df['depth_error'].abs(), alpha=0.3, label='Raw Error', color='orange')
                axes[1].plot(df.index, df['depth_error_ma'], label=f'Moving Average (window={window})', color='green', linewidth=2)
            else:
                axes[1].plot(df.index, df['depth_error'].abs(), label='Depth Error', color='orange')

            axes[1].set_xlabel('Step')
            axes[1].set_ylabel('Depth Error (m)')
            axes[1].set_title('Depth Control Error')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图像
        output_path = "/home/jacobi/ros2_ws/src/auv_training/training_analysis.png"
        plt.savefig(output_path, dpi=150)
        print(f"\n✓ 图表已保存到: {output_path}")

        # 显示图像
        print(f"\n[4] 打开图表窗口...")
        plt.show()

else:
    print("✗ 未找到奖励日志CSV文件")

# 2. 检查Monitor生成的数据
print("\n[5] 检查Monitor数据...")
monitor_files = list(Path("/home/jacobi/ros2_ws/src/auv_training").glob("**/monitor.csv"))
print(f"  找到 {len(monitor_files)} 个monitor.csv文件")

if monitor_files:
    for monitor_file in monitor_files:
        print(f"  - {monitor_file}")
        try:
            # Monitor CSV前两行是注释，跳过
            df_monitor = pd.read_csv(monitor_file, skiprows=2)
            print(f"    Episodes: {len(df_monitor)}")
            if 'r' in df_monitor.columns:
                print(f"    Mean Reward: {df_monitor['r'].mean():.2f}")
                print(f"    Max Reward: {df_monitor['r'].max():.2f}")
        except Exception as e:
            print(f"    读取失败: {e}")

print("\n" + "="*60)
print("分析完成")
print("="*60)
