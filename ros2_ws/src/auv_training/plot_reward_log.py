#!/usr/bin/env python3
"""
Reward日志可视化工具
用于分析DDPG训练过程中的reward分解数据
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path


def plot_reward_log(csv_file, output_dir=None):
    """
    绘制reward分解曲线

    Args:
        csv_file: CSV日志文件路径
        output_dir: 图片保存目录（默认与CSV文件同目录）
    """
    # 读取CSV文件
    try:
        df = pd.read_csv(csv_file)
        print(f"✓ 成功读取CSV文件: {csv_file}")
        print(f"  总行数: {len(df)}")
        print(f"  时间范围: {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")
    except Exception as e:
        print(f"✗ 读取CSV文件失败: {e}")
        return

    # 创建输出目录
    if output_dir is None:
        output_dir = Path(csv_file).parent
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建图形
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle(f'DDPG Training Reward Analysis\n{Path(csv_file).name}',
                 fontsize=16, fontweight='bold')

    # 1. 深度曲线
    ax = axes[0, 0]
    ax.plot(df['episode_step'], df['depth'], label='Current Depth', linewidth=0.5)
    ax.set_xlabel('Episode Steps')
    ax.set_ylabel('Depth [m]')
    ax.set_title('AUV Depth Over Time')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. 深度误差曲线
    ax = axes[0, 1]
    ax.plot(df['episode_step'], df['depth_error'], label='Depth Error', linewidth=0.5, color='orange')
    ax.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Target')
    ax.axhline(y=0.1, color='g', linestyle=':', alpha=0.5, label='Tolerance (±0.1m)')
    ax.axhline(y=-0.1, color='g', linestyle=':', alpha=0.5)
    ax.set_xlabel('Episode Steps')
    ax.set_ylabel('Depth Error [m]')
    ax.set_title('Depth Error (Target - Current)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Action曲线
    ax = axes[1, 0]
    ax.plot(df['episode_step'], df['action'], label='Vertical Thrust Action', linewidth=0.5, color='purple')
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.axhline(y=1, color='r', linestyle='--', alpha=0.3, label='Max Down')
    ax.axhline(y=-1, color='b', linestyle='--', alpha=0.3, label='Max Up')
    ax.set_xlabel('Episode Steps')
    ax.set_ylabel('Action [-1, 1]')
    ax.set_title('Vertical Thruster Control Signal')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. 总Reward曲线
    ax = axes[1, 1]
    # 使用滑动平均平滑曲线
    window_size = max(100, len(df) // 100)  # 自适应窗口大小
    if len(df) > window_size:
        df['reward_total_smooth'] = df['reward_total'].rolling(window=window_size).mean()
        ax.plot(df['episode_step'], df['reward_total'], label='Total Reward', linewidth=0.3, alpha=0.5, color='gray')
        ax.plot(df['episode_step'], df['reward_total_smooth'], label=f'Smoothed (window={window_size})', linewidth=1, color='red')
    else:
        ax.plot(df['episode_step'], df['reward_total'], label='Total Reward', linewidth=0.5)
    ax.set_xlabel('Episode Steps')
    ax.set_ylabel('Total Reward')
    ax.set_title('Total Reward Over Time')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 5. Reward分量曲线（深度误差奖励）
    ax = axes[2, 0]
    ax.plot(df['episode_step'], df['reward_depth'], label='Depth Error Reward', linewidth=0.5, color='green')
    ax.set_xlabel('Episode Steps')
    ax.set_ylabel('Depth Error Reward')
    ax.set_title('Depth Error Component (negative = bad)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 6. Reward分量曲线（其他项）
    ax = axes[2, 1]
    ax.plot(df['episode_step'], df['reward_smooth'], label='Smoothness', linewidth=0.5, alpha=0.7)
    ax.plot(df['episode_step'], df['reward_energy'], label='Energy', linewidth=0.5, alpha=0.7)
    ax.plot(df['episode_step'], df['reward_attitude'], label='Attitude', linewidth=0.5, alpha=0.7)
    ax.set_xlabel('Episode Steps')
    ax.set_ylabel('Reward Component')
    ax.set_title('Other Reward Components')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    # 保存图片
    output_file = output_dir / f"{Path(csv_file).stem}_analysis.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ 图片已保存: {output_file}")

    # 显示统计信息
    print("\n===== Reward统计 =====")
    print(f"总Reward:  平均={df['reward_total'].mean():.3f},  标准差={df['reward_total'].std():.3f}")
    print(f"            最小={df['reward_total'].min():.3f},  最大={df['reward_total'].max():.3f}")
    print(f"\n深度误差:   平均={df['depth_error'].abs().mean():.3f}m")
    print(f"Action范围: [{df['action'].min():.3f}, {df['action'].max():.3f}]")
    print(f"姿态惩罚次数: {(df['reward_attitude'] < -0.01).sum()} ({(df['reward_attitude'] < -0.01).sum()/len(df)*100:.1f}%)")

    plt.show()


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("用法: python plot_reward_log.py <csv_file> [output_dir]")
        print("\n示例:")
        print("  python plot_reward_log.py reward_log_20260308_123456.csv")
        print("  python plot_reward_log.py ../reward_log_20260308_123456.csv ./output")
        sys.exit(1)

    csv_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None

    if not Path(csv_file).exists():
        print(f"✗ 文件不存在: {csv_file}")
        sys.exit(1)

    plot_reward_log(csv_file, output_dir)


if __name__ == "__main__":
    main()
