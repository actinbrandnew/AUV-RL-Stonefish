#!/usr/bin/env python3
"""分析DDPG奖励组件 - 深入分析每个奖励项"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("DDPG奖励组件详细分析")
print("="*60)

# 1. 读取最新的奖励日志
print("\n[1] 读取奖励日志...")
csv_files = sorted(Path("/home/jacobi/ws/stonefish_ws/stonefish/build/Tests").glob("reward_log_*.csv"))

if not csv_files:
    print("✗ 未找到奖励日志文件")
    exit(1)

latest_csv = csv_files[-1]
print(f"✓ 文件: {latest_csv.name}")

df = pd.read_csv(latest_csv)
print(f"  数据行数: {len(df)}")

# 奖励组件列
reward_components = ['reward_depth', 'reward_smooth', 'reward_energy', 'reward_attitude', 'reward_total']
available_components = [col for col in reward_components if col in df.columns]

print(f"\n[2] 奖励组件统计:")
print("-" * 60)
print(f"{'组件':<20} {'平均值':<12} {'最大值':<12} {'最小值':<12} {'标准差':<12}")
print("-" * 60)

for comp in available_components:
    mean_val = df[comp].mean()
    max_val = df[comp].max()
    min_val = df[comp].min()
    std_val = df[comp].std()
    print(f"{comp:<20} {mean_val:<12.3f} {max_val:<12.3f} {min_val:<12.3f} {std_val:<12.3f}")

print("-" * 60)

# 计算各组件在总奖励中的占比
if 'reward_total' in available_components and len(available_components) > 1:
    component_cols = [col for col in available_components if col != 'reward_total']
    abs_means = [df[col].abs().mean() for col in component_cols]
    total = sum(abs_means)

    print(f"\n[3] 奖励组件贡献度（按绝对值平均）:")
    print("-" * 60)
    for col, abs_mean in zip(component_cols, abs_means):
        percentage = (abs_mean / total * 100) if total > 0 else 0
        print(f"  {col:<20} {abs_mean:.3f} ({percentage:>5.1f}%)")
    print("-" * 60)

# 2. 创建多子图分析
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(4, 2, hspace=0.3, wspace=0.3)

# 计算移动平均窗口
window = min(500, len(df) // 20)
print(f"\n[4] 绘制曲线 (移动平均窗口={window})...")

# 子图1: 总奖励
ax1 = fig.add_subplot(gs[0, :])
if 'reward_total' in df.columns:
    if window > 1:
        df['reward_total_ma'] = df['reward_total'].rolling(window=window).mean()
        ax1.plot(df.index, df['reward_total'], alpha=0.2, color='blue', linewidth=0.5, label='Raw')
        ax1.plot(df.index, df['reward_total_ma'], color='red', linewidth=2, label=f'MA({window})')
    else:
        ax1.plot(df.index, df['reward_total'], color='blue', linewidth=0.5, label='Raw')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Total Reward (All Components)', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.5)

# 子图2-5: 各奖励组件
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
titles = {
    'reward_depth': 'Depth Error Reward (Closer to target = better)',
    'reward_smooth': 'Action Smoothness Reward (Smoother = better)',
    'reward_energy': 'Energy Penalty (Less thrust = better)',
    'reward_attitude': 'Attitude Penalty (Level = better)'
}

for idx, comp in enumerate(['reward_depth', 'reward_smooth', 'reward_energy', 'reward_attitude']):
    if comp not in df.columns:
        continue

    row = (idx // 2) + 1
    col = idx % 2
    ax = fig.add_subplot(gs[row, col])

    if window > 1:
        df[f'{comp}_ma'] = df[comp].rolling(window=window).mean()
        ax.plot(df.index, df[comp], alpha=0.2, color=colors[idx], linewidth=0.5, label='Raw')
        ax.plot(df.index, df[f'{comp}_ma'], color=colors[idx], linewidth=2, label=f'MA({window})')
    else:
        ax.plot(df.index, df[comp], color=colors[idx], linewidth=0.5, label='Raw')

    ax.set_ylabel(comp.replace('reward_', '').title())
    ax.set_title(titles.get(comp, comp), fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)

# 保存图像
output_path = "/home/jacobi/ros2_ws/src/auv_training/reward_components_analysis.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n✓ 详细组件图已保存到: {output_path}")

# 3. 创建箱线图对比
fig2, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图: 箱线图
component_cols = [col for col in available_components if col != 'reward_total']
if component_cols:
    data_to_plot = [df[col].values for col in component_cols]
    labels = [col.replace('reward_', '').replace('_', ' ').title() for col in component_cols]

    bp = axes[0].boxplot(data_to_plot, labels=labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors[:len(component_cols)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    axes[0].set_ylabel('Reward Value')
    axes[0].set_title('Reward Components Distribution (Box Plot)', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].axhline(y=0, color='black', linestyle='--', linewidth=1)

    # 旋转x轴标签
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=15, ha='right')

# 右图: 累积分布函数 (CDF)
for idx, comp in enumerate(component_cols):
    # 排序并计算CDF
    sorted_vals = np.sort(df[comp].values)
    cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
    axes[1].plot(sorted_vals, cdf, label=comp.replace('reward_', '').replace('_', ' ').title(),
                 color=colors[idx], linewidth=2)

axes[1].set_xlabel('Reward Value')
axes[1].set_ylabel('Cumulative Probability')
axes[1].set_title('Reward Components CDF', fontsize=12, fontweight='bold')
axes[1].legend(loc='best', fontsize=9)
axes[1].grid(True, alpha=0.3)
axes[1].axvline(x=0, color='black', linestyle='--', linewidth=1)

plt.tight_layout()
output_path2 = "/home/jacobi/ros2_ws/src/auv_training/reward_distribution.png"
plt.savefig(output_path2, dpi=150, bbox_inches='tight')
print(f"✓ 分布图已保存到: {output_path2}")

# 4. 时间序列分析（分时段）
if len(df) > 1000:
    print(f"\n[5] 时间分段分析:")

    # 将数据分为5个时段
    n_segments = 5
    segment_size = len(df) // n_segments

    fig3, ax = plt.subplots(figsize=(14, 6))

    segment_means = []
    segment_labels = []

    for i in range(n_segments):
        start_idx = i * segment_size
        end_idx = (i + 1) * segment_size if i < n_segments - 1 else len(df)
        segment_df = df.iloc[start_idx:end_idx]

        segment_means.append([segment_df[comp].mean() for comp in component_cols])
        percentage = (i + 1) * 20
        segment_labels.append(f'{percentage}%')

    segment_means = np.array(segment_means)

    x = np.arange(len(component_cols))
    width = 0.15

    for i in range(n_segments):
        offset = (i - n_segments/2 + 0.5) * width
        bars = ax.bar(x + offset, segment_means[i], width, label=f'Segment {segment_labels[i]}',
                      color=colors[i % len(colors)], alpha=0.7)

    ax.set_xlabel('Reward Component')
    ax.set_ylabel('Mean Reward Value')
    ax.set_title('Reward Components Evolution Over Training', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([col.replace('reward_', '').replace('_', ' ').title() for col in component_cols],
                       rotation=15, ha='right')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)

    plt.tight_layout()
    output_path3 = "/home/jacobi/ros2_ws/src/auv_training/reward_evolution.png"
    plt.savefig(output_path3, dpi=150, bbox_inches='tight')
    print(f"✓ 演化图已保存到: {output_path3}")

# 5. 打印关键洞察
print(f"\n[6] 关键洞察:")
print("-" * 60)

if 'reward_depth' in df.columns and 'reward_total' in df.columns:
    depth_reward_std = df['reward_depth'].std()
    total_reward_std = df['reward_total'].std()
    print(f"  • 深度奖励标准差: {depth_reward_std:.3f} (变化{'大' if depth_reward_std > 2 else '小'})")
    print(f"  • 总奖励标准差: {total_reward_std:.3f} (变化{'大' if total_reward_std > 2 else '小'})")

if 'reward_energy' in df.columns:
    avg_energy_penalty = df['reward_energy'].mean()
    print(f"  • 平均能量惩罚: {avg_energy_penalty:.3f} (能量使用{'高' if abs(avg_energy_penalty) > 1 else '低'})")

if 'reward_smooth' in df.columns:
    avg_smooth_reward = df['reward_smooth'].mean()
    print(f"  • 平均平滑度奖励: {avg_smooth_reward:.3f} (动作{'抖动' if avg_smooth_reward < -0.1 else '平滑'})")

if 'reward_attitude' in df.columns:
    attitude_penalty_count = (df['reward_attitude'] < -5).sum()
    attitude_penalty_pct = attitude_penalty_count / len(df) * 100
    print(f"  • 姿态惩罚频率: {attitude_penalty_pct:.1f}% 的步数受到姿态惩罚")

print("-" * 60)

print(f"\n[7] 图像文件已保存:")
print(f"  1. {output_path}")
print(f"  2. {output_path2}")
print(f"  3. {output_path3}")

print(f"\n[8] 打开图表窗口...")
plt.show()

print("\n" + "="*60)
print("分析完成")
print("="*60)
