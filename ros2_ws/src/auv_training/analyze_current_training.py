#!/usr/bin/env python3
"""
分析当前DDPG训练数据 - 2024年3月9日训练会话
生成综合可视化报告并保存到plot文件夹
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# 训练元数据（将从CSV动态读取）
TRAINING_INFO = {
    'date': 'TBD',  # 从CSV文件名提取
    'start_time': 'TBD',
    'end_time': 'TBD',
    'duration_minutes': 0.0,
    'algorithm': 'DDPG',
    'environment': 'Stonefish AUV Depth Control',
    'total_steps': 0,  # 从CSV行数计算
    # ⚠️ 超参数需要从训练配置文件读取，这里使用默认值
    'learning_rate': 'TBD',
    'buffer_size': 'TBD',
    'batch_size': 'TBD',
    'gamma': 'TBD',
    'tau': 'TBD',
    'noise': 'TBD',
    'buoyancy_compensation': 'TBD',
}

# 路径设置
REWARD_LOG_PATH = "/home/jacobi/ws/stonefish_ws/stonefish/build/Tests/reward_log_20260420_155431_auv0.csv"
OUTPUT_DIR_BASE = Path("/home/jacobi/ros2_ws/src/auv_training/plot")
# OUTPUT_DIR 将在main()中根据CSV文件名动态创建

# 全局变量：从数据中推断的目标深度
TARGET_DEPTH = 7.0  # 默认值，会被load_data()动态更新

def print_section(title):
    """打印分隔的章节标题"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)

def load_data():
    """加载训练数据"""
    print_section("1. 加载训练数据")

    df = pd.read_csv(REWARD_LOG_PATH)
    total_steps = len(df)

    # 从文件名提取日期
    csv_name = Path(REWARD_LOG_PATH).name
    # reward_log_20260418_180810_auv0.csv -> 2026-04-18
    if 'reward_log_' in csv_name:
        date_part = csv_name.split('_')[2]  # 20260418
        date_formatted = f"{date_part[0:4]}-{date_part[4:6]}-{date_part[6:8]}"
    else:
        date_formatted = 'Unknown'

    # 更新TRAINING_INFO
    TRAINING_INFO['date'] = date_formatted
    TRAINING_INFO['total_steps'] = total_steps
    TRAINING_INFO['start_time'] = df['timestamp'].iloc[0].split()[1]
    TRAINING_INFO['end_time'] = df['timestamp'].iloc[-1].split()[1]

    # 计算训练时长
    start = pd.to_datetime(df['timestamp'].iloc[0])
    end = pd.to_datetime(df['timestamp'].iloc[-1])
    duration = (end - start).total_seconds() / 60  # 转换为分钟
    TRAINING_INFO['duration_minutes'] = duration

    print(f"✓ 文件: {Path(REWARD_LOG_PATH).name}")
    print(f"✓ 日期: {date_formatted}")
    print(f"✓ 总步数: {total_steps:,}")
    print(f"✓ 开始时间: {TRAINING_INFO['start_time']}")
    print(f"✓ 结束时间: {TRAINING_INFO['end_time']}")
    print(f"✓ 训练时长: {duration:.1f} 分钟 ({duration/60:.2f} 小时)")

    # 从数据中推断目标深度（depth_error = target - current => target = current + depth_error）
    # 使用众数来找到最常见的目标深度值
    inferred_target_depth = (df['depth'] + df['depth_error']).round(1).mode().iloc[0]
    print(f"✓ 推断目标深度: {inferred_target_depth} m")

    # 更新全局变量
    global TARGET_DEPTH
    TARGET_DEPTH = inferred_target_depth

    return df

def compute_statistics(df):
    """计算训练统计指标"""
    print_section("2. 训练统计")

    # 基本统计
    print("\n[奖励统计]")
    print(f"  平均奖励:     {df['reward_total'].mean():.3f}")
    print(f"  标准差:       {df['reward_total'].std():.3f}")
    print(f"  最大值:       {df['reward_total'].max():.3f}")
    print(f"  最小值:       {df['reward_total'].min():.3f}")
    print(f"  中位数:       {df['reward_total'].median():.3f}")

    print("\n[深度控制统计]")
    print(f"  平均深度误差: {df['depth_error'].abs().mean():.3f} m")
    print(f"  最小误差:     {df['depth_error'].abs().min():.3f} m")
    print(f"  最大误差:     {df['depth_error'].abs().max():.3f} m")

    # 计算收敛性能
    tolerance_01 = (df['depth_error'].abs() < 0.1).sum() / len(df) * 100
    tolerance_05 = (df['depth_error'].abs() < 0.5).sum() / len(df) * 100
    tolerance_10 = (df['depth_error'].abs() < 1.0).sum() / len(df) * 100

    print(f"\n[收敛性能]")
    print(f"  误差 < 0.1m:  {tolerance_01:.1f}% 的步数")
    print(f"  误差 < 0.5m:  {tolerance_05:.1f}% 的步数")
    print(f"  误差 < 1.0m:  {tolerance_10:.1f}% 的步数")

    print("\n[动作统计 - Stern]")
    if 'action_stern' in df.columns:
        print(f"  平均动作:     {df['action_stern'].mean():.3f}")
        print(f"  动作标准差:   {df['action_stern'].std():.3f}")
        print(f"  动作范围:     [{df['action_stern'].min():.3f}, {df['action_stern'].max():.3f}]")
    else:
        # 兼容旧格式（单一action列）
        print(f"  平均动作:     {df['action'].mean():.3f}")
        print(f"  动作标准差:   {df['action'].std():.3f}")
        print(f"  动作范围:     [{df['action'].min():.3f}, {df['action'].max():.3f}]")

    if 'action_bow' in df.columns:
        print("\n[动作统计 - Bow]")
        print(f"  平均动作:     {df['action_bow'].mean():.3f}")
        print(f"  动作标准差:   {df['action_bow'].std():.3f}")
        print(f"  动作范围:     [{df['action_bow'].min():.3f}, {df['action_bow'].max():.3f}]")

    # 计算奖励组件贡献（包含最大最小值和占比）
    # 🆕 2026-04-12: 添加新的3个奖励项
    components = ['reward_depth', 'reward_smooth', 'reward_energy', 'reward_pitch',
                 'reward_target_distance', 'reward_depth_stability', 'reward_pitch_stability']
    if 'reward_convergence' in df.columns:
        components.append('reward_convergence')

    component_stats = {}
    for comp in components:
        if comp in df.columns:
            component_stats[comp] = {
                'mean': float(df[comp].mean()),
                'min': float(df[comp].min()),
                'max': float(df[comp].max()),
                'std': float(df[comp].std())
            }

    # 计算各组件占总奖励的占比（按绝对值总和计算）
    total_abs_sum = float(sum(df[comp].abs().sum() for comp in components if comp in df.columns))
    component_ratios = {}
    for comp in components:
        if comp in df.columns:
            abs_sum = float(df[comp].abs().sum())
            component_ratios[comp] = (abs_sum / total_abs_sum * 100) if total_abs_sum > 0 else 0.0

    print("\n[奖励组件详细统计]")
    for comp in components:
        if comp not in component_stats:
            continue
        stats = component_stats[comp]
        ratio = component_ratios.get(comp, 0)
        print(f"  {comp}:")
        print(f"    平均值:     {stats['mean']:+.4f}")
        print(f"    最大值:     {stats['max']:+.4f}")
        print(f"    最小值:     {stats['min']:+.4f}")
        print(f"    标准差:     {stats['std']:.4f}")
        print(f"    占比:       {ratio:.1f}%")

    # 保存统计信息到JSON
    stats = {
        'training_info': TRAINING_INFO,
        'reward_stats': {
            'mean': float(df['reward_total'].mean()),
            'std': float(df['reward_total'].std()),
            'max': float(df['reward_total'].max()),
            'min': float(df['reward_total'].min()),
            'median': float(df['reward_total'].median())
        },
        'depth_control': {
            'mean_error_m': float(df['depth_error'].abs().mean()),
            'min_error_m': float(df['depth_error'].abs().min()),
            'max_error_m': float(df['depth_error'].abs().max()),
            'tolerance_01_pct': float(tolerance_01),
            'tolerance_05_pct': float(tolerance_05),
            'tolerance_10_pct': float(tolerance_10)
        },
        'action_stats': {
            'stern_mean': float(df['action_stern'].mean()) if 'action_stern' in df.columns else float(df['action'].mean()),
            'stern_std': float(df['action_stern'].std()) if 'action_stern' in df.columns else float(df['action'].std()),
            'stern_min': float(df['action_stern'].min()) if 'action_stern' in df.columns else float(df['action'].min()),
            'stern_max': float(df['action_stern'].max()) if 'action_stern' in df.columns else float(df['action'].max()),
            'bow_mean': float(df['action_bow'].mean()) if 'action_bow' in df.columns else None,
            'bow_std': float(df['action_bow'].std()) if 'action_bow' in df.columns else None,
            'bow_min': float(df['action_bow'].min()) if 'action_bow' in df.columns else None,
            'bow_max': float(df['action_bow'].max()) if 'action_bow' in df.columns else None,
        },
        'reward_components': component_stats,
        'reward_component_ratios': component_ratios
    }

    return df, stats

def plot_overview(df, output_dir):
    """绘制训练总览图（包含pitch分析）"""
    print_section("3. 绘制训练总览")

    has_pitch = 'pitch_deg' in df.columns

    if has_pitch:
        fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('DDPG Training Overview - 2024-03-09\n'
                 f'{TRAINING_INFO["total_steps"]:,} steps, {TRAINING_INFO["duration_minutes"]:.1f} min',
                 fontsize=16, fontweight='bold')

    # 计算移动平均窗口
    window = min(1000, len(df) // 50)

    # 1. 总奖励曲线
    ax = axes[0, 0]
    if window > 1:
        df['reward_ma'] = df['reward_total'].rolling(window=window).mean()
        ax.plot(df.index, df['reward_total'], alpha=0.2, color='blue', linewidth=0.3, label='Raw')
        ax.plot(df.index, df['reward_ma'], color='red', linewidth=2, label=f'MA({window})')
    else:
        ax.plot(df.index, df['reward_total'], color='blue', linewidth=0.5)
    ax.set_ylabel('Total Reward')
    ax.set_title('Total Reward Over Time')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)

    # 2. 深度误差曲线
    ax = axes[0, 1]
    if window > 1:
        df['depth_ma'] = df['depth_error'].abs().rolling(window=window).mean()
        ax.plot(df.index, df['depth_error'].abs(), alpha=0.2, color='orange', linewidth=0.3, label='Raw')
        ax.plot(df.index, df['depth_ma'], color='green', linewidth=2, label=f'MA({window})')
    else:
        ax.plot(df.index, df['depth_error'].abs(), color='orange', linewidth=0.5)
    ax.axhline(y=0.1, color='r', linestyle='--', alpha=0.5, label='Tolerance ±0.1m')
    ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Tolerance ±0.5m')
    ax.axhline(y=1.0, color='yellow', linestyle='--', alpha=0.5, label='Tolerance ±1.0m')
    ax.set_ylabel('Depth Error (m)')
    ax.set_title('Depth Control Error (Absolute Value)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. 动作曲线（2D动作空间）
    ax = axes[1, 0]
    if 'action_stern' in df.columns and 'action_bow' in df.columns:
        # 新格式：2D动作
        ax.plot(df.index, df['action_stern'], alpha=0.3, color='purple', linewidth=0.3, label='Stern')
        ax.plot(df.index, df['action_bow'], alpha=0.3, color='orange', linewidth=0.3, label='Bow')
        if window > 1:
            df['action_stern_ma'] = df['action_stern'].rolling(window=window).mean()
            df['action_bow_ma'] = df['action_bow'].rolling(window=window).mean()
            ax.plot(df.index, df['action_stern_ma'], color='purple', linewidth=2, label=f'Stern MA({window})')
            ax.plot(df.index, df['action_bow_ma'], color='orange', linewidth=2, label=f'Bow MA({window})')
    else:
        # 旧格式：1D动作（兼容）
        ax.plot(df.index, df['action'], alpha=0.3, color='purple', linewidth=0.3, label='Action')
        if window > 1:
            df['action_ma'] = df['action'].rolling(window=window).mean()
            ax.plot(df.index, df['action_ma'], color='purple', linewidth=2, label=f'MA({window})')

    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.axhline(y=1, color='r', linestyle='--', alpha=0.3, label='Max Down')
    ax.axhline(y=-1, color='b', linestyle='--', alpha=0.3, label='Max Up')
    ax.set_ylabel('Action [-1, 1]')
    ax.set_xlabel('Training Steps')
    ax.set_title('Vertical Thruster Control Signal')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. 深度曲线
    ax = axes[1, 1]
    ax.plot(df.index, df['depth'], alpha=0.3, color='cyan', linewidth=0.3, label='Depth')
    if window > 1:
        df['depth_val_ma'] = df['depth'].rolling(window=window).mean()
        ax.plot(df.index, df['depth_val_ma'], color='blue', linewidth=2, label=f'MA({window})')
    ax.axhline(y=TARGET_DEPTH, color='r', linestyle='--', alpha=0.5, label=f'Target ({TARGET_DEPTH}m)')
    ax.set_ylabel('Depth (m)')
    ax.set_xlabel('Training Steps')
    ax.set_title('AUV Depth Over Time')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    # 5. Pitch误差曲线（如果有数据）
    if has_pitch:
        ax = axes[2, 0]
        if window > 1:
            df['pitch_ma'] = df['pitch_deg'].abs().rolling(window=window).mean()
            ax.plot(df.index, df['pitch_deg'].abs(), alpha=0.2, color='red', linewidth=0.3, label='Raw')
            ax.plot(df.index, df['pitch_ma'], color='darkred', linewidth=2, label=f'MA({window})')
        else:
            ax.plot(df.index, df['pitch_deg'].abs(), color='red', linewidth=0.5)
        ax.axhline(y=1.0, color='g', linestyle=':', alpha=0.7, label='1° threshold')
        ax.axhline(y=10.0, color='r', linestyle='--', alpha=0.7, label='10° limit')
        ax.set_ylabel('Pitch Error (deg)')
        ax.set_xlabel('Training Steps')
        ax.set_title('Pitch Control Error (Absolute Value)')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

        # 6. Pitch分布直方图
        ax = axes[2, 1]
        ax.hist(df['pitch_deg'].values, bins=100, alpha=0.7, color='red', edgecolor='black')
        ax.axvline(x=0, color='k', linestyle='--', linewidth=2, label='Target (0°)')
        ax.axvline(x=1.0, color='g', linestyle=':', linewidth=1.5, label='±1°')
        ax.axvline(x=-1.0, color='g', linestyle=':', linewidth=1.5)
        ax.axvline(x=10.0, color='r', linestyle='--', linewidth=1.5, label='±10°')
        ax.axvline(x=-10.0, color='r', linestyle='--', linewidth=1.5)
        ax.set_xlabel('Pitch (deg)')
        ax.set_ylabel('Frequency')
        ax.set_title('Pitch Distribution')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_file = output_dir / "training_overview.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ 训练总览图已保存: {output_file}")

    return output_file

def plot_reward_components(df, output_dir):
    """绘制奖励组件分解图（包含收敛速度奖励和pitch奖励）"""
    print_section("4. 绘制奖励组件分解")

    # 检查是否有 reward_convergence 列
    has_convergence = 'reward_convergence' in df.columns

    # 使用2x3布局以容纳5个组件
    if has_convergence:
        fig, axes = plt.subplots(2, 3, figsize=(20, 10))
        fig.suptitle('Reward Components Analysis (Including Convergence & Pitch Reward)',
                     fontsize=16, fontweight='bold')
        components = [
            ('reward_depth', 'Depth Error Reward', 'green'),
            ('reward_smooth', 'Action Smoothness Reward', 'blue'),
            ('reward_energy', 'Energy Penalty', 'orange'),
            ('reward_pitch', 'Pitch Penalty', 'red'),
            ('reward_convergence', 'Convergence Reward', 'purple')
        ]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Reward Components Analysis', fontsize=16, fontweight='bold')
        components = [
            ('reward_depth', 'Depth Error Reward', 'green'),
            ('reward_smooth', 'Action Smoothness Reward', 'blue'),
            ('reward_energy', 'Energy Penalty', 'orange'),
            ('reward_pitch', 'Pitch Penalty', 'red')
        ]

    window = min(1000, len(df) // 50)

    for idx, (col, title, color) in enumerate(components):
        if col not in df.columns:
            continue

        if has_convergence:
            row = idx // 3
            col_idx = idx % 3
            ax = axes[row, col_idx]
        else:
            row = idx // 2
            col_idx = idx % 2
            ax = axes[row, col_idx]

        ax.plot(df.index, df[col], alpha=0.2, color=color, linewidth=0.3, label='Raw')
        if window > 1:
            df[f'{col}_ma'] = df[col].rolling(window=window).mean()
            ax.plot(df.index, df[f'{col}_ma'], color=color, linewidth=2, label=f'MA({window})')

        ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
        ax.set_ylabel('Reward')
        if idx >= len(components) - (3 if has_convergence else 2):
            ax.set_xlabel('Training Steps')
        ax.set_title(title)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    # 隐藏未使用的子图
    if has_convergence:
        for idx in range(len(components), 6):
            row = idx // 3
            col_idx = idx % 3
            axes[row, col_idx].set_visible(False)

    plt.tight_layout()

    output_file = output_dir / "reward_components.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ 奖励组件图已保存: {output_file}")

    return output_file

def plot_performance_distribution(df, output_dir):
    """绘制性能分布图（包含pitch分析）"""
    print_section("5. 绘制性能分布")

    has_pitch = 'pitch_deg' in df.columns
    if has_pitch:
        fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Performance Distribution Analysis', fontsize=16, fontweight='bold')

    # 1. 深度误差分布直方图
    ax = axes[0, 0]
    ax.hist(df['depth_error'].values, bins=100, alpha=0.7, color='orange', edgecolor='black')
    ax.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Target')
    ax.axvline(x=0.1, color='g', linestyle=':', linewidth=1.5, label='±0.1m')
    ax.axvline(x=-0.1, color='g', linestyle=':', linewidth=1.5)
    ax.set_xlabel('Depth Error (m)')
    ax.set_ylabel('Frequency')
    ax.set_title('Depth Error Distribution')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # 2. Pitch误差分布直方图（如果有数据）
    ax = axes[0, 1]
    if has_pitch:
        ax.hist(df['pitch_deg'].abs().values, bins=100, alpha=0.7, color='red', edgecolor='black')
        ax.axvline(x=1.0, color='g', linestyle=':', linewidth=1.5, label='1° threshold')
        ax.axvline(x=10.0, color='r', linestyle='--', linewidth=1.5, label='10° limit')
        ax.set_xlabel('Pitch Error (deg)')
        ax.set_ylabel('Frequency')
        ax.set_title('Pitch Error Distribution (Absolute Value)')
        ax.legend(loc='upper right')
    else:
        # 兼容旧数据：显示动作分布
        if 'action_stern' in df.columns and 'action_bow' in df.columns:
            ax.hist(df['action_stern'].values, bins=100, alpha=0.4, color='purple', edgecolor='black', label='Stern')
            ax.hist(df['action_bow'].values, bins=100, alpha=0.4, color='orange', edgecolor='black', label='Bow')
        else:
            ax.hist(df['action'].values, bins=100, alpha=0.7, color='purple', edgecolor='black')
        ax.axvline(x=0, color='k', linestyle='-', linewidth=2, label='Zero')
        ax.set_xlabel('Action Value')
        ax.set_ylabel('Frequency')
        ax.set_title('Action Distribution')
        ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # 3. 奖励分布箱线图（增加pitch项）
    ax = axes[1, 0]
    reward_data = [
        df['reward_total'].values,
        df['reward_depth'].values,
        df['reward_smooth'].values,
        df['reward_energy'].values
    ]
    reward_labels = ['Total', 'Depth', 'Smooth', 'Energy']
    colors_box = ['blue', 'green', 'orange', 'red']

    if has_pitch and 'reward_pitch' in df.columns:
        reward_data.append(df['reward_pitch'].values)
        reward_labels.append('Pitch')
        colors_box.append('purple')

    bp = ax.boxplot(reward_data, tick_labels=reward_labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_ylabel('Reward Value')
    ax.set_title('Reward Distribution (Box Plot)')
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)

    # 4. 深度误差演化（时间分段）
    ax = axes[1, 1]
    n_segments = 5
    segment_size = len(df) // n_segments

    segment_depth_errors = []
    segment_pitch_errors = []
    segment_labels = []

    for i in range(n_segments):
        start_idx = i * segment_size
        end_idx = (i + 1) * segment_size if i < n_segments - 1 else len(df)
        segment_df = df.iloc[start_idx:end_idx]

        segment_depth_errors.append(segment_df['depth_error'].abs().mean())
        if has_pitch:
            segment_pitch_errors.append(segment_df['pitch_deg'].abs().mean())
        percentage = (i + 1) * 20
        segment_labels.append(f'{percentage}%')

    x = np.arange(n_segments)
    width = 0.35
    bars1 = ax.bar(x - width/2, segment_depth_errors, width,
                   color='orange', alpha=0.7, edgecolor='black', label='Depth Error')

    if has_pitch:
        # 创建第二个Y轴显示pitch误差
        ax2 = ax.twinx()
        bars2 = ax2.bar(x + width/2, segment_pitch_errors, width,
                        color='red', alpha=0.7, edgecolor='black', label='Pitch Error')
        ax2.set_ylabel('Mean Pitch Error (deg)', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        ax2.legend(loc='upper right')

    ax.set_xticks(x)
    ax.set_xticklabels(segment_labels)
    ax.set_ylabel('Mean Depth Error (m)', color='orange')
    ax.set_title('Performance Evolution Over Training')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')

    # 5. Pitch演化详细图（如果有数据）
    if has_pitch:
        ax = axes[2, 0]
        window = min(1000, len(df) // 50)
        if window > 1:
            df['pitch_ma'] = df['pitch_deg'].abs().rolling(window=window).mean()
            ax.plot(df.index, df['pitch_deg'].abs(), alpha=0.2, color='red', linewidth=0.3, label='Raw')
            ax.plot(df.index, df['pitch_ma'], color='darkred', linewidth=2, label=f'MA({window})')
        else:
            ax.plot(df.index, df['pitch_deg'].abs(), color='red', linewidth=0.5)
        ax.axhline(y=1.0, color='g', linestyle=':', alpha=0.7, label='1° threshold')
        ax.axhline(y=10.0, color='r', linestyle='--', alpha=0.7, label='10° limit')
        ax.set_ylabel('Pitch Error (deg)')
        ax.set_xlabel('Training Steps')
        ax.set_title('Pitch Error Evolution Over Training')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    # 6. 隐藏或显示占位图
    if has_pitch:
        ax = axes[2, 1]
        ax.text(0.5, 0.5, 'Pitch Analysis\nComplete', ha='center', va='center',
                fontsize=14, color='gray', transform=ax.transAxes)
        ax.set_visible(False)  # 隐藏多余的子图

    plt.tight_layout()

    output_file = output_dir / "performance_distribution.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ 性能分布图已保存: {output_file}")

    return output_file

def plot_time_series_analysis(df, output_dir):
    """绘制时间序列详细分析（最后10个episode的depth_error和pitch_deg）"""
    print_section("6. 绘制时间序列详细分析")

    has_pitch = 'pitch_deg' in df.columns

    # 识别episode边界（episode_step从大数变回1表示新episode开始）
    df['is_new_episode'] = df['episode_step'] == 1

    # 为每个episode分配编号
    df['episode_num'] = df['is_new_episode'].cumsum()

    # 获取episode编号列表
    episode_nums = df['episode_num'].unique()
    num_episodes = len(episode_nums)
    num_to_plot = min(10, num_episodes)  # 最多画10个episode

    print(f"  总episode数: {num_episodes}")
    print(f"  将绘制最后 {num_to_plot} 个 episode")

    # 提取最后N个episode的数据
    last_episodes = episode_nums[-num_to_plot:]
    df_last = df[df['episode_num'].isin(last_episodes)].copy()

    # 为每个episode创建相对步数（1-5000）
    df_last['relative_step'] = df_last.groupby('episode_num').cumcount() + 1

    if has_pitch:
        fig, axes = plt.subplots(2, 1, figsize=(18, 10))
    else:
        fig, axes = plt.subplots(1, 1, figsize=(18, 6))
        axes = [axes]
    fig.suptitle(f'Detailed Time Series Analysis (Last {num_to_plot} Episodes)',
                 fontsize=16, fontweight='bold')

    # 颜色映射（10种颜色）
    colors = plt.cm.tab10(np.linspace(0, 1, num_to_plot))

    # 1. 深度误差
    ax = axes[0]
    for idx, ep_num in enumerate(last_episodes):
        ep_data = df_last[df_last['episode_num'] == ep_num]
        ax.plot(ep_data['relative_step'], ep_data['depth_error'],
                alpha=0.6, color=colors[idx], linewidth=1.0, label=f'Ep {ep_num}')

    ax.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Target')
    ax.axhline(y=0.1, color='g', linestyle=':', linewidth=1.5, label='±0.1m')
    ax.axhline(y=-0.1, color='g', linestyle=':', linewidth=1.5)
    ax.axhline(y=0.5, color='orange', linestyle=':', linewidth=1, label='±0.5m')
    ax.axhline(y=-0.5, color='orange', linestyle=':', linewidth=1)
    ax.set_ylabel('Depth Error (m)')
    ax.set_title('Depth Error (Target - Current)')
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 5000)
    ax.set_ylim(-6, 6)

    # 2. Pitch误差（如果有数据）
    if has_pitch:
        ax = axes[1]
        for idx, ep_num in enumerate(last_episodes):
            ep_data = df_last[df_last['episode_num'] == ep_num]
            ax.plot(ep_data['relative_step'], ep_data['pitch_deg'],
                    alpha=0.6, color=colors[idx], linewidth=1.0, label=f'Ep {ep_num}')

        ax.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Target (0°)')
        ax.axhline(y=1.0, color='g', linestyle=':', linewidth=1.5, label='±1° threshold')
        ax.axhline(y=-1.0, color='g', linestyle=':', linewidth=1.5)
        ax.axhline(y=10.0, color='r', linestyle='--', linewidth=1.5, label='±10° limit')
        ax.axhline(y=-10.0, color='r', linestyle='--', linewidth=1.5)
        ax.set_ylabel('Pitch (deg)')
        ax.set_xlabel('Episode Steps')
        ax.set_title('Pitch Angle Over Episodes')
        ax.legend(loc='upper right', fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 5000)
        ax.set_ylim(-15, 15)
    else:
        axes[0].set_xlabel('Episode Steps')

    plt.tight_layout()

    output_file = output_dir / "time_series_detail.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ 时间序列详细图已保存: {output_file}")

    return output_file

def generate_summary_report(stats, output_dir):
    """生成文本总结报告"""
    print_section("7. 生成总结报告")

    report = []
    report.append("=" * 70)
    report.append("DDPG TRAINING SUMMARY REPORT")
    report.append("=" * 70)
    report.append("")

    # 训练信息
    report.append("[TRAINING INFORMATION]")
    report.append(f"  Date:           {TRAINING_INFO['date']}")
    report.append(f"  Start Time:     {TRAINING_INFO['start_time']}")
    report.append(f"  End Time:       {TRAINING_INFO['end_time']}")
    report.append(f"  Duration:       {TRAINING_INFO['duration_minutes']:.1f} minutes")
    report.append(f"  Algorithm:      {TRAINING_INFO['algorithm']}")
    report.append(f"  Total Steps:    {TRAINING_INFO['total_steps']:,}")
    report.append("")

    # 超参数
    report.append("[HYPERPARAMETERS]")
    # 安全格式化函数
    def fmt(value, format_type=''):
        if isinstance(value, (int, float)):
            if format_type == ',':
                return f"{value:,}"
            return str(value)
        return value if value != 'TBD' else 'N/A'

    report.append(f"  Learning Rate:  {fmt(TRAINING_INFO['learning_rate'])}")
    report.append(f"  Buffer Size:    {fmt(TRAINING_INFO['buffer_size'], ',')}")
    report.append(f"  Batch Size:     {fmt(TRAINING_INFO['batch_size'])}")
    report.append(f"  Gamma:          {fmt(TRAINING_INFO['gamma'])}")
    report.append(f"  Tau:            {fmt(TRAINING_INFO['tau'])}")
    report.append(f"  Noise:          {fmt(TRAINING_INFO['noise'])}")
    report.append(f"  Buoyancy Comp:  {fmt(TRAINING_INFO['buoyancy_compensation'])}")
    report.append("")

    # 性能指标
    report.append("[PERFORMANCE METRICS]")
    report.append(f"  Mean Reward:    {stats['reward_stats']['mean']:.3f}")
    report.append(f"  Std Reward:     {stats['reward_stats']['std']:.3f}")
    report.append(f"  Max Reward:     {stats['reward_stats']['max']:.3f}")
    report.append(f"  Mean Error:     {stats['depth_control']['mean_error_m']:.3f} m")
    report.append(f"  < 0.1m Tolerance: {stats['depth_control']['tolerance_01_pct']:.1f}%")
    report.append(f"  < 0.5m Tolerance: {stats['depth_control']['tolerance_05_pct']:.1f}%")
    report.append(f"  < 1.0m Tolerance: {stats['depth_control']['tolerance_10_pct']:.1f}%")
    report.append("")

    # 动作统计
    if 'bow_mean' in stats['action_stats'] and 'stern_mean' in stats['action_stats']:
        report.append("[ACTION STATISTICS]")
        report.append(f"  Stern - Mean:    {stats['action_stats']['stern_mean']:.3f}")
        report.append(f"  Stern - Std:     {stats['action_stats']['stern_std']:.3f}")
        report.append(f"  Stern - Range:   [{stats['action_stats']['stern_min']:.3f}, {stats['action_stats']['stern_max']:.3f}]")
        report.append(f"  Bow - Mean:     {stats['action_stats']['bow_mean']:.3f}")
        report.append(f"  Bow - Std:      {stats['action_stats']['bow_std']:.3f}")
        report.append(f"  Bow - Range:    [{stats['action_stats']['bow_min']:.3f}, {stats['action_stats']['bow_max']:.3f}]")
        report.append("")
    else:
        report.append("[ACTION STATISTICS]")
        report.append(f"  Mean Action:    {stats['action_stats']['stern_mean']:.3f}")
        report.append(f"  Std Action:     {stats['action_stats']['stern_std']:.3f}")
        report.append(f"  Action Range:   [{stats['action_stats']['stern_min']:.3f}, {stats['action_stats']['stern_max']:.3f}]")
        report.append("")

    # 奖励组件
    report.append("[REWARD COMPONENTS]")
    for comp, comp_stats in stats['reward_components'].items():
        ratio = stats['reward_component_ratios'].get(comp, 0)
        report.append(f"  {comp}:")
        report.append(f"    Mean:     {comp_stats['mean']:+.4f}")
        report.append(f"    Max:      {comp_stats['max']:+.4f}")
        report.append(f"    Min:      {comp_stats['min']:+.4f}")
        report.append(f"    Std:      {comp_stats['std']:.4f}")
        report.append(f"    Ratio:    {ratio:.1f}%")
        report.append("")

    report.append("=" * 70)
    report.append("END OF REPORT")
    report.append("=" * 70)

    report_text = "\n".join(report)
    print(report_text)

    # 保存报告
    report_file = output_dir / "training_summary.txt"
    with open(report_file, 'w') as f:
        f.write(report_text)
    print(f"\n✓ 总结报告已保存: {report_file}")

    # 保存JSON统计
    stats_file = output_dir / "training_stats.json"
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"✓ 统计数据已保存: {stats_file}")

    return report_file, stats_file

def main():
    """主函数"""
    print("\n" + "="*70)
    print("  DDPG TRAINING DATA ANALYSIS - 2024-03-09")
    print("="*70)

    # 创建输出目录（使用CSV文件名作为子文件夹名）
    csv_basename = Path(REWARD_LOG_PATH).stem  # 去掉.csv后缀
    OUTPUT_DIR = Path("/home/jacobi/ros2_ws/src/auv_training/plot") / csv_basename
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n✓ 输出目录: {OUTPUT_DIR}")

    # 加载数据
    df = load_data()

    # 计算统计
    df, stats = compute_statistics(df)

    # 生成可视化
    print("\n[生成可视化图表]")
    plot_overview(df, OUTPUT_DIR)
    plot_reward_components(df, OUTPUT_DIR)
    plot_performance_distribution(df, OUTPUT_DIR)
    plot_time_series_analysis(df, OUTPUT_DIR)

    # 生成报告
    report_file, stats_file = generate_summary_report(stats, OUTPUT_DIR)

    print("\n" + "="*70)
    print("  ANALYSIS COMPLETE")
    print("="*70)
    print(f"\n所有文件已保存到: {OUTPUT_DIR}")
    print(f"  1. training_overview.png - 训练总览")
    print(f"  2. reward_components.png - 奖励组件分析")
    print(f"  3. performance_distribution.png - 性能分布")
    print(f"  4. time_series_detail.png - 时间序列详细分析")
    print(f"  5. training_summary.txt - 文本总结报告")
    print(f"  6. training_stats.json - 统计数据（JSON格式）")
    print("")

if __name__ == "__main__":
    main()
