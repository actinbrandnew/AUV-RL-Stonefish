#!/usr/bin/env python3
"""
AUV深度控制测试数据分析脚本（通用版）
支持：PID测试（RLTest）和 DDPG测试（DDPGTest）

功能：
1. 读取CSV文件（time, depth, action）
2. 绘制深度随时间变化图（含稳态分析）
3. 绘制动作随时间变化图
4. 绘制洋流扰动曲线
5. 生成控制效果分析报告（聚焦稳态性能）

用法：
  python analyze_test_results.py                    # 分析最新的测试文件
  python analyze_test_results.py <csv_file>         # 分析指定文件
  python analyze_test_results.py --all              # 分析所有未处理的文件
  python analyze_test_results.py --compare <dir1> <dir2>  # 对比两个测试结果
"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from pathlib import Path

# 设置字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 配置
# ============================================================================

# 测试数据目录
SCRIPT_DIR = Path(__file__).parent
DATA_DIRS = {
    'PID': SCRIPT_DIR / 'RLTest' / 'TestData',
    'DDPG': SCRIPT_DIR / 'DDPGEvalTest' / 'TestData',
}

# 测试模式定义
TEST_MODES = {
    0: {"name": "手动模式", "target": None},
    1: {"name": "无洋流-目标7m", "target": 7.0},
    2: {"name": "无洋流-目标2m", "target": 2.0},
    3: {"name": "随机大扰动-目标7m", "target": 7.0},
    4: {"name": "随机小扰动-目标7m", "target": 7.0},
}

# 稳态分析参数
TOLERANCE = 0.5              # 容差范围 [m]
SETTLING_DURATION = 6     # 调节时间判定：连续在容差内的时长 [s]
SAMPLING_RATE = 20           # 默认采样频率 [Hz]


# ============================================================================
# 工具函数
# ============================================================================

def find_all_csv_files():
    """查找所有CSV文件"""
    csv_files = []
    for controller_type, data_dir in DATA_DIRS.items():
        if data_dir.exists():
            for f in data_dir.glob("*.csv"):
                # 排除扰动文件
                if not f.name.startswith("perturbation_"):
                    csv_files.append((f, controller_type))

    # 按修改时间排序（最新的在前）
    csv_files.sort(key=lambda x: x[0].stat().st_mtime, reverse=True)
    return csv_files


def find_latest_csv():
    """查找最新的CSV文件"""
    csv_files = find_all_csv_files()
    return csv_files[0] if csv_files else (None, None)


def parse_filename(filename):
    """从文件名解析控制器类型和测试模式"""
    name = Path(filename).stem
    controller_type = "Unknown"
    mode_num = -1
    mode_name = name

    # 判断控制器类型
    if "RLTest" in str(filename) or "PID" in str(filename):
        controller_type = "PID"
    elif "DDPG" in str(filename):
        controller_type = "DDPG"

    # 解析测试模式
    if "Testmode" in name:
        try:
            mode_str = name.split("_")[0].replace("Testmode", "")
            mode_num = int(mode_str)
            mode_info = TEST_MODES.get(mode_num, {"name": f"模式{mode_num}", "target": None})
            mode_name = mode_info["name"]
        except ValueError:
            pass
    elif "Manual" in name:
        mode_num = 0
        mode_name = "手动模式"

    return controller_type, mode_num, mode_name


def get_target_depth(mode_num):
    """根据模式编号获取目标深度"""
    mode_info = TEST_MODES.get(mode_num, {"name": "未知", "target": None})
    return mode_info["target"]


def find_perturbation_file(control_csv):
    """查找对应的扰动数据文件"""
    control_path = Path(control_csv)
    data_dir = control_path.parent

    # 尝试查找扰动文件
    perturb_files = list(data_dir.glob("perturbation_*.csv"))

    if not perturb_files:
        return None

    # 从控制文件名提取时间戳
    control_name = control_path.stem
    control_time = None
    for part in control_name.split("_"):
        if len(part) == 15 and part[:8].isdigit():  # YYYYMMDD_HHMMSS
            control_time = part
            break

    if control_time is None:
        # 返回最新的扰动文件
        return max(perturb_files, key=lambda f: f.stat().st_mtime)

    # 找时间最接近的扰动文件
    best_match = None
    best_diff = float('inf')

    for pf in perturb_files:
        pf_name = pf.stem
        for part in pf_name.split("_"):
            if len(part) == 15 and part[:8].isdigit():
                diff = abs(int(part) - int(control_time))
                if diff < best_diff:
                    best_diff = diff
                    best_match = pf
                break

    return best_match


def load_perturbation_data(perturb_file):
    """加载扰动数据"""
    if perturb_file is None or not Path(perturb_file).exists():
        return None

    try:
        df = pd.read_csv(perturb_file)
        if 'time' in df.columns and 'horizontal_velocity' in df.columns and 'vertical_velocity' in df.columns:
            return df
    except Exception as e:
        print(f"读取扰动文件失败: {e}")

    return None


# ============================================================================
# 分析函数
# ============================================================================

def calculate_settling_time(df, target_depth, tolerance=TOLERANCE, settling_duration=SETTLING_DURATION):
    """
    计算调节时间：首次连续settling_duration秒在容差范围内的时间点

    返回：(settling_time, settling_index) 或 (None, None)
    """
    if target_depth is None:
        return None, None

    error = (target_depth - df['depth']).abs()
    in_tolerance = error < tolerance

    # 计算采样间隔
    dt = df['time'].diff().mean()
    if np.isnan(dt) or dt <= 0:
        dt = 1.0 / SAMPLING_RATE

    # 计算需要连续多少个点
    points_needed = max(1, int(settling_duration / dt))

    # 滑动窗口检测
    for i in range(len(df) - points_needed + 1):
        if in_tolerance.iloc[i:i + points_needed].all():
            settling_time = df['time'].iloc[i]
            settling_index = i
            return settling_time, settling_index

    return None, None


def analyze_control_performance(df, target_depth=None):
    """分析控制效果（聚焦稳态性能）"""
    results = {}

    # 基本统计
    results['total_time'] = df['time'].max() - df['time'].min()
    results['sample_count'] = len(df)
    results['sampling_rate'] = results['sample_count'] / results['total_time'] if results['total_time'] > 0 else 0
    results['tolerance'] = TOLERANCE

    # 计算采样间隔
    dt = df['time'].diff().mean()
    results['dt'] = dt if not np.isnan(dt) else 1.0 / SAMPLING_RATE

    # 动作统计（全时段）- 支持单action和双action格式
    if 'action' in df.columns:
        # PID格式：单action列
        results['action_mean'] = df['action'].mean()
        results['action_std'] = df['action'].std()
        results['action_min'] = df['action'].min()
        results['action_max'] = df['action'].max()
        action_col = 'action'
    elif 'action_stern' in df.columns and 'action_bow' in df.columns:
        # DDPG格式：双action列
        results['action_stern_mean'] = df['action_stern'].mean()
        results['action_stern_std'] = df['action_stern'].std()
        results['action_bow_mean'] = df['action_bow'].mean()
        results['action_bow_std'] = df['action_bow'].std()
        # 计算综合action（均值）
        df['action_combined'] = (df['action_stern'] + df['action_bow']) / 2
        results['action_mean'] = df['action_combined'].mean()
        results['action_std'] = df['action_combined'].std()
        results['action_min'] = df['action_combined'].min()
        results['action_max'] = df['action_combined'].max()
        action_col = 'action_combined'
    else:
        action_col = None

    # 动作变化率（平滑度）
    if action_col is not None:
        action_diff = df[action_col].diff().abs()
        mean_diff = action_diff.mean()
        results['action_smoothness'] = 1.0 / (1.0 + mean_diff) if not np.isnan(mean_diff) else 1.0

        # 计算能量消耗（动作平方积分）
        results['energy'] = (df[action_col] ** 2).sum() * results['dt']

    # 全局深度统计
    results['depth_mean'] = df['depth'].mean()
    results['depth_std'] = df['depth'].std()
    results['depth_min'] = df['depth'].min()
    results['depth_max'] = df['depth'].max()
    results['depth_range'] = results['depth_max'] - results['depth_min']

    # 如果有目标深度，计算误差统计
    if target_depth is not None:
        df = df.copy()  # 避免修改原数据
        df['error'] = target_depth - df['depth']
        results['target_depth'] = target_depth

        # ====== 计算调节时间 ======
        settling_time, settling_idx = calculate_settling_time(df, target_depth)
        results['settling_time'] = settling_time
        results['settling_idx'] = settling_idx

        # ====== 全时段统计（用于对比） ======
        results['full_error_mean'] = df['error'].mean()
        results['full_error_std'] = df['error'].std()
        results['full_rmse'] = np.sqrt((df['error'] ** 2).mean())

        # ====== 稳态统计（从调节时间开始） ======
        if settling_idx is not None:
            steady_df = df.iloc[settling_idx:]  # 调节后的数据

            results['steady_depth_mean'] = steady_df['depth'].mean()
            results['steady_depth_std'] = steady_df['depth'].std()
            results['steady_depth_min'] = steady_df['depth'].min()
            results['steady_depth_max'] = steady_df['depth'].max()
            results['steady_depth_range'] = results['steady_depth_max'] - results['steady_depth_min']

            results['steady_error_mean'] = steady_df['error'].mean()
            results['steady_error_std'] = steady_df['error'].std()
            results['steady_rmse'] = np.sqrt((steady_df['error'] ** 2).mean())
            results['steady_mae'] = steady_df['error'].abs().mean()

            # 稳态时间
            results['steady_time'] = results['total_time'] - settling_time

            # 稳态期间的动作统计
            results['steady_action_mean'] = steady_df['action'].mean()
            results['steady_action_std'] = steady_df['action'].std()

            # 判断是否收敛
            results['is_settled'] = True
        else:
            # 未收敛，使用全时段数据
            results['steady_depth_mean'] = df['depth'].mean()
            results['steady_depth_std'] = df['depth'].std()
            results['steady_depth_min'] = df['depth'].min()
            results['steady_depth_max'] = df['depth'].max()
            results['steady_depth_range'] = results['depth_range']
            results['steady_error_mean'] = results['full_error_mean']
            results['steady_error_std'] = results['full_error_std']
            results['steady_rmse'] = results['full_rmse']
            results['steady_mae'] = df['error'].abs().mean()
            results['steady_time'] = results['total_time']
            results['steady_action_mean'] = results['action_mean']
            results['steady_action_std'] = results['action_std']
            results['is_settled'] = False

        # 计算超调量（调节前）
        initial_depth = df['depth'].iloc[0]
        if settling_idx is not None and settling_idx > 0:
            transient_df = df.iloc[:settling_idx]
            if target_depth > initial_depth:  # 目标是更深
                overshoot = transient_df['depth'].max() - target_depth
            else:  # 目标是更浅
                overshoot = target_depth - transient_df['depth'].min()
        else:
            overshoot = 0
        results['overshoot'] = max(0, overshoot)
        results['overshoot_percent'] = (results['overshoot'] / abs(target_depth)) * 100 if target_depth != 0 else 0

    return results


def plot_results(df, results, output_dir, controller_type, mode_name, perturb_df=None):
    """绘制结果图（4行subplot：深度、动作、pitch、扰动）"""

    # 检查是否有pitch数据
    has_pitch = 'pitch' in df.columns

    # 根据是否有扰动数据和pitch数据决定子图数量
    n_subplots = 3  # 至少3个：深度、动作、pitch或扰动
    if perturb_df is not None and has_pitch:
        n_subplots = 4
    elif perturb_df is not None or has_pitch:
        n_subplots = 3
    else:
        n_subplots = 2

    fig, axes = plt.subplots(n_subplots, 1, figsize=(14, 4 + 3 * n_subplots))

    if n_subplots == 1:
        axes = [axes]
    elif n_subplots == 2:
        axes = [axes[0], axes[1]]

    fig.suptitle(f'{controller_type} Control Test - {mode_name}', fontsize=14, fontweight='bold')

    t_min, t_max = df['time'].min(), df['time'].max()

    # ========== 子图1：深度随时间变化 ==========
    ax1 = axes[0]
    ax1.plot(df['time'], df['depth'], 'b-', linewidth=1.5, label='Actual Depth')

    if 'target_depth' in results:
        target = results['target_depth']
        tol = results['tolerance']

        # 目标线
        ax1.axhline(y=target, color='r', linestyle='--', linewidth=2, label=f'Target: {target:.1f}m')

        # 容差带
        ax1.fill_between(df['time'], target - tol, target + tol,
                         alpha=0.2, color='green', label=f'Tolerance: +/-{tol}m')

        # 调节时间垂直线
        if results.get('settling_time') is not None:
            ax1.axvline(x=results['settling_time'], color='orange', linestyle=':', linewidth=2,
                        label=f'Settling Time: {results["settling_time"]:.2f}s')

        # 稳态range水平线（最大最小值）
        if results.get('is_settled', False) and results.get('settling_idx') is not None:
            steady_min = results['steady_depth_min']
            steady_max = results['steady_depth_max']
            settling_idx = results['settling_idx']

            # 从调节时间开始画稳态range线
            ax1.hlines([steady_max, steady_min], df['time'].iloc[settling_idx], t_max,
                       colors='purple', linestyles='-.', linewidths=1.5,
                       label=f'Steady Range: [{steady_min:.2f}, {steady_max:.2f}]m')

    ax1.set_xlabel('Time (s)', fontsize=11)
    ax1.set_ylabel('Depth (m)', fontsize=11)
    ax1.set_title('Depth vs Time', fontsize=12)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(t_min, t_max)

    # 统计信息文本框
    if 'target_depth' in results:
        stats_lines = [
            f"Steady Mean: {results['steady_depth_mean']:.3f}m",
            f"Steady Std: {results['steady_depth_std']:.4f}m",
            f"Steady Range: {results['steady_depth_range']:.3f}m",
            f"Steady RMSE: {results['steady_rmse']:.4f}m",
        ]
        if results.get('settling_time') is not None:
            stats_lines.insert(0, f"Settling Time: {results['settling_time']:.2f}s")
        if not results.get('is_settled', False):
            stats_lines = ["WARNING: Not settled!"] + stats_lines
    else:
        stats_lines = [
            f"Mean: {results['depth_mean']:.3f}m",
            f"Std: {results['depth_std']:.4f}m",
            f"Range: {results['depth_range']:.3f}m",
        ]

    bbox_color = 'lightyellow' if results.get('is_settled', True) else 'lightcoral'
    ax1.text(0.02, 0.98, '\n'.join(stats_lines), transform=ax1.transAxes, fontsize=9,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor=bbox_color, alpha=0.8))

    # ========== 子图2：控制动作 ==========
    ax2 = axes[1]

    # 根据CSV格式选择action数据
    if 'action' in df.columns:
        # PID格式：单action列
        ax2.plot(df['time'], df['action'], 'g-', linewidth=1.0, alpha=0.8, label='Control Action')
        fill_color = 'blue'
        action_label = 'Control Action'
    elif 'action_stern' in df.columns and 'action_bow' in df.columns:
        # DDPG格式：双action列
        ax2.plot(df['time'], df['action_stern'], 'g-', linewidth=1.0, alpha=0.7, label='Stern Action')
        ax2.plot(df['time'], df['action_bow'], 'c-', linewidth=1.0, alpha=0.7, label='Bow Action')
        fill_color = 'orange'
        action_label = 'DDPG Actions'
    else:
        ax2.text(0.5, 0.5, 'No action data', transform=ax2.transAxes,
                ha='center', va='center', fontsize=12)
        action_label = None

    if action_label is not None:
        ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

        # 浮力补偿线 (0.27) - 仅对PID显示
        if controller_type == 'PID':
            BUOYANCY_COMP = 0.27
            ax2.axhline(y=BUOYANCY_COMP, color='purple', linestyle='--', linewidth=1.5,
                        label=f'Buoyancy Comp: {BUOYANCY_COMP}')

        # 调节时间垂直线（与子图1对齐）
        if 'target_depth' in results and results.get('settling_time') is not None:
            ax2.axvline(x=results['settling_time'], color='orange', linestyle=':', linewidth=2)

        # 填充区域（仅对单action）
        if 'action' in df.columns:
            ax2.fill_between(df['time'], 0, df['action'], alpha=0.3, color=fill_color)

        ax2.set_xlabel('Time (s)', fontsize=11)
        ax2.set_ylabel('Action', fontsize=11)
        ax2.set_title('Control Action vs Time', fontsize=12)
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(t_min, t_max)
        ax2.set_ylim(-1.1, 1.1)

        # 动作统计信息
        action_lines = [
            f"Mean: {results['action_mean']:+.4f}",
            f"Std: {results['action_std']:.4f}",
            f"Smoothness: {results['action_smoothness']:.3f}",
        ]
        if 'action_stern_mean' in results:
            action_lines.extend([
                f"Stern: {results['action_stern_mean']:+.4f}",
                f"Bow: {results['action_bow_mean']:+.4f}",
            ])
        if 'steady_action_mean' in results:
            action_lines.append(f"Steady Mean: {results['steady_action_mean']:+.4f}")

        ax2.text(0.02, 0.98, '\n'.join(action_lines), transform=ax2.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

    # ========== 子图3：Pitch角度（如果有数据）==========
    ax_idx = 2
    if has_pitch:
        ax3 = axes[ax_idx]
        ax3.plot(df['time'], df['pitch'], 'm-', linewidth=1.2, label='Pitch Angle')
        ax3.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

        # 目标pitch线（通常是0度）
        ax3.axhline(y=0, color='r', linestyle='--', linewidth=1.5, label='Target: 0°')

        # 调节时间垂直线
        if 'target_depth' in results and results.get('settling_time') is not None:
            ax3.axvline(x=results['settling_time'], color='orange', linestyle=':', linewidth=2)

        ax3.set_xlabel('Time (s)', fontsize=11)
        ax3.set_ylabel('Pitch (deg)', fontsize=11)
        ax3.set_title('Pitch Angle vs Time', fontsize=12)
        ax3.legend(loc='upper right', fontsize=8)
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(t_min, t_max)

        # Pitch统计信息
        pitch_mean = df['pitch'].mean()
        pitch_std = df['pitch'].std()
        pitch_min = df['pitch'].min()
        pitch_max = df['pitch'].max()

        pitch_lines = [
            f"Mean: {pitch_mean:+.2f}°",
            f"Std: {pitch_std:.2f}°",
            f"Range: [{pitch_min:+.1f}°, {pitch_max:+.1f}°]",
        ]
        ax3.text(0.02, 0.98, '\n'.join(pitch_lines), transform=ax3.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='plum', alpha=0.5))

        ax_idx += 1

    # ========== 子图4：洋流扰动 ==========
    if perturb_df is not None:
        ax4 = axes[ax_idx]

        ax4.plot(perturb_df['time'], perturb_df['horizontal_velocity'], 'b-',
                 linewidth=1.2, label='Horizontal Velocity', alpha=0.8)
        ax4.plot(perturb_df['time'], perturb_df['vertical_velocity'], 'r-',
                 linewidth=1.2, label='Vertical Velocity', alpha=0.8)
        ax4.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

        # 调节时间垂直线
        if 'target_depth' in results and results.get('settling_time') is not None:
            ax4.axvline(x=results['settling_time'], color='orange', linestyle=':', linewidth=2)

        ax4.set_xlabel('Time (s)', fontsize=11)
        ax4.set_ylabel('Velocity (m/s)', fontsize=11)
        ax4.set_title('Ocean Current Perturbation (OU Process)', fontsize=12)
        ax4.legend(loc='upper right', fontsize=8)
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim(t_min, t_max)

        # 扰动统计
        h_mean = perturb_df['horizontal_velocity'].mean()
        h_std = perturb_df['horizontal_velocity'].std()
        v_mean = perturb_df['vertical_velocity'].mean()
        v_std = perturb_df['vertical_velocity'].std()

        perturb_lines = [
            f"H: mean={h_mean:+.3f}, std={h_std:.3f} m/s",
            f"V: mean={v_mean:+.3f}, std={v_std:.3f} m/s",
        ]
        ax4.text(0.02, 0.98, '\n'.join(perturb_lines), transform=ax4.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.tight_layout()

    # 保存图像
    plot_path = output_dir / "analysis_plot.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return plot_path


def generate_report(results, controller_type, mode_name, csv_file, output_dir, perturb_file=None):
    """生成分析报告（聚焦稳态性能）"""
    report_path = output_dir / "analysis_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write(f"{controller_type} 控制测试分析报告\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据文件: {csv_file.name}\n")
        if perturb_file:
            f.write(f"扰动文件: {perturb_file.name}\n")
        f.write(f"测试模式: {mode_name}\n")
        f.write(f"控制器类型: {controller_type}\n\n")

        f.write("-" * 40 + "\n")
        f.write("基本统计\n")
        f.write("-" * 40 + "\n")
        f.write(f"测试时长: {results['total_time']:.2f} 秒\n")
        f.write(f"数据点数: {results['sample_count']}\n")
        f.write(f"采样频率: {results['sampling_rate']:.1f} Hz\n\n")

        if 'target_depth' in results:
            f.write("-" * 40 + "\n")
            f.write("稳态性能分析（收敛后）\n")
            f.write("-" * 40 + "\n")
            f.write(f"目标深度: {results['target_depth']:.2f} m\n")
            f.write(f"容差范围: +/-{results['tolerance']:.2f} m\n\n")

            # 收敛状态
            if results.get('is_settled', False):
                f.write(f"调节时间: {results['settling_time']:.2f} s\n")
                f.write(f"稳态时长: {results['steady_time']:.2f} s\n\n")

                f.write("稳态深度统计:\n")
                f.write(f"  稳态均值: {results['steady_depth_mean']:.4f} m\n")
                f.write(f"  稳态标准差: {results['steady_depth_std']:.4f} m\n")
                f.write(f"  稳态最小值: {results['steady_depth_min']:.4f} m\n")
                f.write(f"  稳态最大值: {results['steady_depth_max']:.4f} m\n")
                f.write(f"  稳态波动范围: {results['steady_depth_range']:.4f} m\n\n")

                f.write("稳态误差统计:\n")
                f.write(f"  稳态RMSE: {results['steady_rmse']:.4f} m\n")
                f.write(f"  稳态MAE: {results['steady_mae']:.4f} m\n")
                f.write(f"  稳态误差均值: {results['steady_error_mean']:+.4f} m\n")
                f.write(f"  稳态误差标准差: {results['steady_error_std']:.4f} m\n\n")

                f.write("稳态动作统计:\n")
                f.write(f"  稳态动作均值: {results['steady_action_mean']:+.4f}\n")
                f.write(f"  稳态动作标准差: {results['steady_action_std']:.4f}\n\n")
            else:
                f.write("WARNING: 未收敛！系统未能在容差范围内稳定。\n\n")
                f.write("全时段统计:\n")
                f.write(f"  深度均值: {results['depth_mean']:.4f} m\n")
                f.write(f"  深度标准差: {results['depth_std']:.4f} m\n")
                f.write(f"  全时段RMSE: {results['full_rmse']:.4f} m\n\n")

            # 超调量
            f.write("调节过程:\n")
            f.write(f"  超调量: {results['overshoot']:.4f} m ({results['overshoot_percent']:.1f}%)\n\n")

            # 全时段对比
            f.write("-" * 40 + "\n")
            f.write("全时段统计（对比参考）\n")
            f.write("-" * 40 + "\n")
            f.write(f"  全时段RMSE: {results['full_rmse']:.4f} m\n")
            f.write(f"  全时段误差均值: {results['full_error_mean']:+.4f} m\n")
            f.write(f"  全时段误差标准差: {results['full_error_std']:.4f} m\n\n")

        else:
            f.write("-" * 40 + "\n")
            f.write("深度控制性能\n")
            f.write("-" * 40 + "\n")
            f.write(f"平均深度: {results['depth_mean']:.3f} m\n")
            f.write(f"深度标准差: {results['depth_std']:.3f} m\n")
            f.write(f"深度范围: {results['depth_min']:.3f} ~ {results['depth_max']:.3f} m\n\n")

        f.write("-" * 40 + "\n")
        f.write("控制动作分析\n")
        f.write("-" * 40 + "\n")

        # 根据是否有双action列选择输出格式
        if 'action_stern_mean' in results:
            # DDPG格式：分别显示两个推进器
            f.write(f"Stern推进器:\n")
            f.write(f"  平均: {results['action_stern_mean']:+.4f}\n")
            f.write(f"  标准差: {results['action_stern_std']:.4f}\n")
            f.write(f"Bow推进器:\n")
            f.write(f"  平均: {results['action_bow_mean']:+.4f}\n")
            f.write(f"  标准差: {results['action_bow_std']:.4f}\n")
            f.write(f"综合动作（平均值）:\n")
            f.write(f"  平均: {results['action_mean']:+.4f}\n")
            f.write(f"  标准差: {results['action_std']:.4f}\n")
            f.write(f"  范围: {results['action_min']:+.4f} ~ {results['action_max']:+.4f}\n")
        else:
            # PID格式：单action列
            f.write(f"平均动作: {results['action_mean']:+.4f}\n")
            f.write(f"动作标准差: {results['action_std']:.4f}\n")
            f.write(f"动作范围: {results['action_min']:+.4f} ~ {results['action_max']:+.4f}\n")

        f.write(f"动作平滑度: {results['action_smoothness']:.4f} (越接近1越平滑)\n")
        f.write(f"能量消耗指标: {results['energy']:.4f}\n\n")

        # 评价
        if 'target_depth' in results and results.get('is_settled', False):
            f.write("-" * 40 + "\n")
            f.write("控制效果评价\n")
            f.write("-" * 40 + "\n")

            # 基于稳态RMSE评价
            if results['steady_rmse'] < 0.1:
                rating = "优秀"
            elif results['steady_rmse'] < 0.2:
                rating = "良好"
            elif results['steady_rmse'] < 0.3:
                rating = "一般"
            else:
                rating = "需要改进"

            f.write(f"综合评价: {rating}\n\n")

            # 详细分析
            f.write("详细分析:\n")

            if abs(results['steady_error_mean']) > 0.1:
                direction = "偏浅" if results['steady_error_mean'] > 0 else "偏深"
                f.write(f"- 稳态存在偏差（{direction}: {results['steady_error_mean']:+.3f}m）\n")
                if controller_type == "PID":
                    f.write("  建议: 调整浮力补偿或Ki参数\n")

            if results['steady_depth_range'] > 0.3:
                f.write(f"- 稳态波动较大（范围: {results['steady_depth_range']:.3f}m）\n")
                if controller_type == "PID":
                    f.write("  建议: 增加Kd或检查洋流扰动\n")

            if results['settling_time'] > 5.0:
                f.write(f"- 调节时间较长（{results['settling_time']:.2f}s）\n")
                if controller_type == "PID":
                    f.write("  建议: 适当增大Kp\n")

            if results['overshoot_percent'] > 10:
                f.write(f"- 超调量较大（{results['overshoot_percent']:.1f}%）\n")
                if controller_type == "PID":
                    f.write("  建议: 减小Kp或增加Kd\n")

            if results['action_smoothness'] < 0.8:
                f.write("- 动作抖动较大\n")

            if results['steady_rmse'] < 0.15:
                f.write("- 稳态控制精度很高，参数设置良好\n")

        f.write("\n" + "=" * 60 + "\n")

    return report_path


def analyze_single_file(csv_file, controller_type=None):
    """分析单个CSV文件"""
    csv_file = Path(csv_file)

    if not csv_file.exists():
        print(f"错误：文件不存在: {csv_file}")
        return None

    print(f"\n{'='*60}")
    print(f"分析文件: {csv_file.name}")
    print(f"{'='*60}")

    # 解析文件名
    detected_type, mode_num, mode_name = parse_filename(csv_file)
    if controller_type is None:
        controller_type = detected_type

    print(f"控制器类型: {controller_type}")
    print(f"测试模式: {mode_name}")

    # 获取目标深度
    target_depth = get_target_depth(mode_num)
    if target_depth:
        print(f"目标深度: {target_depth}m")

    # 读取CSV数据
    try:
        df = pd.read_csv(csv_file)
        print(f"数据行数: {len(df)}")
    except Exception as e:
        print(f"读取CSV失败: {e}")
        return None

    # 检查必需的列（支持PID和DDPG两种格式）
    # PID格式: time, depth, depth_error, thrust_stern, thrust_bow, control_signal
    # DDPG格式: time, depth, target_depth, action_stern, action_bow, pitch
    if 'action' in df.columns:
        # PID测试格式
        required_cols = ['time', 'depth', 'action']
        controller_format = 'pid'
    elif 'action_stern' in df.columns and 'action_bow' in df.columns:
        # DDPG测试格式（双推进器）
        required_cols = ['time', 'depth', 'action_stern', 'action_bow']
        controller_format = 'ddpg'
    else:
        print(f"错误：无法识别CSV格式")
        print(f"可用列: {list(df.columns)}")
        return None

    for col in required_cols:
        if col not in df.columns:
            print(f"错误：缺少必需的列: {col}")
            return None

    print(f"检测到格式: {controller_format}")
    if controller_format == 'ddpg' and 'target_depth' in df.columns:
        target_depth_from_csv = df['target_depth'].iloc[0]
        print(f"从CSV读取目标深度: {target_depth_from_csv} m")

    # 查找扰动数据
    perturb_file = find_perturbation_file(csv_file)
    perturb_df = None
    if perturb_file:
        print(f"扰动文件: {perturb_file.name}")
        perturb_df = load_perturbation_data(perturb_file)
        if perturb_df is not None:
            print(f"扰动数据行数: {len(perturb_df)}")

    # 创建输出目录
    output_dir = csv_file.parent / csv_file.stem
    output_dir.mkdir(exist_ok=True)
    print(f"输出目录: {output_dir}")

    # 分析控制性能
    print("\n正在分析控制性能...")
    results = analyze_control_performance(df, target_depth)

    # 绘制图表
    print("正在生成图表...")
    plot_path = plot_results(df, results, output_dir, controller_type, mode_name, perturb_df)

    # 生成报告
    print("正在生成分析报告...")
    report_path = generate_report(results, controller_type, mode_name, csv_file, output_dir, perturb_file)

    # 打印摘要
    print("\n" + "-" * 40)
    print("分析摘要")
    print("-" * 40)
    print(f"测试时长: {results['total_time']:.2f} 秒")

    if 'target_depth' in results:
        print(f"目标深度: {results['target_depth']:.2f} m")
        if results.get('settling_time') is not None:
            print(f"调节时间: {results['settling_time']:.2f} s")
            print(f"稳态均值: {results['steady_depth_mean']:.3f} m")
            print(f"稳态标准差: {results['steady_depth_std']:.4f} m")
            print(f"稳态RMSE: {results['steady_rmse']:.4f} m")
        else:
            print("WARNING: 未收敛！")

    print(f"\n输出文件:")
    print(f"  图表: {plot_path}")
    print(f"  报告: {report_path}")

    return {
        'csv_file': csv_file,
        'output_dir': output_dir,
        'plot_path': plot_path,
        'report_path': report_path,
        'results': results,
    }


def compare_results(result1, result2, label1="Test1", label2="Test2"):
    """对比两个测试结果"""
    print("\n" + "=" * 60)
    print("测试结果对比")
    print("=" * 60)

    r1, r2 = result1['results'], result2['results']

    print(f"\n{'指标':<30} {label1:<15} {label2:<15} {'差异':<15}")
    print("-" * 75)

    metrics = [
        ('测试时长 (s)', 'total_time', '.2f'),
        ('动作平滑度', 'action_smoothness', '.4f'),
        ('能量消耗', 'energy', '.4f'),
    ]

    if 'target_depth' in r1 and 'target_depth' in r2:
        metrics.extend([
            ('调节时间 (s)', 'settling_time', '.2f'),
            ('稳态均值 (m)', 'steady_depth_mean', '.4f'),
            ('稳态标准差 (m)', 'steady_depth_std', '.4f'),
            ('稳态RMSE (m)', 'steady_rmse', '.4f'),
            ('稳态波动范围 (m)', 'steady_depth_range', '.4f'),
            ('超调量 (m)', 'overshoot', '.4f'),
        ])

    for name, key, fmt in metrics:
        v1 = r1.get(key)
        v2 = r2.get(key)
        if v1 is not None and v2 is not None:
            diff = v2 - v1
            print(f"{name:<30} {v1:{fmt}}  {v2:{fmt}}  {diff:+{fmt}}")
        elif v1 is not None:
            print(f"{name:<30} {v1:{fmt}}  N/A  N/A")
        elif v2 is not None:
            print(f"{name:<30} N/A  {v2:{fmt}}  N/A")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='AUV深度控制测试数据分析工具')
    parser.add_argument('csv_file', nargs='?', help='要分析的CSV文件路径')
    parser.add_argument('--all', action='store_true', help='分析所有未处理的CSV文件')
    parser.add_argument('--compare', nargs=2, metavar=('FILE1', 'FILE2'),
                        help='对比两个测试结果')

    args = parser.parse_args()

    print("=" * 60)
    print("AUV深度控制测试数据分析工具")
    print("支持: PID测试 (RLTest) 和 DDPG测试 (DDPGTest)")
    print("聚焦稳态性能分析")
    print("=" * 60)

    if args.compare:
        # 对比模式
        file1, file2 = args.compare
        result1 = analyze_single_file(file1)
        result2 = analyze_single_file(file2)
        if result1 and result2:
            compare_results(result1, result2,
                            label1=Path(file1).stem,
                            label2=Path(file2).stem)

    elif args.all:
        # 分析所有文件
        csv_files = find_all_csv_files()
        if not csv_files:
            print("未找到任何CSV文件")
            return

        print(f"\n找到 {len(csv_files)} 个CSV文件")
        for csv_file, controller_type in csv_files:
            analyze_single_file(csv_file, controller_type)

    elif args.csv_file:
        # 分析指定文件
        analyze_single_file(args.csv_file)

    else:
        # 分析最新的文件
        csv_file, controller_type = find_latest_csv()
        if csv_file is None:
            print("\n未找到CSV文件")
            print("\n用法:")
            print("  python analyze_test_results.py <csv_file>   # 分析指定文件")
            print("  python analyze_test_results.py --all        # 分析所有文件")
            print("  python analyze_test_results.py --compare <f1> <f2>  # 对比两个结果")
            return

        analyze_single_file(csv_file, controller_type)

    print("\n" + "=" * 60)
    print("分析完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
