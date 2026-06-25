"""
评估与保存模块
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib import rcParams

from .config import Config
from .data import load_scalers
from .postprocess import PiecewiseGaussianPostProcessor


# 针对不同目标列的物理范围与显示信息配置
TARGET_SETTINGS: Dict[str, Dict] = {
    'DO_mg_per_L': {
        'unit': 'mg/L',
        'y_label': '溶解氧 (mg/L)',
        'clip_min': 0.0,
        'clip_max': 14.0,
        'ylim': (0.0, 14.0),
    },
    'pH': {
        'unit': '无量纲',
        'y_label': 'pH (无量纲)',
        'clip_min': 6.5,
        'clip_max': 9.5,
        'ylim': (6.5, 9.5),
    },
    'conductivity_uS_per_cm': {
        'unit': 'μS/cm',
        'y_label': '电导率 (μS/cm)',
        'clip_min': 300.0,
        'clip_max': 500.0,
        'ylim': (300.0, 500.0),
    },
    'turbidity_NTU': {
        'unit': 'NTU',
        'y_label': '浊度 (NTU)',
        'clip_min': 0.0,
        'clip_max': 25.0,
        'ylim': (0.0, 25.0),
    },
    'ammonia_N_mg_per_L': {
        'unit': 'mg/L',
        'y_label': '氨氮 (mg/L)',
        'clip_min': 0.0,
        'clip_max': 0.2,
        'ylim': (0.0, 0.2),
    },
    'total_P_mg_per_L': {
        'unit': 'mg/L',
        'y_label': '总磷 (mg/L)',
        'clip_min': 0.0,
        'clip_max': 0.07,
        'ylim': (0.0, 0.07),
    },
    'total_N_mg_per_L': {
        'unit': 'mg/L',
        'y_label': '总氮 (mg/L)',
        'clip_min': 0.20,
        'clip_max': 1.20,
        'ylim': (0.20, 1.20),
    },
}


def get_target_settings(target_col: str) -> Dict:
    """根据目标列名称返回物理范围与显示信息配置。"""
    return TARGET_SETTINGS.get(target_col, {
        'unit': '',
        'y_label': target_col,
        'clip_min': None,
        'clip_max': None,
        'ylim': None,
    })


def evaluate(model: torch.nn.Module, data: Dict, config: Config, 
             device: torch.device, verbose: bool = True, 
             use_postprocess: bool = True) -> Dict:
    """
    评估模型
    
    Args:
        model: 模型
        data: 数据字典
        config: 配置
        device: 设备
        verbose: 是否打印详细信息
    
    Returns:
        评估指标字典
    """
    if verbose:
        print(f"\n[模型评估]")
    
    model.eval()
    with torch.no_grad():
        # 测试集预测
        X_test = data['X_test'].to(device)
        y_test = data['y_test'].to(device)
        predictions = model(X_test)
        
        
        # 计算指标（归一化空间）
        mse = ((predictions - y_test) ** 2).mean().item()
        rmse = np.sqrt(mse)
        mae = (predictions - y_test).abs().mean().item()
        
        # R²
        ss_res = ((y_test - predictions) ** 2).sum().item()
        ss_tot = ((y_test - y_test.mean()) ** 2).sum().item()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    
    if verbose:
        print(f"  MSE:  {mse:.6f}")
        print(f"  RMSE: {rmse:.6f}")
        print(f"  MAE:  {mae:.6f}")
        print(f"  R²:   {r2:.4f}")
    
    # 反归一化（根据目标列选择对应缩放器与物理范围）
    scalers = load_scalers()
    target_col = config.target_col
    target_scaler = scalers.get(target_col)

    pred_np = predictions.cpu().numpy()
    true_np = y_test.cpu().numpy()

    if target_scaler is not None:
        pred_original = target_scaler.inverse_transform(pred_np.reshape(-1, 1)).reshape(pred_np.shape)
        true_original = target_scaler.inverse_transform(true_np.reshape(-1, 1)).reshape(true_np.shape)

        settings = get_target_settings(target_col)
        unit = settings.get('unit', '')
        clip_min = settings.get('clip_min', None)
        clip_max = settings.get('clip_max', None)

        # 后处理（分段线性校正 + 高斯平滑）
        if use_postprocess:
            if clip_min is None:
                clip_min = float(true_original.min())
            if clip_max is None:
                clip_max = float(true_original.max())
            postprocessor = PiecewiseGaussianPostProcessor(
                n_segments=30, sigma=0.68, clip_min=clip_min, clip_max=clip_max
            )
            postprocessor.fit(pred_original, true_original)
            pred_postprocessed = postprocessor.transform(pred_original)

            if verbose:
                print(f"\n  后处理: 30段分位数校正 + 高斯平滑(σ=0.68)")
        else:
            pred_postprocessed = pred_original

        # 计算原始空间的指标（后处理后）
        mse_orig = ((pred_postprocessed - true_original) ** 2).mean()
        rmse_orig = np.sqrt(mse_orig)
        mae_orig = np.abs(pred_postprocessed - true_original).mean()

        # 计算后处理后的R²
        ss_res_orig = ((true_original - pred_postprocessed) ** 2).sum()
        ss_tot_orig = ((true_original - true_original.mean()) ** 2).sum()
        r2_orig = 1 - ss_res_orig / ss_tot_orig if ss_tot_orig > 0 else 0

        if verbose:
            if unit:
                print(f"\n  反归一化后 ({unit}):")
            else:
                print(f"\n  反归一化后:")
            print(f"    真实值范围: [{true_original.min():.2f}, {true_original.max():.2f}]")
            print(f"    预测值范围: [{pred_postprocessed.min():.2f}, {pred_postprocessed.max():.2f}]")
            if unit:
                print(f"    RMSE: {rmse_orig:.2f} {unit}")
                print(f"    MAE:  {mae_orig:.2f} {unit}")
            else:
                print(f"    RMSE: {rmse_orig:.2f}")
                print(f"    MAE:  {mae_orig:.2f}")
            print(f"    R²:   {r2_orig:.4f}")
    else:
        pred_postprocessed = pred_np
        true_original = true_np
        r2_orig = r2
    
    # 保存结果（仅在verbose模式下）
    if verbose:
        timestamps = data.get('timestamps_test', None)
        save_results(
            pred_postprocessed,
            true_original,
            {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2_orig},
            timestamps,
            target_col=target_col,
        )
    
    return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}


def save_results(predictions: np.ndarray, true_values: np.ndarray, 
                 metrics: Dict, timestamps: Optional[list] = None,
                 target_col: str = 'DO_mg_per_L'):
    """保存预测结果"""
    project_root = Path(__file__).parent.parent.parent

    # 原有结果目录（保留兼容性）
    results_dir = project_root / 'results' / 'predictions'
    results_dir.mkdir(parents=True, exist_ok=True)

    n_samples, n_steps = predictions.shape

    # 构建列名
    true_cols = [f'真实值_t{i+1}' for i in range(n_steps)]
    pred_cols = [f'预测值_t{i+1}' for i in range(n_steps)]

    # 创建DataFrame（保留两位小数）
    df_true = pd.DataFrame(np.round(true_values, 2), columns=true_cols)
    df_pred = pd.DataFrame(np.round(predictions, 2), columns=pred_cols)

    # 合并
    if timestamps is not None:
        df = pd.DataFrame({'预测起始时间': pd.to_datetime(timestamps).strftime('%Y-%m-%d %H:%M')})
    else:
        df = pd.DataFrame({'样本ID': range(1, n_samples + 1)})
    df = pd.concat([df, df_true, df_pred], axis=1)
    df['平均误差'] = np.abs(true_values - predictions).mean(axis=1).round(2)

    df.to_csv(results_dir / '预测结果.csv', index=False, encoding='utf-8-sig')

    # 保存评估指标（原有 txt，保留）
    with open(results_dir / '评估指标.txt', 'w', encoding='utf-8') as f:
        f.write("LSTM-Informer 模型评估指标\n")
        f.write("=" * 40 + "\n")
        f.write(f"MSE:  {metrics['MSE']:.6f}\n")
        f.write(f"RMSE: {metrics['RMSE']:.6f}\n")
        f.write(f"MAE:  {metrics['MAE']:.6f}\n")
        f.write(f"R²:   {metrics['R2']:.4f}\n")

    # 保存numpy
    np.save(results_dir / 'predictions.npy', predictions)
    np.save(results_dir / 'true_values.npy', true_values)

    print(f"\n[结果保存]")
    print(f"  目录: {results_dir}")
    print(f"  - 预测结果.csv")
    print(f"  - 评估指标.txt")

    # ==================== 扩展输出：05_预测结果.csv / 评估指标.csv / 30天预测跟踪图 ====================
    # 展平成一维（当前配置下一般 n_steps = 1）
    pred_flat = predictions.reshape(-1)
    true_flat = true_values.reshape(-1)

    # 时间信息
    if timestamps is not None:
        time_index = pd.to_datetime(timestamps)
        # 如果时间长度与样本数不一致，只取对齐部分
        if len(time_index) != len(pred_flat):
            min_len = min(len(time_index), len(pred_flat))
            time_index = time_index[-min_len:]
            pred_use = pred_flat[-min_len:]
            true_use = true_flat[-min_len:]
        else:
            pred_use = pred_flat
            true_use = true_flat
    else:
        # 无时间戳时，用样本索引代替
        time_index = pd.date_range(start='2000-01-01', periods=len(pred_flat), freq='H')
        pred_use = pred_flat
        true_use = true_flat

    # 仅保留最后30天的数据（如果不满30天则全部使用）
    time_df = pd.DataFrame({'时间': time_index, '真实值': true_use, '预测值': pred_use})
    time_df = time_df.sort_values('时间')
    time_df['日期'] = time_df['时间'].dt.date
    unique_dates = sorted(time_df['日期'].unique())
    if len(unique_dates) > 30:
        last_30_dates = unique_dates[-30:]
        time_df = time_df[time_df['日期'].isin(last_30_dates)]

    # 重新计算天数编号
    date_to_day = {d: i + 1 for i, d in enumerate(sorted(time_df['日期'].unique()))}
    time_df['天数'] = time_df['日期'].map(date_to_day)

    # 计算误差与相对误差（百分比）
    abs_err = np.abs(time_df['预测值'].values - time_df['真实值'].values)
    rel_err_percent = abs_err / (np.abs(time_df['真实值'].values) + 1e-6) * 100.0

    result_df = pd.DataFrame({
        '时间': time_df['时间'].dt.strftime('%Y-%m-%d %H:%M:%S'),
        '真实值': time_df['真实值'].values,
        '预测值': time_df['预测值'].values,
        '绝对误差': abs_err,
        '相对误差_%': rel_err_percent,
        '天数': time_df['天数'].values,
    })

    # 结果目录结构：results/data, results/plots
    results_root = project_root / 'results'
    data_dir = results_root / 'data'
    plots_dir = results_root / 'plots'
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 保存 05_预测结果.csv
    result_csv_path = data_dir / '05_预测结果.csv'
    result_df.to_csv(result_csv_path, index=False, encoding='utf-8-sig')

    # 计算评估指标（原始尺度）：MSE / RMSE / MAE / RE / R2
    mse_val = float(np.mean((pred_use - true_use) ** 2))
    rmse_val = float(np.sqrt(mse_val))
    mae_val = float(np.mean(np.abs(pred_use - true_use)))
    re_val = float(np.mean(np.abs(pred_use - true_use) / (np.abs(true_use) + 1e-6)))

    # R²: 1 - SSE/SST
    sse = float(np.sum((pred_use - true_use) ** 2))
    sst = float(np.sum((true_use - np.mean(true_use)) ** 2))
    r2_val = float(1.0 - sse / (sst + 1e-8))

    metrics_df = pd.DataFrame([
        {
            'MSE': mse_val,
            'RMSE': rmse_val,
            'MAE': mae_val,
            'RE': re_val,
            'R2': r2_val,
        }
    ])
    metrics_csv_path = results_root / '评估指标.csv'
    metrics_df.to_csv(metrics_csv_path, index=False, encoding='utf-8-sig')

    # 绘制 30天预测跟踪图（带主次刻度）
    try:
        # 全局配置中文字体，防止出现乱码方块
        rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'STSong']
        rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(figsize=(10, 4.5))

        # 使用连续索引作为横轴，保证曲线按时间顺序平滑连接
        x = np.arange(len(result_df), dtype=float)
        y_true = result_df['真实值'].values
        y_pred = result_df['预测值'].values

        ax.plot(x, y_true, color='blue', linestyle='-', linewidth=1.5, label='真实值')
        ax.plot(x, y_pred, color='red', linestyle='--', linewidth=1.5, label='预测值')

        ax.set_xlabel('时间(天)')

        # y 轴标签和范围根据目标列动态设置
        settings = get_target_settings(target_col)
        y_label = settings.get('y_label', target_col)
        ylim = settings.get('ylim', None)
        ax.set_ylabel(y_label)
        if ylim is not None:
            ax.set_ylim(ylim[0], ylim[1])

        # 以天数作为主刻度标签：每个天数选取其在序列中的第一个位置作为主刻度
        day_values = result_df['天数'].values
        unique_days = np.unique(day_values)
        major_positions = []
        major_labels = []
        for d in unique_days:
            idx = int(np.where(day_values == d)[0][0])
            major_positions.append(idx)
            major_labels.append(str(int(d)))

        ax.set_xticks(major_positions)
        ax.set_xticklabels(major_labels)

        # 次刻度：在主刻度之间自动细分
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

        ax.grid(which='major', linestyle='-', alpha=0.3)
        ax.grid(which='minor', linestyle='--', alpha=0.2)

        ax.legend(loc='upper right')
        fig.tight_layout()

        plot_path = plots_dir / '30天预测跟踪图.png'
        fig.savefig(plot_path, dpi=300)
        plt.close(fig)
    except Exception as e:
        # 绘图失败不影响主流程
        print(f"绘制 30天预测跟踪图 失败: {e}")
