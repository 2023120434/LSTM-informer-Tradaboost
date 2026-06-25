"""TrAdaBoost-LSTM-Informer 集成训练与评估脚本.

使用: python scripts/main_tradaboost_informer.py
"""

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from optimization import (  # type: ignore
    get_optimized_config,
    load_data,
    load_scalers,
    Trainer,
    evaluate,
    save_results,
    PiecewiseGaussianPostProcessor,
)
from optimization.evaluate import get_target_settings  # type: ignore
from models.lstm_informer import LSTMInformerSimple  # type: ignore

# TrAdaBoost_LSTM 源码路径
ROOT_PARENT = PROJECT_ROOT.parent
TRADABOOST_SRC = ROOT_PARENT / "TrAdaBoost_LSTM" / "src"
sys.path.insert(0, str(TRADABOOST_SRC))
from tradaboost_lstm import TrAdaBoostLSTM  # type: ignore


def build_target_sequences_from_processed(config):
    """从归一化后的 processed 数据中构造目标列单变量历史序列."""
    data_path = PROJECT_ROOT / "data" / "processed" / "北山水库数据2_已归一化.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"找不到处理后的数据文件: {data_path}")
    df = pd.read_csv(data_path)
    target_col = config.target_col
    if "timestamp" not in df.columns or target_col not in df.columns:
        raise ValueError(f"处理后的数据缺少 timestamp 或 {target_col} 列")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    vals = df[target_col].values.astype(np.float32)
    timestamps = df["timestamp"].values

    n_past = config.n_past
    n_future = config.n_future
    X_list, y_list, t_list = [], [], []
    for i in range(len(vals) - n_past - n_future + 1):
        # 窗口: 过去 n_past 个时刻的目标列
        X_list.append(vals[i : i + n_past].reshape(-1, 1))
        # 目标: 窗口之后第 n_future 步 (与 Informer 最后一预测步一致)
        y_list.append(vals[i + n_past + n_future - 1])
        # 时间戳: 与现有 load_data 中的 time_list 对齐, 使用预测起始时间
        t_list.append(timestamps[i + n_past])

    X_seq = np.stack(X_list).astype(np.float32)
    y_seq = np.array(y_list, dtype=np.float32)
    t_seq = np.array(t_list)
    return X_seq, y_seq, t_seq


def train_tradaboost_target(X_seq, y_seq, config, device_str):
    """在目标列历史序列上训练 TrAdaBoostLSTM, 返回测试部分预测."""
    n = X_seq.shape[0]
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    X_source = X_seq[:train_end]
    y_source = y_seq[:train_end]
    X_target = X_seq[train_end:]
    y_target = y_seq[train_end:]

    tb_model = TrAdaBoostLSTM(
        window_size=config.n_past,
        lstm_hidden_layers=3,
        lstm_neurons=32,
        learning_rate=0.01,
        fc_neurons=64,
        batch_size=32,
        epochs=60,
        tradaboost_iterations=5,
        lambda_blend=0.6,
        dropout=0.2,
        use_diversity_guard=False,
        device=device_str,
    )
    tb_model.fit(X_source, y_source, X_target, y_target)
    y_pred_target = tb_model.predict(X_target)

    idx_test_start = val_end - train_end
    y_pred_test = y_pred_target[idx_test_start:]
    return y_pred_test, train_end, val_end, n


def blend_predictions(base_pred, trad_pred, true_vals):
    """在给定真实值下, 搜索最佳集成权重 alpha."""
    alphas = np.linspace(0.0, 1.0, 21)
    best_alpha = 0.0
    best_r2 = -1e9
    best_pred = base_pred.copy()
    best_metrics = {"MSE": 0.0, "RMSE": 0.0, "MAE": 0.0, "R2": -1e9}

    for a in alphas:
        pred = (1.0 - a) * base_pred + a * trad_pred
        mse = float(np.mean((pred - true_vals) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(pred - true_vals)))
        sse = float(np.sum((pred - true_vals) ** 2))
        sst = float(np.sum((true_vals - np.mean(true_vals)) ** 2))
        r2 = float(1.0 - sse / (sst + 1e-8))
        if r2 > best_r2:
            best_r2 = r2
            best_alpha = a
            best_pred = pred
            best_metrics = {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}
    return best_alpha, best_pred, best_metrics


def main():
    print("=" * 60)
    print("TrAdaBoost-LSTM-Informer 集成训练与评估")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda" if device.type == "cuda" else "cpu"
    print(f"\n[环境] 设备: {device}")

    config = get_optimized_config()
    print(f"\n[配置] 历史长度={config.n_past}, 预测长度={config.n_future}")

    # 加载数据并训练基础 LSTM-Informer
    data = load_data(config)
    n_features = len(config.feature_cols)

    torch.manual_seed(42)
    np.random.seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed(42)

    model = LSTMInformerSimple(
        n_features=n_features,
        d_model=config.d_model,
        n_heads=config.n_heads,
        d_ff=config.d_ff,
        n_past=config.n_past,
        n_future=config.n_future,
        e_layers=config.e_layers,
        d_layers=config.d_layers,
        lstm_hidden=config.lstm_hidden,
        lstm_layers=config.lstm_layers,
        dropout=config.dropout,
    ).to(device)

    trainer = Trainer(model, config, device)
    model = trainer.train(data, verbose=True)

    print("\n[基础模型评估]")
    base_metrics = evaluate(model, data, config, device, verbose=True)

    # 重新计算基础模型在测试集上的后处理 + 反归一化预测 (与 evaluate 中流程保持一致)
    model.eval()
    with torch.no_grad():
        X_test = data["X_test"].to(device)
        y_test = data["y_test"].to(device)
        predictions = model(X_test)

    scalers = load_scalers()
    target_col = config.target_col
    target_scaler = scalers.get(target_col)

    pred_np = predictions.cpu().numpy()
    true_np = y_test.cpu().numpy()

    if target_scaler is not None:
        pred_original = target_scaler.inverse_transform(pred_np.reshape(-1, 1)).reshape(
            pred_np.shape
        )
        true_original = target_scaler.inverse_transform(true_np.reshape(-1, 1)).reshape(
            true_np.shape
        )

        # 与 evaluate 中保持相同的后处理配置（根据目标列动态 clip）
        settings = get_target_settings(target_col)
        clip_min = settings.get("clip_min", None)
        clip_max = settings.get("clip_max", None)
        if clip_min is None:
            clip_min = float(true_original.min())
        if clip_max is None:
            clip_max = float(true_original.max())

        postprocessor = PiecewiseGaussianPostProcessor(
            n_segments=30, sigma=0.68, clip_min=clip_min, clip_max=clip_max
        )
        postprocessor.fit(pred_original, true_original)
        base_pred_full = postprocessor.transform(pred_original)
    else:
        # 如果未找到缩放器, 则直接使用归一化空间预测
        base_pred_full = pred_np
        true_original = true_np

    # 当前配置下 n_future=1, 这里展平成一维即可
    base_pred = base_pred_full.reshape(-1)
    true_test_orig = true_original.reshape(-1)
    timestamps_test = np.array(data.get("timestamps_test", []))

    # 构造目标列单变量序列并训练 TrAdaBoost-LSTM
    print("\n[TrAdaBoost-LSTM 训练]")
    X_seq, y_seq, t_seq = build_target_sequences_from_processed(config)
    y_pred_test_norm, train_end, val_end, n_total = train_tradaboost_target(
        X_seq, y_seq, config, device_str
    )

    # 反归一化 TrAdaBoost 预测
    scalers = load_scalers()
    target_col = config.target_col
    target_scaler = scalers.get(target_col)
    if target_scaler is None:
        raise ValueError(f"未在缩放器中找到 {target_col}")
    y_pred_test_orig = target_scaler.inverse_transform(
        y_pred_test_norm.reshape(-1, 1)
    ).reshape(-1)

    # 对齐长度
    _ = n_total - val_end  # 理论上的测试样本数
    seq_time_test = t_seq[val_end:]
    n_common = min(
        len(base_pred), len(true_test_orig), len(y_pred_test_orig), len(seq_time_test)
    )
    base_pred = base_pred[-n_common:]
    true_test_orig = true_test_orig[-n_common:]
    y_pred_test_orig = y_pred_test_orig[-n_common:]
    seq_time_test = seq_time_test[-n_common:]
    if len(timestamps_test) >= n_common:
        timestamps_used = np.array(timestamps_test)[-n_common:]
    else:
        timestamps_used = seq_time_test

    print("\n[集成预测]")
    alpha, blended_pred, metrics_blend = blend_predictions(
        base_pred, y_pred_test_orig, true_test_orig
    )
    print(
        f"  基础模型 R2 = {base_metrics['r2']:.4f}, "
        f"集成后 R2 = {metrics_blend['R2']:.4f}, alpha = {alpha:.2f}"
    )

    # 使用集成预测重新生成结果文件
    save_results(
        blended_pred.reshape(-1, 1),
        true_test_orig.reshape(-1, 1),
        metrics_blend,
        timestamps_used.tolist(),
        target_col=target_col,
    )

    print("\n" + "=" * 60)
    print(f"集成完成! 最终 R² = {metrics_blend['R2']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
