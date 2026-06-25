"""数据加载模块"""

import numpy as np
import pandas as pd
import pickle
import torch
from pathlib import Path
from typing import Dict

from .config import Config


def load_scalers() -> Dict:
    """加载标准化器"""
    scalers_path = Path(__file__).parent.parent.parent / 'data' / 'processed' / '北山水库数据2_已归一化_scalers.pkl'
    with open(scalers_path, 'rb') as f:
        return pickle.load(f)


def load_data(config: Config) -> Dict:
    """加载并准备数据"""
    data_path = Path(__file__).parent.parent.parent / 'data' / 'processed' / '北山水库数据2_已归一化.csv'
    
    print(f"\n[数据加载]")
    print(f"  文件: {data_path.name}")
    
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    print(f"  数据量: {len(df)} 行")
    print(f"  时间范围: {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")
    
    feature_cols = config.feature_cols
    features = df[feature_cols].values
    target = df[config.target_col].values
    timestamps = df['timestamp'].values
    
    print(f"  特征数: {len(feature_cols)}")
    
    # 创建序列
    X_list, y_list, time_list = [], [], []
    for i in range(len(df) - config.n_past - config.n_future + 1):
        X_list.append(features[i:i + config.n_past])
        y_list.append(target[i + config.n_past:i + config.n_past + config.n_future])
        time_list.append(timestamps[i + config.n_past])
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # 划分数据集（80%训练，10%验证，10%测试）
    n = len(X)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    
    data = {
        'X_train': torch.FloatTensor(X[:train_end]),
        'y_train': torch.FloatTensor(y[:train_end]),
        'X_val': torch.FloatTensor(X[train_end:val_end]),
        'y_val': torch.FloatTensor(y[train_end:val_end]),
        'X_test': torch.FloatTensor(X[val_end:]),
        'y_test': torch.FloatTensor(y[val_end:]),
        'timestamps_test': time_list[val_end:],
        'feature_cols': feature_cols,
    }
    
    # 导出时序特征流数据到 results/data
    project_root = Path(__file__).parent.parent.parent
    results_data_dir = project_root / 'results' / 'data'
    results_data_dir.mkdir(parents=True, exist_ok=True)

    n_samples, n_past, n_features = X.shape
    n_future = y.shape[1]

    feature_col_names = []
    for lag in range(config.n_past):
        offset = config.n_past - lag
        for feat in feature_cols:
            feature_col_names.append(f't-{offset}_{feat}')

    target_col_names = [f'y_t+{i+1}' for i in range(n_future)]

    records = []
    for i in range(n_samples):
        row = {
            '样本索引': i + 1,
            '预测起始时间': time_list[i],
        }

        x_flat = X[i].reshape(-1)
        for col_name, value in zip(feature_col_names, x_flat):
            row[col_name] = float(value)

        for j, col_name in enumerate(target_col_names):
            row[col_name] = float(y[i, j])

        records.append(row)

    ts_df = pd.DataFrame(records)
    ts_df['预测起始时间'] = pd.to_datetime(ts_df['预测起始时间']).dt.strftime('%Y-%m-%d %H:%M:%S')
    ts_output_path = results_data_dir / '04_时序特征流数据.csv'
    ts_df.to_csv(ts_output_path, index=False, encoding='utf-8-sig')

    print(f"  序列: X={X.shape}, y={y.shape}")
    print(f"  划分: 训练{train_end} / 验证{val_end-train_end} / 测试{n-val_end}")
    
    return data
