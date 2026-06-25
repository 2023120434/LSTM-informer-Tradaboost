"""
LSTM-Informer 溶解氧预测

使用: python scripts/main.py
"""

import sys
import os
import torch
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from optimization import Config, get_optimized_config, load_data, Trainer, evaluate
from models.lstm_informer import LSTMInformerSimple


def main():
    print("=" * 60)
    print("LSTM-Informer 溶解氧预测")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[环境] 设备: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # 配置
    config = get_optimized_config()
    print(f"\n[配置]")
    print(f"  历史长度: {config.n_past}, 预测长度: {config.n_future}")
    print(f"  模型: d={config.d_model}, heads={config.n_heads}, e_layers={config.e_layers}")
    
    # 加载数据
    data = load_data(config)
    n_features = len(config.feature_cols)
    
    # 固定随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # 创建模型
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
        dropout=config.dropout
    ).to(device)
    
    # 训练
    trainer = Trainer(model, config, device)
    model = trainer.train(data, verbose=True)
    
    # 评估
    metrics = evaluate(model, data, config, device, verbose=True)
    
    print("\n" + "=" * 60)
    print(f"完成! R² = {metrics['r2']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
