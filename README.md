# 溶解氧预测系统 (LSTM-Informer)

基于 **LSTM-Informer 混合模型** 的水质溶解氧预测系统。

## 性能指标

| 指标 | 数值 |
|------|------|
| **R²** | **0.7450** |
| **RMSE** | 1.03 mg/L |
| **MAE** | 0.81 mg/L |

## 快速开始

```bash
# 运行训练和预测
python scripts/main.py
```

输出结果保存在 `results/predictions/` 目录。

## 项目结构

```
LSTM_Informer/
├── scripts/
│   ├── main.py                 # 主运行文件
│   └── optimization/           # 核心模块
│       ├── config.py           # 模型配置
│       ├── data.py             # 数据加载
│       ├── trainer.py          # 训练器
│       ├── evaluate.py         # 评估与后处理
│       └── postprocess.py      # 后处理器
├── models/
│   └── lstm_informer.py        # LSTM-Informer模型
├── data/
│   └── processed/              # 预处理数据
├── results/
│   └── predictions/            # 预测结果
└── checkpoints/
    └── best_model.pth          # 最佳模型权重
```

## 模型配置

| 参数 | 值 |
|------|-----|
| 历史长度 | 36 步 |
| 预测长度 | 1 步 |
| 模型维度 | 64 |
| 注意力头 | 4 |
| 编码器层 | 2 |
| 解码器层 | 1 |

## 后处理方法

采用 **分段线性校正 + 高斯平滑**：
- 30段分位数划分
- 高斯平滑 σ=0.68
- 范围约束 [4.0, 25.0] mg/L

## 数据说明

- 数据来源：北山水库
- 时间范围：2022-11-03 ~ 2023-09-19
- 采样间隔：4小时
- 特征：水温、pH、电导率、浊度、高锰酸盐指数、氨氮、总磷、总氮

## 依赖

- Python 3.9+
- PyTorch 2.0+
- NumPy, Pandas, Scikit-learn, SciPy