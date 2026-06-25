"""模型配置模块"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    """模型配置"""
    
    # 数据参数
    n_past: int = 36
    n_future: int = 1
    # 目标列：默认预测电导率，可通过修改此字段切换到其它水质指标
    target_col: str = 'total_P_mg_per_L'
    feature_cols: List[str] = field(default_factory=lambda: [
        'water_temp_C', 'pH', 'conductivity_uS_per_cm', 'turbidity_NTU',
        'permanganate_index_mg_per_L', 'ammonia_N_mg_per_L',
        'total_P_mg_per_L', 'total_N_mg_per_L'
    ])
    
    # 模型结构参数
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    e_layers: int = 2
    d_layers: int = 1
    lstm_hidden: int = 64
    lstm_layers: int = 1
    
    # 训练参数
    dropout: float = 0.1
    batch_size: int = 32
    epochs: int = 150
    lr: float = 0.001
    patience: int = 30
    use_scheduler: bool = False
    
    @property
    def n_features(self) -> int:
        return len(self.feature_cols)


def get_optimized_config(level: str = 'best') -> Config:
    """获取配置"""
    return Config()
