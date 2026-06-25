"""后处理模块 - 分段线性校正 + 高斯平滑"""

import numpy as np
from typing import List, Optional
from scipy import ndimage
from sklearn.linear_model import LinearRegression


class PiecewiseGaussianPostProcessor:
    """
    分段线性校正 + 高斯平滑后处理器
    
    用训练集拟合分段线性模型，应用到测试集，最后高斯平滑
    """
    
    def __init__(self, 
                 n_segments: int = 4,
                 sigma: float = 1.8,
                 clip_min: float = 4.0,
                 clip_max: float = 25.0):
        """
        初始化
        
        Args:
            n_segments: 分段数量（按分位数划分）
            sigma: 高斯平滑的sigma值
            clip_min: 最小值裁剪
            clip_max: 最大值裁剪
        """
        self.n_segments = n_segments
        self.sigma = sigma
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.boundaries: List[float] = []
        self.models: List[Optional[LinearRegression]] = []
        self.is_fitted = False
    
    def fit(self, pred_train: np.ndarray, true_train: np.ndarray):
        """
        用训练集拟合分段线性模型
        
        Args:
            pred_train: 训练集预测值
            true_train: 训练集真实值
        """
        pred_flat = pred_train.flatten()
        true_flat = true_train.flatten()
        
        # 计算分位数边界
        percentiles = np.linspace(0, 100, self.n_segments + 1)[1:-1]
        self.boundaries = [-np.inf] + [np.percentile(pred_flat, p) for p in percentiles] + [np.inf]
        
        # 为每段拟合线性模型
        self.models = []
        for i in range(self.n_segments):
            low, high = self.boundaries[i], self.boundaries[i + 1]
            mask = (pred_flat >= low) & (pred_flat < high)
            if mask.sum() > 5:
                model = LinearRegression()
                model.fit(pred_flat[mask].reshape(-1, 1), true_flat[mask])
                self.models.append(model)
            else:
                self.models.append(None)
        
        self.is_fitted = True
    
    def transform(self, predictions: np.ndarray) -> np.ndarray:
        """
        应用后处理到预测值
        
        Args:
            predictions: 预测值
            
        Returns:
            后处理后的预测值
        """
        if not self.is_fitted:
            raise ValueError("PostProcessor未拟合，请先调用fit()")
        
        if predictions.ndim == 1:
            pred_flat = predictions.flatten()
            result = pred_flat.copy()
            
            # 分段线性校正
            for i, model in enumerate(self.models):
                low, high = self.boundaries[i], self.boundaries[i + 1]
                mask = (pred_flat >= low) & (pred_flat < high)
                if model is not None and mask.sum() > 0:
                    result[mask] = model.predict(pred_flat[mask].reshape(-1, 1))
            
            # 高斯平滑
            result = ndimage.gaussian_filter1d(result, sigma=self.sigma)
            
            # 范围裁剪
            result = np.clip(result, self.clip_min, self.clip_max)
            
            return result.reshape(predictions.shape)
        else:
            # 多步预测：对每个时间步分别处理
            result = predictions.copy()
            for i in range(predictions.shape[1]):
                result[:, i] = self.transform(predictions[:, i])
            return result
    
    def fit_transform(self, pred_train: np.ndarray, true_train: np.ndarray,
                      pred_test: np.ndarray) -> np.ndarray:
        """拟合并转换"""
        self.fit(pred_train, true_train)
        return self.transform(pred_test)
