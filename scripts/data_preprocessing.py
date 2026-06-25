"""
数据预处理模块 - 北山水库数据预处理完整流程

统一接口，支持：
1. 单文件处理
2. 批量处理
3. 自定义配置

使用方法：
    # 批量处理北山水库数据
    python data_preprocessing.py --batch
    
    # 处理单个文件
    python data_preprocessing.py -i "data.csv" -o "output.csv"
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import IsolationForest
import pickle
import json
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Union
from dataclasses import dataclass, field
from datetime import datetime
import warnings
import argparse

warnings.filterwarnings('ignore')


# ==================== 配置类 ====================

@dataclass
class PreprocessConfig:
    """预处理配置"""
    # 列名映射
    column_mapping: Dict[str, str] = field(default_factory=lambda: {
        '监测时间': 'timestamp',
        '水温(℃)': 'water_temp_C',
        'pH(无量纲)': 'pH',
        '溶解氧(mg/L)': 'DO_mg_per_L',
        '电导率(μS/cm)': 'conductivity_uS_per_cm',
        '浊度(NTU)': 'turbidity_NTU',
        '高锰酸盐指数(mg/L)': 'permanganate_index_mg_per_L',
        '氨氮(mg/L)': 'ammonia_N_mg_per_L',
        '总磷(mg/L)': 'total_P_mg_per_L',
        '总氮(mg/L)': 'total_N_mg_per_L',
    })
    
    # 特征列（不含时间戳和目标列）
    feature_cols: List[str] = field(default_factory=lambda: [
        'water_temp_C', 'pH', 'conductivity_uS_per_cm', 'turbidity_NTU',
        'permanganate_index_mg_per_L', 'ammonia_N_mg_per_L',
        'total_P_mg_per_L', 'total_N_mg_per_L'
    ])
    
    # 目标列
    target_col: str = 'total_P_mg_per_L'
    
    # 时间列
    time_col: str = 'timestamp'
    
    # 归一化方法
    normalize_method: str = 'minmax'
    
    # 异常值检测参数
    outlier_contamination: float = 0.05
    
    # 溶解氧物理范围与单步最大变化量
    do_min: float = 0.0
    do_max: float = 14.0
    max_do_step_change: float = 3.0

    # pH 物理范围与单步最大变化量
    ph_min: float = 6.5
    ph_max: float = 9.5
    max_ph_step_change: float = 2.0

    # 电导率(μS/cm) 物理范围与单步最大变化量
    cond_min: float = 300.0
    cond_max: float = 500.0
    max_cond_step_change: float = 10.0

    # 浊度(NTU) 物理范围与单步最大变化量
    turb_min: float = 0.0
    turb_max: float = 25.0
    max_turb_step_change: float = 2.0

    # 氨氮(mg/L) 物理范围与单步最大变化量
    nh4_min: float = 0.0
    nh4_max: float = 0.2
    max_nh4_step_change: float = 0.05

    # 总磷(mg/L) 物理范围与单步最大变化量
    tp_min: float = 0.00
    tp_max: float = 0.07
    max_tp_step_change: float = 0.015

    # 总氮(mg/L) 物理范围与单步最大变化量
    tn_min: float = 0.20
    tn_max: float = 1.20
    max_tn_step_change: float = 0.2
    
    # 序列参数
    n_past: int = 36
    n_future: int = 12
    
    # 数据划分比例
    train_ratio: float = 0.8
    val_ratio: float = 0.1


# ==================== 数据预处理器（统一接口）====================

class DataPreprocessor:
    """
    数据预处理器 - 统一接口
    
    整合数据转换、清洗、归一化、序列生成功能
    """
    
    def __init__(self, config: PreprocessConfig = None):
        self.config = config or PreprocessConfig()
        self.scalers = {}
    
    # -------------------- 数据转换 --------------------
    
    def convert(self, df: pd.DataFrame) -> pd.DataFrame:
        """转换数据格式（列名映射、时间转换、数值清洗）"""
        df = df.copy()
        
        # 列名映射
        df = df.rename(columns=self.config.column_mapping)
        
        # 时间转换
        if self.config.time_col in df.columns:
            df[self.config.time_col] = pd.to_datetime(df[self.config.time_col], errors='coerce')
            self._fill_missing_timestamps(df)
        
        # 数值列清洗
        numeric_cols = self.config.feature_cols + [self.config.target_col]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 选择需要的列（保持顺序且去重，避免目标列与特征列重名导致重复列）
        all_cols = [self.config.time_col] + self.config.feature_cols + [self.config.target_col]
        selected_cols: List[str] = []
        for col in all_cols:
            if col in df.columns and col not in selected_cols:
                selected_cols.append(col)
        df = df[selected_cols].copy()
        
        # 按时间排序
        if self.config.time_col in df.columns:
            df = df.sort_values(self.config.time_col).reset_index(drop=True)
        
        return df
    
    def _fill_missing_timestamps(self, df: pd.DataFrame):
        """填充缺失时间戳"""
        time_col = self.config.time_col
        missing = df[time_col].isnull().sum()
        
        if missing > 0:
            # 前向推断（每4小时）
            for idx in df[df[time_col].isnull()].index:
                if idx > 0 and pd.notna(df.loc[idx - 1, time_col]):
                    df.loc[idx, time_col] = df.loc[idx - 1, time_col] + pd.Timedelta(hours=4)
            
            # 后向推断
            for idx in df[df[time_col].isnull()].index:
                if idx < len(df) - 1 and pd.notna(df.loc[idx + 1, time_col]):
                    df.loc[idx, time_col] = df.loc[idx + 1, time_col] - pd.Timedelta(hours=4)
    
    # -------------------- 数据清洗 --------------------
    
    def clean(self, df: pd.DataFrame, 
              handle_missing: bool = True,
              handle_outliers: bool = True) -> pd.DataFrame:
        """
        清洗数据（缺失值、异常值统一使用线性插值处理）
        
        处理逻辑：
        1. 检测异常值 → 标记为NaN
        2. 缺失值 + 异常值 → 统一线性插值填充
        """
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if not numeric_cols:
            return df
        
        # 第一步：检测并标记异常值为NaN
        if handle_outliers:
            X = df[numeric_cols].fillna(df[numeric_cols].median())
            iso_forest = IsolationForest(
                contamination=self.config.outlier_contamination, 
                random_state=42
            )
            outlier_mask = iso_forest.fit_predict(X) == -1
            
            if outlier_mask.sum() > 0:
                # 将异常值标记为NaN（与缺失值统一处理）
                for col in numeric_cols:
                    df.loc[outlier_mask, col] = np.nan

        # 第二步：针对各关键水质指标的物理范围与相邻变化幅度做规则清洗
        if handle_outliers:
            rules = [
                ('DO_mg_per_L', self.config.do_min, self.config.do_max, self.config.max_do_step_change),
                ('pH', self.config.ph_min, self.config.ph_max, self.config.max_ph_step_change),
                ('conductivity_uS_per_cm', self.config.cond_min, self.config.cond_max, self.config.max_cond_step_change),
                ('turbidity_NTU', self.config.turb_min, self.config.turb_max, self.config.max_turb_step_change),
                ('ammonia_N_mg_per_L', self.config.nh4_min, self.config.nh4_max, self.config.max_nh4_step_change),
                ('total_P_mg_per_L', self.config.tp_min, self.config.tp_max, self.config.max_tp_step_change),
                ('total_N_mg_per_L', self.config.tn_min, self.config.tn_max, self.config.max_tn_step_change),
            ]

            for col, vmin, vmax, max_step in rules:
                if col in numeric_cols and col in df.columns:
                    s = df[col]
                    phys_mask = (s < vmin) | (s > vmax)
                    diff = s.diff().abs()
                    grad_mask = diff > max_step
                    rule_mask = phys_mask | grad_mask
                    # 显式用 numpy 归约为一个布尔值，避免 pandas 对 Series/DataFrame 的模糊判断
                    if rule_mask.to_numpy().any():
                        df.loc[rule_mask, col] = np.nan
        
        # 第二步：统一使用线性插值填充（缺失值 + 异常值）
        if handle_missing or handle_outliers:
            for col in numeric_cols:
                # 显式用 numpy 归约为一个布尔值，避免 pandas 对 Series/DataFrame 的模糊判断
                if df[col].isnull().to_numpy().any():
                    # 线性插值（保留时间趋势）
                    df[col] = df[col].interpolate(method='linear')
                    # 边界填充（处理首尾）
                    df[col] = df[col].bfill().ffill()
        
        return df
    
    # -------------------- 数据归一化 --------------------
    
    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """归一化数据"""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numeric_cols:
            scaler = MinMaxScaler() if self.config.normalize_method == 'minmax' else StandardScaler()
            # 使用列的值 (Series) 并重塑为 (n_samples, 1)，避免重复列名导致多特征缩放
            values = df[col].to_numpy().reshape(-1, 1)
            df[col] = scaler.fit_transform(values)
            self.scalers[col] = scaler
        
        return df
    
    def inverse_normalize(self, df: pd.DataFrame, columns: List[str] = None) -> pd.DataFrame:
        """反归一化"""
        df = df.copy()
        columns = columns or list(self.scalers.keys())
        
        for col in columns:
            if col in self.scalers and col in df.columns:
                values = df[col].to_numpy().reshape(-1, 1)
                df[col] = self.scalers[col].inverse_transform(values)
        
        return df
    
    def save_scalers(self, path: str):
        """保存缩放器"""
        with open(path, 'wb') as f:
            pickle.dump(self.scalers, f)
    
    def load_scalers(self, path: str):
        """加载缩放器"""
        with open(path, 'rb') as f:
            self.scalers = pickle.load(f)
    
    # -------------------- 序列生成 --------------------
    
    def generate_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """生成时间序列数据"""
        features = df[self.config.feature_cols].values
        target = df[self.config.target_col].values
        
        X_list, y_list = [], []
        for i in range(len(df) - self.config.n_past - self.config.n_future + 1):
            X_list.append(features[i:i + self.config.n_past])
            y_list.append(target[i + self.config.n_past:i + self.config.n_past + self.config.n_future])
        
        return np.array(X_list), np.array(y_list)
    
    def split_data(self, X: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
        """划分数据集"""
        n = len(X)
        train_end = int(n * self.config.train_ratio)
        val_end = int(n * (self.config.train_ratio + self.config.val_ratio))
        
        return {
            'X_train': X[:train_end], 'y_train': y[:train_end],
            'X_val': X[train_end:val_end], 'y_val': y[train_end:val_end],
            'X_test': X[val_end:], 'y_test': y[val_end:]
        }
    
    # -------------------- 统一处理接口 --------------------
    
    def process(self, input_path: str, output_path: str = None, 
                verbose: bool = True) -> pd.DataFrame:
        """
        统一处理接口：转换 -> 清洗 -> 归一化
        
        Args:
            input_path: 输入文件路径
            output_path: 输出文件路径（可选）
            verbose: 是否打印详细信息
        
        Returns:
            处理后的DataFrame
        """
        if verbose:
            print(f"\n处理文件: {Path(input_path).name}")

        # 结果数据输出目录（results/data）
        project_root = Path(__file__).parent.parent
        results_data_dir = project_root / 'results' / 'data'
        results_data_dir.mkdir(parents=True, exist_ok=True)

        # 读取数据
        df_raw = pd.read_csv(input_path, encoding='utf-8')
        if verbose:
            print(f"\n[1/4] 读取原始数据")
            print(f"  行数: {len(df_raw)}")
            print(f"  列数: {len(df_raw.columns)}")
            print(f"  列名: {list(df_raw.columns)[:5]}{'...' if len(df_raw.columns) > 5 else ''}")
        
        # 转换（包含时间列插补等基础处理）
        df_converted = self.convert(df_raw)
        if verbose:
            print(f"\n[2/4] 数据转换")
            print(f"  行数: {len(df_converted)}")
            print(f"  特征列: {self.config.feature_cols}")
            print(f"  目标列: {self.config.target_col}")
            if self.config.time_col in df_converted.columns:
                print(f"  时间范围: {df_converted[self.config.time_col].min()} ~ {df_converted[self.config.time_col].max()}")
        
        # 清洗前统计
        missing_before = df_converted.isnull().sum().sum()

        # 清洗（包含异常值检测与数值插补）
        df_clean = self.clean(df_converted)
        if verbose:
            print(f"\n[3/4] 数据清洗")
            print(f"  处理前缺失值: {missing_before}")
            print(f"  处理后缺失值: {df_clean.isnull().sum().sum()}")
            print(f"  异常值检测率: {self.config.outlier_contamination*100:.1f}%")
            # 显示各列统计（使用 NumPy 计算标量 min/max，兼容重复列名等情况）
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            print(f"  数值列范围:")
            for col in numeric_cols[:5]:
                values = df_clean[col].to_numpy()
                col_min = float(np.nanmin(values))
                col_max = float(np.nanmax(values))
                print(f"    {col}: [{col_min:.4f}, {col_max:.4f}]")
            if len(numeric_cols) > 5:
                print(f"    ... 共 {len(numeric_cols)} 列")
        
        # 归一化
        df_normalized = self.normalize(df_clean)
        if verbose:
            print(f"\n[4/4] 数据归一化")
            print(f"  方法: {self.config.normalize_method}")
            print(f"  归一化后范围: [0, 1]")
            print(f"  缩放器数量: {len(self.scalers)}")
        
        # 保存
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            df_normalized.to_csv(output_path, index=False, encoding='utf-8-sig')
            scalers_path = output_path.replace('.csv', '_scalers.pkl')
            self.save_scalers(scalers_path)
            if verbose:
                print(f"\n[输出文件]")
                print(f"  数据文件: {output_path}")
                print(f"  缩放器: {scalers_path}")
                print(f"  最终数据: {len(df_normalized)} 行 × {len(df_normalized.columns)} 列")

        # 将关键中间结果导出到 results/data 目录
        # 1) 插补后的数据：时间戳已补齐，数值缺失值和异常值也已统一插补（df_clean，未归一化）
        imputed_output_path = results_data_dir / '01_插补后的数据.csv'
        df_clean.to_csv(imputed_output_path, index=False, encoding='utf-8-sig')

        # 2) 清洗后的数据：目前与插补后的数据内容相同（同为 df_clean，预留后续更复杂清洗逻辑）
        clean_output_path = results_data_dir / '02_清洗后的数据.csv'
        df_clean.to_csv(clean_output_path, index=False, encoding='utf-8-sig')

        # 3) 特征提取与归一化后的数据（模型训练使用的标准输入）
        feature_output_path = results_data_dir / '03_特征提取与归一化数据.csv'
        df_normalized.to_csv(feature_output_path, index=False, encoding='utf-8-sig')

        return df_normalized
    
    def process_with_sequences(self, input_path: str, output_dir: str,
                               verbose: bool = True) -> Dict:
        """
        完整处理流程：转换 -> 清洗 -> 归一化 -> 生成序列
        
        Args:
            input_path: 输入文件路径
            output_dir: 输出目录
        
        Returns:
            处理结果信息
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        name = Path(input_path).stem
        output_path = output_dir / f'{name}_已归一化.csv'
        
        # 处理数据
        df = self.process(input_path, str(output_path), verbose)
        
        # 生成序列
        X, y = self.generate_sequences(df)
        data = self.split_data(X, y)
        
        # 保存序列
        sequences_dir = output_dir / 'sequences'
        sequences_dir.mkdir(exist_ok=True)
        
        for key, arr in data.items():
            np.save(sequences_dir / f'{key}.npy', arr)
        
        # 保存元数据
        metadata = {
            'feature_cols': self.config.feature_cols,
            'target_col': self.config.target_col,
            'n_past': self.config.n_past,
            'n_future': self.config.n_future,
            'n_features': len(self.config.feature_cols),
            'samples': {k: len(v) for k, v in data.items() if k.startswith('X_')},
            'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open(sequences_dir / 'metadata.json', 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        if verbose:
            print(f"  序列数据: X={X.shape}, y={y.shape}")
            print(f"  已保存到: {sequences_dir}")

        return {'df': df, 'X': X, 'y': y, 'data': data, 'metadata': metadata}


# ==================== 数据加载器 ====================

class DataLoader_:
    """数据加载器"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        for path in [self.data_dir / 'metadata.json', 
                     self.data_dir / 'sequences' / 'metadata.json']:
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        return {}
    
    def load_sequences(self) -> Dict[str, np.ndarray]:
        data = {}
        for search_dir in [self.data_dir, self.data_dir / 'sequences']:
            for split in ['train', 'val', 'test']:
                for prefix in ['X', 'y']:
                    path = search_dir / f'{prefix}_{split}.npy'
                    if path.exists():
                        data[f'{prefix}_{split}'] = np.load(path)
        return data
    
    def create_torch_loaders(self, batch_size: int = 32) -> Dict[str, DataLoader]:
        data = self.load_sequences()
        loaders = {}
        
        for split in ['train', 'val', 'test']:
            if f'X_{split}' in data and f'y_{split}' in data:
                dataset = TensorDataset(
                    torch.FloatTensor(data[f'X_{split}']),
                    torch.FloatTensor(data[f'y_{split}'])
                )
                loaders[split] = DataLoader(
                    dataset, batch_size=batch_size,
                    shuffle=(split == 'train'),
                    drop_last=(split == 'train')
                )
        
        return loaders


# ==================== 北山水库数据批量处理 ====================

def process_beishan_data(input_path: str = None, output_path: str = None, 
                         verbose: bool = True) -> List[Dict]:
    """
    处理北山水库数据（统一接口）
    
    Args:
        input_path: 输入文件路径（可选，不指定则自动检测raw目录下的CSV文件）
        output_path: 输出文件路径（可选，不指定则自动生成）
        verbose: 是否打印详细信息
    
    Returns:
        处理结果列表
    """
    project_root = Path(__file__).parent.parent
    raw_dir = project_root / 'data' / 'raw'
    processed_dir = project_root / 'data' / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # 确定要处理的文件
    if input_path:
        # 指定了输入文件
        files = [(Path(input_path), Path(output_path) if output_path else None)]
    else:
        # 自动检测raw目录下的CSV文件
        files = [(f, None) for f in raw_dir.glob('*.csv') if f.is_file()]
    
    if not files:
        print("未找到可处理的CSV文件")
        return []
    
    if verbose:
        print("=" * 60)
        print("北山水库数据预处理")
        print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"检测到 {len(files)} 个文件")
        print("=" * 60)
    
    preprocessor = DataPreprocessor()
    results = []
    
    for input_file, output_file in files:
        if not input_file.exists():
            continue
        
        # 自动生成输出文件名
        if output_file is None:
            name = input_file.stem
            # 简化文件名
            if '北山水库' in name:
                # 提取数据编号
                for i in ['1', '2', '3']:
                    if f'数据{i}' in name or f'数据 {i}' in name:
                        output_file = processed_dir / f'北山水库数据{i}_已归一化.csv'
                        break
                else:
                    output_file = processed_dir / f'{name}_已归一化.csv'
            else:
                output_file = processed_dir / f'{name}_已归一化.csv'
        
        if verbose:
            print(f"\n{'#' * 60}")
        
        df = preprocessor.process(str(input_file), str(output_file), verbose)
        
        results.append({
            'input': str(input_file),
            'output': str(output_file),
            'rows': len(df)
        })
    
    if verbose:
        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)
        for r in results:
            print(f"  {Path(r['output']).name}: {r['rows']} 行")
    
    return results


# ==================== 主函数 ====================

def main():
    """自动检测并处理data/raw目录下的CSV文件"""
    process_beishan_data()


if __name__ == "__main__":
    main()
