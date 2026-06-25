"""
训练模块

优化方向2：训练策略优化
- 学习率调度（Cosine, Step, Plateau）
- 预热（Warmup）
- 早停（Early Stopping）
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Optional
import math
from pathlib import Path

from .config import Config


class WarmupCosineScheduler:
    """预热 + 余弦退火学习率调度"""
    
    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, 
                 min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]['lr']
    
    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            # 线性预热
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            # 余弦退火
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr


class Trainer:
    """训练器"""
    
    def __init__(self, model: nn.Module, config: Config, device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        # 检查点目录（项目根目录下的 checkpoints）
        self.checkpoint_dir = Path(__file__).parent.parent.parent / 'checkpoints'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=config.lr,
            weight_decay=1e-5  # 减小L2正则化
        )
        
        # 损失函数
        self.criterion = nn.MSELoss()
        
        # 学习率调度器
        self.scheduler = None
        if config.use_scheduler:
            if config.scheduler_type == 'cosine':
                self.scheduler = WarmupCosineScheduler(
                    self.optimizer, 
                    config.warmup_epochs, 
                    config.epochs
                )
            elif config.scheduler_type == 'step':
                self.scheduler = torch.optim.lr_scheduler.StepLR(
                    self.optimizer, step_size=30, gamma=0.5
                )
            elif config.scheduler_type == 'plateau':
                self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer, mode='min', factor=0.5, patience=10
                )
        
        # 训练状态
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.best_model_state = None
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(X_batch)
            loss = self.criterion(output, y_batch)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, X_val: torch.Tensor, y_val: torch.Tensor) -> float:
        """验证"""
        self.model.eval()
        with torch.no_grad():
            X_val = X_val.to(self.device)
            y_val = y_val.to(self.device)
            output = self.model(X_val)
            loss = self.criterion(output, y_val)
        return loss.item()
    
    def train(self, data: Dict, verbose: bool = True) -> nn.Module:
        """完整训练流程"""
        if verbose:
            print(f"\n[模型训练]")
            print(f"  参数量: {sum(p.numel() for p in self.model.parameters()):,}")
            print(f"  优化器: AdamW (lr={self.config.lr})")
            print(f"  批次大小: {self.config.batch_size}")
            if self.config.use_scheduler:
                print(f"  学习率调度: {self.config.scheduler_type}")
                if self.config.warmup_epochs > 0:
                    print(f"  预热轮数: {self.config.warmup_epochs}")
        
        # 数据加载器
        train_dataset = TensorDataset(data['X_train'], data['y_train'])
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config.batch_size, 
            shuffle=True,
            drop_last=True
        )
        
        if verbose:
            print(f"\n  开始训练 ({self.config.epochs} epochs)...")
        
        for epoch in range(self.config.epochs):
            # 学习率调度
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler and isinstance(self.scheduler, WarmupCosineScheduler):
                current_lr = self.scheduler.step(epoch)
            
            # 训练
            train_loss = self.train_epoch(train_loader)
            
            # 验证
            val_loss = self.validate(data['X_val'], data['y_val'])
            
            # 学习率调度（非预热类型）
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                elif not isinstance(self.scheduler, WarmupCosineScheduler):
                    self.scheduler.step()
            
            # 打印进度
            if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
                print(f"  Epoch {epoch+1:3d}/{self.config.epochs} | "
                      f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
                      f"LR: {current_lr:.6f}")
            
            # 早停检查
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.best_model_state = self.model.state_dict().copy()
                checkpoint_path = self.checkpoint_dir / 'best_model.pth'
                torch.save(self.best_model_state, checkpoint_path)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.patience:
                    if verbose:
                        print(f"  早停 (epoch {epoch+1})")
                    break
        
        # 加载最佳模型
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
        if verbose:
            print(f"  最佳验证损失: {self.best_val_loss:.6f}")
        
        return self.model
