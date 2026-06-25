#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Notebook通用设置模块
统一处理库导入和中文字体设置
"""

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import numpy as np
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
import shutil

# 忽略警告信息
warnings.filterwarnings('ignore')

def setup_chinese_font():
    """
    设置中文字体显示
    这个函数会：
    1. 清理matplotlib缓存
    2. 重新扫描系统字体
    3. 设置中文字体参数
    """
    print("=" * 60)
    print("开始设置中文字体显示")
    print("=" * 60)
    
    # 1. 清理matplotlib缓存
    print("\n1. 清理matplotlib缓存...")
    try:
        cache_dir = matplotlib.get_cachedir()
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)
            os.makedirs(cache_dir, exist_ok=True)
        print("已清理matplotlib缓存")
    except Exception as e:
        print(f"清理缓存时出错: {e}")
    
    # 2. 重新扫描字体
    print("\n2. 重新扫描系统字体...")
    try:
        fm.fontManager.__init__()
        print("字体缓存已重建")
    except Exception as e:
        print(f"字体缓存重建失败: {e}")
        try:
            fm._load_fontmanager(try_read_cache=False)
            print("使用替代方法重建字体缓存")
        except:
            print("替代方法也失败，继续使用现有字体")
    
    # 3. 获取中文字体
    print("\n3. 扫描中文字体...")
    all_fonts = [f.name for f in fm.fontManager.ttflist]
    chinese_keywords = [
        'microsoft yahei', 'simhei', 'simsun', 'kaiti', 'fangsong',
        'pingfang', 'hiragino', 'stheit', 'wenquanyi', 'noto',
        'microsoft jhenghei', 'arial unicode ms', 'dejavu sans'
    ]
    
    chinese_fonts = []
    for font in all_fonts:
        font_lower = font.lower()
        if any(keyword in font_lower for keyword in chinese_keywords):
            chinese_fonts.append(font)
    
    chinese_fonts = sorted(list(set(chinese_fonts)))
    print(f"找到 {len(chinese_fonts)} 个中文字体")
    
    # 4. 构建字体列表
    priority_fonts = [
        'Microsoft YaHei', 'Microsoft JhengHei', 'SimHei', 'SimSun',
        'Arial Unicode MS', 'PingFang SC', 'Hiragino Sans GB', 
        'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans'
    ]
    
    font_list = []
    for font in priority_fonts:
        if font in chinese_fonts:
            font_list.append(font)
    
    for font in chinese_fonts:
        if font not in font_list and len(font_list) < 8:
            font_list.append(font)
    
    font_list.extend(['DejaVu Sans', 'Arial', 'sans-serif'])
    print(f"最终字体列表: {font_list[:5]}")
    
    # 5. 设置matplotlib参数
    print("\n5. 设置matplotlib参数...")
    matplotlib.rcdefaults()
    matplotlib.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': font_list,
        'font.serif': ['Times New Roman', 'Times', 'serif'],
        'font.monospace': ['Courier New', 'Courier', 'monospace'],
        'axes.unicode_minus': False,
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 16,
        'figure.figsize': (12, 8),
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.facecolor': 'white',
        'axes.grid': True,
        'grid.alpha': 0.3
    })
    
    print("matplotlib参数设置完成")
    print(f"当前主字体: {matplotlib.rcParams['font.sans-serif'][0]}")
    
    # 6. 设置seaborn样式
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    
    print("\n中文字体设置完成!")
    return font_list

def ensure_chinese_font():
    """
    确保中文字体设置生效
    在需要显示中文的cell中调用此函数
    """
    matplotlib.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Microsoft YaHei', 'Microsoft JhengHei', 'SimHei', 'SimSun', 'DejaVu Sans'],
        'axes.unicode_minus': False
    })
    return True

def test_chinese_display():
    """
    测试中文字体显示
    创建一个测试图形验证中文显示效果
    """
    print("\n创建测试图形验证中文显示...")
    try:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.linspace(0, 10, 100)
        y1 = np.sin(x)
        y2 = np.cos(x)
        
        ax.plot(x, y1, 'b-', linewidth=2, label='正弦波', marker='o', markersize=3)
        ax.plot(x, y2, 'r--', linewidth=2, label='余弦波', marker='s', markersize=3)
        
        ax.set_title('中文字体测试 - 鱼塘溶解氧预测项目', fontsize=16, fontweight='bold')
        ax.set_xlabel('时间 (秒)', fontsize=14)
        ax.set_ylabel('振幅', fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        ax.annotate('这是中文注释测试', xy=(5, 0.5), xytext=(7, 0.8),
                    arrowprops=dict(arrowstyle='->', color='green', lw=2),
                    fontsize=12, color='green', fontweight='bold')
        
        plt.tight_layout()
        
        test_file = 'chinese_font_test.png'
        plt.savefig(test_file, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print(f"测试图片已保存: {test_file}")
        
        plt.show()
        print("中文字体测试成功!")
        
    except Exception as e:
        print(f"字体验证失败: {e}")
        import traceback
        traceback.print_exc()

# 自动设置中文字体
if __name__ == "__main__":
    setup_chinese_font()
    test_chinese_display()
else:
    # 当作为模块导入时，自动设置字体
    setup_chinese_font()





































