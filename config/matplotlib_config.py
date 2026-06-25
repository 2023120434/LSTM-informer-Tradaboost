#!/usr/bin/env python3
"""
中文字体配置脚本
解决matplotlib中文显示问题
"""

import matplotlib.pyplot as plt
import matplotlib
import platform
import os

def setup_chinese_fonts():
    """配置matplotlib中文字体"""
    
    print("配置matplotlib中文字体...")
    
    # 获取系统信息
    system = platform.system()
    print(f"操作系统: {system}")
    
    # 设置中文字体
    if system == "Windows":
        # Windows系统字体
        fonts = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong', 'SimSun']
    elif system == "Darwin":  # macOS
        # macOS系统字体
        fonts = ['Arial Unicode MS', 'PingFang SC', 'Hiragino Sans GB', 'STHeiti']
    else:  # Linux
        # Linux系统字体
        fonts = ['DejaVu Sans', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC']
    
    # 设置字体
    plt.rcParams['font.sans-serif'] = fonts
    plt.rcParams['axes.unicode_minus'] = False
    
    print(f"设置字体: {fonts}")
    
    # 测试中文显示
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot([1, 2, 3, 4], [1, 4, 2, 3], 'b-o')
        ax.set_title('中文字体测试 - 溶解氧预测')
        ax.set_xlabel('时间步')
        ax.set_ylabel('DO (mg/L)')
        ax.grid(True, alpha=0.3)
        
        # 保存测试图片
        test_file = 'chinese_font_test.png'
        plt.savefig(test_file, dpi=150, bbox_inches='tight')
        print(f"中文字体测试图片已保存: {test_file}")
        
        # 显示图片
        plt.show()
        
        return True
        
    except Exception as e:
        print(f"中文字体测试失败: {e}")
        return False

def check_available_fonts():
    """检查可用的中文字体"""
    
    print("\n检查可用字体...")
    
    try:
        from matplotlib.font_manager import FontManager
        
        fm = FontManager()
        fonts = [f.name for f in fm.ttflist]
        
        # 查找中文字体
        chinese_fonts = []
        for font in fonts:
            if any(keyword in font.lower() for keyword in ['simhei', 'yahei', 'kaiti', 'fangsong', 'simsun', 'pingfang', 'hiragino', 'stheit', 'wenquanyi', 'noto']):
                chinese_fonts.append(font)
        
        if chinese_fonts:
            print("找到中文字体:")
            for font in set(chinese_fonts):
                print(f"  - {font}")
        else:
            print("未找到中文字体")
            print("建议安装中文字体或使用以下解决方案:")
            print("1. Windows: 确保系统已安装中文字体")
            print("2. macOS: 安装 Arial Unicode MS 字体")
            print("3. Linux: 安装中文字体包")
        
        return chinese_fonts
        
    except Exception as e:
        print(f"检查字体时出错: {e}")
        return []

def create_font_config():
    """创建字体配置文件"""
    
    config_content = '''
# matplotlib中文字体配置
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 设置图表样式
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
'''
    
    with open('matplotlib_chinese_config.py', 'w', encoding='utf-8') as f:
        f.write(config_content)
    
    print("字体配置文件已创建: matplotlib_chinese_config.py")

def main():
    """主函数"""
    
    print("=" * 60)
    print("matplotlib中文字体配置工具")
    print("=" * 60)
    
    # 检查可用字体
    available_fonts = check_available_fonts()
    
    # 配置字体
    success = setup_chinese_fonts()
    
    # 创建配置文件
    create_font_config()
    
    print("\n" + "=" * 60)
    if success:
        print("中文字体配置成功!")
        print("现在可以在matplotlib中正常显示中文了")
    else:
        print("中文字体配置失败")
        print("请检查系统字体安装情况")
    
    print("=" * 60)
    
    print("\n使用方法:")
    print("1. 在Python脚本开头导入配置:")
    print("   from matplotlib_chinese_config import *")
    print()
    print("2. 或者直接设置:")
    print("   plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']")
    print("   plt.rcParams['axes.unicode_minus'] = False")

if __name__ == "__main__":
    main()
