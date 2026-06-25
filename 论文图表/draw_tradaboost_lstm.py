# -*- coding: utf-8 -*-
"""
TrAdaBoost + LSTM 模型架构示意图 - 论文插图
展示迁移学习框架 + LSTM弱学习器的迭代训练过程
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib
import numpy as np

matplotlib.rcParams['font.family'] = ['Times New Roman', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ========== 颜色 ==========
C_SRC     = '#E3F2FD'   # 源域 蓝
C_TGT     = '#FCE4EC'   # 目标域 粉
C_LSTM    = '#FFF3E0'   # LSTM 橙
C_WEIGHT  = '#F3E5F5'   # 权重 紫
C_ERROR   = '#FFEBEE'   # 误差 红
C_ITER    = '#E8F5E9'   # 迭代 绿
C_OUTPUT  = '#E0F7FA'   # 输出 青
C_MERGE   = '#FFF9C4'   # 集成 黄
C_BORDER  = '#37474F'
C_ARROW   = '#455A64'

def box(ax, x, y, w, h, text, color, fs=9, bold=False, bc=C_BORDER, lw=1.2, radius=0.12):
    p = FancyBboxPatch((x, y), w, h,
                        boxstyle=f"round,pad=0.04,rounding_size={radius}",
                        facecolor=color, edgecolor=bc, linewidth=lw)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fs, fontweight='bold' if bold else 'normal', color='black',
            linespacing=1.4)

def arrow(ax, x1, y1, x2, y2, c=C_ARROW, lw=1.5):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw, mutation_scale=14))

def curved_arrow(ax, x1, y1, x2, y2, c=C_ARROW, lw=1.3, conn='arc3,rad=0.3'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw,
                                connectionstyle=conn, mutation_scale=12))

def dashed_rect(ax, x, y, w, h, label, c='#78909C', fs=10):
    rect = mpatches.FancyBboxPatch((x, y), w, h,
                                     boxstyle="round,pad=0.08,rounding_size=0.25",
                                     facecolor='none', edgecolor=c,
                                     linewidth=1.8, linestyle='--')
    ax.add_patch(rect)
    ax.text(x + w/2, y + h + 0.18, label, ha='center', va='bottom',
            fontsize=fs, fontweight='bold', color=c,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none'))

# ========== 画布 ==========
fig, ax = plt.subplots(figsize=(16, 22))
ax.set_xlim(0, 16)
ax.set_ylim(0, 22)
ax.axis('off')

bw = 4.5
bh = 0.8

# ========== 标题 ==========
ax.text(8, 21.5, 'TrAdaBoost-LSTM Model Architecture',
        ha='center', va='center', fontsize=16, fontweight='bold', color='#1A237E')
ax.text(8, 21.1, '(Transfer Learning Framework with LSTM Base Learners)',
        ha='center', va='center', fontsize=10, color='#5C6BC0', style='italic')

# ====================================================
# 第一部分: 数据输入与域划分 (顶部)
# ====================================================
# --- 原始 DO 序列 ---
y_input = 20.0
box(ax, 8 - bw/2, y_input, bw, bh,
    'Input: DO Univariate Sequence\n$X = (x_1, x_2, ..., x_N)$', '#E8F5E9', fs=10, bold=True)

# --- 域划分 ---
y_split = 18.7
split_w = 5.5
box(ax, 2.5, y_split, split_w, 0.9,
    'Source Domain (80%)\n$\\mathcal{D}_s = \\{(X_s^i, y_s^i)\\}_{i=1}^{n_s}$',
    C_SRC, fs=9, bold=True, bc='#1565C0')
box(ax, 8.5, y_split, split_w, 0.9,
    'Target Domain (20%)\n$\\mathcal{D}_t = \\{(X_t^j, y_t^j)\\}_{j=1}^{n_t}$',
    C_TGT, fs=9, bold=True, bc='#C62828')

arrow(ax, 8, y_input, 5.25, y_split + 0.9, c='#1565C0', lw=1.3)
arrow(ax, 8, y_input, 11.25, y_split + 0.9, c='#C62828', lw=1.3)

ax.text(4.0, y_input - 0.15, 'Split', fontsize=8, color='#78909C', ha='center',
        bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none'))

# --- 初始化权重 ---
y_w0 = 17.5
box(ax, 8 - 3.2, y_w0, 6.4, 0.7,
    'Initialize Sample Weights:  $w_i^{(0)} = \\frac{1}{n_s + n_t},\\; \\forall i$',
    C_WEIGHT, fs=9, bold=True, bc='#7B1FA2')
arrow(ax, 5.25, y_split, 8, y_w0 + 0.7, c='#455A64', lw=1.2)
arrow(ax, 11.25, y_split, 8, y_w0 + 0.7, c='#455A64', lw=1.2)

# ====================================================
# 第二部分: TrAdaBoost 迭代框架 (中间大框)
# ====================================================
iter_x = 1.0
iter_y = 4.5
iter_w = 14.0
iter_h = 12.2
dashed_rect(ax, iter_x, iter_y, iter_w, iter_h,
            'TrAdaBoost Iterative Training  ($t = 1, 2, ..., T$)', c='#2E7D32', fs=12)

arrow(ax, 8, y_w0, 8, iter_y + iter_h + 0.05, c=C_ARROW, lw=1.5)

# ----- 步骤1: 加权训练LSTM -----
y_s1 = 15.4
step_w = 12.0
step_x = 8 - step_w/2

# LSTM 弱学习器区域
lstm_zone_x = step_x + 0.3
lstm_zone_y = y_s1 - 0.15
lstm_zone_w = step_w - 0.6
lstm_zone_h = 2.4
dashed_rect(ax, lstm_zone_x, lstm_zone_y - lstm_zone_h, lstm_zone_w, lstm_zone_h,
            'LSTM Base Learner $\\mathcal{L}_t$', c='#E65100', fs=10)

# LSTM 结构 (简化展示)
lstm_bw = 3.5
lstm_bh = 0.7
# 加权数据输入
box(ax, 8 - lstm_bw/2, y_s1, lstm_bw + 2, 0.7,
    'Weighted Training Data: $(X, y, w^{(t)})$',
    C_WEIGHT, fs=9, bold=True, bc='#7B1FA2')

# LSTM 内部
y_lstm = y_s1 - 1.1
box(ax, 3.5, y_lstm, 3.8, 1.0,
    'LSTM\n(3-layer, 32 units)\n$h_t = \\mathrm{LSTM}(x_t, h_{t-1})$',
    C_LSTM, fs=8.5, bold=True, bc='#E65100')

box(ax, 8.5, y_lstm, 3.8, 1.0,
    'FC Layers\n$\\hat{y} = \\mathrm{FC}_3(\\mathrm{FC}_2(\\mathrm{FC}_1(h_T)))$\n(128 → 64 → 1)',
    '#FFF3E0', fs=8, bold=True, bc='#E65100')

arrow(ax, 8, y_s1, 5.4, y_lstm + 1.0, c='#E65100', lw=1.3)
arrow(ax, 7.3, y_lstm + 0.5, 8.5, y_lstm + 0.5, c='#E65100', lw=1.3)

# 输出 prediction
y_pred = y_lstm - 0.9
box(ax, 8 - lstm_bw/2, y_pred, lstm_bw, 0.6,
    'Prediction: $\\hat{y}^{(t)}$', '#C8E6C9', fs=9, bold=True, bc='#2E7D32')
arrow(ax, 10.4, y_lstm, 8, y_pred + 0.6, c='#E65100', lw=1.3)

# ----- 步骤2: 计算误差 -----
y_err = 11.6
box(ax, 8 - step_w/2 + 0.5, y_err, step_w - 1, 0.8,
    'Compute Weighted Error:  $\\epsilon_t = \\sum_i w_i^{(t)} \\cdot |\\hat{y}_i^{(t)} - y_i|^2 \\;/\\; \\sum_i w_i^{(t)}$',
    C_ERROR, fs=9, bold=True, bc='#C62828')
arrow(ax, 8, y_pred, 8, y_err + 0.8, c=C_ARROW, lw=1.5)

# ----- 步骤3: 计算 beta -----
y_beta = 10.4
box(ax, 8 - step_w/2 + 0.5, y_beta, step_w - 1, 0.8,
    'Compute Learner Weight:\n'
    '$\\beta_t^{\\mathrm{target}} = \\epsilon_t / (1 - \\epsilon_t)$'
    '  ,   '
    '$\\beta^{\\mathrm{source}} = 1 / (1 + \\sqrt{2\\ln(T)/n_s})$',
    '#FFF9C4', fs=8.5, bold=True, bc='#F57F17')
arrow(ax, 8, y_err, 8, y_beta + 0.8, c=C_ARROW, lw=1.5)

# ----- 步骤4: 更新权重 -----
y_upd = 8.6
upd_h = 1.7
# 左侧: 源域权重更新
box(ax, 2.2, y_upd, 5.2, upd_h,
    'Source Domain Weight Update\n\n'
    'High error → decrease weight\n'
    '$w_i^{(t+1)} = w_i^{(t)} \\cdot (\\beta^s)^{e_i}$\n'
    '(Suppress dissimilar samples)',
    C_SRC, fs=8, bc='#1565C0', lw=1.3)

# 右侧: 目标域权重更新
box(ax, 8.6, y_upd, 5.2, upd_h,
    'Target Domain Weight Update\n\n'
    'High error → increase weight\n'
    '$w_j^{(t+1)} = w_j^{(t)} \\cdot (\\beta_t^{\\mathrm{tgt}})^{-e_j}$\n'
    '(Focus on hard samples)',
    C_TGT, fs=8, bc='#C62828', lw=1.3)

arrow(ax, 6, y_beta, 4.8, y_upd + upd_h, c='#1565C0', lw=1.3)
arrow(ax, 10, y_beta, 11.2, y_upd + upd_h, c='#C62828', lw=1.3)

# ----- 步骤5: 归一化权重 -----
y_norm = 7.5
box(ax, 8 - step_w/2 + 1.5, y_norm, step_w - 3, 0.7,
    'Normalize Weights: $w^{(t+1)} = w^{(t+1)} / \\sum_i w_i^{(t+1)}$',
    C_WEIGHT, fs=9, bc='#7B1FA2')
arrow(ax, 4.8, y_upd, 6, y_norm + 0.7, c='#455A64', lw=1.2)
arrow(ax, 11.2, y_upd, 10, y_norm + 0.7, c='#455A64', lw=1.2)

# --- 循环箭头 (回到训练步骤) ---
# 从归一化权重回到加权训练数据
curved_arrow(ax, 8 - step_w/2 + 1.5, y_norm + 0.35,
             iter_x + 0.15, y_s1 + 0.35,
             c='#2E7D32', lw=2.0, conn='arc3,rad=-0.5')
ax.text(1.3, (y_norm + y_s1) / 2 + 1.0, 'Next\nIteration\n$t+1$',
        fontsize=9, color='#2E7D32', fontweight='bold', ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.2', fc='#E8F5E9', ec='#2E7D32', lw=1.0))

# --- 保存学习器 ---
y_save = 5.3
box(ax, 8 - step_w/2 + 0.5, y_save, step_w - 1, 0.7,
    'Save Learner $\\mathcal{L}_t$ and Weight $\\beta_t$  →  Store in Ensemble',
    C_ITER, fs=9, bold=True, bc='#2E7D32')
arrow(ax, 8, y_norm, 8, y_save + 0.7, c=C_ARROW, lw=1.5)

# ====================================================
# 第三部分: 最终集成输出 (底部)
# ====================================================
y_ens = 3.2
ens_w = 12.0
box(ax, 8 - ens_w/2, y_ens, ens_w, 1.0,
    'Weighted Ensemble of T Learners\n'
    '$\\hat{y}_{\\mathrm{final}} = \\sum_{t=1}^{T} \\alpha_t \\cdot \\hat{y}^{(t)}$'
    '  where  $\\alpha_t \\propto \\mathrm{quality}(\\mathcal{L}_t)$',
    C_MERGE, fs=10, bold=True, bc='#F57F17', lw=1.5)
arrow(ax, 8, y_save, 8, y_ens + 1.0, c=C_ARROW, lw=1.8)

# --- 最终输出 ---
y_out = 1.8
box(ax, 8 - bw/2, y_out, bw, 0.85,
    'Output: DO Prediction\n$\\hat{y}_{\\mathrm{DO}}$ (mg/L)', C_OUTPUT, fs=10, bold=True, bc='#00695C', lw=1.5)
arrow(ax, 8, y_ens, 8, y_out + 0.85, c=C_ARROW, lw=1.8)

# ====================================================
# 右侧注释
# ====================================================
note_x = 14.5
notes = [
    (19.3, 'Only DO column is used\nas univariate input'),
    (18.0, 'Temporal domain shift:\nearlier data = source,\nrecent data = target'),
    (15.2, 'Each iteration trains\na new LSTM learner\nwith weighted samples'),
    (11.2, 'Weighted MSE evaluates\nlearner performance'),
    (9.5, 'Source: suppress\n  dissimilar samples\nTarget: focus on\n  hard-to-predict samples'),
    (3.5, 'Final prediction:\nweighted combination\nof all learners'),
]
for ny, txt in notes:
    ax.text(note_x, ny, txt, fontsize=7.5, color='#546E7A', va='center', ha='left',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#ECEFF1', edgecolor='#B0BEC5', lw=0.8),
            linespacing=1.4)

# ====================================================
# 左下角: 示意图例
# ====================================================
legend_y = 0.6
legend_items = [
    (1.5, C_SRC, 'Source Domain'),
    (4.0, C_TGT, 'Target Domain'),
    (6.5, C_LSTM, 'LSTM Learner'),
    (9.0, C_WEIGHT, 'Sample Weights'),
    (11.5, C_MERGE, 'Ensemble'),
]
for lx, lc, lt in legend_items:
    p = FancyBboxPatch((lx, legend_y), 0.5, 0.35,
                        boxstyle="round,pad=0.02,rounding_size=0.05",
                        facecolor=lc, edgecolor=C_BORDER, linewidth=0.8)
    ax.add_patch(p)
    ax.text(lx + 0.65, legend_y + 0.175, lt, fontsize=7.5, va='center', color='#37474F')

plt.tight_layout(pad=0.5)
plt.savefig(r'd:\project\1_LSTM_Informer - 副本 - 副本\1_LSTM_Informer\LSTM_Informer\论文图表\TrAdaBoost_LSTM_Architecture.png',
            dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(r'd:\project\1_LSTM_Informer - 副本 - 副本\1_LSTM_Informer\LSTM_Informer\论文图表\TrAdaBoost_LSTM_Architecture.pdf',
            bbox_inches='tight', facecolor='white')
print("TrAdaBoost+LSTM 示意图已保存!")
plt.show()
