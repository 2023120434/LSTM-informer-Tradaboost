# -*- coding: utf-8 -*-
"""
LSTM + Attention 模型架构示意图 - 论文插图
基于项目中 LSTM-Informer 解码器的实际结构绘制
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib
import numpy as np

matplotlib.rcParams['font.family'] = ['Times New Roman', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ========== 颜色 ==========
C_INPUT   = '#E8F5E9'
C_EMBED   = '#FFF3E0'
C_ATTN    = '#E3F2FD'
C_LSTM    = '#FCE4EC'
C_NORM    = '#F3E5F5'
C_FFN     = '#E0F7FA'
C_OUTPUT  = '#FFEBEE'
C_CROSS   = '#E8EAF6'
C_GATE    = '#FFF9C4'
C_BORDER  = '#37474F'
C_ARROW   = '#455A64'
C_RES     = '#1565C0'

# ========== 工具函数 ==========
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

def darrow(ax, x1, y1, x2, y2, c=C_RES, lw=1.2):
    """虚线箭头(残差)"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw,
                                linestyle='--', mutation_scale=12))

def dashed_rect(ax, x, y, w, h, label, c='#78909C', fs=10):
    rect = mpatches.FancyBboxPatch((x, y), w, h,
                                     boxstyle="round,pad=0.08,rounding_size=0.25",
                                     facecolor='none', edgecolor=c,
                                     linewidth=1.8, linestyle='--')
    ax.add_patch(rect)
    ax.text(x + w/2, y + h + 0.18, label, ha='center', va='bottom',
            fontsize=fs, fontweight='bold', color=c,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none'))

def add_circle(ax, x, y, label='+', r=0.22):
    c = plt.Circle((x, y), r, fc='white', ec=C_BORDER, lw=1.5, zorder=5)
    ax.add_patch(c)
    ax.text(x, y, label, ha='center', va='center', fontsize=13, fontweight='bold',
            color=C_BORDER, zorder=6)

# ========== 画布 ==========
fig, ax = plt.subplots(figsize=(14, 20))
ax.set_xlim(0, 14)
ax.set_ylim(0, 20)
ax.axis('off')

# 基本参数
bw = 4.8   # 框宽
bh = 0.8   # 框高
cx = 7.0   # 中心x

# ========== 标题 ==========
ax.text(cx, 19.5, 'LSTM + Attention Model Architecture',
        ha='center', va='center', fontsize=16, fontweight='bold', color='#1A237E')

# ========== 1. 输入层 ==========
y = 18.2
box(ax, cx - bw/2, y, bw, bh, 'Input: Time Series\n$X = (x_1, x_2, ..., x_T)$', C_INPUT, fs=10, bold=True)

# ========== 2. LSTM 层 区域 ==========
y_lstm_top = 16.8
lstm_zone_h = 6.8
dashed_rect(ax, cx - bw/2 - 1.2, y_lstm_top - lstm_zone_h, bw + 2.4, lstm_zone_h,
            'LSTM Layer', c='#C62828', fs=11)
arrow(ax, cx, y, cx, y_lstm_top + 0.05)

# --- LSTM 展开示意 (横向展开 3 个时间步) ---
cell_w = 2.8
cell_h = 1.5
gap = 0.6
n_cells = 3
total_w = n_cells * cell_w + (n_cells - 1) * gap
start_x = cx - total_w / 2
y_cell = 14.8

labels_t = ['$t-2$', '$t-1$', '$t$']
for i in range(n_cells):
    xi = start_x + i * (cell_w + gap)
    # LSTM Cell 框
    box(ax, xi, y_cell, cell_w, cell_h, '', C_LSTM, lw=1.5, bc='#C62828', radius=0.15)
    # 内部门控标注
    gate_y = y_cell + cell_h - 0.35
    gw = 0.7
    gh = 0.28
    # forget gate
    box(ax, xi + 0.15, gate_y, gw, gh, '$f_t$', C_GATE, fs=7, bc='#F57F17', lw=0.8)
    # input gate
    box(ax, xi + 0.15 + gw + 0.1, gate_y, gw, gh, '$i_t$', C_GATE, fs=7, bc='#F57F17', lw=0.8)
    # output gate
    box(ax, xi + 0.15 + 2*(gw + 0.1), gate_y, gw, gh, '$o_t$', C_GATE, fs=7, bc='#F57F17', lw=0.8)
    # Cell state
    box(ax, xi + 0.4, y_cell + 0.15, cell_w - 0.8, 0.55, '$C_t$\nCell State', '#FFCDD2', fs=7.5, bc='#E53935', lw=0.8)
    # 时间步标签
    ax.text(xi + cell_w/2, y_cell - 0.25, labels_t[i], ha='center', va='center',
            fontsize=10, fontweight='bold', color='#C62828')
    # 输入箭头 (从上方)
    arrow(ax, xi + cell_w/2, y_lstm_top + 0.05, xi + cell_w/2, y_cell + cell_h, c='#C62828', lw=1.2)
    # 水平箭头 (cell 之间)
    if i < n_cells - 1:
        arrow(ax, xi + cell_w, y_cell + cell_h/2, xi + cell_w + gap, y_cell + cell_h/2,
              c='#C62828', lw=1.5)
        # cell state 横向箭头
        arrow(ax, xi + cell_w, y_cell + cell_h - 0.15, xi + cell_w + gap, y_cell + cell_h - 0.15,
              c='#E53935', lw=1.0)

# 输入标签
ax.text(start_x + cell_w/2, y_lstm_top + 0.25, '$x_{t-2}$', ha='center', fontsize=9, color='#455A64')
ax.text(start_x + cell_w + gap + cell_w/2, y_lstm_top + 0.25, '$x_{t-1}$', ha='center', fontsize=9, color='#455A64')
ax.text(start_x + 2*(cell_w + gap) + cell_w/2, y_lstm_top + 0.25, '$x_t$', ha='center', fontsize=9, color='#455A64')

# --- Hidden states 输出 ---
y_h = 13.2
# 从每个cell底部引出h_t
for i in range(n_cells):
    xi = start_x + i * (cell_w + gap) + cell_w / 2
    arrow(ax, xi, y_cell, xi, y_h + 0.55, c='#455A64', lw=1.0)

box(ax, cx - bw/2, y_h - 0.3, bw, 0.75,
    'Hidden States: $H = (h_1, h_2, ..., h_T)$', '#FFCDD2', fs=9, bold=True, bc='#C62828')

# 省略号
ax.text(start_x - 0.5, y_cell + cell_h/2, '...', fontsize=16, ha='center', va='center', color='#78909C')
ax.text(start_x + total_w + 0.5, y_cell + cell_h/2, '...', fontsize=16, ha='center', va='center', color='#78909C')

# LSTM到下方的箭头
y_below_lstm = y_lstm_top - lstm_zone_h
arrow(ax, cx, y_h - 0.3, cx, y_below_lstm - 0.15, c=C_ARROW, lw=1.5)

# ========== 3. Attention 机制区域 ==========
y_attn_top = 9.2
attn_zone_h = 4.8
dashed_rect(ax, cx - bw/2 - 1.2, y_attn_top - attn_zone_h, bw + 2.4, attn_zone_h,
            'Attention Mechanism', c='#1565C0', fs=11)

# --- Q, K, V 投影 ---
y_qkv = 8.5
qkv_w = 1.3
qkv_h = 0.65
qkv_gap = 0.5
qkv_total = 3 * qkv_w + 2 * qkv_gap
qkv_start = cx - qkv_total / 2

box(ax, qkv_start, y_qkv, qkv_w, qkv_h, 'Query\n$W_Q H$', '#BBDEFB', fs=8, bold=True, bc='#1565C0')
box(ax, qkv_start + qkv_w + qkv_gap, y_qkv, qkv_w, qkv_h, 'Key\n$W_K H$', '#BBDEFB', fs=8, bold=True, bc='#1565C0')
box(ax, qkv_start + 2*(qkv_w + qkv_gap), y_qkv, qkv_w, qkv_h, 'Value\n$W_V H$', '#BBDEFB', fs=8, bold=True, bc='#1565C0')

# H 分叉到 Q, K, V
for i in range(3):
    xi = qkv_start + i * (qkv_w + qkv_gap) + qkv_w / 2
    arrow(ax, cx, y_attn_top + 0.05, xi, y_qkv + qkv_h, c='#1565C0', lw=1.2)

# --- Scaled Dot-Product Attention ---
y_sdp = 7.2
box(ax, cx - bw/2, y_sdp, bw, 0.85,
    'Scaled Dot-Product Attention\n$\\mathrm{Attention}(Q,K,V) = \\mathrm{softmax}(\\frac{QK^T}{\\sqrt{d_k}})V$',
    C_ATTN, fs=8.5, bold=True, bc='#1565C0')

# Q,K,V -> Attention
for i in range(3):
    xi = qkv_start + i * (qkv_w + qkv_gap) + qkv_w / 2
    arrow(ax, xi, y_qkv, xi, y_sdp + 0.85, c='#1565C0', lw=1.2)

# --- Attention Weights 可视化提示 ---
y_aw = 6.3
box(ax, cx - bw/2, y_aw, bw, 0.6,
    'Attention Weights: $\\alpha = \\mathrm{softmax}(\\frac{QK^T}{\\sqrt{d_k}})$',
    '#E3F2FD', fs=8, bc='#42A5F5', lw=1.0)
arrow(ax, cx, y_sdp, cx, y_aw + 0.6, c='#1565C0', lw=1.2)

# --- Context Vector ---
y_ctx = 5.3
box(ax, cx - bw/2, y_ctx, bw, 0.65,
    'Context Vector: $c = \\sum_i \\alpha_i \\cdot v_i$',
    '#C8E6C9', fs=9, bold=True, bc='#2E7D32')
arrow(ax, cx, y_aw, cx, y_ctx + 0.65, c='#1565C0', lw=1.2)

# ========== 4. Concat & 全连接 ==========
y_concat = 4.0
box(ax, cx - bw/2, y_concat, bw, 0.7,
    'Concatenate & Linear Projection', C_NORM, fs=9, bold=True)
arrow(ax, cx, y_ctx, cx, y_concat + 0.7)

# 残差连接: 从 LSTM hidden states 直接到 concat
darrow(ax, cx + bw/2 + 0.3, y_h - 0.3, cx + bw/2 + 0.3, y_concat + 0.35)
arrow(ax, cx + bw/2 + 0.3, y_concat + 0.35, cx + bw/2, y_concat + 0.35, c=C_RES, lw=1.2)
ax.text(cx + bw/2 + 0.55, (y_h - 0.3 + y_concat + 0.35)/2, 'Residual',
        fontsize=8, color=C_RES, rotation=90, ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='none'))

# ========== 5. LayerNorm ==========
y_ln = 3.1
box(ax, cx - bw/2, y_ln, bw, 0.55, 'Layer Normalization', C_NORM, fs=9)
arrow(ax, cx, y_concat, cx, y_ln + 0.55)

# ========== 6. Feed-Forward ==========
y_ff = 2.1
box(ax, cx - bw/2, y_ff, bw, 0.65,
    'Feed-Forward Network\n(FC → GELU → Dropout → FC)', C_FFN, fs=8.5, bold=True)
arrow(ax, cx, y_ln, cx, y_ff + 0.65)

# ========== 7. 输出 ==========
y_out = 1.0
box(ax, cx - bw/2, y_out, bw, 0.7,
    'Output: $\\hat{y}$ (Prediction)', C_OUTPUT, fs=10, bold=True, bc='#C62828')
arrow(ax, cx, y_ff, cx, y_out + 0.7)

# ========== 右侧注释说明 ==========
note_x = 11.8
note_fs = 7.5
notes = [
    (17.5, 'Input: multivariate time\nseries (e.g. 36 timesteps,\n9 water quality features)'),
    (14.5, 'LSTM captures sequential\ndependencies via gating:\n• Forget gate $f_t$\n• Input gate $i_t$\n• Output gate $o_t$'),
    (7.8, 'Attention computes\nweighted sum over all\nhidden states to focus\non important timesteps'),
    (5.0, 'Context vector aggregates\nrelevant information from\nentire input sequence'),
    (2.3, 'FFN refines features\nfor final prediction'),
]
for ny, txt in notes:
    ax.text(note_x, ny, txt, fontsize=note_fs, color='#546E7A', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECEFF1', edgecolor='#B0BEC5', lw=0.8),
            linespacing=1.5)

plt.tight_layout(pad=0.5)
plt.savefig(r'd:\project\1_LSTM_Informer - 副本 - 副本\1_LSTM_Informer\LSTM_Informer\论文图表\LSTM_Attention_Architecture.png',
            dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(r'd:\project\1_LSTM_Informer - 副本 - 副本\1_LSTM_Informer\LSTM_Informer\论文图表\LSTM_Attention_Architecture.pdf',
            bbox_inches='tight', facecolor='white')
print("LSTM+Attention 示意图已保存!")
plt.show()
