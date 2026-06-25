# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

COLORS = {
    'input_fill': '#E8F5E9',
    'input_edge': '#2E7D32',
    'lstm_fill': '#FCE4EC',
    'lstm_edge': '#C2185B',
    'attn_fill': '#E3F2FD',
    'attn_edge': '#1565C0',
    'merge_fill': '#F3E5F5',
    'merge_edge': '#7B1FA2',
    'head_fill': '#FFF3E0',
    'head_edge': '#EF6C00',
    'output_fill': '#E0F7FA',
    'output_edge': '#00695C',
    'panel_edge': '#90A4AE',
    'arrow': '#455A64',
    'note_fill': '#ECEFF1',
    'note_edge': '#B0BEC5',
    'title': '#1A237E',
    'subtitle': '#5C6BC0',
    'gate_fill': '#FFF9C4',
    'gate_edge': '#F9A825',
}

def rounded_box(ax, x, y, w, h, text, fc, ec, fs=12, weight='normal', radius=0.12, align='center', lw=1.8):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.03,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + (w / 2 if align == 'center' else 0.18),
        y + h / 2,
        text,
        ha=align,
        va='center',
        fontsize=fs,
        fontweight=weight,
        color='#263238',
        linespacing=1.35,
    )

def straight_arrow(ax, x1, y1, x2, y2, color=None, lw=1.8, style='-|>'):
    ax.annotate(
        '',
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color or COLORS['arrow'], lw=lw, mutation_scale=16),
    )

def dashed_panel(ax, x, y, w, h, label):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.06,rounding_size=0.18',
        facecolor='none',
        edgecolor=COLORS['panel_edge'],
        linewidth=1.6,
        linestyle='--',
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.2,
        y + h + 0.18,
        label,
        ha='left',
        va='bottom',
        fontsize=12,
        fontweight='bold',
        color='#546E7A',
        bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none'),
    )

def step_badge(ax, x, y, text, fc, ec):
    c = Circle((x, y), 0.22, facecolor=fc, edgecolor=ec, linewidth=1.6)
    ax.add_patch(c)
    ax.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold', color=ec)

def draw_lstm_cells(ax, left, bottom, lang):
    cell_w = 1.7
    cell_h = 1.25
    gap = 0.45
    labels = ['t-2', 't-1', 't']
    input_labels = ['$x_{t-2}$', '$x_{t-1}$', '$x_t$']
    hidden_labels = ['$h_{t-2}$', '$h_{t-1}$', '$h_t$']
    gate_text = ('Forget', 'Input', 'Output') if lang == 'en' else ('遗忘门', '输入门', '输出门')
    cell_caption = 'LSTM Cell' if lang == 'en' else 'LSTM单元'
    state_caption = 'Cell State' if lang == 'en' else '细胞状态'
    for i in range(3):
        x = left + i * (cell_w + gap)
        rounded_box(ax, x, bottom, cell_w, cell_h, '', COLORS['lstm_fill'], COLORS['lstm_edge'], lw=1.8)
        gate_w = 0.42
        gate_h = 0.22
        gate_y = bottom + cell_h - 0.32
        for j, gt in enumerate(gate_text):
            gx = x + 0.13 + j * 0.5
            rounded_box(ax, gx, gate_y, gate_w, gate_h, gt if len(gt) <= 6 else gt[:2], COLORS['gate_fill'], COLORS['gate_edge'], fs=7.2, radius=0.05, lw=1.0)
        rounded_box(ax, x + 0.18, bottom + 0.20, cell_w - 0.36, 0.38, state_caption, '#F8BBD0', '#D81B60', fs=8.0, weight='bold', radius=0.06, lw=1.0)
        ax.text(x + cell_w / 2, bottom + 0.74, cell_caption, ha='center', va='center', fontsize=10.5, fontweight='bold', color='#6A1B9A')
        ax.text(x + cell_w / 2, bottom - 0.22, labels[i], ha='center', va='center', fontsize=10.5, color='#6D4C41', fontweight='bold')
        ax.text(x + cell_w / 2, bottom + cell_h + 0.22, input_labels[i], ha='center', va='center', fontsize=10.5, color='#455A64')
        ax.text(x + cell_w / 2, bottom - 0.58, hidden_labels[i], ha='center', va='center', fontsize=10.5, color='#455A64')
        straight_arrow(ax, x + cell_w / 2, bottom + cell_h + 0.05, x + cell_w / 2, bottom + cell_h - 0.02, color=COLORS['lstm_edge'], lw=1.3)
        straight_arrow(ax, x + cell_w / 2, bottom - 0.02, x + cell_w / 2, bottom - 0.40, color=COLORS['arrow'], lw=1.2)
        if i < 2:
            straight_arrow(ax, x + cell_w, bottom + cell_h / 2, x + cell_w + gap, bottom + cell_h / 2, color=COLORS['lstm_edge'], lw=1.6)
            straight_arrow(ax, x + cell_w, bottom + cell_h - 0.10, x + cell_w + gap, bottom + cell_h - 0.10, color='#D81B60', lw=1.1)
    ax.text(left - 0.35, bottom + cell_h / 2, '...', fontsize=18, color='#90A4AE', ha='center', va='center')
    ax.text(left + 3 * (cell_w + gap) - gap + 0.35, bottom + cell_h / 2, '...', fontsize=18, color='#90A4AE', ha='center', va='center')

def draw_diagram(lang='en'):
    fig, ax = plt.subplots(figsize=(18, 9.5))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 9.5)
    ax.axis('off')

    if lang == 'en':
        title = 'LSTM + Attention Architecture'
        subtitle = 'Compact forecasting pipeline inspired by recent time-series papers: modular blocks, larger labels, minimal equations'
        stage1 = '1. Input'
        stage2 = '2. Sequential Encoding'
        stage3 = '3. Attention Aggregation'
        stage4 = '4. Prediction Head'
        input_text = 'Multivariate time series\n(36 timesteps, 9 features)'
        hidden_text = 'Hidden-state sequence  H = [h1, h2, ..., hT]'
        score_text = 'Attention scoring\nscore(h_t, h_T)'
        weight_text = 'Attention weights\nα = softmax(score)'
        context_text = 'Context vector\nc = Σ α_t h_t'
        merge_text = 'Feature fusion\n[c ; h_T] + linear projection'
        head_text = 'Regression head\nFC → GELU → Dropout → FC'
        out_text = 'prediction  ŷ'
        notes = [
            'LSTM captures short- and mid-range temporal dependencies through gated memory.',
            'Attention reweights all hidden states so the model focuses on informative timesteps.',
            'The context vector and the last hidden state are fused before final regression.',
        ]
        file_stem = 'LSTM_Attention_Architecture_Optimized_EN'
    else:
        title = 'LSTM + 注意力 模型示意图'
        subtitle = '参考近年时序论文常见风格：模块化分区、字号更大、公式更少、重点更突出'
        stage1 = '1. 输入模块'
        stage2 = '2. 序列编码'
        stage3 = '3. 注意力聚合'
        stage4 = '4. 预测头'
        input_text = '多变量时间序列\n（36个时间步，9个特征）'
        hidden_text = '隐状态序列  H = [h1, h2, ..., hT]'
        score_text = '注意力打分\nscore(h_t, h_T)'
        weight_text = '注意力权重\nα = softmax(score)'
        context_text = '上下文向量\nc = Σ α_t h_t'
        merge_text = '特征融合\n[c ; h_T] + 线性映射'
        head_text = '回归预测头\nFC → GELU → Dropout → FC'
        out_text = '预测值  ŷ'
        notes = [
            'LSTM 通过门控记忆捕获短期与中期时序依赖。',
            '注意力机制会对全部隐状态重新加权，突出关键时间步。',
            '上下文向量与最后时刻隐状态融合后，再进入回归层输出预测值。',
        ]
        file_stem = 'LSTM_Attention_Architecture_Optimized_CN'

    ax.text(9, 9.05, title, ha='center', va='center', fontsize=20, fontweight='bold', color=COLORS['title'])
    ax.text(9, 8.70, subtitle, ha='center', va='center', fontsize=10.8, color=COLORS['subtitle'])

    dashed_panel(ax, 0.6, 5.8, 2.8, 1.9, stage1)
    dashed_panel(ax, 3.9, 4.6, 6.4, 3.2, stage2)
    dashed_panel(ax, 10.8, 4.6, 3.2, 3.2, stage3)
    dashed_panel(ax, 14.5, 4.9, 2.8, 2.6, stage4)

    step_badge(ax, 0.95, 7.35, '1', COLORS['input_fill'], COLORS['input_edge'])
    rounded_box(ax, 0.95, 6.15, 2.05, 1.05, input_text, COLORS['input_fill'], COLORS['input_edge'], fs=12.5, weight='bold', radius=0.10)

    step_badge(ax, 4.25, 7.35, '2', COLORS['lstm_fill'], COLORS['lstm_edge'])
    draw_lstm_cells(ax, 4.45, 5.75, lang)
    rounded_box(ax, 4.70, 4.85, 5.10, 0.62, hidden_text, '#F8BBD0', COLORS['lstm_edge'], fs=11.5, weight='bold', radius=0.08)

    step_badge(ax, 11.15, 7.35, '3', COLORS['attn_fill'], COLORS['attn_edge'])
    rounded_box(ax, 11.15, 6.65, 2.45, 0.62, score_text, COLORS['attn_fill'], COLORS['attn_edge'], fs=11.2, weight='bold', radius=0.08)
    rounded_box(ax, 11.15, 5.85, 2.45, 0.62, weight_text, '#D6EAF8', COLORS['attn_edge'], fs=11.0, weight='bold', radius=0.08)
    rounded_box(ax, 11.15, 5.05, 2.45, 0.62, context_text, '#D5F5E3', '#2E7D32', fs=11.2, weight='bold', radius=0.08)

    step_badge(ax, 14.85, 7.35, '4', COLORS['head_fill'], COLORS['head_edge'])
    rounded_box(ax, 14.85, 6.45, 2.10, 0.72, merge_text, COLORS['merge_fill'], COLORS['merge_edge'], fs=10.8, weight='bold', radius=0.08)
    rounded_box(ax, 14.85, 5.45, 2.10, 0.72, head_text, COLORS['head_fill'], COLORS['head_edge'], fs=10.6, weight='bold', radius=0.08)
    rounded_box(ax, 14.85, 4.45, 2.10, 0.72, out_text, COLORS['output_fill'], COLORS['output_edge'], fs=12.5, weight='bold', radius=0.08)

    straight_arrow(ax, 3.00, 6.68, 4.15, 6.68, lw=2.0)
    straight_arrow(ax, 9.80, 5.16, 10.95, 5.16, lw=2.0)
    straight_arrow(ax, 13.60, 5.40, 14.80, 6.80, lw=2.0)
    straight_arrow(ax, 15.90, 6.45, 15.90, 6.17, lw=1.8)
    straight_arrow(ax, 15.90, 5.45, 15.90, 5.17, lw=1.8)
    straight_arrow(ax, 9.85, 5.16, 14.40, 5.16, color='#7B1FA2', lw=1.5)

    ax.annotate('', xy=(14.78, 6.80), xytext=(9.80, 5.16), arrowprops=dict(arrowstyle='-|>', lw=1.4, linestyle='--', color=COLORS['merge_edge'], mutation_scale=15))
    ax.text(13.05, 6.05, 'h_T' if lang == 'en' else '最后隐状态 h_T', fontsize=11.0, color=COLORS['merge_edge'], fontweight='bold')

    rounded_box(ax, 0.9, 1.2, 16.0, 2.15, '', 'white', '#CFD8DC', fs=1, radius=0.10, lw=1.2)
    note_title = 'Figure notes' if lang == 'en' else '图注说明'
    ax.text(1.25, 3.00, note_title, fontsize=13, fontweight='bold', color='#455A64', ha='left', va='center')
    for idx, note in enumerate(notes):
        y = 2.55 - idx * 0.58
        ax.text(1.35, y, f'{idx + 1}. {note}', fontsize=11.9, color='#546E7A', ha='left', va='center')

    caption = 'Recommended for paper insertion: clean modular layout with readable labels.' if lang == 'en' else '适合直接插入论文：模块分区清晰，字号更大，结构重点更明确。'
    ax.text(9, 0.42, caption, ha='center', va='center', fontsize=10.5, color='#607D8B')

    base = 'd:\\project\\1_LSTM_Informer - 副本 - 副本\\1_LSTM_Informer\\LSTM_Informer\\论文图表\\'
    plt.tight_layout(pad=0.6)
    plt.savefig(base + file_stem + '.png', dpi=320, bbox_inches='tight', facecolor='white')
    plt.savefig(base + file_stem + '.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

if __name__ == '__main__':
    draw_diagram('en')
    draw_diagram('cn')
    print('LSTM+Attention bilingual diagrams saved.')
