# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

COLORS = {
    'source_fill': '#E3F2FD',
    'source_edge': '#1565C0',
    'target_fill': '#FCE4EC',
    'target_edge': '#C62828',
    'weight_fill': '#F3E5F5',
    'weight_edge': '#7B1FA2',
    'lstm_fill': '#FFF3E0',
    'lstm_edge': '#EF6C00',
    'error_fill': '#FFEBEE',
    'error_edge': '#D32F2F',
    'ensemble_fill': '#FFF9C4',
    'ensemble_edge': '#F9A825',
    'output_fill': '#E0F7FA',
    'output_edge': '#00695C',
    'loop_fill': '#E8F5E9',
    'loop_edge': '#2E7D32',
    'panel_edge': '#90A4AE',
    'title': '#1A237E',
    'subtitle': '#5C6BC0',
    'arrow': '#455A64',
}

def rounded_box(ax, x, y, w, h, text, fc, ec, fs=12, weight='normal', radius=0.12, lw=1.8):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.03,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight=weight, color='#263238', linespacing=1.35)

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
    ax.text(x + 0.18, y + h + 0.16, label, ha='left', va='bottom', fontsize=12, fontweight='bold', color='#546E7A', bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none'))

def straight_arrow(ax, x1, y1, x2, y2, color=None, lw=1.8, style='-|>'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=style, color=color or COLORS['arrow'], lw=lw, mutation_scale=16))

def curved_arrow(ax, x1, y1, x2, y2, rad=0.25, color=None, lw=1.8):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=color or COLORS['arrow'], lw=lw, mutation_scale=16, connectionstyle=f'arc3,rad={rad}'))

def elbow_arrow(ax, points, color=None, lw=1.8):
    line_color = color or COLORS['arrow']
    for (x1, y1), (x2, y2) in zip(points[:-2], points[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=line_color, lw=lw, solid_capstyle='round')
    straight_arrow(ax, points[-2][0], points[-2][1], points[-1][0], points[-1][1], color=line_color, lw=lw)

def step_badge(ax, x, y, text, fc, ec):
    c = Circle((x, y), 0.22, facecolor=fc, edgecolor=ec, linewidth=1.6)
    ax.add_patch(c)
    ax.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold', color=ec)

def learner_stack(ax, x, y, lang):
    labels = ['Learner 1', 'Learner 2', 'Learner T'] if lang == 'en' else ['学习器1', '学习器2', '学习器T']
    offsets = [0.0, -0.78, -1.56]
    for label, dy in zip(labels, offsets):
        rounded_box(ax, x, y + dy, 1.85, 0.56, label, COLORS['lstm_fill'], COLORS['lstm_edge'], fs=10.0, weight='bold', radius=0.08, lw=1.4)

def draw_diagram(lang='en'):
    fig, ax = plt.subplots(figsize=(18, 10.5))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10.5)
    ax.axis('off')

    if lang == 'en':
        title = 'TrAdaBoost + LSTM Architecture'
        subtitle = 'Cleaner transfer-learning workflow: domain split, iterative reweighting, and ensemble prediction'
        p1 = '1. Domain Preparation'
        p2 = '2. Iterative Reweighting and LSTM Training'
        p3 = '3. Ensemble Prediction'
        input_text = 'DO univariate sequence\n(sliding window samples)'
        source_text = 'Source domain\nfirst 80% of samples'
        target_text = 'Target domain\nlast 20% of samples'
        init_text = 'Initialize sample weights\nw^(0) = 1 / N'
        weighted_text = 'Weighted training set\n(X, y, w^(t))'
        lstm_text = 'LSTM base learner\n3-layer LSTM + FC head'
        pred_text = 'Weak prediction\nŷ^(t)'
        err_text = 'Target-aware error\nε_t'
        src_update = 'Down-weight source\nsamples with high error'
        tgt_update = 'Up-weight difficult\ntarget samples'
        norm_text = 'Normalize weights\nand start next iteration'
        save_text = 'Keep learner L_t\nand learner weight β_t'
        ens_text = 'Weighted ensemble of accepted learners'
        out_text = 'Final prediction'
        loop_label = 'Repeat for t = 1 ... T'
        notes = [
            'The source-target split makes the temporal distribution shift explicit.',
            'Each round trains one LSTM weak learner on reweighted samples.',
            'TrAdaBoost suppresses misleading source samples and emphasizes difficult target samples.',
            'The final prediction is produced by weighted aggregation of retained learners.',
        ]
        file_stem = 'TrAdaBoost_LSTM_Architecture_Optimized_EN'
    else:
        title = 'TrAdaBoost + LSTM 模型示意图'
        subtitle = '更适合论文展示的迁移学习流程：域划分、迭代重加权、集成输出'
        p1 = '1. 域划分与数据准备'
        p2 = '2. 迭代重加权 + LSTM训练'
        p3 = '3. 集成预测输出'
        input_text = 'DO单变量序列\n（滑动窗口样本）'
        source_text = '源域\n前80%样本'
        target_text = '目标域\n后20%样本'
        init_text = '初始化样本权重\nw^(0) = 1 / N'
        weighted_text = '加权训练集\n(X, y, w^(t))'
        lstm_text = 'LSTM弱学习器\n3层LSTM + 全连接头'
        pred_text = '单轮预测结果\nŷ^(t)'
        err_text = '目标域相关误差\nε_t'
        src_update = '降低高误差\n源域样本权重'
        tgt_update = '提高困难\n目标样本权重'
        norm_text = '权重归一化\n进入下一轮迭代'
        save_text = '保留学习器 L_t\n及其权重 β_t'
        ens_text = '对保留下来的学习器进行加权集成'
        out_text = '最终预测值'
        loop_label = '循环迭代  t = 1 ... T'
        notes = [
            '源域/目标域划分体现了时间分布漂移，这是迁移学习的核心前提。',
            '每一轮都会在当前权重下训练一个新的 LSTM 弱学习器。',
            'TrAdaBoost 会削弱误导性的源域样本，同时强调困难的目标域样本。',
            '最终结果由多个有效学习器加权聚合得到。',
        ]
        file_stem = 'TrAdaBoost_LSTM_Architecture_Optimized_CN'

    ax.text(9, 10.00, title, ha='center', va='center', fontsize=20, fontweight='bold', color=COLORS['title'])
    ax.text(9, 9.65, subtitle, ha='center', va='center', fontsize=10.8, color=COLORS['subtitle'])

    dashed_panel(ax, 0.7, 5.95, 5.0, 2.85, p1)
    dashed_panel(ax, 6.1, 2.95, 6.9, 5.85, p2)
    dashed_panel(ax, 13.55, 4.10, 3.55, 4.10, p3)

    step_badge(ax, 1.10, 8.45, '1', COLORS['loop_fill'], COLORS['loop_edge'])
    rounded_box(ax, 1.05, 7.25, 1.95, 0.82, input_text, COLORS['loop_fill'], COLORS['loop_edge'], fs=12.0, weight='bold', radius=0.08)
    rounded_box(ax, 3.45, 7.50, 1.65, 0.66, source_text, COLORS['source_fill'], COLORS['source_edge'], fs=10.7, weight='bold', radius=0.08)
    rounded_box(ax, 3.45, 6.70, 1.65, 0.66, target_text, COLORS['target_fill'], COLORS['target_edge'], fs=10.7, weight='bold', radius=0.08)
    rounded_box(ax, 1.25, 6.05, 3.95, 0.68, init_text, COLORS['weight_fill'], COLORS['weight_edge'], fs=10.9, weight='bold', radius=0.08)

    straight_arrow(ax, 3.00, 7.72, 3.45, 7.83, color=COLORS['source_edge'], lw=1.4)
    straight_arrow(ax, 3.00, 7.48, 3.45, 7.03, color=COLORS['target_edge'], lw=1.4)
    straight_arrow(ax, 4.28, 7.50, 3.65, 6.73, lw=1.2)
    straight_arrow(ax, 4.28, 6.70, 4.05, 6.73, lw=1.2)

    step_badge(ax, 6.45, 8.45, '2', COLORS['loop_fill'], COLORS['loop_edge'])
    rounded_box(ax, 8.10, 7.55, 2.40, 0.74, weighted_text, COLORS['weight_fill'], COLORS['weight_edge'], fs=11.2, weight='bold', radius=0.08)
    rounded_box(ax, 6.75, 6.40, 2.25, 0.78, lstm_text, COLORS['lstm_fill'], COLORS['lstm_edge'], fs=10.9, weight='bold', radius=0.08)
    rounded_box(ax, 9.75, 6.40, 2.00, 0.78, err_text, COLORS['error_fill'], COLORS['error_edge'], fs=11.1, weight='bold', radius=0.08)
    rounded_box(ax, 7.00, 5.35, 1.75, 0.64, pred_text, '#D5F5E3', '#2E7D32', fs=10.8, weight='bold', radius=0.08)
    rounded_box(ax, 8.70, 4.80, 2.10, 0.78, src_update, COLORS['source_fill'], COLORS['source_edge'], fs=10.2, weight='bold', radius=0.08)
    rounded_box(ax, 11.00, 4.80, 1.70, 0.78, tgt_update, COLORS['target_fill'], COLORS['target_edge'], fs=10.0, weight='bold', radius=0.08)
    rounded_box(ax, 9.05, 3.85, 2.55, 0.74, norm_text, COLORS['weight_fill'], COLORS['weight_edge'], fs=10.9, weight='bold', radius=0.08)
    rounded_box(ax, 8.10, 3.00, 4.15, 0.74, save_text, COLORS['loop_fill'], COLORS['loop_edge'], fs=10.8, weight='bold', radius=0.08)

    elbow_arrow(ax, [(5.20, 6.39), (5.85, 6.39), (5.85, 7.92), (8.10, 7.92)], lw=1.8)
    straight_arrow(ax, 9.30, 7.55, 8.05, 7.18, color=COLORS['loop_edge'], lw=1.5)
    straight_arrow(ax, 7.88, 6.40, 7.88, 5.99, lw=1.5)
    elbow_arrow(ax, [(8.75, 5.67), (9.35, 5.67), (9.35, 6.79), (9.75, 6.79)], lw=1.5)
    straight_arrow(ax, 10.75, 6.40, 10.75, 5.58, lw=1.5)
    straight_arrow(ax, 10.75, 5.58, 9.75, 5.58, lw=1.2)
    straight_arrow(ax, 10.75, 5.58, 11.85, 5.58, lw=1.2)
    straight_arrow(ax, 9.75, 4.80, 9.95, 4.59, lw=1.4)
    straight_arrow(ax, 11.85, 4.80, 10.75, 4.59, lw=1.4)
    straight_arrow(ax, 10.32, 3.85, 10.32, 3.74, lw=1.4)
    elbow_arrow(ax, [(8.10, 3.37), (6.55, 3.37), (6.55, 7.92), (8.10, 7.92)], color=COLORS['loop_edge'], lw=2.0)
    ax.text(6.28, 5.65, loop_label, fontsize=10.8, color=COLORS['loop_edge'], fontweight='bold', ha='center', va='center', rotation=90)

    step_badge(ax, 13.92, 7.95, '3', COLORS['ensemble_fill'], COLORS['ensemble_edge'])
    learner_stack(ax, 14.38, 7.38, lang)
    rounded_box(ax, 13.98, 5.20, 2.70, 0.72, ens_text, COLORS['ensemble_fill'], COLORS['ensemble_edge'], fs=10.9, weight='bold', radius=0.08)
    rounded_box(ax, 14.28, 4.30, 2.10, 0.72, out_text, COLORS['output_fill'], COLORS['output_edge'], fs=12.0, weight='bold', radius=0.08)

    elbow_arrow(ax, [(12.25, 3.37), (13.20, 3.37), (13.20, 5.56), (13.98, 5.56)], lw=1.8)
    straight_arrow(ax, 15.30, 6.60, 15.30, 5.92, lw=1.5)
    straight_arrow(ax, 15.33, 5.20, 15.33, 5.02, lw=1.5)

    rounded_box(ax, 0.9, 0.90, 16.1, 1.55, '', 'white', '#CFD8DC', fs=1, radius=0.10, lw=1.2)
    note_title = 'Figure notes' if lang == 'en' else '图注说明'
    ax.text(1.20, 2.12, note_title, fontsize=13, fontweight='bold', color='#455A64', ha='left', va='center')
    for idx, note in enumerate(notes):
        ax.text(1.25 + (idx % 2) * 7.8, 1.62 - (idx // 2) * 0.52, f'{idx + 1}. {note}', fontsize=11.3, color='#546E7A', ha='left', va='center')

    legend_y = 0.38
    legend = [
        (1.3, COLORS['source_fill'], COLORS['source_edge'], 'Source' if lang == 'en' else '源域'),
        (4.1, COLORS['target_fill'], COLORS['target_edge'], 'Target' if lang == 'en' else '目标域'),
        (6.9, COLORS['weight_fill'], COLORS['weight_edge'], 'Weights' if lang == 'en' else '权重'),
        (9.7, COLORS['lstm_fill'], COLORS['lstm_edge'], 'LSTM learner' if lang == 'en' else 'LSTM学习器'),
        (13.0, COLORS['ensemble_fill'], COLORS['ensemble_edge'], 'Ensemble' if lang == 'en' else '集成'),
    ]
    for lx, fc, ec, label in legend:
        rounded_box(ax, lx, legend_y, 0.48, 0.24, '', fc, ec, fs=1, radius=0.04, lw=1.0)
        ax.text(lx + 0.62, legend_y + 0.12, label, fontsize=9.8, color='#546E7A', ha='left', va='center')

    base = 'd:\\project\\1_LSTM_Informer - 副本 - 副本\\1_LSTM_Informer\\LSTM_Informer\\论文图表\\'
    plt.tight_layout(pad=0.6)
    plt.savefig(base + file_stem + '.png', dpi=320, bbox_inches='tight', facecolor='white')
    plt.savefig(base + file_stem + '.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

if __name__ == '__main__':
    draw_diagram('en')
    draw_diagram('cn')
    print('TrAdaBoost+LSTM bilingual diagrams saved.')
