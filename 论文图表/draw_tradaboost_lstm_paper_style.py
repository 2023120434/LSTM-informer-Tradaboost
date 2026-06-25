import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib
import matplotlib.patches as mpatches

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial', 'Times New Roman']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

COLORS = {
    'ink': '#1F1F1F',
    'muted': '#61707F',
    'dash': '#A3B1C2',
    'src': '#6EA6DE',
    'src_fill': '#F7FBFF',
    'tgt': '#E25D5D',
    'tgt_fill': '#FFF8F8',
    'mix': '#8BC17A',
    'mix_fill': '#FCFFF7',
    'gold': '#D6B15A',
    'gold_fill': '#FFF4CC',
    'w': '#7E5BB8',
    'ens': '#8DAA52',
    'ens_fill': '#E6EFCF',
    'pred': '#F0A824',
}

def dashed_panel(ax, x, y, w, h, label, edge, fill='none'):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.03,rounding_size=0.08',
        facecolor=fill,
        edgecolor=edge,
        linestyle=(0, (4, 3)),
        linewidth=1.0,
    )
    ax.add_patch(patch)
    ax.text(x + 0.06, y + h + 0.08, label, ha='left', va='bottom', fontsize=10.2, color=COLORS['ink'])

def thin_box(ax, x, y, w, h, text, edge, fill='white', fs=9.0, lw=1.0, weight='normal', color=None):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.02,rounding_size=0.04',
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=color or COLORS['ink'], fontweight=weight, linespacing=1.3)

def arrow(ax, x1, y1, x2, y2, color=None, lw=1.2, style='-|>', shrink_a=1.4, shrink_b=1.4):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=style, lw=lw, color=color or COLORS['ink'], mutation_scale=12, shrinkA=shrink_a, shrinkB=shrink_b))

def curved_arrow(ax, x1, y1, x2, y2, color=None, lw=1.0, rad=0.25, style='-|>'):
    patch = mpatches.FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, linewidth=lw, color=color or COLORS['ink'], connectionstyle=f'arc3,rad={rad}')
    ax.add_patch(patch)

def line(ax, x1, y1, x2, y2, color=None, lw=1.0, ls='-'):
    ax.plot([x1, x2], [y1, y2], color=color or COLORS['ink'], lw=lw, linestyle=ls)

def polyline_arrow(ax, pts, color=None, lw=1.0):
    use_color = color or COLORS['ink']
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        line(ax, x1, y1, x2, y2, color=use_color, lw=lw)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=use_color, lw=lw)

def cylinder(ax, x, y, w, h, label, edge, fill, points, fs=8.4):
    rect = mpatches.Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=1.15)
    top = mpatches.Ellipse((x + w / 2, y + h), w, 0.28, facecolor=fill, edgecolor=edge, linewidth=1.15)
    bottom = mpatches.Arc((x + w / 2, y), w, 0.28, theta1=180, theta2=360, edgecolor=edge, linewidth=1.15)
    ax.add_patch(rect)
    ax.add_patch(top)
    ax.add_patch(bottom)
    line(ax, x, y, x, y + h, color=edge, lw=1.15)
    line(ax, x + w, y, x + w, y + h, color=edge, lw=1.15)
    ax.text(x + w / 2, y + h + 0.01, label, ha='center', va='center', fontsize=fs, color=edge, fontstyle='italic')
    for rx, ry, marker, size, color in points:
        ax.scatter(x + rx * w, y + 0.12 + ry * (h - 0.24), s=size, c=color, marker=marker, linewidths=0, zorder=6)

def repeat_icon(ax, x, y):
    curved_arrow(ax, x - 0.20, y + 0.08, x + 0.20, y + 0.08, color=COLORS['ens'], lw=1.0, rad=0.75)
    curved_arrow(ax, x + 0.20, y - 0.08, x - 0.20, y - 0.08, color=COLORS['pred'], lw=1.0, rad=0.75)

def main():
    fig, ax = plt.subplots(figsize=(13.8, 8.2))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 8.3)
    ax.axis('off')

    ax.text(6.90, 7.95, 'Project-specific TrAdaBoost-LSTM Branch', ha='center', va='center', fontsize=15.0, fontweight='bold', color=COLORS['ink'])
    ax.text(6.90, 7.62, 'Paper-style adaptation aligned with the current LSTM-Informer project', ha='center', va='center', fontsize=9.8, color=COLORS['muted'], style='italic')

    thin_box(ax, 0.42, 6.82, 2.55, 0.66, 'Normalized target column\nsliding windows (n_past)', COLORS['ink'], fill='white', fs=8.8, weight='bold')

    src_points = [
        (0.15, 0.18, 'o', 20, COLORS['src']), (0.33, 0.58, 'o', 20, COLORS['src']),
        (0.46, 0.30, 'o', 20, COLORS['src']), (0.62, 0.70, 'o', 20, COLORS['src']),
        (0.74, 0.40, 'o', 20, COLORS['src']), (0.24, 0.80, 'o', 20, COLORS['src']),
        (0.55, 0.15, 'o', 20, COLORS['src']), (0.83, 0.68, 'o', 20, COLORS['src'])
    ]
    tgt_points = [
        (0.18, 0.18, '^', 30, COLORS['tgt']), (0.36, 0.56, '^', 30, COLORS['tgt']),
        (0.52, 0.28, '^', 30, COLORS['tgt']), (0.69, 0.68, '^', 30, COLORS['tgt']),
        (0.82, 0.38, '^', 30, COLORS['tgt']), (0.24, 0.78, '^', 30, COLORS['tgt'])
    ]
    mix_points = [
        (0.14, 0.22, 'o', 18, COLORS['src']), (0.28, 0.68, '^', 26, COLORS['tgt']),
        (0.40, 0.34, 'o', 18, COLORS['src']), (0.55, 0.76, '^', 26, COLORS['tgt']),
        (0.68, 0.52, 'o', 18, COLORS['src']), (0.81, 0.24, '^', 26, COLORS['tgt']),
        (0.22, 0.84, 'o', 18, COLORS['src']), (0.44, 0.16, '^', 26, COLORS['tgt']),
        (0.74, 0.74, 'o', 18, COLORS['src'])
    ]

    cylinder(ax, 0.78, 4.82, 1.82, 1.02, 'Source domain windows\n(earlier 80%)', COLORS['src'], COLORS['src_fill'], src_points)
    cylinder(ax, 0.78, 2.55, 1.82, 1.02, 'Target domain windows\n(later 20%)', COLORS['tgt'], COLORS['tgt_fill'], tgt_points)
    arrow(ax, 1.70, 6.82, 1.66, 5.98, color=COLORS['src'], lw=1.0)
    arrow(ax, 1.70, 6.82, 1.66, 3.71, color=COLORS['tgt'], lw=1.0)

    plus = Circle((3.38, 4.12), 0.23, facecolor='#FFC94D', edgecolor='none')
    ax.add_patch(plus)
    ax.text(3.38, 4.12, '+', ha='center', va='center', fontsize=16, fontweight='bold', color='white')
    arrow(ax, 2.62, 5.18, 3.14, 4.34, color=COLORS['src'], lw=1.0)
    arrow(ax, 2.62, 3.05, 3.14, 3.90, color=COLORS['tgt'], lw=1.0)

    cylinder(ax, 4.02, 3.48, 2.08, 1.12, 'Merged weighted set\n(X, y, w^(t))', COLORS['mix'], COLORS['mix_fill'], mix_points, fs=8.5)
    arrow(ax, 3.62, 4.12, 4.02, 4.12, color='#D39C12', lw=1.1)

    dashed_panel(ax, 6.55, 4.10, 6.55, 2.92, 'Weak learner training  (iteration t)', COLORS['gold'], fill=COLORS['gold_fill'])
    thin_box(ax, 6.82, 5.77, 1.08, 0.48, 'Input\nwindow', COLORS['ink'], fs=8.4, weight='bold')
    ax.text(7.36, 5.18, '$x_{t-p+1}$\n$\\vdots$\n$x_t$', ha='center', va='center', fontsize=9.1, color=COLORS['muted'])
    thin_box(ax, 8.22, 5.74, 0.88, 0.44, 'LSTM\n1', COLORS['gold'], fill='white', fs=7.9, weight='bold')
    thin_box(ax, 9.32, 5.74, 0.88, 0.44, 'LSTM\n2', COLORS['gold'], fill='white', fs=7.9, weight='bold')
    thin_box(ax, 10.42, 5.74, 0.88, 0.44, 'LSTM\n3', COLORS['gold'], fill='white', fs=7.9, weight='bold')
    thin_box(ax, 11.62, 5.74, 1.08, 0.44, 'FC head\n64→32→1', COLORS['gold'], fill='white', fs=7.8, weight='bold')
    thin_box(ax, 11.88, 4.95, 0.64, 0.34, '$\\hat{y}^{(t)}$', COLORS['pred'], fill='white', fs=8.7, weight='bold')
    arrow(ax, 6.08, 4.14, 6.92, 6.00, color=COLORS['mix'], lw=1.05)
    arrow(ax, 7.90, 5.98, 8.22, 5.98, color=COLORS['ink'], lw=1.0)
    arrow(ax, 9.10, 5.96, 9.32, 5.96, color=COLORS['ink'], lw=1.0)
    arrow(ax, 10.20, 5.96, 10.42, 5.96, color=COLORS['ink'], lw=1.0)
    arrow(ax, 11.30, 5.96, 11.62, 5.96, color=COLORS['ink'], lw=1.0)
    arrow(ax, 12.16, 5.72, 12.16, 5.31, color=COLORS['ink'], lw=1.0)
    ax.text(7.33, 4.30, 'Input', ha='center', va='center', fontsize=8.2, color=COLORS['muted'])
    ax.text(9.76, 4.30, '3-layer LSTM learner', ha='center', va='center', fontsize=8.2, color=COLORS['muted'])
    ax.text(12.05, 4.30, 'Output', ha='center', va='center', fontsize=8.2, color=COLORS['muted'])

    thin_box(ax, 7.12, 4.46, 1.34, 0.32, 'target loss  $\\epsilon_t$', COLORS['tgt'], fill='white', fs=8.0)
    thin_box(ax, 8.74, 4.46, 1.16, 0.32, 'source  $\\downarrow$', COLORS['src'], fill='white', fs=8.0)
    thin_box(ax, 10.04, 4.46, 1.16, 0.32, 'target  $\\uparrow$', COLORS['tgt'], fill='white', fs=8.0)
    thin_box(ax, 11.34, 4.46, 1.08, 0.32, 'normalize', COLORS['w'], fill='white', fs=8.0)
    arrow(ax, 12.16, 4.95, 12.16, 4.80, color=COLORS['pred'], lw=1.0)
    arrow(ax, 11.88, 4.62, 8.46, 4.62, color=COLORS['ink'], lw=0.95)
    arrow(ax, 8.46, 4.62, 8.74, 4.62, color=COLORS['ink'], lw=0.95)
    arrow(ax, 9.90, 4.62, 10.04, 4.62, color=COLORS['ink'], lw=0.95)
    arrow(ax, 11.20, 4.62, 11.34, 4.62, color=COLORS['ink'], lw=0.95)

    thin_box(ax, 10.46, 3.60, 1.58, 0.32, 'save  $L_t,\\beta_t$', COLORS['ens'], fill='white', fs=8.0)
    arrow(ax, 11.88, 4.10, 11.24, 3.92, color=COLORS['ens'], lw=1.0)
    curved_arrow(ax, 11.86, 4.44, 5.96, 4.34, color=COLORS['ens'], lw=1.0, rad=0.32)
    ax.text(8.74, 3.88, 'update  $w^{(t+1)}$  and repeat', ha='center', va='center', fontsize=8.2, color=COLORS['ens'])

    repeat_icon(ax, 11.94, 3.18)
    arrow(ax, 11.24, 3.60, 11.24, 2.98, color=COLORS['ens'], lw=1.0)

    dashed_panel(ax, 8.38, 0.82, 4.78, 2.34, 'Saved learners and aggregation', COLORS['ens'], fill=COLORS['ens_fill'])
    rows = [2.64, 2.20, 1.76, 1.32]
    beta_labels = ['$\\beta_1$', '$\\beta_2$', '$\\vdots$', '$\\beta_T$']
    learner_labels = ['$L_1$', '$L_2$', '$\\cdots$', '$L_T$']
    for row, beta_label, learner_label in zip(rows, beta_labels, learner_labels):
        thin_box(ax, 8.82, row, 0.72, 0.28, beta_label, COLORS['ens'], fill='white', fs=8.0)
        thin_box(ax, 10.06, row, 0.84, 0.28, learner_label, COLORS['ens'], fill='white', fs=8.0)
        arrow(ax, 9.54, row + 0.14, 10.06, row + 0.14, color=COLORS['ens'], lw=0.9)

    merge_node = Circle((7.42, 1.96), 0.47, facecolor='white', edgecolor=COLORS['ink'], linewidth=1.0)
    ax.add_patch(merge_node)
    ax.text(7.42, 1.96, 'adaptive\naggregation', ha='center', va='center', fontsize=8.1, color=COLORS['ink'], fontweight='bold')
    for row in rows:
        line(ax, 8.82, row + 0.14, 7.82, 1.96, color=COLORS['ink'], lw=0.85)

    thin_box(ax, 1.00, 1.72, 1.62, 0.42, 'target-domain\nforecast', COLORS['pred'], fill='white', fs=8.2, weight='bold')
    thin_box(ax, 3.00, 1.72, 1.64, 0.42, 'inverse\nnormalization', COLORS['ink'], fill='white', fs=8.2)
    thin_box(ax, 5.08, 1.72, 1.32, 0.42, 'trad_pred', COLORS['pred'], fill='white', fs=8.7, weight='bold')
    arrow(ax, 6.95, 1.96, 2.62, 1.94, color=COLORS['ink'], lw=1.05)
    arrow(ax, 2.62, 1.94, 3.00, 1.94, color=COLORS['ink'], lw=1.0)
    arrow(ax, 4.64, 1.94, 5.08, 1.94, color=COLORS['ink'], lw=1.0)
    thin_box(ax, 4.58, 0.94, 2.44, 0.34, 'later blended with  base_pred', COLORS['dash'], fill='white', fs=8.1, color=COLORS['muted'])
    arrow(ax, 5.74, 1.72, 5.78, 1.28, color=COLORS['dash'], lw=0.95)

    ax.text(6.90, 0.36, 'This adaptation follows the reference paper style, but uses the current project flow: normalized target series → temporal source/target split → TrAdaBoost-LSTM learners → inverse normalization → trad_pred.', ha='center', va='center', fontsize=8.3, color=COLORS['muted'])

    base = 'd:\\project\\1_LSTM_Informer - 副本 - 副本\\1_LSTM_Informer\\LSTM_Informer\\论文图表\\'
    plt.tight_layout(pad=0.25)
    plt.savefig(base + 'TrAdaBoost_LSTM_Project_PaperStyle.png', dpi=320, bbox_inches='tight', facecolor='white')
    plt.savefig(base + 'TrAdaBoost_LSTM_Project_PaperStyle.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
