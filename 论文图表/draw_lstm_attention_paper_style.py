import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib
import textwrap

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial', 'Times New Roman']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

COLORS = {
    'ink': '#202020',
    'muted': '#606A78',
    'dash': '#9AAABD',
    'blue': '#3E6FB0',
    'green': '#7EAF4B',
    'gold': '#D1A24B',
    'red': '#C75C5C',
}


def dashed_panel(ax, x, y, w, h, label):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.03,rounding_size=0.08',
        facecolor='none',
        edgecolor=COLORS['dash'],
        linestyle=(0, (4, 3)),
        linewidth=1.0,
    )
    ax.add_patch(patch)
    ax.text(x + 0.05, y + h + 0.08, label, ha='left', va='bottom', fontsize=10.2, color=COLORS['ink'])


def thin_box(ax, x, y, w, h, text, edge, fill='white', fs=9.5, lw=1.0, weight='normal'):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.02,rounding_size=0.04',
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=COLORS['ink'], fontweight=weight)


def arrow(ax, x1, y1, x2, y2, color=None, lw=1.1, style='-|>', shrink_a=1.8, shrink_b=1.8):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=style, lw=lw, color=color or COLORS['ink'], mutation_scale=11, shrinkA=shrink_a, shrinkB=shrink_b))


def line(ax, x1, y1, x2, y2, color=None, lw=1.1, ls='-'):
    ax.plot([x1, x2], [y1, y2], color=color or COLORS['ink'], lw=lw, linestyle=ls)


def polyline_arrow(ax, pts, color=None, lw=1.1):
    use_color = color or COLORS['ink']
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        line(ax, x1, y1, x2, y2, color=use_color, lw=lw)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=use_color, lw=lw)


def op(ax, x, y, label, fc='white', ec=None, r=0.14, fs=9.5):
    circ = Circle((x, y), r, facecolor=fc, edgecolor=ec or COLORS['ink'], linewidth=0.9)
    ax.add_patch(circ)
    ax.text(x, y, label, ha='center', va='center', fontsize=fs, color=COLORS['ink'], fontweight='bold')


def junction(ax, x, y, r=0.026):
    circ = Circle((x, y), r, facecolor=COLORS['ink'], edgecolor=COLORS['ink'], linewidth=0)
    ax.add_patch(circ)


def draw_notes(ax, zh_note, en_note):
    zh_wrapped = textwrap.fill(zh_note, width=76)
    en_wrapped = textwrap.fill(en_note, width=100)
    ax.text(0.70, 1.62, '注：', ha='left', va='top', fontsize=13.5, fontweight='bold', color=COLORS['ink'])
    ax.text(1.18, 1.62, zh_wrapped, ha='left', va='top', fontsize=10.3, color=COLORS['ink'], linespacing=1.55)
    ax.text(0.70, 0.78, 'Note:', ha='left', va='top', fontsize=13.0, fontweight='bold', color=COLORS['ink'])
    ax.text(1.34, 0.78, en_wrapped, ha='left', va='top', fontsize=10.0, color=COLORS['ink'], linespacing=1.55)


def draw_lstm_cell(ax):
    dashed_panel(ax, 1.55, 3.65, 5.25, 3.25, 'LSTM encoding')
    cell = FancyBboxPatch((3.20, 4.35), 2.95, 2.18, boxstyle='round,pad=0.03,rounding_size=0.12', facecolor='none', edgecolor=COLORS['ink'], linewidth=1.1)
    ax.add_patch(cell)

    line(ax, 2.30, 6.02, 3.86, 6.02)
    line(ax, 4.14, 6.02, 5.16, 6.02)
    line(ax, 5.44, 6.02, 6.02, 6.02)
    line(ax, 6.50, 6.02, 6.90, 6.02)
    line(ax, 2.30, 4.92, 6.90, 4.92, lw=1.15)
    arrow(ax, 6.90, 6.02, 7.25, 6.02)
    arrow(ax, 6.90, 4.92, 7.25, 4.92)
    ax.text(2.12, 6.02, 'C_{t-1}', ha='right', va='center', fontsize=10.5, color=COLORS['ink'])
    ax.text(2.12, 4.92, 'h_{t-1}', ha='right', va='center', fontsize=10.5, color=COLORS['ink'])
    ax.text(7.30, 6.02, 'C_t', ha='left', va='center', fontsize=10.5, color=COLORS['ink'])
    ax.text(7.30, 4.92, 'h_t', ha='left', va='center', fontsize=10.5, color=COLORS['ink'])
    ax.text(3.38, 3.96, 'x_t', ha='center', va='top', fontsize=10.2, color=COLORS['ink'])
    arrow(ax, 3.38, 3.95, 3.38, 4.90, shrink_b=0.8)
    junction(ax, 3.38, 4.92, r=0.03)

    dashed_panel(ax, 3.52, 4.72, 0.78, 1.15, 'f_t')
    dashed_panel(ax, 4.48, 4.72, 1.26, 1.15, 'i_t')
    dashed_panel(ax, 5.98, 4.72, 0.74, 1.15, 'o_t')

    thin_box(ax, 3.74, 5.06, 0.26, 0.24, 'σ', COLORS['green'], fill='#FBFFF6', fs=8.6, lw=0.9)
    thin_box(ax, 4.78, 5.06, 0.26, 0.24, 'σ', COLORS['green'], fill='#FBFFF6', fs=8.6, lw=0.9)
    thin_box(ax, 5.12, 5.04, 0.42, 0.26, 'tanh', COLORS['gold'], fill='#FFFBF1', fs=7.2, lw=0.9)
    thin_box(ax, 6.08, 5.06, 0.26, 0.24, 'σ', COLORS['green'], fill='#FBFFF6', fs=8.6, lw=0.9)
    thin_box(ax, 6.00, 5.70, 0.42, 0.26, 'tanh', COLORS['gold'], fill='#FFFBF1', fs=7.2, lw=0.9)

    op(ax, 4.00, 6.02, '×', fc='#F5F8FE', ec=COLORS['blue'], r=0.13, fs=8.9)
    op(ax, 5.30, 5.56, '×', fc='#F5F8FE', ec=COLORS['blue'], r=0.13, fs=8.9)
    op(ax, 5.30, 6.02, '+', fc='#FFF4F4', ec=COLORS['red'], r=0.13, fs=8.8)
    op(ax, 6.34, 5.33, '×', fc='#F5F8FE', ec=COLORS['blue'], r=0.13, fs=8.9)

    line(ax, 3.87, 4.92, 3.87, 5.06, lw=1.05)
    line(ax, 4.91, 4.92, 4.91, 5.06, lw=1.05)
    line(ax, 5.33, 4.92, 5.33, 5.04, lw=1.05)
    line(ax, 6.21, 4.92, 6.21, 5.06, lw=1.05)
    line(ax, 6.34, 5.20, 6.34, 4.92, lw=1.05)
    junction(ax, 3.87, 4.92, r=0.03)
    junction(ax, 4.91, 4.92, r=0.03)
    junction(ax, 5.33, 4.92, r=0.03)
    junction(ax, 6.21, 4.92, r=0.03)
    junction(ax, 6.34, 4.92, r=0.03)

    arrow(ax, 3.86, 5.36, 3.98, 5.86)
    arrow(ax, 4.86, 5.36, 5.18, 5.48)
    arrow(ax, 5.32, 5.34, 5.30, 5.42)
    arrow(ax, 5.30, 5.72, 5.30, 5.86)
    arrow(ax, 6.20, 5.36, 6.24, 5.20)
    arrow(ax, 6.26, 5.86, 6.32, 5.48)

    ax.text(3.56, 4.18, 'repeat over time  →  H = [h1, h2, ..., hT]', ha='left', va='center', fontsize=9.6, color=COLORS['muted'])


def draw_attention_and_head(ax):
    dashed_panel(ax, 7.25, 4.05, 2.65, 2.85, 'Attention')
    thin_box(ax, 7.56, 5.98, 1.94, 0.32, 'Query: h_T', COLORS['blue'], fs=8.9, lw=0.9)
    thin_box(ax, 7.84, 5.34, 1.38, 0.32, 'score(h_i, h_T)', COLORS['gold'], fs=8.5, lw=0.9)
    thin_box(ax, 7.80, 4.76, 1.48, 0.32, 'α_i = softmax(score)', COLORS['green'], fs=8.3, lw=0.9)
    thin_box(ax, 7.78, 4.16, 1.58, 0.32, 'c = Σ α_i h_i', COLORS['red'], fs=8.9, weight='bold', lw=0.9)
    arrow(ax, 8.58, 6.00, 8.58, 5.74)
    arrow(ax, 8.58, 5.40, 8.58, 5.18)
    arrow(ax, 8.58, 4.84, 8.58, 4.57)

    dashed_panel(ax, 10.30, 4.05, 2.35, 2.85, 'Prediction')
    thin_box(ax, 10.74, 5.76, 1.52, 0.34, '[c ; h_T]', COLORS['ink'], fs=9.2, weight='bold', lw=0.9)
    thin_box(ax, 11.08, 5.06, 0.82, 0.30, 'FC', COLORS['blue'], fs=8.8, lw=0.9)
    thin_box(ax, 10.96, 4.44, 1.08, 0.30, 'prediction ŷ', COLORS['green'], fs=8.8, weight='bold', lw=0.9)
    arrow(ax, 11.50, 5.76, 11.50, 5.38)
    arrow(ax, 11.50, 5.06, 11.50, 4.74)


def main():
    fig, ax = plt.subplots(figsize=(13.2, 8.4))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 9.2)
    ax.axis('off')

    ax.text(6.60, 8.72, 'LSTM + Attention Architecture', ha='center', va='center', fontsize=15.5, fontweight='bold', color=COLORS['ink'])

    dashed_panel(ax, 0.58, 5.05, 0.72, 2.85, 'Input')
    line(ax, 0.78, 6.18, 1.18, 6.18)
    line(ax, 0.86, 6.06, 0.86, 6.30)
    line(ax, 1.02, 6.06, 1.02, 6.30)
    ax.text(0.86, 5.88, 'x1', ha='center', va='top', fontsize=8.8, color=COLORS['muted'])
    ax.text(1.02, 5.88, 'x2', ha='center', va='top', fontsize=8.8, color=COLORS['muted'])
    ax.text(1.16, 6.18, '...', ha='left', va='center', fontsize=11, color=COLORS['muted'])
    ax.text(0.70, 6.62, 'sequence', ha='left', va='center', fontsize=9.2, color=COLORS['ink'])
    arrow(ax, 1.30, 6.18, 1.78, 6.18)

    draw_lstm_cell(ax)
    draw_attention_and_head(ax)

    polyline_arrow(ax, [(6.32, 4.18), (6.96, 4.18), (6.96, 4.32), (7.76, 4.32)], color=COLORS['red'])
    polyline_arrow(ax, [(7.23, 4.92), (7.52, 4.92), (7.52, 6.18), (7.65, 6.18)], color=COLORS['blue'])
    polyline_arrow(ax, [(9.36, 4.32), (9.78, 4.32), (9.78, 5.72), (10.68, 5.72)], color=COLORS['red'])
    polyline_arrow(ax, [(7.25, 4.92), (7.44, 4.92), (7.44, 4.62), (9.36, 4.62), (9.36, 5.92), (10.68, 5.92)], color=COLORS['muted'], lw=1.0)
    ax.text(9.20, 4.70, 'h_T', ha='right', va='bottom', fontsize=8.9, color=COLORS['muted'])

    zh_note = 'x_t 为当前时刻输入；h_{t-1} 与 C_{t-1} 分别表示前一时刻隐状态与记忆单元值；f_t、i_t、o_t 表示门控；σ 为 Sigmoid 函数；tanh 为双曲正切函数；H 表示全部 LSTM 隐状态序列；h_T 表示最后时刻隐状态；score(h_i, h_T) 表示注意力打分；α_i 表示归一化权重；c 表示上下文向量；ŷ 表示最终预测值。'
    en_note = 'x_t denotes the input at the current time step; h_{t-1} and C_{t-1} denote the previous hidden state and memory cell value, respectively; f_t, i_t, and o_t denote the gates; σ represents the Sigmoid function; tanh represents the hyperbolic tangent function; H denotes the hidden-state sequence of the LSTM branch; h_T denotes the last hidden state; score(h_i, h_T) denotes the attention score; α_i denotes the normalized attention weight; c denotes the context vector; and ŷ denotes the final prediction.'
    draw_notes(ax, zh_note, en_note)

    base = 'd:\\project\\1_LSTM_Informer - 副本 - 副本\\1_LSTM_Informer\\LSTM_Informer\\论文图表\\'
    plt.tight_layout(pad=0.35)
    plt.savefig(base + 'LSTM_Attention_Architecture.png', dpi=320, bbox_inches='tight', facecolor='white')
    plt.savefig(base + 'LSTM_Attention_Architecture.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
    print('LSTM_Attention_Architecture paper-style figure saved.')
