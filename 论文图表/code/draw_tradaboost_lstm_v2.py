"""
TrAdaBoost + LSTM Architecture – paper-style schematic (v2)
Clean layout: Domain split → Iterative update → Ensemble
No heavy boxes; simple arrows + labels for input/output.
Bilingual notes at the bottom.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon
import textwrap, os

# ── fonts ──────────────────────────────────────────────────────────
for f in ['Microsoft YaHei', 'SimHei', 'STSong', 'Arial']:
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams['font.family'] = f
        break
    except Exception:
        continue
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42

# ── colour palette ─────────────────────────────────────────────────
C = dict(
    ink='#202020', muted='#7A7A7A',
    src='#627EA3', tgt='#A36A6A',
    w='#202020', lstm='#202020',
    iter='#202020', ens='#202020',
    dashed='#B7B7B7',
)

# ── drawing primitives ─────────────────────────────────────────────

def line(ax, x1, y1, x2, y2, color=None, lw=0.9, ls='-'):
    ax.plot([x1, x2], [y1, y2], color=color or C['ink'], lw=lw, ls=ls,
            solid_capstyle='round', clip_on=False)

def arrow(ax, x1, y1, x2, y2, color=None, lw=1.0, style='-|>',
          shrinkA=2, shrinkB=2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, lw=lw,
                                color=color or C['ink'],
                                mutation_scale=10,
                                shrinkA=shrinkA, shrinkB=shrinkB),
                clip_on=False)

def polyline_arrow(ax, pts, color=None, lw=1.0):
    c = color or C['ink']
    for i in range(len(pts) - 2):
        line(ax, pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1], color=c, lw=lw)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=c, lw=lw)

def dashed_panel(ax, x, y, w, h, label='', fs=8.5):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle='round,pad=0.06,rounding_size=0.10',
                          facecolor='none', edgecolor=C['dashed'],
                          linewidth=0.85, linestyle='--')
    ax.add_patch(rect)
    if label:
        ax.text(x + 0.08, y + h - 0.06, label, ha='left', va='top',
                fontsize=fs, fontstyle='italic', color=C['dashed'])

def thin_box(ax, x, y, w, h, text, ec, fc='white', fs=9, lw=1.0, bold=False):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle='round,pad=0.02,rounding_size=0.04',
                           facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(patch)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fs, color=C['ink'],
            fontweight='bold' if bold else 'normal')

def diamond(ax, x, y, size, text, ec, fc='white', fs=9.5, lw=1.0, bold=False):
    patch = Polygon([(x, y + size), (x + size, y), (x, y - size), (x - size, y)],
                    closed=True, facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(patch)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs,
            color=C['ink'], fontweight='bold' if bold else 'normal')

def node_circle(ax, x, y, r, text, ec, fc='white', fs=9.5, bold=False):
    patch = Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=1.0)
    ax.add_patch(patch)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs,
            color=C['ink'], fontweight='bold' if bold else 'normal')

def badge(ax, x, y, label, color):
    circ = Circle((x, y), 0.18, facecolor='white', edgecolor=color, linewidth=1.1)
    ax.add_patch(circ)
    ax.text(x, y, label, ha='center', va='center', fontsize=8.5,
            fontweight='bold', color=color)

def vertical_stack(ax, x, y, labels, ec, fs=8.5):
    for i, lb in enumerate(labels):
        thin_box(ax, x, y - i * 0.52, 1.10, 0.30, lb, ec=ec, fs=fs, lw=0.9)


# ── notes ──────────────────────────────────────────────────────────
def draw_notes(ax, y_base):
    zh = ('注：归一化后的 DO 目标序列先按时间划分为源域与目标域，并初始化样本权重 '
          'w^(0)；在第 t 轮 boosting 中，当前加权样本 (X, y, w^(t)) 训练 '
          'LSTM 弱学习器 L_t，计算目标域误差 ε_t，随后分别调整源域与目标域样本权重，'
          '并归一化后进入下一轮；全部轮次结束后，对保留学习器进行自适应加权聚合，'
          '输出最终的 target forecast。')
    en = ('Note: The normalized DO target sequence is first split into source '
          'and target domains, and the sample weights w^(0) are initialized. '
          'At boosting round t, the weighted samples (X, y, w^(t)) train an '
          'LSTM weak learner L_t, the target-domain error ε_t is evaluated, '
          'the source and target sample weights are adjusted and normalized for '
          'the next round. After all rounds, the retained learners are adaptively '
          'aggregated to produce the final target forecast.')
    ax.text(0.55, y_base, '注：', fontsize=11, fontweight='bold',
            color=C['ink'], va='top')
    ax.text(1.05, y_base, textwrap.fill(zh.replace('注：', ''), width=78),
            fontsize=9.5, color=C['ink'], va='top', linespacing=1.55)
    ax.text(0.55, y_base - 1.30, 'Note:', fontsize=10.5, fontweight='bold',
            color=C['ink'], va='top')
    ax.text(1.25, y_base - 1.30, textwrap.fill(en.replace('Note: ', ''), width=98),
            fontsize=9.2, color=C['ink'], va='top', linespacing=1.55)


# ── main ───────────────────────────────────────────────────────────
def main():
    fig, ax = plt.subplots(figsize=(13.5, 9.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(-0.35, 9.2)
    ax.axis('off')

    # title
    ax.text(6.75, 9.20, 'TrAdaBoost + LSTM Architecture',
            ha='center', va='center', fontsize=16, fontweight='bold',
            color=C['ink'])
    ax.text(6.75, 8.88, 'wire-style paper schematic aligned with the project branch',
            ha='center', va='center', fontsize=9.2, color=C['muted'],
            fontstyle='italic')

    # ================================================================
    # PANEL 1 – Domain split
    # ================================================================
    ds_x, ds_y, ds_w, ds_h = 0.38, 4.78, 2.55, 3.05
    dashed_panel(ax, ds_x, ds_y, ds_w, ds_h, 'Domain split')
    badge(ax, ds_x + 0.28, ds_y + ds_h - 0.22, '1', C['ink'])

    # DO seq. box – centre-left of panel
    do_x, do_y, do_w, do_h = 0.56, 6.92, 1.18, 0.40
    thin_box(ax, do_x, do_y, do_w, do_h, 'normalized\nDO series', C['ink'], fs=8.9, bold=True)

    # Source / Target – right of DO seq., vertically separated
    sr_x = 1.84
    thin_box(ax, sr_x, 6.08, 0.88, 0.32, 'Source', C['src'], fs=8.9)
    thin_box(ax, sr_x, 5.40, 0.88, 0.32, 'Target', C['tgt'], fs=8.9)

    # DO seq. → Source / Target
    arrow(ax, do_x + do_w, do_y + do_h * 0.68, sr_x, 6.24, color=C['src'], lw=0.95)
    arrow(ax, do_x + do_w, do_y + do_h * 0.28, sr_x, 5.56, color=C['tgt'], lw=0.95)

    # weights – CENTRED at the bottom of the panel
    wt_w = 0.98
    wt_x = 1.78
    wt_y = 4.90
    thin_box(ax, wt_x, wt_y, wt_w, 0.40, 'init. weights\n$w^{(0)}$', C['ink'], fs=8.7)

    # Source → weights (blue, angled down)
    polyline_arrow(ax, [(sr_x + 0.44, 6.08), (sr_x + 0.44, 5.64),
                        (wt_x + wt_w * 0.52, wt_y + 0.40)],
                   color=C['src'], lw=0.85)
    # Target → weights (red, angled down)
    polyline_arrow(ax, [(sr_x + 0.44, 5.40), (sr_x + 0.44, 5.12),
                        (wt_x + wt_w * 0.52, wt_y + 0.40)],
                   color=C['tgt'], lw=0.85)

    # small sequence label below DO seq.
    ax.text(do_x + do_w / 2, do_y - 0.16, '$x_1, x_2, \\ldots, x_N$',
            ha='center', va='top', fontsize=8, color=C['muted'])

    # left input arrow
    arrow(ax, 0.08, do_y + do_h / 2, do_x, do_y + do_h / 2,
          color=C['ink'], lw=1.0)
    ax.text(0.10, do_y + do_h / 2 + 0.16, 'target sequence',
            ha='left', va='bottom', fontsize=8.5, color=C['muted'])

    # ================================================================
    # PANEL 2 – Iterative update
    # ================================================================
    dashed_panel(ax, 3.35, 3.58, 5.85, 4.25, 'Boosting iteration')
    badge(ax, 3.62, 7.61, '2', C['ink'])

    # weighted sample input
    thin_box(ax, 5.18, 7.02, 1.56, 0.36, '$(X, y, w^{(t)})$', C['ink'], fs=8.9)

    # LSTM learner
    thin_box(ax, 5.18, 6.16, 1.38, 0.38, 'LSTM  $L_t$', C['ink'], fs=9.4,
             bold=True)

    # error
    node_circle(ax, 7.66, 5.36, 0.22, '$\\epsilon_t$', C['ink'], fs=8.7)

    # prediction
    thin_box(ax, 7.06, 6.18, 1.06, 0.34, '$\\hat{y}^{(t)}$', C['ink'], fs=9)

    # source ↓ / target ↑
    thin_box(ax, 5.54, 4.50, 1.16, 0.30, 'source ↓', C['src'], fs=8.4)
    thin_box(ax, 7.00, 4.50, 1.16, 0.30, 'target ↑', C['tgt'], fs=8.4)

    # normalize
    diamond(ax, 6.85, 4.00, 0.24, 'N', C['ink'], fs=8.4, bold=True)
    ax.text(7.22, 4.00, 'normalize', ha='left', va='center',
            fontsize=8.4, color=C['muted'])

    # save
    thin_box(ax, 6.00, 3.62, 1.72, 0.30, 'save  $L_t, \\beta_t$', C['ink'], fs=8.7)

    # ── arrows inside iterative panel ──
    # weights → (X,y,w)
    polyline_arrow(ax, [(wt_x + wt_w, wt_y + 0.20), (4.12, wt_y + 0.20),
                        (4.12, 7.20), (5.18, 7.20)],
                   color=C['ink'], lw=1.0)

    # (X,y,w) → LSTM
    arrow(ax, 5.96, 7.02, 5.90, 6.54, color=C['ink'], lw=0.95)

    # LSTM → ŷ
    arrow(ax, 6.56, 6.35, 7.06, 6.35, lw=0.95)

    # ŷ → error (via connection)
    arrow(ax, 7.59, 6.18, 7.64, 5.58, lw=0.95)

    # error → source ↓
    arrow(ax, 7.50, 5.18, 6.70, 4.80, lw=0.95)
    # error → target ↑
    arrow(ax, 7.82, 5.18, 7.58, 4.80, lw=0.95)

    # source ↓ → normalize
    arrow(ax, 6.12, 4.50, 6.67, 4.15, lw=0.95)
    # target ↑ → normalize
    arrow(ax, 7.58, 4.50, 7.03, 4.15, lw=0.95)

    # normalize → save
    arrow(ax, 6.85, 3.76, 6.85, 3.92, lw=0.95)

    # save → loop back to (X,y,w)  [repeat]
    polyline_arrow(ax, [(6.00, 3.77), (4.18, 3.77), (4.18, 7.20), (5.18, 7.20)],
                   color=C['ink'], lw=0.80)
    ax.text(4.04, 5.56, 'repeat over\nboosting rounds', ha='center', va='center',
            fontsize=8.2, color=C['muted'])

    # ================================================================
    # PANEL 3 – Ensemble
    # ================================================================
    dashed_panel(ax, 9.55, 4.72, 2.95, 3.11, 'Adaptive ensemble')
    badge(ax, 9.82, 7.61, '3', C['ink'])

    # learner stack
    thin_box(ax, 9.90, 6.96, 2.24, 0.42, 'saved learners\n$L_1, L_2, \\ldots, L_T$', C['ink'], fs=8.3)
    thin_box(ax, 9.90, 6.24, 2.24, 0.42, 'learner weights\n$\\beta_1, \\beta_2, \\ldots, \\beta_T$', C['ink'], fs=8.2)
    thin_box(ax, 9.90, 5.48, 2.24, 0.46, 'adaptive weighted\naggregation', C['ink'], fs=8.4, bold=True)
    thin_box(ax, 10.18, 4.90, 1.68, 0.34, 'target forecast\n$\\hat{y}$', C['ink'], fs=8.2, bold=True)

    # save → ensemble (horizontal bridge)
    polyline_arrow(ax, [(7.72, 3.77), (9.18, 3.77), (9.18, 7.17), (9.90, 7.17)],
                   lw=1.0)

    # learner stack → ensemble
    arrow(ax, 11.02, 6.96, 11.02, 6.66, lw=0.95)

    # ensemble → prediction
    arrow(ax, 11.02, 6.24, 11.02, 5.94, lw=0.95)
    arrow(ax, 11.02, 5.48, 11.02, 5.24, lw=0.95)

    # ================================================================
    # NOTES
    # ================================================================
    draw_notes(ax, y_base=2.00)

    # ── save ──
    plots_dir = r'd:\project\1_LSTM_Informer - 副本 - 副本\1_LSTM_Informer\LSTM_Informer\论文图表\plots'
    os.makedirs(plots_dir, exist_ok=True)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(plots_dir, 'TrAdaBoost_LSTM_Architecture.png'),
                dpi=320, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(plots_dir, 'TrAdaBoost_LSTM_Architecture.pdf'),
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('TrAdaBoost+LSTM figure saved to plots/')


if __name__ == '__main__':
    main()
