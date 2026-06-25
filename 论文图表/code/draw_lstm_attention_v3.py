import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
import numpy as np
import os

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
C = {
    'bg_mid': '#F4F9EC',        # Processing core
    'sub_green': '#D5E8D4',     # LSTM section
    'sub_blue': '#DAE8FC',      # Attention section
    'box_white': '#FFFFFF',     # Node color
    'line': '#333333',          # Primary stroke
}

# ── drawing primitives ─────────────────────────────────────────────
def draw_rounded_rect(ax, x, y, w, h, facecolor, edgecolor, linestyle='-', lw=1.5, radius=0.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, 
        linestyle=linestyle, linewidth=lw, zorder=1
    )
    ax.add_patch(patch)

def draw_module(ax, x, y, w, h, title, facecolor, is_dashed=True, title_y_offset=0.35, fs=15):
    ls = '--' if is_dashed else '-'
    draw_rounded_rect(ax, x, y, w, h, facecolor, C['line'], linestyle=ls, lw=1.5, radius=0.3)
    ax.text(x + w/2, y + h - title_y_offset, title, ha='center', va='center', fontsize=fs, fontweight='bold', color='#1A1A1A', zorder=3)

def draw_node(ax, x, y, w, h, text, fs=11, fc=None):
    patch = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.1",
        facecolor=fc or C['box_white'], edgecolor=C['line'], linewidth=1.2, zorder=4
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, fontweight='bold', color='#222222', zorder=5)

def draw_formula(ax, x, y, text, fs=10.5):
    ax.text(x, y, text, fontsize=fs, ha='center', va='center', zorder=5)

def draw_arrow(ax, x1, y1, x2, y2, lw=1.5, head_width=0.15, head_length=0.2, color=None, linestyle='-'):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=f"-|>,head_width={head_width},head_length={head_length}", 
                                color=color or C['line'], lw=lw, linestyle=linestyle), zorder=2)

def draw_polyline_arrow(ax, points, lw=1.5, head_width=0.15, head_length=0.2, color=None, linestyle='-'):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=color or C['line'], lw=lw, zorder=2, linestyle=linestyle)
    draw_arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1], lw=lw, head_width=head_width, head_length=head_length, color=color, linestyle=linestyle)

def draw_complex_icon(ax, x, y, type='heatmap'):
    if type == 'heatmap':
        base_x, base_y = x - 0.4, y - 0.4
        size = 0.8
        grid_size = 5
        step = size / grid_size
        colors = ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725']
        np.random.seed(42)
        ax.add_patch(Rectangle((base_x, base_y), size, size, facecolor='white', edgecolor='black', lw=1.5, zorder=6))
        for i in range(grid_size):
            for j in range(grid_size):
                idx = np.random.randint(0, len(colors))
                if i == j: idx = -1 
                ax.add_patch(Rectangle((base_x+j*step, base_y+(grid_size-1-i)*step), step, step, 
                                     facecolor=colors[idx], edgecolor='white', lw=0.5, zorder=6.5))

# ── main ───────────────────────────────────────────────────────────
def main():
    fig, ax = plt.subplots(figsize=(14, 9.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9.5)
    ax.axis('off')

    # =========================================================
    # CORE MODULE: LSTM-Attention (Detailed)
    # =========================================================
    m2_x, m2_y, m2_w, m2_h = 2.0, 0.5, 10.0, 8.5
    draw_module(ax, m2_x, m2_y, m2_w, m2_h, "LSTM-Attention 特征提取模块", C['bg_mid'], is_dashed=True, fs=16)

    # ---------------------------------------------------------
    # Sub-module 2.1: LSTM layer (Upper)
    # ---------------------------------------------------------
    s1_x, s1_y, s1_w, s1_h = 2.4, 5.0, 9.2, 3.2
    draw_module(ax, s1_x, s1_y, s1_w, s1_h, "LSTM 序列特征编码层", C['sub_green'], is_dashed=False, title_y_offset=0.35, fs=14)

    # Draw unrolled LSTM Cells
    cell_w, cell_h = 1.0, 0.8
    spacing = 2.0
    start_x = s1_x + 2.0
    base_y = s1_y + 1.2

    # Draw 3 explicit cells + Cell t
    for i in range(3):
        cx = start_x + i * spacing
        # Cell box
        draw_node(ax, cx, base_y, cell_w, cell_h, f"LSTM\nCell {i+1}", fc='#F6B26B')
        
        # Input arrow
        draw_arrow(ax, cx, base_y - 0.8, cx, base_y - cell_h/2)
        draw_formula(ax, cx, base_y - 1.0, r"$x_{" + str(i+1) + "}$")
        
        # Output arrow
        draw_arrow(ax, cx, base_y + cell_h/2, cx, base_y + 0.8)
        draw_formula(ax, cx, base_y + 1.0, r"$h_{" + str(i+1) + "}$")

        # Recurrent connections
        if i < 2:
            draw_arrow(ax, cx + cell_w/2, base_y, cx + spacing - cell_w/2, base_y)
            draw_formula(ax, cx + spacing/2, base_y + 0.2, r"$h_{" + str(i+1) + "}, c_{" + str(i+1) + "}$")

    # Connect Cell 3 to Cell t via dashed line
    c3_x = start_x + 2 * spacing
    ct_x = start_x + 3 * spacing
    draw_arrow(ax, c3_x + cell_w/2, base_y, ct_x - cell_w/2, base_y, linestyle='--')
    draw_formula(ax, (c3_x + ct_x)/2, base_y + 0.2, r"$\dots$", fs=14)

    # Draw LSTM Cell t
    draw_node(ax, ct_x, base_y, cell_w, cell_h, "LSTM\nCell t", fc='#F6B26B')
    draw_arrow(ax, ct_x, base_y - 0.8, ct_x, base_y - cell_h/2)
    draw_formula(ax, ct_x, base_y - 1.0, r"$x_t$")
    draw_arrow(ax, ct_x, base_y + cell_h/2, ct_x, base_y + 0.8)
    draw_formula(ax, ct_x, base_y + 1.0, r"$h_t$")
    
    # Final Hidden State box
    final_x = start_x + 3.8 * spacing
    draw_node(ax, final_x, base_y, 1.4, 0.9, "提取完整隐状态\n" + r"$H \in \mathbb{R}^{L \times d_h}$")
    
    # Connect from Cell t to final
    draw_arrow(ax, ct_x + cell_w/2, base_y, final_x - 0.7, base_y)

    # Grouping the hidden states into a single Matrix H
    group_y = base_y + 1.25
    draw_polyline_arrow(ax, [(start_x, base_y + 1.2), (start_x, group_y), (final_x, group_y), (final_x, base_y + 0.45)], color='#666666')
    draw_polyline_arrow(ax, [(start_x + spacing, base_y + 1.2), (start_x + spacing, group_y)], color='#666666')
    draw_polyline_arrow(ax, [(start_x + 2*spacing, base_y + 1.2), (start_x + 2*spacing, group_y)], color='#666666')
    draw_polyline_arrow(ax, [(ct_x, base_y + 1.2), (ct_x, group_y)], color='#666666')

    # ---------------------------------------------------------
    # Sub-module 2.2: Attention layer (Lower)
    # ---------------------------------------------------------
    s2_x, s2_y, s2_w, s2_h = 2.4, 0.2, 9.2, 4.4
    draw_module(ax, s2_x, s2_y, s2_w, s2_h, "Self-Attention 注意力机制层", C['sub_blue'], is_dashed=False, title_y_offset=0.35, fs=14)

    # Q, K, V Generation
    qkv_y = s2_y + 3.0
    qx, kx, vx = s2_x + 1.8, s2_x + 4.6, s2_x + 7.4
    draw_node(ax, qx, qkv_y, 1.6, 0.7, "Query (Q)\n" + r"$Q = H W_Q$")
    draw_node(ax, kx, qkv_y, 1.6, 0.7, "Key (K)\n" + r"$K = H W_K$")
    draw_node(ax, vx, qkv_y, 1.6, 0.7, "Value (V)\n" + r"$V = H W_V$")

    # Bridge from LSTM (H) down to Attention (Q, K, V)
    bridge_x = final_x
    bridge_y_top = s1_y
    bridge_y_bot = qkv_y + 0.35
    
    draw_polyline_arrow(ax, [(bridge_x, bridge_y_top), (bridge_x, qkv_y + 0.7), (qx, qkv_y + 0.7), (qx, bridge_y_bot)])
    draw_polyline_arrow(ax, [(bridge_x, qkv_y + 0.7), (kx, qkv_y + 0.7), (kx, bridge_y_bot)])
    draw_polyline_arrow(ax, [(bridge_x, qkv_y + 0.7), (vx, qkv_y + 0.7), (vx, bridge_y_bot)])

    # Attention Score Calculation
    score_x = s2_x + 3.2
    score_y = s2_y + 1.4
    draw_complex_icon(ax, score_x, score_y + 0.9, 'heatmap')
    draw_node(ax, score_x, score_y - 0.8, 2.2, 0.7, "注意力权重矩阵\n" + r"$\alpha = \text{softmax}(\frac{Q K^T}{\sqrt{d_k}})$")
    
    # Arrows from Q, K to Heatmap area
    draw_polyline_arrow(ax, [(qx, qkv_y - 0.35), (qx, score_y + 0.9), (score_x - 0.45, score_y + 0.9)])
    draw_polyline_arrow(ax, [(kx, qkv_y - 0.35), (kx, score_y + 0.9), (score_x + 0.45, score_y + 0.9)])
    
    # Arrow from Heatmap to Weight Matrix Box
    draw_arrow(ax, score_x, score_y + 0.5, score_x, score_y - 0.45)

    # Context Vector Calculation
    context_x = s2_x + 7.4
    context_y = s2_y + 1.4
    draw_node(ax, context_x, context_y - 0.8, 2.2, 0.8, "上下文向量生成\n" + r"$V_{context} = \alpha \cdot V$")
    
    # Arrow from Weight Matrix to Context Vector
    draw_polyline_arrow(ax, [(score_x + 1.1, score_y - 0.8), (context_x - 1.1, score_y - 0.8)])
    # Arrow from V to Context Vector
    draw_polyline_arrow(ax, [(vx, qkv_y - 0.35), (vx, context_y + 0.4), (context_x, context_y + 0.4), (context_x, context_y - 0.4)])



    # =========================================================
    # EXTERNAL CONNECTIONS (Input / Output Mentions)
    # =========================================================
    # Input from Embedding
    draw_arrow(ax, 0.2, base_y - 1.0, cx - 2*spacing, base_y - 1.0, lw=2.0)
    draw_formula(ax, 1.2, base_y - 0.7, "来自 Data Embedding\n" + r"$X_{emb}$", fs=11)

    # Output to FCL
    draw_arrow(ax, context_x, s2_y, context_x, 0.1, lw=2.0)
    draw_polyline_arrow(ax, [(context_x, s2_y), (context_x, 0.2), (13.8, 0.2)], lw=2.0)
    draw_formula(ax, 12.8, 0.4, "输入至 TimeSeriesFCL\n回归预测", fs=11)

    # ── save ──
    plots_dir = r'd:\project\1_LSTM_Informer - 副本 - 副本\1_LSTM_Informer\LSTM_Informer\论文图表\plots'
    os.makedirs(plots_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'LSTM_Attention_Detailed.png'), dpi=320, bbox_inches='tight')
    plt.savefig(os.path.join(plots_dir, 'LSTM_Attention_Detailed.pdf'), bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()
