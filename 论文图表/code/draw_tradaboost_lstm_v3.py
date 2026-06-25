import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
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
    'bg_blue': '#E6F0FA',       # Left module background
    'bg_mid': '#F4F9EC',        # Middle module background
    'sub_green': '#D5E8D4',     # Upper sub-module
    'sub_blue': '#DAE8FC',      # Lower sub-module
    'bg_green': '#E2EFDA',      # Right module background
    'box_white': '#FFFFFF',     # Node background
    'line': '#333333',          # Line and text color
    'red_arrow': '#E05252',     # Red feedback arrow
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

def draw_module(ax, x, y, w, h, title, facecolor, is_dashed=True, title_y_offset=0.35, fs=14):
    ls = '--' if is_dashed else '-'
    draw_rounded_rect(ax, x, y, w, h, facecolor, C['line'], linestyle=ls, lw=1.5, radius=0.3)
    ax.text(x + w/2, y + h - title_y_offset, title, 
            ha='center', va='center', fontsize=fs, fontweight='bold', color='#1A1A1A', zorder=3)

def draw_node(ax, x, y, w, h, text, fs=11, fc=None):
    patch = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.1",
        facecolor=fc or C['box_white'], edgecolor=C['line'], linewidth=1.2, zorder=4
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, fontweight='bold', color='#222222', zorder=5)

def draw_complex_icon(ax, x, y, type='data'):
    """Draws more beautiful, colored pseudo-images using Matplotlib patches"""
    if type == 'data':
        # Draw a 3D-like colored tensor block representing data
        base_x, base_y = x - 0.2, y - 0.15
        dx, dy = 0.4, 0.4
        offset_x, offset_y = 0.15, 0.15
        
        # Back faces
        ax.add_patch(Polygon([[base_x+offset_x, base_y+offset_y], [base_x+dx+offset_x, base_y+offset_y], 
                              [base_x+dx+offset_x, base_y+dy+offset_y], [base_x+offset_x, base_y+dy+offset_y]], 
                             closed=True, facecolor='#6D9EEB', edgecolor='black', lw=0.8, zorder=6))
        # Top face
        ax.add_patch(Polygon([[base_x, base_y+dy], [base_x+dx, base_y+dy], 
                              [base_x+dx+offset_x, base_y+dy+offset_y], [base_x+offset_x, base_y+dy+offset_y]], 
                             closed=True, facecolor='#A4C2F4', edgecolor='black', lw=0.8, zorder=6))
        # Right face
        ax.add_patch(Polygon([[base_x+dx, base_y], [base_x+dx+offset_x, base_y+offset_y], 
                              [base_x+dx+offset_x, base_y+dy+offset_y], [base_x+dx, base_y+dy]], 
                             closed=True, facecolor='#4A86E8', edgecolor='black', lw=0.8, zorder=6))
        # Front face
        ax.add_patch(Rectangle((base_x, base_y), dx, dy, facecolor='#C9DAF8', edgecolor='black', lw=1, zorder=6))
        
        # Grid lines on front face
        for i in range(1, 3):
            ax.plot([base_x, base_x+dx], [base_y+i*dy/3, base_y+i*dy/3], color='black', lw=0.5, alpha=0.5, zorder=7)
            ax.plot([base_x+i*dx/3, base_x+i*dx/3], [base_y, base_y+dy], color='black', lw=0.5, alpha=0.5, zorder=7)

    elif type == 'model':
        # Draw an RNN/LSTM unrolled cell representation
        base_x, base_y = x, y - 0.1
        box_w, box_h = 0.25, 0.25
        spacing = 0.35
        
        for i in range(-1, 2):
            cx = base_x + i * spacing
            # Cell block
            ax.add_patch(Rectangle((cx - box_w/2, base_y), box_w, box_h, facecolor='#F6B26B', edgecolor='black', lw=1, zorder=6))
            # Text inside
            ax.text(cx, base_y + box_h/2, "A", fontsize=9, fontweight='bold', ha='center', va='center', zorder=7)
            
            # Output arrow (up)
            ax.plot([cx, cx], [base_y + box_h, base_y + box_h + 0.15], color='black', lw=1, zorder=6)
            ax.plot(cx, base_y + box_h + 0.15, marker='^', color='black', markersize=3, zorder=7)
            
            # Input arrow (down)
            ax.plot([cx, cx], [base_y - 0.15, base_y], color='black', lw=1, zorder=6)
            ax.plot(cx, base_y, marker='^', color='black', markersize=3, zorder=7)
            
            # Recurrent connection arrows
            if i < 1:
                ax.plot([cx + box_w/2, cx + spacing - box_w/2], [base_y + box_h/2, base_y + box_h/2], color='black', lw=1, zorder=6)
                ax.plot(cx + spacing - box_w/2, base_y + box_h/2, marker='>', color='black', markersize=3, zorder=7)

def draw_formula(ax, x, y, text, fs=10):
    ax.text(x, y, text, fontsize=fs, ha='center', va='center', zorder=5)

def draw_arrow(ax, x1, y1, x2, y2, lw=1.5, head_width=0.15, head_length=0.2, color=None):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=f"-|>,head_width={head_width},head_length={head_length}", 
                        color=color or C['line'], lw=lw, joinstyle='miter'),
        zorder=2
    )

def draw_polyline_arrow(ax, points, lw=1.5, head_width=0.15, head_length=0.2, color=None):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs[:-1], ys[:-1], color=color or C['line'], lw=lw, zorder=2)
    draw_arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1], lw=lw, head_width=head_width, head_length=head_length, color=color)

# ── main ───────────────────────────────────────────────────────────
def main():
    fig, ax = plt.subplots(figsize=(16, 9.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.5)
    ax.axis('off')

    # =========================================================
    # PANEL 1: Data Split & Initialization (Left)
    # =========================================================
    m1_x, m1_y, m1_w, m1_h = 0.5, 0.5, 3.5, 8.5
    draw_module(ax, m1_x, m1_y, m1_w, m1_h, "数据划分与初始化模块", C['bg_blue'], is_dashed=True)

    nx1 = m1_x + m1_w / 2
    nw, nh = 2.4, 0.8
    
    draw_complex_icon(ax, nx1, 8.0, 'data')
    y1_1 = 7.0
    draw_node(ax, nx1, y1_1, nw, nh + 0.3, "归一化目标列序列\n(Normalized DO)\n" + r"$x' = \frac{x-\mu}{\sigma}$")
    
    draw_node(ax, nx1 - 0.6, 4.6, 1.1, nh, "源域数据\nSource")
    draw_node(ax, nx1 + 0.6, 4.6, 1.1, nh, "目标域数据\nTarget")
    
    y1_3 = 2.5
    draw_node(ax, nx1, y1_3, nw, nh + 0.3, "初始化全局样本权重\n" + r"$w^{(0)}$" + "\n" + r"$w_i^{(0)} = \frac{1}{n}$")

    # connections
    draw_polyline_arrow(ax, [(nx1, y1_1 - nh/2), (nx1, 5.2), (nx1 - 0.6, 5.2), (nx1 - 0.6, 4.6 + nh/2)])
    draw_polyline_arrow(ax, [(nx1, y1_1 - nh/2), (nx1, 5.2), (nx1 + 0.6, 5.2), (nx1 + 0.6, 4.6 + nh/2)])
    
    draw_polyline_arrow(ax, [(nx1 - 0.6, 4.6 - nh/2), (nx1 - 0.6, 3.2), (nx1, 3.2), (nx1, y1_3 + nh/2)])
    draw_polyline_arrow(ax, [(nx1 + 0.6, 4.6 - nh/2), (nx1 + 0.6, 3.2), (nx1, 3.2), (nx1, y1_3 + nh/2)])

    # =========================================================
    # PANEL 2: TrAdaBoost Iterative Training (Middle)
    # =========================================================
    m2_x, m2_y, m2_w, m2_h = 4.3, 0.5, 7.6, 8.5
    draw_module(ax, m2_x, m2_y, m2_w, m2_h, "TrAdaBoost 迭代训练模块", C['bg_mid'], is_dashed=True)

    # Sub-module 2.1: Weak Learner (Top)
    s1_x, s1_y, s1_w, s1_h = 4.6, 4.8, 7.0, 3.5
    draw_module(ax, s1_x, s1_y, s1_w, s1_h, "基学习器训练与预测", C['sub_green'], is_dashed=False, title_y_offset=0.3)

    nx2_top_1 = s1_x + 1.6
    nx2_top_2 = s1_x + 3.5
    nx2_top_3 = s1_x + 5.4
    ny_top = 6.0

    draw_node(ax, nx2_top_1, ny_top, 2.0, 0.8, "当前加权训练样本\n" + r"$(X, y, w^{(t)})$")
    draw_node(ax, nx2_top_2, ny_top, 1.4, 0.8, "训练弱学习器\n" + r"LSTM $L_t$")
    draw_node(ax, nx2_top_3, ny_top, 1.6, 0.8, "输出目标域预测\n" + r"$\hat{y}^{(t)}$")
    draw_complex_icon(ax, nx2_top_2, ny_top + 0.7, 'model')

    draw_arrow(ax, nx2_top_1 + 1.0, ny_top, nx2_top_2 - 0.7, ny_top)
    draw_arrow(ax, nx2_top_2 + 0.7, ny_top, nx2_top_3 - 0.8, ny_top)

    # From Panel 1 to Panel 2
    draw_polyline_arrow(ax, [(nx1, y1_3 - nh/2), (nx1, 1.2), (4.0, 1.2), (4.0, ny_top), (nx2_top_1 - 1.0, ny_top)])

    # Sub-module 2.2: Weight Update (Bottom)
    s2_x, s2_y, s2_w, s2_h = 4.6, 0.8, 7.0, 3.7
    draw_module(ax, s2_x, s2_y, s2_w, s2_h, "误差计算与权重动态更新", C['sub_blue'], is_dashed=False, title_y_offset=0.3)

    nx2_bot_mid = s2_x + 3.5
    draw_node(ax, nx2_bot_mid, 3.4, 3.0, 0.9, "计算目标域预测误差 " + r"$\epsilon_t$" + "\n" + r"$\epsilon_t = \sum w_i |y_i - \hat{y}_i|$")

    draw_node(ax, nx2_bot_mid - 1.2, 2.3, 1.8, 0.6, "降低误导源域权重 ↓")
    draw_node(ax, nx2_bot_mid + 1.2, 2.3, 1.8, 0.6, "提高困难目标权重 ↑")
    draw_node(ax, nx2_bot_mid, 1.3, 2.6, 0.8, "权重全局归一化 " + r"$\rightarrow w^{(t+1)}$" + "\n" + r"$w_i^{(t+1)} \leftarrow w_i^{(t)} \beta^{1-e_i}$")

    # BLACK feedback polyline
    draw_polyline_arrow(ax, [(nx2_top_3 + 0.5, ny_top), (nx2_top_3 + 0.5, 3.4), (nx2_bot_mid + 1.5, 3.4)], color=C['line'], lw=2.0)

    # internal flow
    draw_polyline_arrow(ax, [(nx2_bot_mid, 3.4 - 0.45), (nx2_bot_mid, 2.9), (nx2_bot_mid - 1.2, 2.9), (nx2_bot_mid - 1.2, 2.3 + 0.3)])
    draw_polyline_arrow(ax, [(nx2_bot_mid, 3.4 - 0.45), (nx2_bot_mid, 2.9), (nx2_bot_mid + 1.2, 2.9), (nx2_bot_mid + 1.2, 2.3 + 0.3)])
    draw_polyline_arrow(ax, [(nx2_bot_mid - 1.2, 2.3 - 0.3), (nx2_bot_mid - 1.2, 1.8), (nx2_bot_mid, 1.8), (nx2_bot_mid, 1.3 + 0.4)])
    draw_polyline_arrow(ax, [(nx2_bot_mid + 1.2, 2.3 - 0.3), (nx2_bot_mid + 1.2, 1.8), (nx2_bot_mid, 1.8), (nx2_bot_mid, 1.3 + 0.4)])

    # iteration loop
    draw_polyline_arrow(ax, [(nx2_bot_mid - 1.3, 1.3), (s2_x + 0.4, 1.3), (s2_x + 0.4, ny_top + 0.7), (nx2_top_1, ny_top + 0.7), (nx2_top_1, ny_top + 0.4)])
    ax.text(s2_x + 0.5, 2.9, "下一轮迭代\n(t = t + 1)", rotation=90, va='center', ha='left', fontsize=10, fontweight='bold')

    # =========================================================
    # PANEL 3: Ensemble Output (Right)
    # =========================================================
    m3_x, m3_y, m3_w, m3_h = 12.2, 0.5, 3.3, 8.5
    draw_module(ax, m3_x, m3_y, m3_w, m3_h, "集成预测输出模块", C['bg_green'], is_dashed=True)

    nx3 = m3_x + m3_w / 2
    y3_1 = 6.8
    draw_node(ax, nx3, y3_1, nw, 0.9, "保存历轮学习器池\n" + r"$L_1, L_2, \dots, L_T$")
    y3_2 = 5.2
    draw_node(ax, nx3, y3_2, nw, 0.9, "提取对应学习器权重\n" + r"$\beta_1, \beta_2, \dots, \beta_T$")
    y3_3 = 3.6
    draw_node(ax, nx3, y3_3, nw, 1.0, "自适应加权聚合\n(Adaptive Ensemble)\n" + r"$\hat{y} = f(\beta_t, L_t)$")

    
    y3_4 = 2.0
    draw_node(ax, nx3, y3_4, nw, 0.8, "融合目标域预测结果\n(Target Forecast)", fc='#FFF2CC')

    draw_arrow(ax, nx3, y3_1 - 0.45, nx3, y3_2 + 0.45)
    draw_arrow(ax, nx3, y3_2 - 0.45, nx3, y3_3 + 0.45)
    draw_arrow(ax, nx3, y3_3 - 0.45, nx3, y3_4 + 0.4)

    # Bridge from Panel 2 to Panel 3
    draw_polyline_arrow(ax, [(nx2_top_2 + 0.7, ny_top), (s1_x + s1_w + 0.3, ny_top), (s1_x + s1_w + 0.3, y3_1), (nx3 - nw/2, y3_1)])

    # ── save ──
    plots_dir = r'd:\project\1_LSTM_Informer - 副本 - 副本\1_LSTM_Informer\LSTM_Informer\论文图表\plots'
    os.makedirs(plots_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'TrAdaBoost_LSTM_BlockStyle.png'), dpi=320, bbox_inches='tight')
    plt.savefig(os.path.join(plots_dir, 'TrAdaBoost_LSTM_BlockStyle.pdf'), bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()
