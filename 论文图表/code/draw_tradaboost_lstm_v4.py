"""
TrAdaBoost-LSTM 迁移学习预测模块 — 仿 LSTM-Attention 两层堆叠风格 (v4)

设计风格与 draw_lstm_attention_v3.py 保持一致：
- 外层圆角虚线大框 (米黄色) -> TrAdaBoost-LSTM 迁移学习预测模块
- 上子框 (浅红色, 实线)     -> TrAdaBoost 样本权重迭代层
- 下子框 (浅绿色, 实线)     -> LSTM 弱学习器迭代与加权融合层
- 子框间: 下行实线 (加权样本喂入) + 上行虚线 (误差反馈), 体现迭代循环

内容贴合本项目 src/tradaboost_lstm.py 与 main_tradaboost_informer.py 的实际逻辑。
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Ellipse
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
    'bg_outer':   '#F4F9EC',   # 外层大框背景
    'sub_red':    '#F8D7DA',   # 上子框背景 (TrAdaBoost 权重迭代层)
    'sub_green':  '#D5E8D4',   # 下子框背景 (LSTM 弱学习器层)
    'box_white':  '#FFFFFF',
    'cyl_source': '#A9D5F0',   # 源域圆柱 (蓝)
    'cyl_target': '#F4A6A6',   # 目标域圆柱 (红)
    'cyl_mix':    '#E2EFDA',   # 混合数据集 (绿)
    'learner':    '#F6B26B',   # LSTM 弱学习器 (橙)
    'ensemble':   '#9FC5E8',   # 加权融合节点 (蓝)
    'plus':       '#FFE599',   # 加号 (黄)
    'line':       '#333333',
    'feedback':   '#888888',   # 反馈虚线
    'output':     '#C00000',   # 输出红箭头
}


# ── drawing primitives ─────────────────────────────────────────────
def draw_rounded_rect(ax, x, y, w, h, fc, ec, ls='-', lw=1.5, r=0.2, zorder=1):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=zorder
    )
    ax.add_patch(p)


def draw_module(ax, x, y, w, h, title, fc, dashed=True, ofs=0.35, fs=15):
    ls = '--' if dashed else '-'
    draw_rounded_rect(ax, x, y, w, h, fc, C['line'], ls=ls, lw=1.5, r=0.3)
    ax.text(x + w / 2, y + h - ofs, title,
            ha='center', va='center', fontsize=fs,
            fontweight='bold', color='#1A1A1A', zorder=3)


def draw_node(ax, x, y, w, h, text, fs=11, fc=None):
    p = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.1",
        facecolor=fc or C['box_white'], edgecolor=C['line'],
        linewidth=1.2, zorder=4
    )
    ax.add_patch(p)
    ax.text(x, y, text, ha='center', va='center',
            fontsize=fs, fontweight='bold', color='#222222', zorder=5)


def draw_formula(ax, x, y, text, fs=10.5):
    ax.text(x, y, text, fontsize=fs, ha='center', va='center', zorder=5)


def draw_arrow(ax, x1, y1, x2, y2, lw=2.2, hw=0.18, hl=0.24, color=None, ls='-'):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=f"-|>,head_width={hw},head_length={hl}",
            color=color or C['line'], lw=lw, linestyle=ls
        ),
        zorder=2
    )


def draw_polyline_arrow(ax, points, lw=2.2, hw=0.18, hl=0.24, color=None, ls='-'):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=color or C['line'], lw=lw, zorder=2, linestyle=ls)
    draw_arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1],
               lw=lw, hw=hw, hl=hl, color=color, ls=ls)


def draw_cylinder(ax, cx, cy, r=0.45, h=0.65, fc='#A9D5F0',
                  scatter_color='#1F4E78', label=None, label_fs=11):
    """画一个数据集圆柱体 (上椭圆+矩形+下椭圆)，里面带散点。"""
    rect = Rectangle((cx - r, cy - h / 2), 2 * r, h,
                     facecolor=fc, edgecolor=C['line'], lw=1.2, zorder=4)
    ax.add_patch(rect)
    top = Ellipse((cx, cy + h / 2), 2 * r, 0.22,
                  facecolor=fc, edgecolor=C['line'], lw=1.2, zorder=5)
    ax.add_patch(top)
    bot = Ellipse((cx, cy - h / 2), 2 * r, 0.22,
                  facecolor=fc, edgecolor=C['line'], lw=1.2, zorder=4)
    ax.add_patch(bot)
    # 散点
    rng = np.random.default_rng(0)
    pts = rng.random((14, 2))
    pts[:, 0] = cx - r * 0.7 + pts[:, 0] * r * 1.4
    pts[:, 1] = cy - h * 0.35 + pts[:, 1] * h * 0.55
    ax.scatter(pts[:, 0], pts[:, 1], color=scatter_color, s=10, zorder=5)
    if label:
        ax.text(cx, cy + h / 2 + 0.35, label,
                ha='center', va='center', fontsize=label_fs,
                fontweight='bold', color='#1A1A1A', zorder=6)


def draw_diamond(ax, cx, cy, w=0.55, h=0.55, fc='#FFE599', text='+', fs=15):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy),
           (cx, cy - h / 2), (cx - w / 2, cy)]
    poly = Polygon(pts, closed=True,
                   facecolor=fc, edgecolor=C['line'], lw=1.2, zorder=4)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha='center', va='center',
            fontsize=fs, fontweight='bold', zorder=5)


def draw_lstm_inside_learner(ax, cx, cy, w=1.2, h=1.4, label='Learner 1'):
    """画一个弱学习器框 (内部示意 LSTM Cell + FC 堆叠)。"""
    # 外框
    p = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor=C['learner'], edgecolor=C['line'], linewidth=1.2, zorder=4
    )
    ax.add_patch(p)
    # 顶部标题
    ax.text(cx, cy + h / 2 - 0.22, label,
            ha='center', va='center', fontsize=10,
            fontweight='bold', color='#1A1A1A', zorder=5)
    # 内部三个迷你块: LSTM × 3 + FC
    inner_w = 0.85
    inner_h = 0.16
    ys = [cy + 0.12, cy - 0.08, cy - 0.28]
    labels = ['LSTM', 'LSTM', 'FC']
    for yy, ll in zip(ys, labels):
        ax.add_patch(Rectangle(
            (cx - inner_w / 2, yy - inner_h / 2), inner_w, inner_h,
            facecolor='#FFF2CC', edgecolor=C['line'], lw=0.8, zorder=5
        ))
        ax.text(cx, yy, ll, ha='center', va='center',
                fontsize=8.5, color='#1A1A1A', zorder=6)


# ── main ───────────────────────────────────────────────────────────
def main():
    fig, ax = plt.subplots(figsize=(15, 10.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 10.5)
    ax.axis('off')

    # =========================================================
    # 外层大框
    # =========================================================
    out_x, out_y, out_w, out_h = 0.4, 0.3, 14.2, 9.95
    draw_module(ax, out_x, out_y, out_w, out_h,
                "TrAdaBoost-LSTM 迁移学习预测模块",
                C['bg_outer'], dashed=True, fs=16)

    # =========================================================
    # 子层 ① TrAdaBoost 样本权重迭代层 (上)
    # =========================================================
    s1_x, s1_y, s1_w, s1_h = 0.8, 5.85, 13.4, 3.7
    draw_module(ax, s1_x, s1_y, s1_w, s1_h,
                "① TrAdaBoost 样本权重迭代层",
                C['sub_red'], dashed=False, ofs=0.3, fs=14)

    # ── 左侧: 源域 / 目标域 圆柱 ─────────────────────────────
    src_x, src_y = s1_x + 1.0, s1_y + 2.55
    tgt_x, tgt_y = s1_x + 1.0, s1_y + 1.05
    draw_cylinder(ax, src_x, src_y, r=0.45, h=0.65,
                  fc=C['cyl_source'], scatter_color='#1F4E78',
                  label="源域 $X^s$ (前 80%)")
    draw_cylinder(ax, tgt_x, tgt_y, r=0.45, h=0.65,
                  fc=C['cyl_target'], scatter_color='#922B21',
                  label="目标域 $X^t$ (后 20%)")

    # ── 加号: 数据合并 ────────────────────────────────────────
    plus_x, plus_y = s1_x + 2.55, s1_y + 1.8
    draw_diamond(ax, plus_x, plus_y, w=0.55, h=0.55,
                 fc=C['plus'], text='+', fs=15)
    draw_arrow(ax, src_x + 0.5, src_y - 0.15, plus_x - 0.27, plus_y + 0.15)
    draw_arrow(ax, tgt_x + 0.5, tgt_y + 0.15, plus_x - 0.27, plus_y - 0.15)

    # ── 混合数据集圆柱 ────────────────────────────────────────
    mix_x, mix_y = s1_x + 4.1, s1_y + 1.8
    draw_cylinder(ax, mix_x, mix_y, r=0.5, h=0.78,
                  fc=C['cyl_mix'], scatter_color='#1F4E78',
                  label="混合数据集 $D = D^s \\cup D^t$")
    draw_arrow(ax, plus_x + 0.27, plus_y, mix_x - 0.55, mix_y)

    # ── 初始化权重 ────────────────────────────────────────────
    iw_x, iw_y = s1_x + 5.95, s1_y + 1.8
    draw_node(ax, iw_x, iw_y, 1.5, 0.95,
              "初始化样本权重\n" + r"$w_i^{(0)} = \frac{1}{N}$", fs=10.5)
    draw_arrow(ax, mix_x + 0.55, mix_y, iw_x - 0.78, iw_y)

    # ── 加权误差率 ────────────────────────────────────────────
    err_x, err_y = s1_x + 8.3, s1_y + 2.55
    draw_node(ax, err_x, err_y, 2.3, 0.85,
              "加权误差率\n" + r"$\varepsilon_t = \sum_i w_i \cdot r_i^2 / m_t$",
              fs=10)

    # ── β 计算块 ──────────────────────────────────────────────
    beta_x, beta_y = s1_x + 8.3, s1_y + 1.05
    draw_node(ax, beta_x, beta_y, 2.3, 0.95,
              "源/目标域学习率\n"
              + r"$\beta_s = 1 / (1 + \sqrt{2\ln N_s / T})$" + "\n"
              + r"$\beta_t = \varepsilon_t / (1 - \varepsilon_t)$",
              fs=9.5)

    # ── 权重更新规则 ──────────────────────────────────────────
    upd_x, upd_y = s1_x + 11.4, s1_y + 1.8
    draw_node(ax, upd_x, upd_y, 1.85, 1.55,
              "样本权重更新\n"
              + r"$w_i^{(t+1)} =$" + "\n"
              + r"$w_i^{(t)} \cdot \beta^{\,\pm r_i^2 / m_t}$" + "\n"
              + "(平滑后归一化)",
              fs=10)

    # ── 流程箭头 ──────────────────────────────────────────────
    draw_arrow(ax, iw_x + 0.78, iw_y + 0.2, err_x - 1.18, err_y - 0.05)
    draw_arrow(ax, err_x, err_y - 0.45, beta_x, beta_y + 0.5)
    draw_arrow(ax, err_x + 1.18, err_y - 0.05, upd_x - 0.95, upd_y + 0.3)
    draw_arrow(ax, beta_x + 1.18, beta_y + 0.05, upd_x - 0.95, upd_y - 0.3)

    # =========================================================
    # 子层 ② LSTM 弱学习器迭代与加权融合层 (下)
    # =========================================================
    s2_x, s2_y, s2_w, s2_h = 0.8, 0.6, 13.4, 4.8
    draw_module(ax, s2_x, s2_y, s2_w, s2_h,
                "② LSTM 弱学习器迭代与加权融合层",
                C['sub_green'], dashed=False, ofs=0.3, fs=14)

    # ── 4 个显式弱学习器 + ⋯ + Learner T ─────────────────────
    base_y = s2_y + 2.4
    learner_w, learner_h = 1.2, 1.4
    spacing = 1.55
    start_x = s2_x + 1.2
    n_show = 4

    learner_xs = []
    for i in range(n_show):
        cx = start_x + i * spacing
        learner_xs.append(cx)
        draw_lstm_inside_learner(ax, cx, base_y,
                                 w=learner_w, h=learner_h,
                                 label=f"Learner {i+1}")
        # 顶部输出 ŷ^(t), ω_t
        draw_arrow(ax, cx, base_y + learner_h / 2, cx, base_y + 1.05)
        draw_formula(ax, cx, base_y + 1.25,
                     r"$\hat{y}^{(" + str(i + 1) + r")}$, $\omega_" + str(i + 1) + "$",
                     fs=10)
        # 底部权重输入 w^(t)
        draw_arrow(ax, cx, base_y - 0.97, cx, base_y - learner_h / 2)
        draw_formula(ax, cx, base_y - 1.18,
                     r"$w^{(" + str(i + 1) + ")}$", fs=10)

    # 省略号
    dot_x = start_x + n_show * spacing
    draw_formula(ax, dot_x, base_y, r"$\cdots$", fs=14)
    # Learner T
    lt_x = start_x + (n_show + 1) * spacing
    learner_xs.append(lt_x)
    draw_lstm_inside_learner(ax, lt_x, base_y,
                             w=learner_w, h=learner_h, label="Learner T")
    draw_arrow(ax, lt_x, base_y + learner_h / 2, lt_x, base_y + 1.05)
    draw_formula(ax, lt_x, base_y + 1.25,
                 r"$\hat{y}^{(T)}$, $\omega_T$", fs=10)
    draw_arrow(ax, lt_x, base_y - 0.97, lt_x, base_y - learner_h / 2)
    draw_formula(ax, lt_x, base_y - 1.18, r"$w^{(T)}$", fs=10)

    # 横向迭代虚线箭头 (Learner i → Learner i+1)
    for i in range(n_show - 1):
        x1 = start_x + i * spacing + learner_w / 2
        x2 = start_x + (i + 1) * spacing - learner_w / 2
        draw_arrow(ax, x1, base_y, x2, base_y, ls='--', color='#888888')
    draw_arrow(ax, start_x + (n_show - 1) * spacing + learner_w / 2, base_y,
               dot_x - 0.2, base_y, ls='--', color='#888888')
    draw_arrow(ax, dot_x + 0.2, base_y,
               lt_x - learner_w / 2, base_y, ls='--', color='#888888')

    # ── 加权融合节点 ──────────────────────────────────────────
    ens_x, ens_y = lt_x + 1.95, base_y
    draw_node(ax, ens_x, ens_y, 2.1, 1.7,
              "加权融合\n(Weighted Ensemble)\n"
              + r"$\hat{y}_{ens} = \dfrac{\sum_t \omega_t \hat{y}^{(t)}}{\sum_t \omega_t}$",
              fc=C['ensemble'], fs=10)

    # 各学习器输出 → 加权融合 (汇总线放在所有标签的上方, 避免压字)
    # 箭头终点明显高于加权融合方框顶部, 避免重合
    bridge_y = base_y + 2.1
    ens_top = ens_y + 1.7 / 2  # 加权融合方框顶部
    for cx in learner_xs:
        draw_polyline_arrow(
            ax,
            [(cx, base_y + 1.55), (cx, bridge_y),
             (ens_x, bridge_y), (ens_x, ens_top + 0.45)],
            color='#444444', lw=2.4, hw=0.20, hl=0.26
        )

    # =========================================================
    # 子框间双向连接 (体现 TrAdaBoost 迭代循环)
    # =========================================================
    # 下行实线: 上层权重更新 → 下层学习器 (加权样本喂入)
    gap_y_down = 5.55  # 子框间隙的居中位置 (上偏一点, 留出文字空间)
    draw_polyline_arrow(
        ax,
        [(upd_x, s1_y), (upd_x, gap_y_down),
         (start_x + 1.5 * spacing, gap_y_down),
         (start_x + 1.5 * spacing, s2_y + s2_h)],
        lw=2.0, color=C['line']
    )
    draw_formula(ax, (upd_x + start_x + 1.5 * spacing) / 2,
                 gap_y_down + 0.18,
                 r"加权样本喂入 ($w^{(t)}$)", fs=10.5)

    # 上行虚线: 下层学习器误差 → 上层加权误差率 (反馈)
    # 走最右侧外走道, 完全避开下行黑线与出口红箭头
    fb_x_corridor = 14.10  # 外侧垂直走道 (在外框内)
    fb_bot_y = ens_y + 0.6  # 从加权融合方框右上侧出发, 错开出口红箭头
    draw_polyline_arrow(
        ax,
        [(ens_x + 1.05, fb_bot_y),
         (fb_x_corridor, fb_bot_y),
         (fb_x_corridor, err_y),
         (err_x + 1.30, err_y)],
        lw=2.2, ls='--', color=C['feedback'], hw=0.18, hl=0.24
    )
    # 文字放在反馈线上侧水平段上方 (上子框内部, 完全远离黑线)
    ax.text((fb_x_corridor + err_x + 1.30) / 2, err_y + 0.55,
            r"误差反馈 $r_i$",
            fontsize=11, ha='center', va='center',
            color=C['feedback'], fontweight='bold', zorder=5)

    # =========================================================
    # 外部入口 (左) 与 出口 (右)
    # =========================================================
    # 入口: 时序窗口 (X_seq, y_seq) → 源域/目标域
    draw_arrow(ax, 0.05, src_y, src_x - 0.5, src_y, lw=2.6)
    draw_arrow(ax, 0.05, tgt_y, tgt_x - 0.5, tgt_y, lw=2.6)
    draw_formula(ax, 0.42, (src_y + tgt_y) / 2 + 0.25,
                 "目标列时序窗口", fs=10)
    draw_formula(ax, 0.42, (src_y + tgt_y) / 2 - 0.05,
                 r"$(X_{seq}, y_{seq})$", fs=10)

    # 出口: 加权融合 → 迁移预测
    draw_polyline_arrow(
        ax,
        [(ens_x + 1.05, ens_y), (14.6, ens_y)],
        lw=2.6, color=C['output']
    )
    draw_formula(ax, 13.7, ens_y + 0.4,
                 r"迁移预测 $\hat{y}_{trad}$", fs=11)

    # =========================================================
    # 保存
    # =========================================================
    plots_dir = (r'd:\project\1_LSTM_Informer - 副本 - 副本'
                 r'\1_LSTM_Informer\LSTM_Informer\论文图表\plots')
    os.makedirs(plots_dir, exist_ok=True)
    plt.tight_layout()
    out_png = os.path.join(plots_dir, 'TrAdaBoost_LSTM_TwoLayer.png')
    out_pdf = os.path.join(plots_dir, 'TrAdaBoost_LSTM_TwoLayer.pdf')
    plt.savefig(out_png, dpi=320, bbox_inches='tight')
    plt.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] 已保存: {out_png}")
    print(f"[OK] 已保存: {out_pdf}")


if __name__ == '__main__':
    main()
