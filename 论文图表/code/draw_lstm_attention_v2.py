"""
LSTM + Attention Architecture – paper-style schematic (v2)
LSTM cell drawn to match the reference image exactly.
No Input/Prediction dashed boxes; simple arrow + label instead.
Bilingual notes at the bottom.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
import matplotlib.patheffects as pe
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
    ink='#2B2B2B', muted='#888888',
    green='#4CAF50', gold='#F0A030', blue='#3B7DD8',
    red='#E05252', teal='#26A69A',
    gate_green='#4CAF50',       # σ box border
    gate_green_fill='#E8F5E9',  # σ box fill
    tanh_border='#546E7A',      # tanh box border
    tanh_fill='#E0F2F1',        # tanh box fill  (blueish-grey)
    op_blue='#BBDEFB',          # × circle fill
    op_red='#FFCDD2',           # + circle fill
    dashed='#78909C',           # dashed panel border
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

def diamond(ax, cx, cy, w, h, text, ec, fc='white', fs=9, lw=1.0, bold=False):
    patch = Polygon([(cx - w/2, cy), (cx, cy + h/2), (cx + w/2, cy), (cx, cy - h/2)],
                    closed=True, facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(patch)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            color=C['ink'], fontweight='bold' if bold else 'normal')

def op_circle(ax, x, y, label, fc, ec, r=0.16, fs=10):
    circ = Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=1.0)
    ax.add_patch(circ)
    ax.text(x, y, label, ha='center', va='center', fontsize=fs,
            fontweight='bold', color=C['ink'])

def junction(ax, x, y, r=0.032):
    circ = Circle((x, y), r, facecolor=C['ink'], edgecolor='none')
    ax.add_patch(circ)

# ── LSTM cell (matching reference image exactly) ───────────────────
def draw_lstm_cell(ax, ox, oy):
    """
    Reference layout (read the arrows on the user's photo):
      C-line (top):  C_{t-1} ──[×]──────[+]──────────── C_t
                               ↑          ↑      ↓(branch)
      mid row:               f_t σ      C'_t×  [tanh]→[×out]
                               ↑         ↑  ↑          ↑  ↓
      gate row:              [σ]       [σ] [tanh]      [σ]  ↓
      h-line (bot): h_{t-1} ──┼────────┼───┼────────────┼── h_t
                                  ↑ x_t
    Key: tanh in O_t is BELOW C-line, receiving a branch from C.
    """
    W, H = 6.2, 3.6
    cell = FancyBboxPatch((ox, oy), W, H,
                          boxstyle='round,pad=0.04,rounding_size=0.14',
                          facecolor='none', edgecolor=C['ink'], linewidth=1.2)
    ax.add_patch(cell)

    # ── y-levels ──
    y_C    = oy + H - 0.44          # C memory line
    y_bot  = oy + 0.44              # h hidden-state line
    y_gate = oy + 0.68              # gate-box bottom edge
    y_mid  = (y_gate + 0.38 + y_C) / 2  # mid row for C'_t × and O_t tanh/×

    # ── gate x-positions (centres, left→right) ──
    x_f   = ox + 1.00               # forget σ
    x_is  = ox + 1.90               # input σ
    x_it  = ox + 2.70               # candidate tanh
    x_os  = ox + 3.80               # output σ

    # ── operation positions ──
    cx_fmul = ox + 1.30             # forget × on C-line
    cx_add  = ox + 2.80             # + on C-line
    cx_imul = ox + 2.40             # C'_t × at y_mid
    x_tanh2 = ox + 4.40             # O_t tanh at y_mid (BELOW C-line!)
    cx_omul = ox + 5.20             # O_t output × at y_mid

    # ── gate boxes (bottom row) ──
    bw, bh = 0.52, 0.38
    thin_box(ax, x_f  - bw/2, y_gate, bw, bh, 'σ',    C['gate_green'], C['gate_green_fill'], fs=11, lw=1.1, bold=True)
    thin_box(ax, x_is - bw/2, y_gate, bw, bh, 'σ',    C['gate_green'], C['gate_green_fill'], fs=11, lw=1.1, bold=True)
    thin_box(ax, x_it - bw/2, y_gate, bw, bh, 'tanh', C['tanh_border'], C['tanh_fill'],      fs=9,  lw=1.1, bold=True)
    thin_box(ax, x_os - bw/2, y_gate, bw, bh, 'σ',    C['gate_green'], C['gate_green_fill'], fs=11, lw=1.1, bold=True)

    # ── O_t tanh box (mid row, BELOW C-line) ──
    tw, th = 0.62, 0.36
    thin_box(ax, x_tanh2 - tw/2, y_mid - th/2, tw, th, 'tanh',
             C['tanh_border'], C['tanh_fill'], fs=9, lw=1.1, bold=True)

    # ── operation circles ──
    r_big = 0.16
    r_sm  = 0.14
    op_circle(ax, cx_fmul, y_C, '×', C['op_blue'], C['blue'], r=r_big, fs=11)
    op_circle(ax, cx_add,  y_C, '+', C['op_red'],  C['red'],  r=r_big, fs=11)
    op_circle(ax, cx_imul, y_mid, '×', C['op_blue'], C['blue'], r=r_sm, fs=10)
    op_circle(ax, cx_omul, y_mid, '×', C['op_blue'], C['blue'], r=r_sm, fs=10)

    # =================== C memory line (top) ======================
    line(ax, ox - 0.90, y_C, cx_fmul - r_big, y_C, lw=1.1)
    line(ax, cx_fmul + r_big, y_C, cx_add - r_big, y_C, lw=1.1)
    line(ax, cx_add + r_big, y_C, ox + W + 0.10, y_C, lw=1.1)
    arrow(ax, ox + W + 0.10, y_C, ox + W + 0.90, y_C, lw=1.1)
    ax.text(ox - 1.02, y_C, '$C_{t-1}$', ha='right', va='center',
            fontsize=11.5, color=C['ink'])
    ax.text(ox + W + 1.00, y_C, '$C_t$', ha='left', va='center',
            fontsize=11.5, color=C['ink'])

    # C-line branch DOWN to O_t tanh
    jx_ct = x_tanh2
    junction(ax, jx_ct, y_C, r=0.03)
    arrow(ax, jx_ct, y_C - 0.03, jx_ct, y_mid + th/2,
          shrinkA=0, shrinkB=1)

    # O_t tanh → output × (horizontal rightward at y_mid)
    arrow(ax, x_tanh2 + tw/2, y_mid, cx_omul - r_sm, y_mid,
          shrinkA=1, shrinkB=1)

    # =================== h hidden-state line (bottom) =============
    line(ax, ox - 0.90, y_bot, ox + W + 0.10, y_bot, lw=1.15)
    arrow(ax, ox + W + 0.10, y_bot, ox + W + 0.90, y_bot, lw=1.1)
    ax.text(ox - 1.02, y_bot, '$h_{t-1}$', ha='right', va='center',
            fontsize=11.5, fontstyle='italic', color=C['ink'])
    ax.text(ox + W + 1.00, y_bot, '$h_t$', ha='left', va='center',
            fontsize=11.5, fontstyle='italic', color=C['ink'])

    # =================== x_t from below ===========================
    xt_x = (x_f + x_is) / 2
    ax.text(xt_x, oy - 0.58, '$x_t$', ha='center', va='top',
            fontsize=11.5, fontstyle='italic', color=C['ink'])
    arrow(ax, xt_x, oy - 0.42, xt_x, y_bot, shrinkB=0)
    junction(ax, xt_x, y_bot, r=0.035)

    # =================== vertical branches h-line → gates =========
    for gx in [x_f, x_is, x_it, x_os]:
        junction(ax, gx, y_bot, r=0.03)
        arrow(ax, gx, y_bot + 0.03, gx, y_gate, shrinkA=0, shrinkB=1)

    # =================== gate → operation wiring ==================
    # f_t σ → forget × on C-line (straight up)
    arrow(ax, x_f, y_gate + bh, x_f, y_C - 0.40, shrinkA=1, shrinkB=0)
    line(ax, x_f, y_C - 0.40, cx_fmul, y_C - 0.40, lw=0.9)
    arrow(ax, cx_fmul, y_C - 0.40, cx_fmul, y_C - r_big,
          shrinkA=0, shrinkB=0)

    # i_t σ → C'_t × (up then right)
    arrow(ax, x_is, y_gate + bh, x_is, y_mid, shrinkA=1, shrinkB=0)
    arrow(ax, x_is, y_mid, cx_imul - r_sm, y_mid, shrinkA=0, shrinkB=1)

    # candidate tanh → C'_t × (up then left)
    arrow(ax, x_it, y_gate + bh, x_it, y_mid, shrinkA=1, shrinkB=0)
    arrow(ax, x_it, y_mid, cx_imul + r_sm, y_mid, shrinkA=0, shrinkB=1)

    # C'_t × → add + on C-line (diagonal up)
    arrow(ax, cx_imul, y_mid + r_sm, cx_add, y_C - r_big,
          shrinkA=0, shrinkB=0)

    # o_t σ → output × (up to mid row)
    arrow(ax, x_os, y_gate + bh, x_os, y_mid + 0.18, shrinkA=1, shrinkB=0)
    line(ax, x_os, y_mid + 0.18, x_os, y_mid, lw=0.9)
    arrow(ax, x_os, y_mid, cx_omul - r_sm, y_mid, shrinkA=0, shrinkB=1)

    # output × → h-line (straight down)
    arrow(ax, cx_omul, y_mid - r_sm, cx_omul, y_bot + 0.04,
          shrinkA=0, shrinkB=0)
    junction(ax, cx_omul, y_bot, r=0.03)

    # =================== dashed gate-group boxes ==================
    pad = 0.12
    # f_t box: contains σ (bottom) up to × on C-line
    dashed_panel(ax, x_f - bw/2 - pad, y_gate - pad,
                 bw + 2*pad, y_C - y_gate + r_big + pad, '$f_t$', fs=9)

    # i_t box: contains σ, tanh (bottom) and C'_t × (mid)
    it_left  = x_is - bw/2 - pad
    it_right = x_it + bw/2 + pad
    it_top   = y_mid + r_sm + pad
    dashed_panel(ax, it_left, y_gate - pad,
                 it_right - it_left, it_top - y_gate + pad)
    ax.text(it_left + 0.06, it_top - 0.02, '$i_t$', fontsize=9,
            fontstyle='italic', color=C['dashed'])
    ax.text(cx_imul + 0.22, y_mid - 0.04, "$C'_t$", fontsize=9,
            fontstyle='italic', color=C['ink'])

    # O_t box: contains σ (bottom), tanh and × (mid row)
    ot_left  = x_os - bw/2 - pad
    ot_right = cx_omul + r_sm + pad
    ot_top   = y_mid + th/2 + pad + 0.10
    dashed_panel(ax, ot_left, y_gate - pad,
                 ot_right - ot_left, ot_top - y_gate + pad, '$O_t$', fs=9)

    # ── return key positions for external wiring ──
    return dict(
        ct_out_x=ox + W + 0.90, ct_y=y_C,
        ht_out_x=ox + W + 0.90, ht_y=y_bot,
        cell_right=ox + W + 1.00,
        cell_left=ox - 1.02,
        cell_top=oy + H, cell_bot=oy,
        xt_x=xt_x, xt_entry_y=oy - 0.42,
        y_bot=y_bot, y_C=y_C,
    )


# ── Attention block ────────────────────────────────────────────────
def draw_attention(ax, x0, y0):
    """Minimal attention block: Query → score → softmax → context."""
    dashed_panel(ax, x0, y0, 2.6, 2.8, 'Attention')
    cx = x0 + 1.30
    bw = 2.0
    ys = [y0 + 2.30, y0 + 1.72, y0 + 1.14, y0 + 0.42]
    labels = ['Query : $h_T$',
              'score($h_i$, $h_T$)',
              '$α_i$ = softmax(score)',
              '$c = Σ α_i h_i$']
    colors = [C['blue'], C['gold'], C['green'], C['red']]
    bolds  = [False, False, False, True]
    for i, (yy, lb, ec, bd) in enumerate(zip(ys, labels, colors, bolds)):
        thin_box(ax, cx - bw/2, yy, bw, 0.34, lb, ec, fs=8.5, bold=bd)
        if i < len(ys) - 1:
            arrow(ax, cx, yy, cx, ys[i+1] + 0.34)

    return dict(
        query_left=(x0, ys[0] + 0.17),
        context_right=(x0 + 2.6, ys[-1] + 0.17),
        context_y=ys[-1] + 0.17,
        top_y=ys[0] + 0.17,
    )


def draw_pred_head(ax, x0, y0):
    thin_box(ax, x0, y0 + 1.12, 1.52, 0.36, '[c ; $h_T$]', C['ink'], fs=9, bold=True)
    thin_box(ax, x0 + 0.18, y0 + 0.56, 1.16, 0.34, 'FC', C['blue'], fs=8.8)
    thin_box(ax, x0 + 0.06, y0, 1.40, 0.34, 'prediction $ŷ$', C['green'], fs=9, bold=True)
    arrow(ax, x0 + 0.76, y0 + 1.12, x0 + 0.76, y0 + 0.56 + 0.34)
    arrow(ax, x0 + 0.76, y0 + 0.56, x0 + 0.76, y0 + 0.34)
    return dict(
        concat_left=(x0, y0 + 1.30),
        concat_right=(x0 + 1.52, y0 + 1.30),
        pred_right=(x0 + 1.46, y0 + 0.17),
    )


def draw_context_decoder(ax, x0, y0):
    ax.text(x0 - 0.02, y0 + 1.58, 'Attention', fontsize=9, color=C['muted'], ha='center', va='bottom')
    diamond(ax, x0, y0 + 0.95, 1.10, 0.62, '$c$', C['gold'], fc='#F6B26B', fs=10, bold=True)
    thin_box(ax, x0 + 1.15, y0 + 0.68, 1.70, 0.52, 'Decoder', C['blue'], fc='#7EA6F5', fs=9.6, bold=True)
    out_x = x0 + 2.00
    out_y = y0 + 1.90
    circ = Circle((out_x, out_y), 0.30, facecolor=C['blue'], edgecolor=C['blue'], linewidth=1.0)
    ax.add_patch(circ)
    ax.text(out_x, out_y, '$ŷ$', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    arrow(ax, x0 + 0.55, y0 + 0.95, x0 + 1.15, y0 + 0.94)
    arrow(ax, x0 + 2.00, y0 + 1.20, out_x, out_y - 0.30)
    return dict(
        context_left=(x0 - 0.55, y0 + 0.95),
        context_center=(x0, y0 + 0.95),
        decoder_left=(x0 + 1.15, y0 + 0.94),
        output_center=(out_x, out_y),
    )


def draw_encoder_stack(ax, x0, y0):
    dashed_panel(ax, x0, y0, 3.35, 1.92, 'Encoder')
    thin_box(ax, x0 + 0.32, y0 + 1.34, 2.70, 0.30, 'ProbSparse self-attn', C['blue'], fs=8.7)
    thin_box(ax, x0 + 0.32, y0 + 0.88, 2.70, 0.30, 'Distilling + Add&Norm', C['gold'], fs=8.5)
    thin_box(ax, x0 + 0.32, y0 + 0.42, 2.70, 0.30, 'IRFFN', C['green'], fs=8.8, bold=True)
    arrow(ax, x0 + 1.67, y0 + 1.34, x0 + 1.67, y0 + 0.88 + 0.30)
    arrow(ax, x0 + 1.67, y0 + 0.88, x0 + 1.67, y0 + 0.42 + 0.30)
    ax.text(x0 + 3.00, y0 + 0.18, 'stack × e', fontsize=8.2, color=C['muted'], ha='right')
    return dict(
        left=(x0, y0 + 1.49),
        right=(x0 + 3.35, y0 + 0.57),
        out_y=(y0 + 0.57),
    )


def draw_decoder_stack(ax, x0, y0):
    dashed_panel(ax, x0, y0, 2.85, 2.10, 'Decoder')
    thin_box(ax, x0 + 0.28, y0 + 1.48, 2.28, 0.30, 'Self-attn', C['blue'], fs=8.8)
    thin_box(ax, x0 + 0.28, y0 + 0.98, 2.28, 0.30, 'Cross-attn', C['red'], fs=8.8)
    thin_box(ax, x0 + 0.28, y0 + 0.48, 2.28, 0.30, 'IRFFN', C['green'], fs=8.8, bold=True)
    arrow(ax, x0 + 1.42, y0 + 1.48, x0 + 1.42, y0 + 0.98 + 0.30)
    arrow(ax, x0 + 1.42, y0 + 0.98, x0 + 1.42, y0 + 0.48 + 0.30)
    ax.text(x0 + 2.50, y0 + 0.18, 'inner × d', fontsize=8.2, color=C['muted'], ha='right')
    return dict(
        self_left=(x0, y0 + 1.63),
        cross_left=(x0, y0 + 1.13),
        right=(x0 + 2.85, y0 + 0.63),
        top=(x0 + 1.42, y0 + 2.10),
    )


def draw_output_head(ax, x0, y0):
    thin_box(ax, x0, y0 + 0.62, 1.55, 0.34, 'OutputFCL', C['blue'], fs=8.8)
    thin_box(ax, x0 + 0.06, y0, 1.43, 0.34, 'prediction $ŷ$', C['green'], fs=9, bold=True)
    arrow(ax, x0 + 0.775, y0 + 0.62, x0 + 0.775, y0 + 0.34)
    return dict(
        left=(x0, y0 + 0.79),
        pred_right=(x0 + 1.49, y0 + 0.17),
    )


# ── notes ──────────────────────────────────────────────────────────
def draw_notes(ax, y_base):
    zh = ('注：本图绘制的是 LSTM + attention 示意图：输入序列按时间步进入 LSTM 编码单元，'
          '产生隐藏状态序列 $H=[h_1,h_2,\\ldots,h_T]$；以最后时刻隐藏状态 $h_T$ 作为查询，'
          '对全部隐藏状态 $h_i$ 计算注意力分数并经 softmax 得到权重 $\\alpha_i$，再加权求和形成 '
          '上下文向量 $c$；最后将 $c$ 与 $h_T$ 拼接后送入全连接层，输出预测结果 $ŷ$。左侧 LSTM '
          '单元内部的门控连线借鉴参考论文的标准画法，但整体结构仍然表达你的 LSTM + attention 分支。')
    en = ('Note: This figure illustrates an LSTM + attention branch. The input sequence is '
          'encoded by the LSTM over time to produce hidden states '
          '$H=[h_1,h_2,\\ldots,h_T]$. The last hidden state $h_T$ is used as the query to '
          'compute attention scores over all hidden states $h_i$. After softmax normalization, '
          'the weighted sum forms the context vector $c$. Finally, $c$ is concatenated with '
          '$h_T$ and passed through a fully connected layer to generate the prediction $ŷ$. '
          'The detailed gate wiring of the LSTM cell on the left borrows the standard visual '
          'style of the reference paper, while the overall structure remains your LSTM + '
          'attention schematic.')
    ax.text(0.55, y_base, '注：', fontsize=11, fontweight='bold', color=C['ink'], va='top')
    ax.text(1.05, y_base, textwrap.fill(zh.replace('注：',''), width=72),
            fontsize=9.5, color=C['ink'], va='top', linespacing=1.55)
    ax.text(0.55, y_base - 1.40, 'Note:', fontsize=10.5, fontweight='bold', color=C['ink'], va='top')
    ax.text(1.25, y_base - 1.40, textwrap.fill(en.replace('Note: ',''), width=90),
            fontsize=9.2, color=C['ink'], va='top', linespacing=1.55)


# ── main ───────────────────────────────────────────────────────────
def main():
    fig, ax = plt.subplots(figsize=(14.8, 9.8))
    ax.set_xlim(-0.5, 14.8)
    ax.set_ylim(-0.8, 9.8)
    ax.axis('off')

    # title
    ax.text(7.10, 9.40, 'LSTM + Attention Architecture',
            ha='center', va='center', fontsize=16, fontweight='bold', color=C['ink'])

    # ── draw LSTM cell ──
    pos = draw_lstm_cell(ax, ox=1.70, oy=3.95)

    # ── "repeat over time" annotation below cell ──
    ax.text(4.90, 3.52, 'repeat over time  →  $H = [h_1, h_2, \\ldots, h_T]$',
            ha='center', va='center', fontsize=9.5, color=C['muted'])

    # ── left input arrows (simple, no dashed box) ──
    # These just indicate that C_{t-1} and h_{t-1} come from previous step
    # (already labelled by the cell function)

    att = draw_attention(ax, x0=8.95, y0=4.05)
    pred = draw_pred_head(ax, x0=12.20, y0=4.58)

    ht_x = pos['ht_out_x']
    ht_y = pos['ht_y']

    polyline_arrow(ax, [
        (ht_x + 0.06, ht_y),
        (8.55, ht_y),
        (8.55, att['top_y']),
        (att['query_left'][0], att['top_y'])
    ], color=C['blue'], lw=1.0)
    ax.text(8.42, ht_y + 0.12, '$h_T$', fontsize=9, color=C['blue'], ha='right')

    polyline_arrow(ax, [
        (ht_x + 0.06, ht_y - 0.34),
        (8.18, ht_y - 0.34),
        (8.18, att['context_y']),
        (att['query_left'][0], att['context_y'])
    ], color=C['red'], lw=1.0)
    ax.text(8.05, ht_y - 0.22, '$H$', fontsize=9, color=C['red'], ha='right')

    polyline_arrow(ax, [
        (att['context_right'][0], att['context_y']),
        (11.72, att['context_y']),
        (11.72, pred['concat_left'][1]),
        (pred['concat_left'][0], pred['concat_left'][1])
    ], color=C['red'], lw=1.0)
    ax.text(11.56, att['context_y'] + 0.12, '$c$', fontsize=9, color=C['red'], ha='right')

    polyline_arrow(ax, [
        (8.55, att['top_y'] + 0.34),
        (11.92, att['top_y'] + 0.34),
        (11.92, pred['concat_left'][1] + 0.12),
        (pred['concat_left'][0], pred['concat_left'][1] + 0.12)
    ], color=C['muted'], lw=0.9)
    ax.text(11.80, att['top_y'] + 0.46, '$h_T$', fontsize=8.5, color=C['muted'], ha='right')

    arrow(ax, pred['pred_right'][0], pred['pred_right'][1], 14.22, pred['pred_right'][1], color=C['ink'], lw=1.1)
    ax.text(14.30, pred['pred_right'][1], '$ŷ$', fontsize=12, color=C['ink'], ha='left', va='center')

    # ── notes ──
    draw_notes(ax, y_base=2.20)

    # ── save ──
    plots_dir = r'd:\project\1_LSTM_Informer - 副本 - 副本\1_LSTM_Informer\LSTM_Informer\论文图表\plots'
    os.makedirs(plots_dir, exist_ok=True)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(plots_dir, 'LSTM_Attention_Architecture.png'),
                dpi=320, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(plots_dir, 'LSTM_Attention_Architecture.pdf'),
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('LSTM+Attention figure saved to plots/')


if __name__ == '__main__':
    main()
