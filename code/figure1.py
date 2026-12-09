"""Figure 1 of the manuscript (framework overview) at the 6.5 in text width, text at 7 pt on the page.
usage: python3 figure1.py OUTDIR [SIDE_COLUMN_WIDTH_PT]     (the manuscript uses 84)"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.font_manager import FontProperties

out = sys.argv[1]
A = float(sys.argv[2]) if len(sys.argv) > 2 else 96.0     # width of the Vehicles and Aggregator columns (pt)
C1, C2 = "#2a78d6", "#eb6834"
INK, INK2 = "#0b0b0b", "#52514e"
T1, T2, TV = "#eef4fc", "#fdf0ea", "#f4f3f0"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "savefig.facecolor": "white", "figure.facecolor": "white"})

W = 6.5 * 72
BODY, HEAD, TITLE, LAB = 7.0, 7.2, 7.8, 6.7
LH = BODY * 1.2
M = 2.5
PADX, PADY = 4.6, 3.4
SH = 5.0   # offset of the stacked "other RSUs" outlines

STEPS = [("1  Associate", "messages whose sender lies within R (1–4 RSUs per message); one row per message at this RSU"),
         ("2  Receiver aggregates", "from reports of receivers inside R only: number of receivers; minimum, mean, maximum distance"),
         ("3  Per-RSU sender features", "sender history as heard by this RSU (no hand-over between RSUs); range plausibility of the claim"),
         ("4  Local training (training clients only)",
          "gradient-boosted trees on this RSU's view; message weight $1/m_{\\mathrm{train}}$ (training-client views)"),
         ("5  Local inference", "the primary (nearest) RSU scores each message: ensemble score vs. the tune threshold, or the class")]
SENDER = "broadcasts a BSM: claimed position, speed, heading, acceleration"
RECV = "log every reception: one message, many receptions (multi-receiver logs)"
COLLECT = ("one model and its weight per training RSU (k clients), uploaded once. "
           "Client eligibility: ≥ 100 sampled fit messages in total, with both classes represented.")
ENSEMBLE = ("all k models, soft voting weighted by the uploaded weights; sent to every RSU, including RSUs without "
            "training data (new area)")
NOTE = "Exchanged: trained models and aggregation weights. Retained at the RSU: message, reception and history records."
L_BSM, L_REC = "BSM\n(sender\nwithin R)", "reception\nreports\n(forwarding\nassumed)"
L_UP, L_DOWN = "model\nupload\n(once)", "ensemble\ndownload"


def build(H, draw):
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=72)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    rend = fig.canvas.get_renderer()
    info = {}

    def width(s, size, bold=False):
        fp = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
        return max(rend.get_text_width_height_descent(ln, fp, ismath=("$" in ln))[0] for ln in s.split("\n"))

    def wrap(text, maxw, size=BODY):
        lines, cur = [], ""
        for word in text.split(" "):
            trial = (cur + " " + word).strip()
            if cur and width(trial, size) > maxw:
                lines.append(cur); cur = word
            else:
                cur = trial
        return lines + [cur]

    def box_h(body, w):
        n = len(wrap(body, w - 2 * PADX))
        return PADY + HEAD * 1.18 + 1.6 + n * LH + PADY - 1.0, n

    def box(x, ytop, w, head, body, fc="white", ec=INK2, lw=0.7):
        h, _ = box_h(body, w)
        if draw:
            ax.add_patch(FancyBboxPatch((x, ytop - h), w, h, boxstyle="round,pad=0,rounding_size=2.4",
                                        fc=fc, ec=ec, lw=lw, zorder=2))
            ax.text(x + PADX, ytop - PADY, head, ha="left", va="top", fontsize=HEAD, fontweight="bold", color=INK, zorder=3)
            for k, ln in enumerate(wrap(body, w - 2 * PADX)):
                ax.text(x + PADX, ytop - PADY - HEAD * 1.18 - 1.6 - k * LH, ln, ha="left", va="top",
                        fontsize=BODY, color=INK, zorder=3)
        return ytop - h

    def arrow(p0, p1, color=INK2, rad=0.0):
        if draw:
            ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6.5, color=color, lw=0.85,
                                         connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=5))

    def text(x, y, s, size=LAB, color=INK2, ha="center", va="top", bold=False, ls=1.15):
        if draw:
            ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                    linespacing=ls, zorder=6)

    lane1 = max(width(L_BSM, LAB), width(L_REC, LAB)) + 8.0
    lane2 = max(width(L_UP, LAB), width(L_DOWN, LAB)) + 8.0
    xv0, xv1 = M, M + A
    xb0 = xv1 + lane1
    xa1 = W - M; xa0 = xa1 - A
    xb1 = xa0 - lane2 - SH
    sx0, sx1 = xb0 + 5.5, xb1 - 5.5
    info["step_lines"] = [box_h(b, sx1 - sx0)[1] for _, b in STEPS]
    info["veh_lines"] = [box_h(SENDER, A)[1], box_h(RECV, A)[1]]
    info["agg_lines"] = [box_h(COLLECT, A)[1], box_h(ENSEMBLE, A)[1]]

    top = H - M
    for x, t in (((xv0 + xv1) / 2, "Vehicles"), ((xb0 + xb1) / 2, "Virtual RSU j (one of many)"), ((xa0 + xa1) / 2, "Aggregator")):
        text(x, top, t, TITLE, INK, bold=True)
    block_top = top - TITLE * 1.5 - SH
    # RSU block contents
    yy = block_top - 3.5
    text((xb0 + xb1) / 2, yy, "coverage R = 300 m; virtual grid, spacing √2·R", LAB, INK2)
    yy -= LAB * 1.55
    spans = []
    for k, (h1, h2) in enumerate(STEPS):
        bot = box(sx0, yy, sx1 - sx0, h1, h2, ec=C2 if k == 4 else C1, lw=0.8)
        spans.append((yy, bot)); yy = bot - 4.4
    block_bot = spans[-1][1] - 4.6
    for (t0, b0), (t1, _) in zip(spans[:3], spans[1:4]):
        arrow(((sx0 + sx1) / 2, b0 - 0.2), ((sx0 + sx1) / 2, t1 + 0.2))
    if draw:
        for off in (SH, SH / 2):
            ax.add_patch(FancyBboxPatch((xb0 + off, block_bot + off), xb1 - xb0, block_top - block_bot,
                                        boxstyle="round,pad=0,rounding_size=3.5", fc="white", ec="#c9d9f0", lw=0.6, zorder=0))
        ax.add_patch(FancyBboxPatch((xb0, block_bot), xb1 - xb0, block_top - block_bot,
                                    boxstyle="round,pad=0,rounding_size=3.5", fc=T1, ec=C1, lw=0.9, zorder=1))
    mid = lambda s: (s[0] + s[1]) / 2
    # vehicles
    vb1 = box(xv0, block_top, A, "Sender vehicle", SENDER, fc=TV)
    vt2 = vb1 - 16.0
    vb2 = box(xv0, vt2, A, "Receiving vehicles", RECV, fc=TV)
    arrow(((xv0 + xv1) / 2, vb1 - 0.3), ((xv0 + xv1) / 2, vt2 + 0.3))
    ys1 = block_top - (block_top - vb1) * 0.55
    arrow((xv1 + 1.0, ys1), (sx0 - 0.5, mid(spans[0])))
    text((xv1 + xb0) / 2 + 1.0, ys1 + 3.0 + 3 * LAB * 1.15, L_BSM, va="top")
    yr = vt2 - (vt2 - vb2) * 0.4
    arrow((xv1 + 1.0, yr), (sx0 - 0.5, mid(spans[1])), rad=-0.12)
    text((xv1 + xb0) / 2 + 1.0, yr - 6.0, L_REC, va="top")
    nl = []
    for part in NOTE.replace(". Retained", ".\nRetained").split("\n"):
        nl += wrap(part, A)
    text(xv0, block_bot + len(nl) * LH, "\n".join(nl), BODY, INK, ha="left", ls=1.2)
    info["note_top"] = block_bot + len(nl) * LH
    info["veh_bottom"] = vb2
    # aggregator: Ensemble bottom near the block bottom, Collect above it
    eh, _ = box_h(ENSEMBLE, A); ch, _ = box_h(COLLECT, A)
    e_top = block_bot + 2.0 + eh
    c_top = e_top + 16.0 + ch
    info["collect_top"], info["block_top"] = c_top, block_top
    box(xa0, c_top, A, "Collect", COLLECT, fc=T2, ec=C2)
    box(xa0, e_top, A, "Ensemble", ENSEMBLE, fc=T2, ec=C2)
    arrow(((xa0 + xa1) / 2, e_top + 16.0 - 0.3), ((xa0 + xa1) / 2, e_top + 0.3))
    yc = c_top - ch * 0.62
    arrow((sx1 + 0.5, mid(spans[3]) + 2.0), (xa0 - 1.0, yc), color=C1, rad=-0.18)
    text((xb1 + SH + xa0) / 2, yc + 4.0 + 3 * LAB * 1.15, L_UP, color=C1)
    ye = e_top - eh * 0.5
    arrow((xa0 - 1.0, ye), (sx1 + 0.5, mid(spans[4])), color=C2)
    text((xb1 + SH + xa0) / 2, ye + 4.5 + 2 * LAB * 1.15, L_DOWN, color=C2)
    if not draw:
        plt.close(fig)
        return info, block_bot
    return fig, info


info, bb = build(1000, draw=False)
H = 1000 - bb + M
fig, info = build(H, draw=True)
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig1_architecture.png"), dpi=600)
fig.savefig(os.path.join(out, "fig1_architecture.pdf"))
print("wrote fig1_architecture", round(W / 72, 3), "x", round(H / 72, 3), "in")
