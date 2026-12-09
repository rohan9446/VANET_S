#!/usr/bin/env python3
"""Figures 3-6 of the manuscript, drawn from the Stage 4 report (no recomputation); Figure 1 is figure1.py.

  python figures.py --report ../results/report --stage2 STAGE2 --out figures

Figure 3 reads the stage-2 tables (sampled receiver positions and the RSU grid with the seed-0 training clients);
Figures 4-6 read results/report. Each figure is written as PNG (600 dpi) and PDF.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCENARIOS = ["highway_2", "highway_7", "urban_2", "urban_7"]
SC_LABEL = {s: s.replace("_", " ").replace("highway", "Highway").replace("urban", "Urban") for s in SCENARIOS}
# categorical slots 1-3 of the validated reference palette (light), each with a marker as secondary encoding
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
M1, M2, M3 = "o", "s", "^"
INK, INK2, GRID, REF = "#0b0b0b", "#52514e", "#e6e5e1", "#8a8985"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.facecolor": "white", "figure.facecolor": "white", "legend.frameon": False,
})


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


GROUP_LABEL = {"content": "Message content", "seq": "Sequence (vs. previous message)", "hist": "History availability",
               "rcv": "Receiver aggregates", "range": "Range plausibility (RSU only)"}


def map_data(stage2, scenarios, R=300, seed=0, sample=60000):
    """Sampled receiver positions (fit and new-area rows) and the RSU grid with seed-0 client flags, one frame."""
    import json
    import duckdb
    con = duckdb.connect()
    parts = []
    for sc in scenarios:
        d = os.path.join(stage2, sc)
        files = ", ".join(f"'{os.path.join(d, 'global', s + '.parquet')}'" for s in ("Train", "Test"))
        pts = con.execute(f"""SELECT rx_pos_x AS x, rx_pos_y AS y, eval_set AS kind FROM read_parquet([{files}])
                              WHERE eval_set IN ('fit', 'new_area') AND rx_pos_x IS NOT NULL
                              USING SAMPLE reservoir({2 * sample} ROWS) REPEATABLE (7)""").df()
        rs = pd.DataFrame(json.load(open(os.path.join(d, f"clients_R{R}.json")))["rsus"])
        rs = pd.DataFrame({"x": rs.rsu_x, "y": rs.rsu_y,
                           "kind": np.where(rs[f"client_s{seed}"].astype(bool), "rsu_client", "rsu_other")})
        parts.append(pd.concat([pts, rs], ignore_index=True).assign(scenario=sc))
    return pd.concat(parts, ignore_index=True)


def new_area_rsus(pts, R, exclude):
    """Virtual RSUs (square grid, spacing sqrt(2)*R anchored at (0, 0), as in stage 2) within R of a sampled new-area
    receiver position: the RSUs that hear new-area messages. From the map's position sample, for display only."""
    s = np.sqrt(2) * R
    xy = pts[["x", "y"]].to_numpy()
    cand = set()
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1, 2):
            gx = (np.floor(xy[:, 0] / s) + di) * s
            gy = (np.floor(xy[:, 1] / s) + dj) * s
            ok = np.hypot(xy[:, 0] - gx, xy[:, 1] - gy) <= R
            cand |= set(zip(np.round(gx[ok], 3), np.round(gy[ok], 3)))
    cand -= exclude
    return np.array(sorted(cand)) if cand else np.zeros((0, 2))


W = 6.5
FS, FT, FL, FP = 8.5, 8, 8, 9.5          # labels, ticks, legend, part labels
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FT, "ytick.labelsize": FT,
                     "legend.fontsize": FL})


def save(fig, out, name):
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


def part(fig, x, y, letter, text, ha="left"):
    """Part label in figure coordinates: bold letter, then a short plain description."""
    t = fig.text(x, y, f"({letter})", ha=ha, va="bottom", fontsize=FP, fontweight="bold", color=INK)
    if text:
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(bb.x1 + 0.006, y, text, ha="left", va="bottom", fontsize=FP, color=INK)


# ------------------------------------------------------------------ Figure 4: feature groups (no parts)
def fig4_groups(report, out):
    p = pd.read_csv(os.path.join(report, "tables", "X3_permutation.csv"))
    p = p[(p.kind == "groups") & (p.eval_set == "new_area")]
    order = p.groupby("name").auc_drop_mean.mean().sort_values().index.tolist()
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.45), sharey=True, sharex=True)
    yb = np.arange(len(order))
    for ax, sc in zip(axes, SCENARIOS):
        for view, col, mk, dy in (("rsu", C1, M1, 0.15), ("global", C2, M2, -0.15)):
            d = p[(p.scenario == sc) & (p.view == view)].set_index("name").reindex(order)
            ax.hlines(yb + dy, d.auc_drop_min, d.auc_drop_max, color=col, linewidth=1.1)
            ax.plot(d.auc_drop_mean, yb + dy, mk, color=col, markersize=4.6, markeredgecolor="white",
                    markeredgewidth=0.6, label={"rsu": "RSU view", "global": "Global view"}[view])
        ax.axvline(0, color=REF, linewidth=0.6)
        ax.set_title(SC_LABEL[sc], fontsize=FS, loc="left", pad=3, color=INK)
        grid(ax)
    axes[0].set_yticks(yb, [GROUP_LABEL.get(g, g) for g in order])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=2,
               handletextpad=0.3, columnspacing=1.6)
    fig.supxlabel("New-area AUC drop when the group is permuted (mean over 5 seeds; bar: seed min–max)",
                  fontsize=FS, y=0.0)
    fig.tight_layout(w_pad=0.5)
    save(fig, out, "fig4_groups")


# ------------------------------------------------------------------ Figure 5: (a) LSTM, (b) MLP
def fig5_curves(report, out, budget=150, first_budget=50):
    lc = pd.read_csv(os.path.join(report, "figdata", "learning_curves.csv"))
    lc = lc[(lc.exp == "X8") & (lc.role == "main") & (lc.budget == budget) & (lc["round"] >= 1)]
    m = pd.read_csv(os.path.join(report, "tables", "all_metrics_long.csv"))
    cen = m[(m.exp == "X8") & (m.method == "B2-nn") & (m.role == "main") & (m.eval_set == "tune")]
    series = [("FedAvg", 0.0, "FedAvg", C1), ("FedProx", 0.01, "FedProx, μ = 0.01", C2),
              ("FedProx", 0.1, "FedProx, μ = 0.1", C3)]
    seeds = sorted(lc.seed.unique())
    fig, axes = plt.subplots(2, 4, figsize=(W, 4.0), sharex=True, gridspec_kw={"hspace": 0.48, "wspace": 0.34})
    for r, model in enumerate(("lstm10", "mlp")):
        for c, sc in enumerate(SCENARIOS):
            ax = axes[r, c]
            ref = cen[(cen.model == model) & (cen.scenario == sc)].auc.mean()
            ax.axhline(ref, color=REF, linewidth=0.9, linestyle=(0, (4, 2)), label="Centralized (B2-nn)")
            ax.axvline(first_budget, color=REF, linewidth=0.6, linestyle=(0, (1, 2)))
            lo_all = ref
            for meth, mu, lab, col in series:
                d = lc[(lc.model == model) & (lc.scenario == sc) & (lc.method == meth) & np.isclose(lc.mu.fillna(0), mu)]
                g = d.groupby("round").tune_auc.agg(["mean", "count"])
                full = g[g["count"] == len(seeds)]
                part_ = g[(g["count"] >= 2) & (g.index >= (full.index.max() if len(full) else 1))]
                ax.plot(full.index, full["mean"], color=col, linewidth=1.3, label=lab)
                ax.plot(part_.index, part_["mean"], color=col, linewidth=1.1, alpha=0.35)
                lo_all = min(lo_all, float(g["mean"].iloc[min(4, len(g) - 1)]))
            ax.set_ylim(max(0.5, lo_all - 0.01), max(ref, g["mean"].max()) + 0.012)
            ax.set_xticks([0, 50, 100, 150])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            grid(ax, "y")
            ax.set_title(SC_LABEL[sc], fontsize=FS, loc="left", pad=3, color=INK)
            if c == 0:
                ax.set_ylabel("Tune AUC")
    axes[0, 0].text(first_budget + 4, 0.06, "50-round\nbudget", transform=axes[0, 0].get_xaxis_transform(),
                    ha="left", va="bottom", fontsize=FT - 0.5, color=INK2, linespacing=1.0)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, linewidth=1.1, alpha=0.35))
    l.append("Pale: mean of the seeds still running (< 5)")
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.2, columnspacing=1.3)
    fig.supxlabel("Communication round", fontsize=FS, y=0.0)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.10)
    for r, (letter, text) in enumerate((("a", "LSTM clients (w = 10)"), ("b", "MLP clients"))):
        y = axes[r, 0].get_position().y1 + 0.055
        part(fig, 0.0, y, letter, text)
    save(fig, out, "fig5_curves")


# ------------------------------------------------------------------ Figure 6: (a) AUC, (b) detection rate
def fig6_attack(report, out):
    a = pd.read_csv(os.path.join(report, "tables", "X7_per_attack.csv"))
    methods = [("B2", "Centralized (B2)", C1, M1), ("B4", "Federated ensemble (B4)", C2, M2),
               ("B1", "Local models with nearest-client fallback (B1)", C3, M3)]
    order = a[a.method == "B4"].sort_values("auc_mean").attack_type.tolist()
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.75), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (col_m, lo, hi, xl) in zip(axes, (("auc_mean", "auc_min", "auc_max", "AUC (new area)"),
                                             ("detection_rate_mean", "detection_rate_min", "detection_rate_max",
                                              "Detection rate at the 1% FPR tune threshold\n(new area)"))):
        for i, (m, lab, col, mk) in enumerate(methods):
            d = a[a.method == m].set_index("attack_type").reindex(order)
            dy = (1 - i) * 0.24
            ax.hlines(y + dy, d[lo], d[hi], color=col, linewidth=1.0, alpha=0.85)
            ax.plot(d[col_m], y + dy, mk, color=col, markersize=4.4, markeredgecolor="white", markeredgewidth=0.6,
                    label=lab)
        ax.set_xlabel(xl)
        grid(ax)
    axes[0].axvline(0.5, color=REF, linewidth=0.6, linestyle=(0, (3, 2)))
    axes[0].set_xlim(0.45, 1.005)
    axes[1].set_xlim(-0.02, 1.02)
    axes[0].set_yticks(y, order)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               handletextpad=0.3, columnspacing=1.4)
    fig.subplots_adjust(left=0.30, right=0.985, top=0.93, bottom=0.12, wspace=0.08)
    for ax, letter, text in ((axes[0], "a", "AUC"), (axes[1], "b", "Detection rate")):
        pos = ax.get_position()
        part(fig, pos.x0, pos.y1 + 0.012, letter, text)
    save(fig, out, "fig6_attack")


# ------------------------------------------------------------------ Figure 3: (a) highway, (b) urban
def fig3_map(md, out, R=300):
    scen = [s for s in SCENARIOS if s in set(md.scenario)]
    ext = {}
    for sc in scen:
        d = md[md.scenario == sc]
        pts, rs = d[d.kind.isin(["fit", "new_area"])], d[d.kind == "rsu_client"]
        x0 = min(np.nanpercentile(pts.x, 0.2), rs.x.min() - R) - 60
        x1 = max(np.nanpercentile(pts.x, 99.8), rs.x.max() + R) + 60
        y0 = min(np.nanpercentile(pts.y, 0.2), rs.y.min() - R) - 320
        y1 = max(np.nanpercentile(pts.y, 99.8), rs.y.max() + R) + 60
        ext[sc] = (x0, x1, y0, y1)
    yspan = max(e[3] - e[2] for e in ext.values())
    widths = [(ext[s][1] - ext[s][0]) / yspan for s in scen]
    widths.insert(2, 0.10)                                  # gap column between the highway and urban parts
    H = (W - 0.30) / sum(widths) + 0.62
    fig, axes = plt.subplots(1, len(widths), figsize=(W, H), gridspec_kw={"width_ratios": widths, "wspace": 0.06})
    axes[2].axis("off")
    pax = [axes[0], axes[1], axes[3], axes[4]]
    for ax, sc in zip(pax, scen):
        d = md[md.scenario == sc]
        fit, new = d[d.kind == "fit"], d[d.kind == "new_area"]
        cl, ot = d[d.kind == "rsu_client"], d[d.kind == "rsu_other"]
        ax.scatter(fit.x, fit.y, s=0.14, color="#a9a8a2", linewidths=0, rasterized=True, label="Training traffic (fit)")
        ax.scatter(new.x, new.y, s=0.14, color=C2, linewidths=0, rasterized=True, alpha=0.6, label="New-area hold-out")
        for _, r in cl.iterrows():
            ax.add_patch(plt.Circle((r.x, r.y), R, fill=False, color=C1, linewidth=0.5, alpha=0.75))
        ax.plot(ot.x, ot.y, "o", markersize=2.3, markerfacecolor="white", markeredgecolor=REF, markeredgewidth=0.55,
                label="RSU, not a training client")
        ax.plot(cl.x, cl.y, "o", markersize=2.7, color=C1, markeredgewidth=0, label=f"RSU training client (coverage R = {R} m)")
        ex = set(zip(d[d.kind.str.startswith("rsu")].x.round(3), d[d.kind.str.startswith("rsu")].y.round(3)))
        nr = new_area_rsus(new, R, ex)
        ax.plot(nr[:, 0], nr[:, 1], "D", markersize=2.2, markerfacecolor="white", markeredgecolor=C2, markeredgewidth=0.65,
                label="Virtual RSU hearing the new area\n(no training data; circles omitted)")
        x0, x1, y0, y1 = ext[sc]
        yc = (y0 + y1) / 2
        ax.set_xlim(x0, x1)
        ax.set_ylim(yc - yspan / 2, yc + yspan / 2)
        ax.set_aspect("equal")
        ax.set_title(f"{SC_LABEL.get(sc, sc)}\n{len(cl)} training\nclients", fontsize=FS, loc="left", pad=3, color=INK,
                     linespacing=1.1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
    a0 = pax[0]
    x0, x1, y0, y1 = a0.get_xlim() + a0.get_ylim()
    a0.plot([x0 + 60, x0 + 1060], [y0 + 90, y0 + 90], color=INK, linewidth=1.3, clip_on=False)
    a0.text(x0 + 560, y0 + 150, "1 km", ha="center", va="bottom", fontsize=FT, color=INK)
    h, l = a0.get_legend_handles_labels()
    order = [0, 1, 2, 3, 4]
    leg = fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", bbox_to_anchor=(0.5, 1.0),
                     ncol=3, handletextpad=0.4, columnspacing=1.3)
    for lh in leg.legend_handles[:2]:
        lh.set_sizes([16])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.01)
    fig.canvas.draw()
    for ax, letter, text in ((pax[0], "a", "Highway scenarios"), (pax[2], "b", "Urban scenarios")):
        tb = ax._left_title.get_window_extent().transformed(fig.transFigure.inverted())
        part(fig, ax.get_position().x0, tb.y1 + 0.02, letter, text)
    save(fig, out, "fig3_map")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", required=True, help="Stage 4 report folder (tables/, figdata/)")
    ap.add_argument("--stage2", default=None, help="stage-2 folder, for the map of Figure 3")
    ap.add_argument("--map-data", default=None, help="parquet of the map's sampled positions and RSUs (instead of --stage2)")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", nargs="+", default=["3", "4", "5", "6"], choices=["3", "4", "5", "6"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if "3" in a.only:
        if a.map_data:
            md = pd.read_parquet(a.map_data)
        elif a.stage2:
            md = map_data(a.stage2, SCENARIOS)
        else:
            raise SystemExit("Figure 3 needs --stage2 or --map-data (or leave 3 out of --only)")
        fig3_map(md, a.out)
    if "4" in a.only:
        fig4_groups(a.report, a.out)
    if "5" in a.only:
        fig5_curves(a.report, a.out)
    if "6" in a.only:
        fig6_attack(a.report, a.out)


if __name__ == "__main__":
    main()
