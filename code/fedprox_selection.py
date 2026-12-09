"""FedProx with mu selected on tune data: the per-run selection record behind Tables 5 and 6.

For every model (mlp, lstm10), scenario and seed of X8 at the 150-round budget (role "main"), the FedProx run with the
highest tune AUC among mu in {0.001, 0.01, 0.1} is selected; ties go to the smaller mu (deterministic). Each FedProx
run already selected its round on tune (best tune round, recorded as rounds_selected), so the record holds, per
selection: every candidate's tune AUC, the chosen mu and round, the chosen run's new-area metrics, and its
communication cost. The cost is that of the selected run only; running the other mu candidates is not included.

Inputs: a Stage 4 report folder (tables/all_metrics_long.csv, costs.csv). Outputs (in --out):
  fedprox_selection.csv          one row per model, scenario and seed
  fedprox_selected_summary.csv   per model and scenario: means over seeds of the new-area metrics (Table 5) and of the
                                 communication through the selected round and as spent (Table 6)
Every join is checked one-to-one; the script stops (exit 2) on a missing or duplicated candidate, a missing tune AUC, or a
selected run without exactly one new-area row and one cost row.
"""
import argparse
import os
import sys

import pandas as pd

VERSION = "1.1"
MUS = (0.001, 0.01, 0.1)
KEY = ["model", "scenario", "seed"]
METRICS = ["auc", "ap", "tpr_at_fpr1", "recall_thr", "fpr_thr"]
COSTS = ["rounds_selected", "rounds_run", "upload_to_selected", "download_to_selected", "upload_spent", "download_spent"]


def fail(msg):
    print(f"stopped: {msg}", file=sys.stderr)
    sys.exit(2)


def build(report):
    m = pd.read_csv(os.path.join(report, "tables", "all_metrics_long.csv"), low_memory=False)
    c = pd.read_csv(os.path.join(report, "costs.csv"))
    x = m[(m.exp == "X8") & (m.role == "main") & (m.budget == 150) & (m.method == "FedProx")].copy()
    x["mu"] = x.mu.astype(float).round(6)
    tune = x[x.eval_set == "tune"][KEY + ["mu", "auc"]]
    if tune.empty:
        fail("no FedProx tune rows for X8, role main, budget 150")
    if tune.auc.isna().any():
        fail("a FedProx candidate has no tune AUC")
    n = tune.groupby(KEY).mu.apply(lambda s: tuple(sorted(s)))
    if not (n == MUS).all():
        fail(f"tune candidates per run are not exactly {MUS}: {n[n != MUS].head().to_dict()}")
    # highest tune AUC; ties -> smaller mu
    ordered = tune.sort_values(KEY + ["auc", "mu"], ascending=[True, True, True, False, True])
    sel = ordered.groupby(KEY, as_index=False).first().rename(columns={"auc": "tune_auc_selected"})
    wide = tune.pivot_table(index=KEY, columns="mu", values="auc").rename(columns=lambda v: f"tune_auc_mu_{v:g}")
    ties = (wide.rank(axis=1, method="min", ascending=False) == 1).sum(axis=1)
    sel = sel.merge(wide.reset_index(), on=KEY, validate="one_to_one")
    sel["tie_at_top"] = sel.set_index(KEY).index.map(ties) > 1
    na = x[x.eval_set == "new_area"][KEY + ["mu"] + METRICS].rename(columns={k: f"new_area_{k}" for k in METRICS})
    cc = c[(c.exp == "X8") & (c.role == "main") & (c.budget == 150) & (c.method == "FedProx")].copy()
    cc["mu"] = cc.mu.astype(float).round(6)
    try:
        sel = sel.merge(na, on=KEY + ["mu"], how="left", validate="many_to_one")
        sel = sel.merge(cc[KEY + ["mu"] + COSTS], on=KEY + ["mu"], how="left", validate="many_to_one")
    except pd.errors.MergeError as e:
        fail(f"duplicated new-area or cost row for a run: {e}")
    if sel[[f"new_area_{k}" for k in METRICS] + COSTS].isna().any().any():
        fail("a selected run has no new-area metrics or no cost row")
    return sel


def summarize(sel):
    cols = [f"new_area_{k}" for k in METRICS] + COSTS
    s = sel.groupby(["model", "scenario"])[cols].mean()
    s["seeds"] = sel.groupby(["model", "scenario"]).seed.nunique()
    s["mu_selected"] = sel.groupby(["model", "scenario"]).mu.apply(lambda v: " ".join(f"{u:g}" for u in v))
    for k in ("upload_to_selected", "download_to_selected", "upload_spent", "download_spent"):
        s[k + "_MB"] = s[k] / 1e6
    return s.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    sel = build(a.report)
    sel.to_csv(os.path.join(a.out, "fedprox_selection.csv"), index=False)
    summarize(sel).to_csv(os.path.join(a.out, "fedprox_selected_summary.csv"), index=False)
    print(f"fedprox_selection.py {VERSION}: {len(sel)} selections, {int(sel.tie_at_top.sum())} ties at the top")
    return 0


if __name__ == "__main__":
    sys.exit(main())
