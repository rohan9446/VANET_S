"""B1 routing on the hold-out sets: how many scored messages use the nearest-client fallback.

B1 scores a message with the model of the nearest training client that hears it. When no client hears it
(fallback), the primary RSU applies the nearest client's model to its own view. This script counts, from the
stage-2 routing tables, how many scored hold-out messages take each route, and reconciles every count with the
Stage 4 report.

Inputs
  stage2/<scenario>/routing_R<R>/*.parquet   columns seed, eval_set, keep, attacker, b1_fallback
  report/tables/all_metrics_long.csv          X7 B1 rows (one per scenario, R, seed and set)

A message is scored when its keep flag for that seed is true (a missing keep flag counts as not scored). Every
scored message must carry a fallback flag (true or false) and a label of 0 or 1; the counts are
  scored = fallback + non-fallback attack + non-fallback normal,
and a configuration where this does not hold, or where a scored message lacks a flag or a valid label, fails.

Reconciliation, per scenario, R, seed and hold-out (in_area, new_area), one check line each:
  - scored messages = n of the report's X7 B1 row for that set;
  - non-fallback messages = n of the report's <set>_nonfallback row. Stage 4 evaluates a subset only when it holds
    both classes, so the report must have that row exactly when the non-fallback messages include both classes;
  - every report row has a stage-2 count and every stage-2 count of a scenario and R in the report has a report row.

Outputs (in --out)
  fallback_share.csv           one row per scenario, R, seed and hold-out (integer counts, share = fallback / scored),
                               with the report counts beside them
  fallback_share_summary.csv   per scenario, R and hold-out: seeds, mean scored messages, fallback share
                               (mean, minimum and maximum over seeds) and the pooled share (fallback / scored, summed)
  checks.txt                   one PASS / FAIL line per scenario, R, seed and hold-out, plus FAIL lines for coverage

validated_table(out, report) re-reads fallback_share.csv and accepts it only if every configuration of the report
appears exactly once, the integer counts add up, the shares equal fallback / scored, and the counts reconcile with
the report again. make_figures.py and make_results_book.py use it, so the caption and the book read the same table.

Exit codes: 0 every count reconciled, 1 a check failed, 2 stopped (missing or unusable input).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

VERSION = "1.1"
HOLDOUTS = ("in_area", "new_area")
KEY = ["scenario", "R", "seed", "eval_set"]
COUNTS = ["scored", "fallback", "nonfallback_attack", "nonfallback_normal", "flag_missing", "label_invalid"]


class Stop(Exception):
    pass


class FallbackError(Exception):
    """The fallback table cannot be used: raised by validated_table."""


def _q(p):
    return p.replace("'", "''")


def routing_counts(stage2, scenarios=None):
    """Counts per scenario, R, seed and hold-out from the stage-2 routing tables."""
    import duckdb
    rows = []
    scs = scenarios or sorted(d for d in os.listdir(stage2) if glob.glob(os.path.join(stage2, d, "routing_R*")))
    if not scs:
        raise Stop(f"no routing tables under {stage2}")
    for sc in scs:
        dirs = sorted(glob.glob(os.path.join(stage2, sc, "routing_R*")))
        if not dirs:
            raise Stop(f"{sc}: no routing_R<R> folder under {stage2}")
        for d in dirs:
            R = int(re.fullmatch(r"routing_R(\d+)", os.path.basename(d)).group(1))
            files = sorted(glob.glob(os.path.join(d, "*.parquet")))
            if not files:
                raise Stop(f"{sc} R{R}: no parquet files in {d}")
            src = "[" + ", ".join(f"'{_q(f)}'" for f in files) + "]"
            df = duckdb.sql(f"""
                WITH k AS (SELECT * FROM read_parquet({src}, union_by_name = true)
                           WHERE eval_set IN {HOLDOUTS} AND coalesce(keep, false))
                SELECT seed, eval_set,
                       count(*) AS scored,
                       count(*) FILTER (WHERE b1_fallback IS TRUE) AS fallback,
                       count(*) FILTER (WHERE b1_fallback IS FALSE AND attacker = 1) AS nonfallback_attack,
                       count(*) FILTER (WHERE b1_fallback IS FALSE AND attacker = 0) AS nonfallback_normal,
                       count(*) FILTER (WHERE b1_fallback IS NULL) AS flag_missing,
                       count(*) FILTER (WHERE attacker IS NULL OR attacker NOT IN (0, 1)) AS label_invalid
                FROM k GROUP BY 1, 2 ORDER BY 1, 2""").df()
            if df.empty:
                raise Stop(f"{sc} R{R}: the routing tables hold no scored in_area or new_area rows")
            rows.append(df.assign(scenario=sc, R=R))
    out = pd.concat(rows, ignore_index=True)
    for c in COUNTS + ["seed", "R"]:
        out[c] = out[c].astype(int)
    return finish(out)


def finish(cnt):
    """Derived columns from the integer counts."""
    cnt = cnt.copy()
    cnt["nonfallback"] = cnt.nonfallback_attack + cnt.nonfallback_normal
    cnt["fallback_share"] = cnt.fallback / cnt.scored.where(cnt.scored > 0)
    return cnt[KEY + ["scored", "fallback", "nonfallback", "nonfallback_attack", "nonfallback_normal", "flag_missing",
                      "label_invalid", "fallback_share"]]


def report_counts(report):
    p = os.path.join(report, "tables", "all_metrics_long.csv")
    if not os.path.exists(p):
        raise Stop(f"no {p}")
    m = pd.read_csv(p, low_memory=False)
    b = m[(m.exp == "X7") & (m.method == "B1")]
    if b.empty:
        raise Stop("the report has no X7 B1 rows")
    b = b.assign(R=b.R.astype(int), seed=b.seed.astype(int))
    dup = b.groupby(KEY).size()
    if (dup > 1).any():
        raise Stop("the report has more than one X7 B1 row for " + ", ".join(map(str, dup[dup > 1].index[:5])))
    return b.set_index(KEY).n.astype(int).to_dict()


def reconcile(cnt, rep):
    """Adds report_n, report_nonfallback_n and reconciled to cnt; returns (cnt, check lines)."""
    lines, ok = [], []
    cnt = cnt.copy()
    cnt["report_n"] = [rep.get((r.scenario, r.R, r.seed, r.eval_set)) for r in cnt.itertuples()]
    cnt["report_nonfallback_n"] = [rep.get((r.scenario, r.R, r.seed, r.eval_set + "_nonfallback")) for r in cnt.itertuples()]
    for r in cnt.itertuples():
        tag = f"{r.scenario} R{r.R} s{r.seed} {r.eval_set}"
        bad = []
        if r.flag_missing:
            bad.append(f"{r.flag_missing} scored messages without a fallback flag")
        if r.label_invalid:
            bad.append(f"{r.label_invalid} scored messages without a 0/1 label")
        if r.scored != r.fallback + r.nonfallback_attack + r.nonfallback_normal:
            bad.append(f"scored {r.scored} != fallback {r.fallback} + non-fallback attack {r.nonfallback_attack} "
                       f"+ non-fallback normal {r.nonfallback_normal}")
        if r.report_n is None or pd.isna(r.report_n):
            bad.append("no report row")
        elif int(r.report_n) != r.scored:
            bad.append(f"scored {r.scored} != report n {int(r.report_n)}")
        both = r.nonfallback_attack > 0 and r.nonfallback_normal > 0
        has = r.report_nonfallback_n is not None and not pd.isna(r.report_nonfallback_n)
        if both and not has:
            bad.append(f"{r.nonfallback} non-fallback messages with both classes, but no report row")
        elif has and not both:
            bad.append("report has a non-fallback row, but the non-fallback messages do not hold both classes")
        elif has and int(r.report_nonfallback_n) != r.nonfallback:
            bad.append(f"non-fallback {r.nonfallback} != report n {int(r.report_nonfallback_n)}")
        ok.append(not bad)
        lines.append(("FAIL " if bad else "PASS ") + f"{tag}: " + ("; ".join(bad) if bad else
                     f"scored {r.scored} = fallback {r.fallback} + non-fallback {r.nonfallback} "
                     f"({r.nonfallback_attack} attack, {r.nonfallback_normal} normal)"))
    cnt["reconciled"] = ok
    # report rows without a stage-2 count (for the scenarios and radii the report covers)
    have = set(zip(cnt.scenario, cnt.R, cnt.seed, cnt.eval_set))
    for (sc, R, seed, es), n in sorted(rep.items()):
        if es in HOLDOUTS and (sc, R, seed, es) not in have:
            lines.append(f"FAIL {sc} R{R} s{seed} {es}: report n {n}, but no stage-2 routing count")
    # stage-2 scenarios and radii the report does not cover
    covered = {(sc, R) for (sc, R, _, _) in rep}
    for sc, R in sorted(set(zip(cnt.scenario, cnt.R)) - covered):
        lines.append(f"FAIL {sc} R{R}: stage-2 routing counts, but no X7 B1 rows in the report")
    return cnt, lines


def summarize(cnt):
    g = cnt.groupby(["scenario", "R", "eval_set"])
    s = g.agg(seeds=("seed", "nunique"), scored_mean=("scored", "mean"), fallback_share_mean=("fallback_share", "mean"),
              fallback_share_min=("fallback_share", "min"), fallback_share_max=("fallback_share", "max"),
              scored_sum=("scored", "sum"), fallback_sum=("fallback", "sum")).reset_index()
    s["pooled_share"] = s.fallback_sum / s.scored_sum
    return s.drop(columns=["scored_sum", "fallback_sum"])


def validated_table(out, report):
    """fallback_share.csv of a finished run, accepted only after it is checked again against the report.

    Every X7 B1 hold-out configuration of the report (scenario, R, seed, set) must appear exactly once, with no other
    rows; counts must be non-negative integers that add up (scored = fallback + non-fallback attack + normal, no
    missing flags or labels); the stored share must equal fallback / scored; the counts must reconcile with the report.
    Returns the table with the share recomputed from the integer counts."""
    chk = os.path.join(out, "checks.txt")
    if not os.path.exists(chk):
        raise FallbackError(f"no {chk}")
    lines = open(chk).read().splitlines()
    bad = [l for l in lines if l.startswith(("FAIL", "STOP"))]
    if bad or not any(l.startswith("PASS") for l in lines):
        raise FallbackError(f"{out}: fallback_share.py did not reconcile ({bad[0] if bad else 'no checks'})")
    t = pd.read_csv(os.path.join(out, "fallback_share.csv"))
    need = KEY + COUNTS + ["fallback_share"]
    miss = [c for c in need if c not in t]
    if miss:
        raise FallbackError(f"fallback_share.csv lacks columns {miss}")
    for c in COUNTS + ["R", "seed"]:
        v = pd.to_numeric(t[c], errors="coerce")
        if v.isna().any() or (v != np.floor(v)).any() or (v < 0).any():
            raise FallbackError(f"fallback_share.csv: column {c} is not a non-negative integer in every row")
        t[c] = v.astype(int)
    dup = t.groupby(KEY).size()
    if (dup > 1).any():
        raise FallbackError("fallback_share.csv repeats " + ", ".join(map(str, dup[dup > 1].index[:5])))
    if (t.scored <= 0).any():
        raise FallbackError("fallback_share.csv has a configuration without scored messages")
    stored = pd.to_numeric(t.fallback_share, errors="coerce")
    cnt = finish(t[KEY + COUNTS])
    if not np.allclose(stored.to_numpy(dtype=float), cnt.fallback_share.to_numpy(dtype=float), rtol=0, atol=1e-12):
        raise FallbackError("fallback_share.csv: a stored share differs from fallback / scored")
    try:
        rep = report_counts(report)
    except Stop as e:
        raise FallbackError(str(e)) from None
    want = {k for k in rep if k[3] in HOLDOUTS}
    have = set(zip(cnt.scenario, cnt.R, cnt.seed, cnt.eval_set))
    if have != want:
        raise FallbackError(f"fallback_share.csv covers {len(have)} configurations, the report {len(want)}: missing "
                            f"{sorted(want - have)[:4]}, extra {sorted(have - want)[:4]}")
    cnt, lines = reconcile(cnt, rep)
    bad = [l for l in lines if l.startswith("FAIL")]
    if bad:
        raise FallbackError(f"fallback_share.csv does not reconcile with the report: {bad[0]}")
    return cnt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--report", required=True, help="Stage 4 report folder (reconciliation)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", nargs="*", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for f in ("fallback_share.csv", "fallback_share_summary.csv", "checks.txt"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    try:
        rep = report_counts(a.report)
        cnt = routing_counts(a.stage2, a.scenarios)
        scs = set(cnt.scenario)
        rep = {k: v for k, v in rep.items() if a.scenarios is None or k[0] in scs}
        cnt, lines = reconcile(cnt, rep)
    except Stop as e:
        with open(os.path.join(a.out, "checks.txt"), "w") as f:
            f.write(f"STOP {e}\n")
        print(f"stopped: {e}", file=sys.stderr)
        return 2
    cnt.to_csv(os.path.join(a.out, "fallback_share.csv"), index=False)
    summarize(cnt).to_csv(os.path.join(a.out, "fallback_share_summary.csv"), index=False)
    with open(os.path.join(a.out, "checks.txt"), "w") as f:
        f.write(f"fallback_share.py {VERSION}\n" + "\n".join(lines) + "\n")
    nf = sum(l.startswith("FAIL") for l in lines)
    print(f"done: {len(lines) - nf} passed, {nf} failed")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
