#!/usr/bin/env python3
"""
stage4_report.py - Stage 4 of the JDSIS #12314 revision: every table, paired interval and cost figure of the
manuscript, computed from the saved Stage 3 results. Nothing is trained. Protocol: stage4_report_protocol.md (rev 2).

Steps
  1. Provenance. Each Stage 3 runner (stage3_trees 1.1.1, stage3_fl 1.1.2, stage3_multiclass 1.1.1) is replayed
     against the stage-2 folder with its completion check intercepted and every training call forbidden, under the
     module settings each result folder was produced with (e.g. a 150-round cap). The replay yields every expected
     configuration with the fingerprint the runner computes today (code hashes, stage-2 content identity, attack
     scope, full configuration incl. hyperparameter provenance). Each result must carry exactly that fingerprint;
     missing, stale, duplicated or unexpected results stop the report. The code files must equal the approved
     versions. Every predictions file is hashed and checked: unique keys, labels / vehicle keys / attack types equal
     to stage 2, finite authoritative scores.
  2. Recomputation. Every reported metric is recomputed from the saved predictions with the family's authoritative
     score field and reconciled with the result JSON; the largest discrepancies are reported.
  3. Paired comparisons on identical populations: a vehicle bootstrap with one vehicle universe per scenario and
     evaluation set (union over seeds), multiplicities drawn once per replicate and applied to every seed, differences
     within each seed, unweighted mean over seeds, tune thresholds fixed, degenerate replicates discarded and counted.
  4. Tables (csv full precision, md 3 decimals), costs, figure data.

Usage (cluster, from the folder holding the scripts, stage2/ and the result folders):
  python stage4_report.py --stage2 stage2 --out report
  python stage4_report.py --stage2 stage2 --out report --sources my_sources.json --scenarios highway_2 --seeds 0 1
"""
import argparse
import contextlib
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
import types

import numpy as np
import pandas as pd

import s3lib as L

VERSION = "1.1.3"
APPROVED = {"s3lib.py": "48e93f4c95294aa8", "stage3_trees.py": "321b2389620e90e2",
            "stage3_fl.py": "494685e5df049da8", "stage3_multiclass.py": "5c65b8d0fc7fc30a"}
EK = ["eval_set", "file", "sender_id", "messageID"]
HOLDOUTS = ["in_area", "new_area"]

# the cluster's result folders (protocol section 1); role "main" feeds the tables, "sensitivity" the budget tables
DEFAULT_SOURCES = [
    {"folder": "results_v111", "family": "trees", "exps": ["hparams", "X7", "X3", "X2", "X5", "X6", "X9"], "role": "main"},
    {"folder": "results_v111", "family": "fl", "exps": ["X10", "B5"], "role": "main"},
    {"folder": "results_v111", "family": "fl", "exps": ["X8", "X12"], "role": "sensitivity", "budget": 50},
    {"folder": "results_x8_lstm150", "family": "fl", "exps": ["X8"], "kinds": ["lstm10"], "role": "main", "budget": 150,
     "overrides": {"stage3_fl.ROUNDS": 150}},
    {"folder": "results_fl150", "family": "fl", "exps": ["X8"], "kinds": ["mlp"], "role": "main", "budget": 150,
     "overrides": {"stage3_fl.ROUNDS": 150}},
    {"folder": "results_fl150", "family": "fl", "exps": ["X12"], "role": "main", "budget": 150,
     "overrides": {"stage3_fl.ROUNDS": 150}},
    {"folder": "results_mc", "family": "mc", "exps": ["hparams_mc", "mc", "filecheck"], "role": "main"},
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class ReportError(RuntimeError):
    """A failed check: the report stops."""


class Checks:
    """Every check with its outcome, written to checks.txt; fail() records and raises at the end of a step."""

    def __init__(self):
        self.rows, self.failed = [], []

    def ok(self, name, detail=""):
        self.rows.append(("PASS", name, detail))

    def fail(self, name, detail=""):
        self.rows.append(("FAIL", name, detail))
        self.failed.append(f"{name}: {detail}")

    def note(self, name, detail=""):
        self.rows.append(("NOTE", name, detail))

    def stop_if_failed(self, step):
        if self.failed:
            raise ReportError(f"{step}: {len(self.failed)} check(s) failed:\n  " + "\n  ".join(self.failed[:20]))

    def write(self, path):
        with open(path, "w") as fh:
            for st, n, d in self.rows:
                fh.write(f"{st}  {n}" + (f"  |  {d}" if d else "") + "\n")


def sha256_file(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() if n is None else h.hexdigest()[:n]


def key_frame(df):
    """Canonical key columns (the Stage 3 convention: integers as int64, anything else as str)."""
    import stage3_trees as T
    return pd.DataFrame({c: T._key_col(df[c]) for c in EK})


# ------------------------------------------------------------------------------------------
# 1. Provenance: replay of the Stage 3 runners
# ------------------------------------------------------------------------------------------
class ReplayForbidden(RuntimeError):
    pass


def _modules():
    import stage3_fl as F
    import stage3_multiclass as M
    import stage3_trees as T
    return {"s3lib": L, "stage3_trees": T, "stage3_fl": F, "stage3_multiclass": M}


@contextlib.contextmanager
def module_overrides(overrides):
    """Applies {"module.NAME": value} or {"module.DICT.key": value}; restores everything afterwards."""
    mods, saved = _modules(), []
    try:
        for k, v in (overrides or {}).items():
            parts = k.split(".")
            obj = mods[parts[0]]
            if len(parts) == 3:
                old = getattr(obj, parts[1])
                saved.append((obj, parts[1], old))
                d = dict(old)
                d[parts[2]] = v
                setattr(obj, parts[1], d)
            elif len(parts) == 2:
                saved.append((obj, parts[1], getattr(obj, parts[1])))
                setattr(obj, parts[1], v)
            else:
                raise ValueError(f"override {k}: expected module.NAME or module.DICT.key")
        yield
    finally:
        for obj, name, old in reversed(saved):
            setattr(obj, name, old)


@contextlib.contextmanager
def replay_mode(folder, record):
    """Completion checks record (exp, scenario, config id, fingerprint) and report done; any training, simulation
    or result writing raises. The runners therefore compute every fingerprint exactly as in a real run."""
    import xgboost
    import stage3_fl as F
    mods = _modules()
    saved = []

    def setattr_saved(obj, name, val):
        saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)

    def fake_done(out, exp, sc, cid, fp=None, verbose=True):
        if os.path.abspath(out) != os.path.abspath(folder):
            raise ReplayForbidden(f"replay of {folder} asked about {out}")
        record.append({"exp": exp, "scenario": sc, "cid": cid, "fp_hash": None if fp is None else fp[1],
                       "fingerprint": None if fp is None else fp[0]})
        return True

    def forbidden(what):
        def f(*a, **k):
            raise ReplayForbidden(f"replay would {what}: a needed input (hyperparameters or a source result) is "
                                  f"missing or stale in {folder}")
        return f

    try:
        setattr_saved(L, "done", fake_done)
        setattr_saved(L, "save_result", forbidden("write a result"))
        setattr_saved(xgboost, "train", forbidden("train an XGBoost model"))
        setattr_saved(F, "run_flower", forbidden("run a Flower simulation"))
        setattr_saved(F, "train_centralized", forbidden("train a centralized neural model"))
        try:
            import flwr.simulation as fs
            setattr_saved(fs, "run_simulation", forbidden("run a Flower simulation"))
        except Exception:
            pass
        yield mods
    finally:
        for obj, name, old in reversed(saved):
            setattr(obj, name, old)


def replay_source(src, args):
    """Expected configurations of one result source. Returns a list of dicts (exp, scenario, cid, fp_hash, ...)."""
    mods = _modules()
    T, F, M = mods["stage3_trees"], mods["stage3_fl"], mods["stage3_multiclass"]
    folder, fam = src["folder"], src["family"]
    rec = []
    tmp = tempfile.mkdtemp(prefix="s4replay_")
    ns = dict(stage2=args.stage2, out=folder, n_boot=args.run_n_boot, threads=1, device=args.run_device, force=False,
              seeds=args.seeds, max_trees=args.run_max_trees, tmp=tmp)
    with module_overrides(src.get("overrides")), replay_mode(folder, rec):
        if fam == "trees":
            ctx = T.Ctx(argparse.Namespace(**ns, radii=args.tree_radii))
            for e in src["exps"]:
                for sc in args.scenarios:
                    T.EXPS[e](ctx, sc)
        elif fam == "fl":
            ctx = F.Ctx(argparse.Namespace(**ns, radii=[300]))
            for e in src["exps"]:
                for sc in args.scenarios:
                    if e == "X8" and src.get("kinds"):
                        F.exp_x8(ctx, sc, kinds=tuple(src["kinds"]))
                    else:
                        F.EXPS[e](ctx, sc)
        elif fam == "mc":
            ctx = M.Ctx(argparse.Namespace(**ns, radii=[300], schemes=list(M.SCHEMES), methods=["B2", "B4"]))
            for e in src["exps"]:
                for sc in args.scenarios:
                    M.EXPS[e](ctx, sc)
        else:
            raise ValueError(f"unknown family {fam}")
    seen, out = set(), []
    for r in rec:          # the same configuration can be checked twice (e.g. a source result checked by X3)
        k = (r["exp"], r["scenario"], r["cid"])
        if k in seen:
            continue
        seen.add(k)
        out.append(dict(r, folder=folder, family=fam, role=src["role"], budget=src.get("budget"),
                        kinds=src.get("kinds")))
    return out


def check_code(checks, approved=APPROVED):
    here = os.path.dirname(os.path.abspath(__file__))
    for f, want in approved.items():
        got = sha256_file(os.path.join(here, f), len(want))
        (checks.ok if got == want else checks.fail)(f"approved code {f}", f"sha256 {got} (approved {want})")


def check_results(checks, expected, sources):
    """Every expected configuration has exactly its fingerprint; nothing unexpected or duplicated in a main role."""
    found = {}
    for e in expected:
        p = L.result_path(e["folder"], e["exp"], e["scenario"], e["cid"])
        if not os.path.exists(p):
            checks.fail("result present", f"{p} missing")
            continue
        r = json.load(open(p))
        if r.get("fingerprint_hash") != e["fp_hash"]:
            checks.fail("result fingerprint", f"{p}: recorded {str(r.get('fingerprint_hash'))[:12]} != replayed "
                                              f"{str(e['fp_hash'])[:12]} (code, stage-2 content, scope or configuration differ)")
            continue
        e["path"], e["result"] = p, r
        found[(e["folder"], e["exp"], e["scenario"], e["cid"])] = e
    checks.ok("results checked against the replay", f"{len(found)} of {len(expected)} match")
    # unexpected result files in the replayed experiment folders
    exp_dirs = {(e["folder"], e["exp"]) for e in expected}
    known = {(e["folder"], e["exp"], e["scenario"], e["cid"]) for e in expected}
    for folder, exp in sorted(exp_dirs):
        for sc in os.listdir(os.path.join(folder, exp)) if os.path.isdir(os.path.join(folder, exp)) else []:
            d = os.path.join(folder, exp, sc)
            for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if fn.endswith(".json") and (folder, exp, sc, fn[:-5]) not in known and sc in set(e["scenario"] for e in expected):
                    checks.fail("no unexpected results", f"{os.path.join(d, fn)} is not a replayed configuration")
    # a configuration (experiment, scenario, cid) may feed the main tables from one source only
    seen = {}
    for e in expected:
        if e["role"] != "main":
            continue
        k = (e["exp"], e["scenario"], e["cid"])
        if k in seen and seen[k] != e["folder"]:
            checks.fail("one main source per configuration", f"{k} in {seen[k]} and {e['folder']}")
        seen[k] = e["folder"]
    return found


# ------------------------------------------------------------------------------------------
# Predictions: authoritative fields, hashes, keys and labels against stage 2
# ------------------------------------------------------------------------------------------
def score_fields(entry):
    """The authoritative detection score and any other required columns of a result's predictions (protocol 2)."""
    if entry["family"] == "mc" and entry["exp"] == "X13" and entry["result"].get("test") != "file_identity":
        k = len(entry["result"].get("classes") or entry["fingerprint"]["config"]["classes"]["classes"])
        return "attack_logodds", ["attack_logodds", "y_true", "y_pred"] + [f"logodds_c{i}" for i in range(k)]
    if entry["family"] == "mc":
        return None, ["y_true", "y_pred"]
    return "score", ["score"]


def prediction_paths(entry):
    r = entry["result"]
    arts = [a for a in r.get("artifacts", []) if a.endswith(".parquet")]
    if r.get("predictions") and r["predictions"] not in arts:
        arts.append(r["predictions"])
    return [os.path.join(entry["folder"], a) for a in arts]


class Stage2Ref:
    """Stage-2 reference per scenario: every eval-set message of the global table with its label, vehicle key, attack
    type, selection flags, sampling flags keep_s<seed> and receptions; the expected key sets of each selection; the
    B1 routing; the training vehicles of each training selection."""

    def __init__(self, stage2, seeds):
        self.stage2, self.seeds, self.cache, self.S, self.small = stage2, list(seeds), {}, {}, {}

    def stage(self, sc):
        if sc not in self.S:
            self.S[sc] = L.Stage2(self.stage2, sc)
        return self.S[sc]

    def table(self, sc):
        if sc not in self.cache:
            keeps = ", ".join(f"t.keep_s{s}" for s in self.seeds)
            g = self.stage(sc).query("global", L.EVAL_SETS, "t.eval_set, t.file, t.sender_id, t.messageID, t.attacker, "
                                     f"t.vehicle_key, t.attack_type, t.sel_matched, t.sel_single, t.rx100_n, {keeps}")
            k = key_frame(g)
            k["g_attacker"] = g.attacker.to_numpy().astype(np.int8)
            k["g_vehicle"] = g.vehicle_key.astype(str).to_numpy()
            k["g_type"] = g.attack_type.astype(str).to_numpy()
            k["g_sel_matched"] = g.sel_matched.to_numpy().astype(bool)
            k["g_sel_single"] = g.sel_single.to_numpy().astype(bool)
            k["g_rx"] = g.rx100_n.to_numpy().astype(np.int64)
            for s_ in self.seeds:
                k[f"g_keep_s{s_}"] = g[f"keep_s{s_}"].to_numpy().astype(bool)
            if k.duplicated(EK).any():
                raise ReportError(f"{sc}: duplicated keys in the stage-2 global table")
            self.cache = {sc: k}          # one scenario at a time keeps memory bounded
        return self.cache[sc]

    def expected(self, sc, where):
        import stage3_trees as T
        return T.expected_keys(self.stage(sc), where)

    def routing(self, sc, R, seed):
        k = ("routing", sc, R, seed)
        if k not in self.small:
            S = self.stage(sc)
            r = S.con.execute(f"SELECT eval_set, file, sender_id, messageID, b1_model_rsu, b1_fallback, keep FROM "
                              f"read_parquet('{os.path.join(S.d, f'routing_R{R}', '*.parquet')}') WHERE seed = {int(seed)}").df()
            kf = key_frame(r)
            kf["rt_model"] = r.b1_model_rsu.astype(str).to_numpy()
            kf["rt_fallback"] = r.b1_fallback.to_numpy().astype(bool)
            kf["rt_keep"] = r.keep.to_numpy().astype(bool)
            self.small[k] = kf
        return self.small[k]

    def train_vehicles(self, sc, kind, R, seed, where):
        """The vehicles of a training population, selected exactly as the Stage 3 runner selected it."""
        k = ("tv", sc, kind, R, seed, where)
        if k not in self.small:
            S = self.stage(sc)
            if kind == "rsu":                # stage3_trees.rsu_train
                v = S.query(f"rsu_R{R}", ["fit"], "DISTINCT t.vehicle_key", f"t.train_s{seed} AND ({where})")
            elif kind == "rsu_split":        # stage3_fl.load_rsu: Train split rows with train_s<seed>
                v = S.con.execute(f"SELECT DISTINCT v.vehicle_key FROM read_parquet('{os.path.join(S.d, f'rsu_R{R}', 'Train.parquet')}') v "
                                  f"WHERE v.train_s{seed}").df()
            elif kind == "global":           # stage3_trees.glob_train
                v = S.query("global", ["fit"], "DISTINCT t.vehicle_key", where)
            else:
                raise ValueError(kind)
            self.small[k] = set(v.vehicle_key.astype(str))
        return self.small[k]


def eval_scenario(entry):
    """The scenario whose messages a result scores: the target of a cross-scenario transfer, else its own."""
    r = entry["result"]
    return r["target"] if entry["exp"] == "X9" and r.get("test") == "cross" else entry["scenario"]


def population_rule(entry):
    """(scenario, selection) of the exact population a result's predictions must hold, as its runner checked it."""
    r, exp, fam = entry["result"], entry["exp"], entry["family"]
    cfg = (entry.get("fingerprint") or {}).get("config") or {}
    if exp == "X9" and r.get("test") == "cross":
        return r["target"], "t.sel_matched AND t.eval_set IN ('in_area', 'new_area')"
    if exp == "X9" and r.get("test") == "loao":
        return entry["scenario"], f"t.sel_matched AND t.attack_type IN ('normal', '{r['attack']}')"
    if fam == "mc" and r.get("test") == "file_identity":
        return entry["scenario"], "t.sel_matched AND t.attacker = 0"
    if "where_eval" in cfg:                                     # RSU suite
        we = cfg["where_eval"]
        return entry["scenario"], "t.sel_matched" if we == "true" else f"t.sel_matched AND ({we})"
    if "eval_where" in cfg:                                     # global-view runs
        return entry["scenario"], cfg["eval_where"]
    if exp in ("X6", "X8", "X10", "X12", "B5") or fam == "mc":
        return entry["scenario"], "t.sel_matched"
    raise KeyError(f"no population rule for {exp} {entry['cid']}")


def is_b1(entry):
    cfg = (entry.get("fingerprint") or {}).get("config") or {}
    return cfg.get("method") == "B1" and "where_train" in cfg


def _differ(a, b):
    return int(np.sum(np.asarray(a) != np.asarray(b)))


def check_predictions(checks, entry, ref):
    """Every predictions file: hash; required finite score columns; EXACTLY the expected population (no missing, no
    extra rows); labels, vehicle keys, attack types, sampling flags, receptions and policy flags equal to stage 2;
    B1 routes equal to the stage-2 routing; class labels equal to the scheme's mapping (multi-class)."""
    import stage3_multiclass as M
    import stage3_trees as T
    main_score, required = score_fields(entry)
    entry["pred_files"] = {}
    r = entry["result"]
    if not prediction_paths(entry):                 # no saved predictions (hyperparameters, X3 permutation)
        return
    try:
        sc_e, where = population_rule(entry)
    except KeyError as ex:
        checks.fail("population rule", str(ex))
        return
    exp_keys = ref.expected(sc_e, where)
    seed = r.get("seed")
    main_path = os.path.join(entry["folder"], r["predictions"]) if r.get("predictions") else None
    for p in prediction_paths(entry):
        if not os.path.exists(p):
            checks.fail("predictions present", f"{p} missing")
            continue
        df = pd.read_parquet(p)
        entry["pred_files"][p] = sha256_file(p)
        what = os.path.relpath(p, entry["folder"])
        is_main = p == main_path
        miss = [c for c in required if c not in df.columns] if is_main else []
        if miss:
            checks.fail("required score columns", f"{what}: missing {miss}")
            continue
        for c in [c for c in required if c in df.columns and c.startswith(("score", "attack_logodds", "logodds_c"))]:
            if not np.isfinite(df[c].to_numpy(dtype=np.float64)).all():
                checks.fail("finite scores", f"{what}: {c} has non-finite values")
        got = T._sorted_keys(df)
        if got.duplicated().any():
            checks.fail("unique keys", f"{what}: {int(got.duplicated().sum())} duplicated keys")
            continue
        if not (len(got) == len(exp_keys) and all(np.array_equal(got[c].to_numpy(), exp_keys[c].to_numpy()) for c in EK)):
            mm = exp_keys.merge(got, on=EK, how="outer", indicator=True)
            checks.fail("population", f"{what}: {int((mm._merge == 'left_only').sum())} expected rows missing, "
                                      f"{int((mm._merge == 'right_only').sum())} extra rows ({sc_e}: {where})")
            continue
        k = key_frame(df)
        m = k.merge(ref.table(sc_e), on=EK, how="left")
        bad = {"labels": _differ(df.attacker.to_numpy().astype(np.int8), m.g_attacker),
               "vehicle keys": _differ(df.vehicle_key.astype(str).to_numpy(), m.g_vehicle),
               "attack types": _differ(df.attack_type.astype(str).to_numpy(), m.g_type),
               "keep flags": _differ(df.keep.to_numpy().astype(bool), m[f"g_keep_s{seed}"])}
        if "n_receptions" in df.columns:
            bad["receptions"] = _differ(df.n_receptions.to_numpy().astype(np.int64), m.g_rx)
        for pol in ("matched", "single"):
            if f"pol_{pol}" in df.columns:
                bad[f"pol_{pol} flags"] = _differ(df[f"pol_{pol}"].to_numpy().astype(bool), m[f"g_sel_{pol}"])
        if is_main and is_b1(entry):
            rt = k.merge(ref.routing(sc_e, r["R"], seed), on=EK, how="left")
            bad["B1 routes"] = _differ(df.route_model.astype(str).to_numpy(), rt.rt_model) + \
                _differ(df.route_fallback.to_numpy().astype(bool), rt.rt_fallback)
        if is_main and entry["family"] == "mc" and r.get("test") != "file_identity":
            bad["class labels"] = _differ(df.y_true.to_numpy().astype(np.int64), M.labels(df, r["scheme"]))
        if is_main and entry["family"] == "mc" and r.get("test") == "file_identity":
            idx = {f: i for i, f in enumerate(r["train_files"])}
            bad["file labels"] = _differ(df.y_true.to_numpy().astype(np.int64), [idx.get(f, -1) for f in df.file.astype(str)])
        bad = {k_: v for k_, v in bad.items() if v}
        if bad:
            checks.fail("predictions match stage 2", f"{what}: " + ", ".join(f"{v} {k_} differ" for k_, v in bad.items()))


def load_pred(entry, path=None):
    """The result's main predictions with keys canonicalised and the authoritative detection score as 'det'."""
    p = path or os.path.join(entry["folder"], entry["result"]["predictions"])
    df = pd.read_parquet(p)
    k = key_frame(df)
    for c in EK:
        df[c] = k[c].to_numpy()
    main, _ = score_fields(entry)
    if main is not None:
        df.attrs["det_stored_float32"] = bool(df[main].dtype == np.float32)    # stored dtype of the score
        df["det"] = df[main].to_numpy(dtype=np.float64)
    df["keep"] = df["keep"].astype(bool)
    df["vehicle_key"] = df["vehicle_key"].astype(str)
    return df


# ------------------------------------------------------------------------------------------
# 2. Recomputation from the saved predictions, reconciled with the result JSON
# ------------------------------------------------------------------------------------------
POINT = ("auc", "ap", "tpr_at_fpr1")
AUC_KEY = "auc beyond the float32 tie bound"
CNT_KEY = "(messages) beyond those within float32 rounding of the threshold"


def _count(rate, n):
    """A recorded rate back to its message count (rates are counts / n)."""
    return int(round(float(rate) * int(n)))


def reconcile_mc(entry, pred, recon):
    """Classification metrics from y_true / y_pred, class AUC from logodds_c<k>, against the recorded values."""
    import stage3_multiclass as M
    r = entry["result"]
    classes = r["classes"]
    K = len(classes)
    out = {}
    for e, m in r["metrics"]["sets"].items():
        d = pred[(pred.eval_set == e) & pred.keep]
        y, yh = d.y_true.to_numpy().astype(int), d.y_pred.to_numpy().astype(int)
        C = M.confusion(y, yh, K)
        prec, rec, f1, macro, weighted = M.f1_from_confusion(C)
        lo = d[[f"logodds_c{k}" for k in range(K)]].to_numpy(dtype=np.float64)
        mauc, per = M.ovr_auc(y, lo, K)
        acc = float(np.trace(C) / C.sum()) if C.sum() else float("nan")
        out[e] = {"accuracy": acc, "macro_f1": macro, "weighted_f1": weighted, "macro_ovr_auc": mauc,
                  "per_class": {classes[k]: {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
                                             "ovr_auc": per.get(k)} for k in range(K)},
                  "confusion": C.astype(int).tolist(), "support": {classes[k]: int(C[k].sum()) for k in range(K)}}
        allr = pred[(pred.eval_set == e) & (pred.attacker == 1)]
        out[e]["per_attack"] = {a: {"n": int(len(g)), "own_class_rate": float(np.mean(g.y_pred.to_numpy() == g.y_true.to_numpy())),
                                    "any_attack_rate": float(np.mean(g.y_pred.to_numpy() > 0))}
                                for a, g in allr.groupby("attack_type")}
        rec_pa = m.get("per_attack_all_rows", {})
        if set(rec_pa) != set(out[e]["per_attack"]):
            recon[("mc", "per_attack types")] = recon.get(("mc", "per_attack types"), 0) + 1
        for a, v in out[e]["per_attack"].items():
            rv = rec_pa.get(a)
            if rv:
                _rec(recon, ("mc", "per_attack n"), abs(rv["n"] - v["n"]))
                _rec(recon, ("mc", "per_attack own-class count"), abs(rv["own_class_rate"] - v["own_class_rate"]) * v["n"])
                _rec(recon, ("mc", "per_attack any-attack count"), abs(rv["any_attack_rate"] - v["any_attack_rate"]) * v["n"])
        for k in ("accuracy", "macro_f1", "weighted_f1", "macro_ovr_auc"):
            a, b = m.get(k), out[e][k]
            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
                recon[("mc", k)] = max(recon.get(("mc", k), 0.0), abs(a - b))
        if m["confusion"]["counts"] != out[e]["confusion"]:
            recon[("mc", "confusion_cells")] = recon.get(("mc", "confusion_cells"), 0) + 1
    return out


def filecheck_metrics(pred, e, train_files):
    """File-identity metrics from the saved predictions: true file = the row's file, predicted file = the training
    vocabulary entry y_pred names (protocol 4)."""
    d = pred[(pred.eval_set == e) & pred.keep]
    truef = d.file.astype(str).to_numpy()
    predf = np.asarray(train_files, dtype=object)[d.y_pred.to_numpy().astype(int)].astype(str)
    files = sorted(set(truef))
    rec = {f: float(np.mean(predf[truef == f] == f)) for f in files}
    seen = [f for f in files if f in set(train_files)]
    V = len(train_files)
    return {"n": int(len(d)), "accuracy": float(np.mean(truef == predf)) if len(d) else float("nan"),
            "balanced_accuracy": float(np.mean(list(rec.values()))) if rec else float("nan"),
            "balanced_accuracy_seen_files": float(np.mean([rec[f] for f in seen])) if seen else float("nan"),
            "chance_uniform_seen_files": 1.0 / V, "chance_uniform_all_files": len(seen) / len(files) / V if files else float("nan"),
            "recall_per_file": rec, "predicted_share": {f: float(np.mean(predf == f)) for f in train_files},
            "true_share": {f: float(np.mean(truef == f)) for f in files}}


def reconcile_filecheck(entry, pred, recon):
    r = entry["result"]
    out = {}
    for e, m in r["sets"].items():
        out[e] = fm = filecheck_metrics(pred, e, r["train_files"])
        for k in ("accuracy", "balanced_accuracy", "balanced_accuracy_seen_files"):
            recon[("filecheck", k)] = max(recon.get(("filecheck", k), 0.0), abs(fm[k] - m[k]))
    return out


# ------------------------------------------------------------------------------------------
# 3. Paired vehicle bootstrap (protocol section 3)
# ------------------------------------------------------------------------------------------
PAIR_METRICS = ("auc", "tpr_at_fpr1", "recall", "fpr")


class SeedArm:
    """One method's scores on one seed's population, with everything the replicates need precomputed."""

    def __init__(self, y, s, thr):
        self.ra = L.RankAUC(y, s)
        self.rt = L.RankTPR(y, s, 0.01)
        self.flag = (s > thr).astype(np.float64)

    def metrics(self, w, yb):
        wp, wn = (w * yb).sum(), (w * (1 - yb)).sum()
        return {"auc": self.ra.auc(w), "tpr_at_fpr1": self.rt.tpr(w),
                "recall": (w * yb * self.flag).sum() / wp if wp else np.nan,
                "fpr": (w * (1 - yb) * self.flag).sum() / wn if wn else np.nan}


def vehicle_universe(seed_frames):
    """One universe per scenario and evaluation set: the union of the vehicles of every seed's population."""
    allv = np.unique(np.concatenate([np.asarray(f["veh"], dtype=object).astype(str) for f in seed_frames]))
    index = {v: i for i, v in enumerate(allv)}
    return allv, [np.fromiter((index[v] for v in np.asarray(f["veh"]).astype(str)), dtype=np.int64, count=len(f["veh"]))
                  for f in seed_frames]


def paired_bootstrap(seed_frames, n_boot, rng_seed, arms=("a", "b")):
    """seed_frames: one dict per seed with y, veh, rw (row weights) and, per arm, scores s_<arm> and threshold t_<arm>.
    Returns point differences (arm a - arm b, or arm a's level if only one arm) per seed and averaged over seeds,
    pooled and per-seed 95% intervals from shared vehicle multiplicities, and the discarded-replicate count."""
    allv, codes = vehicle_universe(seed_frames)
    V = len(allv)
    prep = []
    for f, c in zip(seed_frames, codes):
        y = np.asarray(f["y"], dtype=np.int8)
        yb = y.astype(np.float64)
        rw = np.ones(len(y)) if f.get("rw") is None else np.asarray(f["rw"], dtype=np.float64)
        prep.append({"y": y, "yb": yb, "rw": rw, "codes": c,
                     "arms": {a: SeedArm(y, np.asarray(f["s_" + a], dtype=np.float64), f["t_" + a]) for a in arms}})

    def evaluate(mult):
        per_seed = []
        for p in prep:
            w = p["rw"] if mult is None else mult[p["codes"]] * p["rw"]
            if (w * p["yb"]).sum() <= 0 or (w * (1 - p["yb"])).sum() <= 0:
                return None                       # degenerate: a seed without positives or negatives
            m = {a: p["arms"][a].metrics(w, p["yb"]) for a in arms}
            per_seed.append({k: (m[arms[0]][k] - m[arms[1]][k]) if len(arms) == 2 else m[arms[0]][k] for k in PAIR_METRICS})
        return per_seed

    point = evaluate(None)
    if point is None:
        raise ReportError("paired comparison: a seed's population has no positives or no negatives")
    rng = np.random.default_rng(rng_seed)
    reps, discarded = [], 0
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, V, V), minlength=V).astype(np.float64)
        r = evaluate(mult)
        if r is None:
            discarded += 1
        else:
            reps.append(r)
    out = {"n_seeds": len(prep), "n_vehicles": int(V), "n_boot": n_boot, "discarded": discarded,
           "stable": discarded <= 0.05 * n_boot}
    for k in PAIR_METRICS:
        ps = np.array([s[k] for s in point], dtype=np.float64)
        pooled = float(np.nanmean(ps))
        rp = np.array([[s[k] for s in r] for r in reps], dtype=np.float64) if reps else np.zeros((0, len(ps)))
        pooled_reps = rp.mean(axis=1) if len(rp) else np.array([])
        sign = np.sign(pooled)
        out[k] = {"diff": pooled, "per_seed": ps.tolist(), "ci95": L.ci(pooled_reps),
                  "per_seed_ci95": [L.ci(rp[:, i]) for i in range(len(ps))] if len(rp) else [],
                  "seed_sd": float(np.std(ps, ddof=1)) if len(ps) > 1 else 0.0,
                  "seed_min": float(np.min(ps)), "seed_max": float(np.max(ps)),
                  "seeds_same_sign": int(np.sum(np.sign(ps) == sign)) if sign != 0 else 0}
        lo, hi = out[k]["ci95"]
        out[k]["clear"] = bool(len(arms) == 2 and out["stable"] and np.isfinite(lo) and (lo > 0 or hi < 0)
                               and out[k]["seeds_same_sign"] == len(ps))
    return out


# ------------------------------------------------------------------------------------------
# Metric blocks of each result, recomputation into one long table
# ------------------------------------------------------------------------------------------
def _ident(p):
    return p


def _policy_selector(pol):
    def sel(p):
        q = p[p[f"pol_{pol}"].astype(bool)].copy()
        if pol == "single":            # single-file normals: every normal kept, attacks as sampled (stage3_trees)
            q["keep"] = q["keep"] | (q.attacker == 0)
        return q
    return sel


def _blk(block, recorded, sel=_ident, thr=None, kind="standard", path=None, subsets=None):
    return {"block": block, "recorded": recorded, "sel": sel, "thr": thr, "kind": kind, "path": path, "subsets": subsets or {}}


def subset_spec(entry):
    """The supplementary subsets the result's runner evaluated beside the main sets (stage3_trees / stage3_fl)."""
    cfg = (entry.get("fingerprint") or {}).get("config") or {}
    r = entry["result"]
    if "where_train" in cfg:                                    # RSU suite: unseen vehicles; B1 also non-fallback
        return {"unseen": ("rsu", r["R"], r["seed"], cfg["where_train"]), "nonfallback": cfg.get("method") == "B1"}
    if "train_where" in cfg and not cfg.get("eval_policies"):   # global view
        return {"unseen": ("global", r["R"], r["seed"], cfg["train_where"])}
    if entry["exp"] in ("X8", "X10"):                           # neural RSU runs: the training views' vehicles
        return {"unseen": ("rsu_split", r["R"], r["seed"], None)}
    return {}


def binary_blocks(entry):
    """Every recorded binary evaluation of a result, with how to rebuild it from the saved predictions."""
    r, exp = entry["result"], entry["exp"]
    if entry["family"] == "mc":
        if r.get("test") == "file_identity" or "metrics" not in r:
            return []
        return [_blk("detection", r["metrics"]["binary_from_multiclass"])]
    if exp == "X3" and r.get("test") == "permutation":
        return []
    if exp == "X3" and r.get("test") == "normals_policy":
        return [_blk(f"test_{pol}", m, _policy_selector(pol)) for pol, m in r["metrics_by_test_policy"].items()]
    if exp == "X6":
        out = [_blk("ensemble", r["ensemble_B4"])] if "ensemble_B4" in r else []
        if "local_routed_B1" in r:
            out.append(_blk("local_routed", r["local_routed_B1"], path=r["local_routed_B1"]["predictions"],
                            subsets={"nonfallback": True}))
        if "local_every_message_B1" in r:
            out.append(_blk("local_every_client", r["local_every_message_B1"], path=r["local_every_message_B1"]["predictions"],
                            kind="every_client"))
        return out
    if exp == "X9" and r.get("test") == "loao":
        return [_blk("loao", {"sets": r["sets"], "thresholds_from_tune": r["thresholds_from_tune_without_attack"]},
                     thr=r["thresholds_from_tune_without_attack"], kind="loao")]
    if exp == "X9" and r.get("test") == "cross":
        return [_blk("cross", r["metrics"], thr=r["metrics"]["thresholds_from_tune"])]
    if "metrics" in r:
        return [_blk("main", r["metrics"], subsets=subset_spec(entry))]
    return []


def tie_bound(y, s, w=None):
    """Largest change of the AUC that ties among the given scores can hide: 0.5 x (weight of tied (attack, normal)
    pairs) / (attack weight x normal weight). Rounding to float32 is monotone, so it never reverses the order of two
    scores; it can only make them equal. An AUC computed before the scores were stored as float32 therefore differs
    from the AUC of the stored scores by at most this bound."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    if not len(y):
        return 0.0
    _, inv = np.unique(s, return_inverse=True)
    pos = np.bincount(inv, weights=w * y)
    neg = np.bincount(inv, weights=w * ~y)
    P, N = pos.sum(), neg.sum()
    return float(0.5 * (pos * neg).sum() / (P * N)) if P > 0 and N > 0 else 0.0


def near_threshold(s, thr):
    """Messages whose decision (score > thr) float32 storage can change: a stored score within one float32 spacing
    of the threshold. Rounding moves a score by at most half a spacing and never past a stored neighbour, so a stored
    score farther from the threshold is on the same side as the score the runner thresholded."""
    s = np.asarray(s, dtype=np.float64)
    if not len(s) or thr is None or not np.isfinite(thr):
        return 0
    sp = np.maximum(np.spacing(np.float32(abs(thr))).astype(np.float64), np.spacing(np.abs(s).astype(np.float32)).astype(np.float64))
    return int((np.abs(s - thr) <= sp).sum())


def _bound_per_type(d, out, thr, f32):
    """Float32 bounds of the all-row per-attack outputs: the AUC tie bound (each attack type against every normal of
    the set) and the messages near each threshold."""
    y, sc, ty = d.attacker.to_numpy(), d.score.to_numpy(), d.attack_type.to_numpy()
    for t, v in out.items():
        if not isinstance(v, dict):
            continue
        if t == "normal":
            v["thr_bound"] = near_threshold(sc[y == 0], thr["fpr1"]) if f32 else 0
            continue
        m = (y == 0) | ((ty == t) & (y == 1))
        v["auc_tie_bound"] = tie_bound(y[m], sc[m]) if f32 else 0.0
        a = (ty == t) & (y == 1)
        v["thr_bound"] = {"detection_rate": near_threshold(sc[a], thr["fpr1"]) if f32 else 0,
                          "detection_rate_fpr5": near_threshold(sc[a], thr["fpr5"]) if f32 else 0}


def recompute_block(pred, blk, ref, sc):
    f32 = bool(pred.attrs.get("det_stored_float32", True))   # stored as float32: rounding may tie scores or move one across a threshold
    p = blk["sel"](pred).assign(score=lambda d: d["det"])
    out = _recompute_block(p, blk, ref, sc)
    if blk["kind"] == "every_client":
        return out
    # the thresholds the recomputation applied: given (LOAO, transfer) or re-derived from the stored tune scores
    thr = blk["thr"] or out.get("thresholds_from_tune") or {"fpr1": None, "fpr5": None}
    for name, v in out["sets"].items():           # the float32 bounds of every recomputed AUC and threshold count
        base = name.split("@")[0]
        if base in L.EVAL_SETS:
            d = p[p.eval_set == base]
        elif base in out.get("_subsets", {}):
            e_, mask = out["_subsets"][base]
            d = p[mask & (p.eval_set == e_)]
        else:
            continue
        k = d if blk["kind"] == "loao" else d[d.keep]
        w = k["n_receptions"].to_numpy() if name.endswith("@weighted") else None
        v["auc_tie_bound"] = tie_bound(k.attacker.to_numpy(), k.score.to_numpy(), w) if f32 else 0.0
        yk, sk = k.attacker.to_numpy(), k.score.to_numpy()
        v["thr_bound"] = {"tp": near_threshold(sk[yk == 1], thr["fpr1"]) if f32 else 0,
                          "fp": near_threshold(sk[yk == 0], thr["fpr1"]) if f32 else 0}
        if "per_type_all_rows" in v:
            _bound_per_type(d, v["per_type_all_rows"], thr, f32)
    out.pop("_subsets", None)
    return out


def _recompute_block(p, blk, ref, sc):
    if blk["kind"] == "loao":          # every hold-out normal and every hold-out message of the attack; tune threshold given
        out = {"thresholds_from_tune": blk["thr"], "sets": {}}
        for e in HOLDOUTS:
            d = p[p.eval_set == e]
            out["sets"][e] = L.evaluate_set(d.attacker.to_numpy(), d.score.to_numpy(), d.vehicle_key.to_numpy(), blk["thr"], 0, 0)
            out["sets"][e]["per_type_all_rows"] = L.per_type(d.attacker.to_numpy(), d.score.to_numpy(),
                                                             d.attack_type.to_numpy(), blk["thr"])
        return out
    if blk["kind"] == "every_client":  # every client's model on every message: AUC spread per hold-out
        cols = [c for c in p.columns if c.startswith("score__")]
        out = {"sets": {}}
        for e in HOLDOUTS:
            d = p[(p.eval_set == e) & p.keep]
            a = [L.RankAUC(d.attacker.to_numpy(), d[c].to_numpy(dtype=np.float64)).auc() for c in cols]
            out["sets"][e] = {"auc_mean": float(np.nanmean(a)), "auc_min": float(np.nanmin(a)), "auc_max": float(np.nanmax(a)),
                              "clients": len(cols),
                              "auc_tie_bound": max([tie_bound(d.attacker.to_numpy(), d[c].to_numpy()) if d[c].dtype == np.float32 else 0.0
                                                    for c in cols] or [0.0])}
        return out
    subs = {}
    if blk["subsets"].get("nonfallback"):
        subs.update({f"{e}_nonfallback": (e, ~p.route_fallback.astype(bool)) for e in HOLDOUTS})
    if blk["subsets"].get("unseen"):
        tv = ref.train_vehicles(sc, *blk["subsets"]["unseen"])
        subs["in_area_unseen_vehicles"] = ("in_area", ~p.vehicle_key.isin(tv))
    weighted = any(k.endswith("@weighted") for k in blk["recorded"].get("sets", {}))
    out = L.evaluate_all(p, 0, 0, extra_subsets=subs, thr=blk["thr"], row_w_col="n_receptions" if weighted else None)
    out["_subsets"] = subs
    return out


def config_fields(entry):
    """Descriptive configuration of a result, used to select table rows and comparison arms."""
    r = entry["result"]
    f = {"exp": entry["exp"], "scenario": entry["scenario"], "eval_scenario": eval_scenario(entry), "seed": r.get("seed"), "R": r.get("R"),
         "folder": entry["folder"], "role": entry["role"], "budget": entry.get("budget"), "family": entry["family"],
         "cid": entry["cid"]}
    for k in ("method", "level", "train_level", "test_level", "setting", "variant", "test", "train_policy",
              "partition", "attack", "source", "target", "view", "model", "mu", "window", "scheme"):
        if k in r and not isinstance(r[k], (dict, list)):
            f[k] = r[k]
    f["fs"] = r.get("feature_set", r.get("fs"))
    if isinstance(r.get("features"), str):          # X12: the raw-field set's name
        f["fs"] = r["features"]
    if entry["exp"] == "X6":
        f["k"], f["n_clients"] = r.get("k_requested"), r.get("n_clients")
        f["rows_dropped"] = r.get("rows_in_small_clients_dropped")
    return f


def metric_row(cfg, block, e, m):
    at = m.get("at_threshold", {})
    return dict(cfg, block=block, eval_set=e, n=m.get("n"), n_attack=m.get("n_attack"), n_vehicles=m.get("n_vehicles"),
                prevalence=(m["n_attack"] / m["n"]) if m.get("n") else np.nan, auc=m.get("auc"), ap=m.get("ap"),
                tpr_at_fpr1=m.get("tpr_at_fpr1"), recall_thr=at.get("recall"), fpr_thr=at.get("fpr"),
                precision_thr=at.get("precision"), f1_thr=at.get("f1"), threshold=at.get("threshold"))


def _family(entry, blk):
    if entry["family"] != "trees":
        return entry["family"]
    ens = (entry["result"].get("method") in ("B3", "B4")) or blk["block"] == "ensemble"
    return "trees-ensemble" if ens else "trees-single"


def _rec(recon, key, v):
    if v is not None and np.isfinite(v):
        recon[key] = max(recon.get(key, 0.0), float(v))


def reconcile_sets(checks, entry, blk, new, recon):
    """Recorded vs recomputed: the same set names (supplementary subsets included), point metrics, threshold
    counts and the all-row per-attack outputs."""
    fam, rec_sets = _family(entry, blk), blk["recorded"].get("sets", {})
    if blk["kind"] == "every_client":
        rec_sets = {k: v for k, v in blk["recorded"].items() if k in HOLDOUTS}
    names_r, names_n = set(rec_sets), set(new["sets"])
    if names_r != names_n:
        checks.fail("recomputed sets", f"{entry['folder']}/{entry['exp']}/{entry['scenario']}/{entry['cid']} {blk['block']}: "
                                       f"recorded only {sorted(names_r - names_n)}, recomputed only {sorted(names_n - names_r)}")
    for es in names_r & names_n:
        mm, nn = rec_sets[es], new["sets"][es]
        if blk["kind"] == "every_client":
            for k in ("auc_mean", "auc_min", "auc_max"):
                _rec(recon, (fam + "-every-client", AUC_KEY), max(0.0, abs(mm[k] - nn[k]) - nn["auc_tie_bound"]))
            continue
        for k in POINT:
            a, b = mm.get(k), nn.get(k)
            if a is not None and b is not None:
                if k == "auc":
                    _rec(recon, (fam, AUC_KEY), max(0.0, abs(a - b) - nn.get("auc_tie_bound", 0.0)))
                else:
                    _rec(recon, (fam, k), abs(a - b))
        if "at_threshold" in mm and "at_threshold" in nn:
            for k in ("tp", "fp"):
                _rec(recon, (fam, f"threshold {k} {CNT_KEY}"),
                     max(0, abs(int(mm["at_threshold"][k]) - int(nn["at_threshold"][k])) - nn.get("thr_bound", {}).get(k, 0)))
        pr, pn = mm.get("per_type_all_rows"), nn.get("per_type_all_rows")
        if pr is not None:                # recorded per-attack outputs must be reproduced (X9 LOAO records none)
            pn = pn or {}
            if set(pr) != set(pn):
                checks.fail("per-attack outputs", f"{entry['cid']} {blk['block']} {es}: attack types differ "
                                                  f"({sorted(set(pr) ^ set(pn))})")
            for t in set(pr) & set(pn):
                _rec(recon, (fam, "per_type n"), abs(pr[t]["n"] - pn[t]["n"]))
                if t == "normal":                 # every normal of the set: false alarms at the tune threshold
                    if np.isfinite(pr[t].get("fpr", np.nan)) or np.isfinite(pn[t].get("fpr", np.nan)):
                        _rec(recon, (fam, f"per_type normal false alarms {CNT_KEY}"),
                             max(0, abs(_count(pr[t]["fpr"], pn[t]["n"]) - _count(pn[t]["fpr"], pn[t]["n"])) - pn[t].get("thr_bound", 0)))
                    continue
                if pr[t].get("auc") is not None and pn[t].get("auc") is not None:
                    _rec(recon, (fam, "per_type " + AUC_KEY), max(0.0, abs(pr[t]["auc"] - pn[t]["auc"]) - pn[t].get("auc_tie_bound", 0.0)))
                for k in ("detection_rate", "detection_rate_fpr5"):
                    _rec(recon, (fam, f"per_type detections {CNT_KEY}"),
                         max(0, abs(_count(pr[t][k], pn[t]["n"]) - _count(pn[t][k], pn[t]["n"])) - pn[t].get("thr_bound", {}).get(k, 0)))


def _collect_entries(entries, ref, checks, recon):
    """Predictions checks, recomputation and reconciliation of a list of results; returns the long-table rows."""
    rows, attack_rows, cls_rows, fc_rows, every_rows = [], [], [], [], []
    for e in entries:
        nf = len(checks.failed)
        check_predictions(checks, e, ref)
        if not e["result"].get("predictions") or len(checks.failed) > nf:     # nothing is recomputed from refused predictions
            continue
        pred = load_pred(e)
        cfg = config_fields(e)
        e["cfg"] = cfg
        for blk in binary_blocks(e):
            pb = pred if blk["path"] is None else load_pred(e, os.path.join(e["folder"], blk["path"]))
            new = recompute_block(pb, blk, ref, e["scenario"])
            e.setdefault("recomputed", {})[blk["block"]] = new
            reconcile_sets(checks, e, blk, new, recon)
            if blk["kind"] == "every_client":
                for es, v in new["sets"].items():
                    every_rows.append(dict(cfg, block=blk["block"], eval_set=es, **v))
                continue
            for es, mm in new["sets"].items():
                rows.append(metric_row(cfg, blk["block"], es, mm))
                for t, v in (mm.get("per_type_all_rows") or {}).items():
                    if t != "normal":
                        attack_rows.append(dict(cfg, block=blk["block"], eval_set=es, attack_type=t, n=v["n"], auc=v["auc"],
                                                detection_rate=v["detection_rate"]))
        if e["family"] == "mc" and e["result"].get("test") != "file_identity" and "metrics" in e["result"]:
            for es, c in reconcile_mc(e, pred, recon).items():
                cls_rows.append(dict(cfg, eval_set=es, accuracy=c["accuracy"], macro_f1=c["macro_f1"],
                                     weighted_f1=c["weighted_f1"], macro_ovr_auc=c["macro_ovr_auc"],
                                     per_class=json.dumps(c["per_class"]), confusion=json.dumps(c["confusion"]),
                                     support=json.dumps(c["support"]), per_attack=json.dumps(c["per_attack"])))
        if e["family"] == "mc" and e["result"].get("test") == "file_identity":
            for es, c in reconcile_filecheck(e, pred, recon).items():
                fc_rows.append(dict(cfg, eval_set=es, **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in c.items()},
                                    vocabulary=len(e["result"]["train_files"])))
    return rows, attack_rows, cls_rows, fc_rows, every_rows


_FOUND = {}


def _sort_key(e):
    return (eval_scenario(e), e["folder"], e["exp"], e["scenario"], e["cid"])


def _collect_job(keys, stage2, seeds):
    """Worker: the results named by keys (taken from the forked parent's _FOUND); returns rows, checks, the
    reconciliation maxima and what the later steps need of each result (configuration, thresholds, hashes)."""
    entries = [_FOUND[k] for k in keys]
    checks, recon = Checks(), {}
    out = _collect_entries(entries, Stage2Ref(stage2, seeds), checks, recon)
    slim = {k: {"cfg": e.get("cfg"), "pred_files": e.get("pred_files"),
                "recomputed": {b: {"thresholds_from_tune": v.get("thresholds_from_tune")} for b, v in e.get("recomputed", {}).items()}}
            for k, e in zip(keys, entries)}
    return out, checks.rows, checks.failed, recon, slim


def collect(found, ref, checks, recon, workers=1):
    """Predictions checks, recomputation and reconciliation of every result (in parallel by scenario chunks);
    returns the long tables in a fixed order."""
    keys = sorted(found, key=lambda k: _sort_key(found[k]))
    parts = []
    if workers <= 1:
        parts.append((_collect_entries([found[k] for k in keys], ref, checks, recon), None, None, None, None))
    else:
        import concurrent.futures as cf
        import multiprocessing as mp
        global _FOUND
        _FOUND = found
        chunks, cur = [], []
        for k in keys:                       # contiguous chunks of one evaluation scenario (one stage-2 table per chunk)
            if cur and (eval_scenario(found[k]) != eval_scenario(found[cur[-1]]) or len(cur) >= 40):
                chunks.append(cur)
                cur = []
            cur.append(k)
        if cur:
            chunks.append(cur)
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            futs = [ex.submit(_collect_job, c, ref.stage2, ref.seeds) for c in chunks]
            for i, f in enumerate(futs):
                parts.append(f.result())
                if (i + 1) % 10 == 0:
                    log(f"recomputed {sum(len(c) for c in chunks[:i + 1])} of {len(keys)} results")
        _FOUND = {}
    rows, attack_rows, cls_rows, fc_rows, every_rows = [], [], [], [], []
    for out, crows, cfailed, rec, slim in parts:
        r_, a_, c_, f_, v_ = out
        rows += r_
        attack_rows += a_
        cls_rows += c_
        fc_rows += f_
        every_rows += v_
        if crows is not None:
            checks.rows += crows
            checks.failed += cfailed
            for k, v in rec.items():
                recon[k] = max(recon.get(k, 0), v)
            for k, v in slim.items():
                found[k].update({kk: vv for kk, vv in v.items() if vv is not None})
    return pd.DataFrame(rows), pd.DataFrame(attack_rows), pd.DataFrame(cls_rows), pd.DataFrame(fc_rows), pd.DataFrame(every_rows)


# ------------------------------------------------------------------------------------------
# 4. Tables
# ------------------------------------------------------------------------------------------
METRICS = ["auc", "tpr_at_fpr1", "recall_thr", "fpr_thr", "ap", "prevalence"]
MD_METRICS = {"auc": "AUC", "tpr_at_fpr1": "TPR@1%FPR", "recall_thr": "recall@thr", "fpr_thr": "FPR@thr", "ap": "AP",
              "prevalence": "attack share"}

# (name, row filter, index columns): one table per manuscript table; mean / sd / min / max over seeds
TABLE_SPECS = [
    ("X7_new_area", {"exp": "X7", "block": "main", "eval_set": "new_area"}, ["R", "scenario", "method"]),
    ("X7_in_area", {"exp": "X7", "block": "main", "eval_set": "in_area"}, ["R", "scenario", "method"]),
    ("X8_new_area", {"exp": "X8", "role": "main", "block": "main", "eval_set": "new_area"}, ["scenario", "model", "method", "mu"]),
    ("X8_budget", {"exp": "X8", "block": "main", "eval_set": "new_area"}, ["scenario", "model", "method", "mu", "budget"]),
    ("X12_new_area", {"exp": "X12", "role": "main", "block": "main", "eval_set": "new_area"}, ["scenario", "fs", "method"]),
    ("X12_budget", {"exp": "X12", "block": "main", "eval_set": "new_area"}, ["scenario", "fs", "method", "budget"]),
    ("X13_detection", {"exp": "X13", "block": "detection", "eval_set": "new_area"}, ["scenario", "scheme", "method"]),
    ("X2_new_area", {"exp": "X2", "block": "main", "eval_set": "new_area"}, ["scenario", "variant"]),
    ("X2_new_area_reception_weighted", {"exp": "X2", "block": "main", "eval_set": "new_area@weighted"}, ["scenario", "variant"]),
    ("X3_feature_groups", {"exp": "X3", "test": "feature_groups", "block": "main", "eval_set": "new_area"},
     ["scenario", "method", "fs"]),
    ("X3_normals_policy", {"exp": "X3", "test": "normals_policy", "eval_set": "new_area"}, ["scenario", "block", "train_policy"]),
    ("X5_new_area", {"exp": "X5", "block": "main", "eval_set": "new_area"},
     ["scenario", "method", "setting", "train_level", "test_level"]),
    ("X6_new_area", {"exp": "X6", "block": "ensemble", "eval_set": "new_area"}, ["scenario", "partition", "k"]),
    ("X6_local_routed_new_area", {"exp": "X6", "block": "local_routed", "eval_set": "new_area"}, ["scenario", "partition", "k"]),
    ("X6_local_routed_new_area_nonfallback", {"exp": "X6", "block": "local_routed", "eval_set": "new_area_nonfallback"},
     ["scenario", "partition", "k"]),
    ("X9_loao", {"exp": "X9", "test": "loao", "eval_set": "new_area"}, ["attack", "scenario"]),
    ("X9_cross", {"exp": "X9", "test": "cross", "eval_set": "new_area"}, ["view", "source", "target"]),
    ("X10_new_area", {"exp": "X10", "block": "main", "eval_set": "new_area"}, ["scenario", "window"]),
    ("B5_new_area", {"exp": "B5", "block": "main", "eval_set": "new_area"}, ["scenario", "method"]),
]


def select(df, flt):
    m = np.ones(len(df), dtype=bool)
    for k, v in flt.items():
        if k not in df.columns:
            return df.iloc[0:0]
        m &= (df[k].isin(v) if isinstance(v, (list, tuple, set)) else (df[k] == v)).to_numpy()
    return df[m]


def summarize(df, by, metrics=METRICS, extra=()):
    if not len(df):
        return pd.DataFrame()
    d = df.copy()
    for c in by:
        d[c] = d[c].astype(object).where(d[c].notna(), "-")
    g = d.groupby(list(by), sort=True)
    out = g[list(metrics)].agg(["mean", "std", "min", "max"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_seeds"] = g["seed"].nunique()
    for c in extra:
        out[c + "_mean"] = g[c].mean()
    return out.reset_index()


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_table(path_base, t, by, metrics=METRICS):
    """csv: full precision; md: mean ± seed SD at 3 decimals (rounded from the csv values)."""
    t.to_csv(path_base + ".csv", index=False)
    if not len(t):
        open(path_base + ".md", "w").write("(no rows)\n")
        return
    head = list(by) + [MD_METRICS.get(m, m) for m in metrics] + ["seeds"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in t.iterrows():
        cells = [str(r[c]) for c in by]
        for m in metrics:
            sd = r.get(m + "_std")
            cells.append(fmt(r[m + "_mean"]) + ("" if sd is None or not np.isfinite(sd) else f" ± {fmt(sd)}"))
        cells.append(str(int(r["n_seeds"])))
        lines.append("| " + " | ".join(cells) + " |")
    open(path_base + ".md", "w").write("\n".join(lines) + "\n")


def build_tables(M, A, C, FC, EV, found, outdir, checks):
    os.makedirs(os.path.join(outdir, "tables"), exist_ok=True)
    tb = os.path.join(outdir, "tables")
    for name, flt, by in TABLE_SPECS:
        t = summarize(select(M, flt), by, extra=("n_clients", "rows_dropped") if name.startswith("X6") else ())
        write_table(os.path.join(tb, name), t, by)
    # per-attack detection (X7, R = 300 m): unweighted means over scenarios x seeds, and per scenario
    pa = select(A, {"exp": "X7", "R": 300, "block": "main", "eval_set": "new_area"})
    if len(pa):
        g = pa.groupby(["method", "attack_type"])
        t = g[["auc", "detection_rate"]].agg(["mean", "std", "min", "max"])
        t.columns = [f"{a}_{b}" for a, b in t.columns]
        t["n_scenario_seeds"] = g.size()
        t.reset_index().to_csv(os.path.join(tb, "X7_per_attack.csv"), index=False)
        pa.groupby(["method", "attack_type", "scenario"])[["auc", "detection_rate"]].mean().reset_index().to_csv(
            os.path.join(tb, "X7_per_attack_by_scenario.csv"), index=False)
    # Sybil shortcut check (X3 feature groups, RSU view): history-only vs no history-derived features vs full
    sy = select(A, {"exp": "X3", "test": "feature_groups", "eval_set": "new_area",
                    "attack_type": ["trafficCongestionSybil", "dosAttack"]})
    if len(sy):
        sy.groupby(["attack_type", "method", "fs", "scenario"])["auc"].agg(["mean", "std", "min", "max"]).reset_index().to_csv(
            os.path.join(tb, "X3_sybil_dos_check.csv"), index=False)
    # multi-class classification (X13)
    if len(C):
        cs = summarize(C, ["eval_set", "scenario", "scheme", "method"], ["accuracy", "macro_f1", "weighted_f1", "macro_ovr_auc"])
        cs.to_csv(os.path.join(tb, "X13_classification.csv"), index=False)
        per_class, conf, own = [], [], []
        for _, r in C.iterrows():
            for cl, v in json.loads(r.per_class).items():
                per_class.append(dict(scenario=r.scenario, scheme=r.scheme, method=r.method, eval_set=r.eval_set, seed=r.seed,
                                      cls=cl, support=json.loads(r.support)[cl], **v))
            for a, v in json.loads(r.per_attack).items():
                own.append(dict(scenario=r.scenario, scheme=r.scheme, method=r.method, eval_set=r.eval_set, seed=r.seed,
                                attack_type=a, **v))
        pc = pd.DataFrame(per_class)
        pc.groupby(["eval_set", "scenario", "scheme", "method", "cls"])[["support", "precision", "recall", "f1", "ovr_auc"]].mean() \
          .reset_index().to_csv(os.path.join(tb, "X13_per_class.csv"), index=False)
        pd.DataFrame(own).groupby(["eval_set", "scheme", "method", "attack_type", "scenario"])[["own_class_rate", "any_attack_rate"]] \
          .mean().reset_index().to_csv(os.path.join(tb, "X13_per_attack.csv"), index=False)
        for (es, sc, scheme, meth), g in C.groupby(["eval_set", "scenario", "scheme", "method"]):
            cnt = np.sum([np.array(json.loads(x)) for x in g.confusion], axis=0)
            classes = list(json.loads(g.per_class.iloc[0]))
            for i, cl in enumerate(classes):
                tot = cnt[i].sum()
                conf.append(dict(eval_set=es, scenario=sc, scheme=scheme, method=meth, true_class=cl, seeds=int(len(g)),
                                 counts="predictions summed over seeds: each message is counted once per seed",
                                 **{f"pred_seed_sum_{c}": int(cnt[i, j]) for j, c in enumerate(classes)},
                                 **{f"rate_{c}": (cnt[i, j] / tot if tot else np.nan) for j, c in enumerate(classes)}))
        pd.DataFrame(conf).to_csv(os.path.join(tb, "X13_confusion.csv"), index=False)
    # file-identity probe: both uniform-guessing levels, seed-level t statistic, per-file lift
    if len(FC):
        rows, lift = [], []
        for (sc, es), g in FC.groupby(["scenario", "eval_set"]):
            ba = g.balanced_accuracy.to_numpy(dtype=float)
            ca = g.chance_uniform_all_files.mean()
            se = np.std(ba, ddof=1) / np.sqrt(len(ba)) if len(ba) > 1 else np.nan
            rows.append(dict(scenario=sc, eval_set=es, seeds=len(g), vocabulary=int(g.vocabulary.iloc[0]),
                             ba_all_mean=ba.mean(), ba_all_sd=np.std(ba, ddof=1) if len(ba) > 1 else np.nan, chance_all=ca,
                             ba_seen_mean=g.balanced_accuracy_seen_files.mean(), chance_seen=g.chance_uniform_seen_files.mean(),
                             accuracy_mean=g.accuracy.mean(), t_seed=(ba.mean() - ca) / se if se and np.isfinite(se) and se > 0 else np.nan))
            rec = pd.DataFrame([json.loads(x) for x in g.recall_per_file]).mean()
            share = pd.DataFrame([json.loads(x) for x in g.predicted_share]).mean()
            tru = pd.DataFrame([json.loads(x) for x in g.true_share]).mean()
            for f in rec.index:
                lift.append(dict(scenario=sc, eval_set=es, file=f, recall=rec[f], predicted_share=share.get(f, np.nan),
                                 true_share=tru.get(f, np.nan),
                                 lift=rec[f] / share[f] if share.get(f, 0) > 0 else np.nan))
        pd.DataFrame(rows).to_csv(os.path.join(tb, "X13_file_probe.csv"), index=False)
        pd.DataFrame(lift).to_csv(os.path.join(tb, "X13_file_probe_lift.csv"), index=False)
    # centralized LSTM run-to-run: main (150-round folder) vs the main sweep's copy (sensitivity folder)
    b2 = select(M, {"exp": "X8", "method": "B2-nn", "block": "main", "eval_set": "new_area"})
    if len(b2) and b2.role.nunique() == 2:
        pv = b2.pivot_table(index=["scenario", "model", "seed"], columns="role", values="auc").dropna()
        pv["abs_diff"] = (pv["main"] - pv["sensitivity"]).abs()
        pv.reset_index().to_csv(os.path.join(tb, "X8_centralized_rerun.csv"), index=False)
        checks.note("centralized neural rerun", f"largest |AUC difference| between runs: {pv.abs_diff.max():.2e}")
    # X6 every client's model on every message (IID / Dirichlet): AUC spread per hold-out
    if len(EV):
        EV.groupby(["scenario", "partition", "k", "eval_set"], dropna=False)[["auc_mean", "auc_min", "auc_max", "clients"]] \
          .mean().reset_index().to_csv(os.path.join(tb, "X6_local_every_client.csv"), index=False)
    # X3 permutation importance (saved X7 models): AUC drop per feature group and single feature, over seeds
    perm = []
    for e in found.values():
        r = e["result"]
        if e["exp"] == "X3" and r.get("test") == "permutation":
            for es, v in r["sets"].items():
                for kind in ("groups", "features"):
                    for name, d in v.get(kind, {}).items():
                        perm.append(dict(scenario=e["scenario"], view=r.get("view"), seed=r.get("seed"), eval_set=es,
                                         kind=kind, name=name, base_auc=v.get("auc"), auc_drop=d["auc_drop_mean"],
                                         auc_drop_sd_within=d["auc_drop_sd"]))
    if perm:
        P_ = pd.DataFrame(perm)
        g = P_.groupby(["eval_set", "view", "kind", "name", "scenario"])
        t = g[["auc_drop", "base_auc"]].agg(["mean", "std", "min", "max"])
        t.columns = [f"{a}_{b}" for a, b in t.columns]
        t["n_seeds"] = g.size()
        t.reset_index().to_csv(os.path.join(tb, "X3_permutation.csv"), index=False)
    M.to_csv(os.path.join(tb, "all_metrics_long.csv"), index=False)


# ------------------------------------------------------------------------------------------
# 3b. Comparisons (protocol section 3): specifications, arm resolution, alignment, execution
# ------------------------------------------------------------------------------------------
RSU_FULL = "content+seq+hist+rcv+range"


def pair_specs():
    """(group, name, arm a, arm b, weighting) - arm = row filter on the configuration fields incl. the block."""
    S = []
    for R in (300, 500):
        for a, b in (("B2", "B4"), ("B3", "B4"), ("B2", "B2-global"), ("B4", "B1")):
            S.append(("X7", f"R{R} {a} vs {b}", {"exp": "X7", "R": R, "method": a, "block": "main"},
                      {"exp": "X7", "R": R, "method": b, "block": "main"}, None))
    for model in ("mlp", "lstm10"):
        fed = {"exp": "X8", "model": model, "method": "FedAvg", "role": "main", "block": "main"}
        S.append(("X8", f"{model} FedAvg vs B2-nn", fed, {"exp": "X8", "model": model, "method": "B2-nn", "role": "main", "block": "main"}, None))
        for mu in (0.001, 0.01, 0.1):
            S.append(("X8", f"{model} FedProx mu={mu} vs FedAvg",
                      {"exp": "X8", "model": model, "method": "FedProx", "mu": mu, "role": "main", "block": "main"}, fed, None))
        S.append(("X8", f"B4 vs {model} FedAvg", {"exp": "X7", "R": 300, "method": "B4", "block": "main"}, fed, None))
    for scheme in ("tri", "six"):
        for m in ("B2", "B4"):
            S.append(("X13", f"{scheme} {m} multi-class vs binary {m}", {"exp": "X13", "scheme": scheme, "method": m, "block": "detection"},
                      {"exp": "X7", "R": 300, "method": m, "block": "main"}, None))
    S.append(("B5", "B5 vs B4", {"exp": "B5", "block": "main"}, {"exp": "X7", "R": 300, "method": "B4", "block": "main"}, None))
    S.append(("X6", "rsu_overlap vs kmeans k=clients", {"exp": "X6", "partition": "rsu_overlap", "block": "ensemble"},
              {"exp": "X6", "partition": "kmeans", "k": "k_match", "block": "ensemble"}, None))
    for a, b, what in (("b_dedup_raw", "a_reception_rows", "deduplication"), ("c_receiver_aggregates", "b_dedup_raw", "receiver aggregates"),
                       ("d_sequence_no_receiver", "b_dedup_raw", "sequence and history"),
                       ("e_full", "c_receiver_aggregates", "sequence/history beside receivers"),
                       ("e_full", "d_sequence_no_receiver", "receivers beside sequence/history")):
        for wt in (None, "n_receptions"):
            S.append(("X2", f"{a} vs {b} ({what})", {"exp": "X2", "variant": a, "block": "main"},
                      {"exp": "X2", "variant": b, "block": "main"}, wt))
    for pol in ("matched", "single"):
        S.append(("X3", f"test {pol}: train matched vs train single",
                  {"exp": "X3", "test": "normals_policy", "train_policy": "matched", "block": f"test_{pol}"},
                  {"exp": "X3", "test": "normals_policy", "train_policy": "single", "block": f"test_{pol}"}, None))
    S.append(("X3", "full vs no history-derived features", {"exp": "X3", "test": "feature_groups", "method": "B2", "fs": RSU_FULL, "block": "main"},
              {"exp": "X3", "test": "feature_groups", "method": "B2", "fs": "content+rcv+range", "block": "main"}, None))
    S.append(("X3", "history-only vs full", {"exp": "X3", "test": "feature_groups", "method": "B2", "fs": "hist", "block": "main"},
              {"exp": "X3", "test": "feature_groups", "method": "B2", "fs": RSU_FULL, "block": "main"}, None))
    for w in (5, 10, 20):
        S.append(("X10", f"w={w} vs w=1", {"exp": "X10", "window": w, "block": "main"}, {"exp": "X10", "window": 1, "block": "main"}, None))
    return S


def resolve_arm(entries, flt, sc, seed, kmatch):
    out = []
    for e in entries:
        c = e.get("cfg")
        if c is None or c["scenario"] != sc or c.get("seed") != seed or flt.get("block") not in e.get("recomputed", {}):
            continue
        if "role" not in flt and c["role"] != "main":
            continue
        ok = True
        for k, v in flt.items():
            if k == "block":
                continue
            if v == "k_match":
                v = kmatch
            if c.get(k) != v:
                ok = False
                break
        if ok:
            out.append(e)
    return out


def arm_rows(entry, block, eval_set, weight_col):
    """The arm's population on one evaluation set: the block's rows (e.g. a test policy), sampled rows only."""
    blk = {b["block"]: b for b in binary_blocks(entry)}[block]
    pred = load_pred(entry, None if blk["path"] is None else os.path.join(entry["folder"], blk["path"]))
    p = blk["sel"](pred)
    d = p[(p.eval_set == eval_set) & p.keep].sort_values(EK, kind="mergesort").reset_index(drop=True)
    thr = entry["recomputed"][block]["thresholds_from_tune"]["fpr1"]
    rw = None if weight_col is None else d[weight_col].to_numpy(dtype=np.float64)
    return d, thr, rw


def build_frames(arm_a, arm_b, eval_set, weight_col, what):
    frames = []
    for (ea, ba), (eb, bb) in zip(arm_a, arm_b):
        da, ta, rw = arm_rows(ea, ba, eval_set, weight_col)
        db, tb, _ = arm_rows(eb, bb, eval_set, weight_col)
        same = len(da) == len(db) and all(np.array_equal(da[c].to_numpy(), db[c].to_numpy()) for c in EK)
        if not same:
            raise ReportError(f"{what} {eval_set} seed {ea['cfg']['seed']}: the two arms score different populations "
                              f"({len(da)} vs {len(db)} rows); populations are never intersected")
        if not (np.array_equal(da.attacker.to_numpy(), db.attacker.to_numpy())
                and np.array_equal(da.vehicle_key.to_numpy(), db.vehicle_key.to_numpy())):
            raise ReportError(f"{what} {eval_set} seed {ea['cfg']['seed']}: labels or vehicle keys differ between arms")
        frames.append({"y": da.attacker.to_numpy(), "veh": da.vehicle_key.to_numpy(), "rw": rw,
                       "s_a": da.det.to_numpy(), "s_b": db.det.to_numpy(), "t_a": ta, "t_b": tb})
    return frames


def _boot_job(frames, n_boot, rng_seed):
    return paired_bootstrap(frames, n_boot, rng_seed)


def _bootstrap_all(tasks, args):
    """Builds each task's aligned frames in this process (alignment checks stop the report) and runs the bootstraps
    in a pool of workers, a bounded number in flight; yields (task, result) in task order."""
    import concurrent.futures as cf
    import multiprocessing as mp
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    if workers == 1:
        for t in tasks:
            group, name, sc, es, wt, aa, ab = t
            try:
                frames = build_frames(aa, ab, es, wt, f"{group} {name} {sc}")
            except ReportError as ex:
                yield t, ex
                continue
            yield t, paired_bootstrap(frames, args.n_boot, L.stable_seed("pair", group, name, sc, es, wt))
        return
    from collections import deque
    q = deque()
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for t in tasks:
            group, name, sc, es, wt, aa, ab = t
            try:
                frames = build_frames(aa, ab, es, wt, f"{group} {name} {sc}")
            except ReportError as err:
                q.append((t, err))
                continue
            q.append((t, ex.submit(_boot_job, frames, args.n_boot, L.stable_seed("pair", group, name, sc, es, wt))))
            if len(q) >= 2 * workers:
                t0, f0 = q.popleft()
                yield t0, (f0 if isinstance(f0, ReportError) else f0.result())
        while q:
            t0, f0 = q.popleft()
            yield t0, (f0 if isinstance(f0, ReportError) else f0.result())


def run_pairs(found, args, checks, outdir):
    entries = [e for e in found.values() if "cfg" in e]
    scenarios = sorted({e["cfg"]["scenario"] for e in entries})
    seeds = args.seeds
    tasks = []
    for group, name, fa, fb, wt in pair_specs():
        for sc in scenarios:
            km = {s: L.Stage2(args.stage2, sc).clients(300)["clients_per_seed"][f"s{s}"] for s in seeds} \
                if any(v == "k_match" for v in list(fa.values()) + list(fb.values())) else {}
            arms_a, arms_b, missing = [], [], []
            for s in seeds:
                ra, rb = resolve_arm(entries, fa, sc, s, km.get(s)), resolve_arm(entries, fb, sc, s, km.get(s))
                if len(ra) != 1 or len(rb) != 1:
                    missing.append((s, len(ra), len(rb)))
                    continue
                arms_a.append((ra[0], fa["block"]))
                arms_b.append((rb[0], fb["block"]))
            if missing and len(missing) < len(seeds):
                checks.fail("comparison arms", f"{group} {name} {sc}: seeds without exactly one result per arm {missing}")
                continue
            if missing:
                checks.note("comparison not available", f"{group} {name} {sc}")
                continue
            for es in HOLDOUTS:
                tasks.append((group, name, sc, es, wt, arms_a, arms_b))
    log(f"paired comparisons: {len(tasks)} (n_boot {args.n_boot})")
    rows = []
    for i, ((group, name, sc, es, wt, aa, ab), res) in enumerate(_bootstrap_all(tasks, args)):
        if isinstance(res, ReportError):          # arms that cannot be paired: reported, never intersected
            checks.fail("comparison alignment", str(res))
            continue
        for k in PAIR_METRICS:
            v = res[k]
            rows.append({"group": group, "comparison": name, "scenario": sc, "eval_set": es,
                         "weighting": wt or "message", "metric": k, "diff": v["diff"], "ci_lo": v["ci95"][0],
                         "ci_hi": v["ci95"][1], "seed_sd": v["seed_sd"], "seed_min": v["seed_min"], "seed_max": v["seed_max"],
                         "seeds_same_sign": v["seeds_same_sign"], "n_seeds": res["n_seeds"], "clear": v["clear"],
                         "discarded": res["discarded"], "n_boot": res["n_boot"], "stable": res["stable"],
                         "n_vehicles": res["n_vehicles"], "per_seed": json.dumps(v["per_seed"]),
                         "per_seed_ci95": json.dumps(v["per_seed_ci95"])})
        if (i + 1) % 20 == 0:
            log(f"  {i + 1} of {len(tasks)} comparisons")
    P = pd.DataFrame(rows)
    os.makedirs(os.path.join(outdir, "paired"), exist_ok=True)
    for g, d in (P.groupby("group") if len(P) else []):
        d.to_csv(os.path.join(outdir, "paired", f"{g}.csv"), index=False)
    return P


def run_population_sensitivity(found, args, outdir):
    """X3: the change between test-normal policies is a population change, reported unpaired: each policy's own
    seed-mean level with its own vehicle interval (single-arm bootstrap), never intersected."""
    entries = [e for e in found.values() if "cfg" in e and e["cfg"]["exp"] == "X3" and e["cfg"].get("test") == "normals_policy"]
    rows = []
    for sc in sorted({e["cfg"]["scenario"] for e in entries}):
        for tp in ("matched", "single"):
            for pol in ("matched", "single"):
                arms = []
                for s in args.seeds:
                    r = resolve_arm(entries, {"exp": "X3", "test": "normals_policy", "train_policy": tp, "block": f"test_{pol}"}, sc, s, None)
                    if len(r) == 1:
                        arms.append(r[0])
                if len(arms) != len(args.seeds):
                    continue
                for es in HOLDOUTS:
                    frames = []
                    for e in arms:
                        d, t, _ = arm_rows(e, f"test_{pol}", es, None)
                        frames.append({"y": d.attacker.to_numpy(), "veh": d.vehicle_key.to_numpy(), "rw": None,
                                       "s_a": d.det.to_numpy(), "t_a": t})
                    res = paired_bootstrap(frames, args.n_boot, L.stable_seed("pop", sc, tp, pol, es), arms=("a",))
                    for k in PAIR_METRICS:
                        rows.append({"scenario": sc, "train_policy": tp, "test_policy": pol, "eval_set": es, "metric": k,
                                     "level": res[k]["diff"], "ci_lo": res[k]["ci95"][0], "ci_hi": res[k]["ci95"][1],
                                     "seed_sd": res[k]["seed_sd"], "n_rows_seed0": int(len(frames[0]["y"])),
                                     "discarded": res["discarded"]})
    P = pd.DataFrame(rows)
    os.makedirs(os.path.join(outdir, "paired"), exist_ok=True)
    P.to_csv(os.path.join(outdir, "paired", "X3_population_sensitivity.csv"), index=False)
    return P


# ------------------------------------------------------------------------------------------
# 4b. Multi-class: an interval for the seed-averaged macro-F1 (shared vehicle resampling, protocol section 4)
# ------------------------------------------------------------------------------------------
def classification_bootstrap(frames, K, n_boot, rng_seed):
    """frames: per seed y (true class), yhat (predicted class), veh. One vehicle universe (union over seeds),
    multiplicities drawn once per replicate and applied to every seed; macro-F1 / weighted F1 / accuracy within each
    seed (classes present in that seed's population), unweighted mean over seeds. A replicate that removes a class
    present in a seed's population is discarded and counted."""
    import stage3_multiclass as M
    allv, codes = vehicle_universe(frames)
    V = len(allv)
    prep = [(np.asarray(f["y"], dtype=np.int64), np.asarray(f["yhat"], dtype=np.int64), c) for f, c in zip(frames, codes)]
    present = [np.bincount(y, minlength=K) > 0 for y, _, _ in prep]

    def stats(mult):
        out = []
        for (y, yh, c), pres in zip(prep, present):
            w = np.ones(len(y)) if mult is None else mult[c]
            C = np.bincount(y * K + yh, weights=w, minlength=K * K).reshape(K, K)
            if (C.sum(axis=1)[pres] <= 0).any():
                return None
            _, _, _, macro, weighted = M.f1_from_confusion(C)
            out.append((macro, weighted, np.trace(C) / C.sum()))
        return np.array(out)

    point = stats(None)
    rng = np.random.default_rng(rng_seed)
    reps, disc = [], 0
    for _ in range(n_boot):
        r = stats(np.bincount(rng.integers(0, V, V), minlength=V).astype(np.float64))
        if r is None:
            disc += 1
        else:
            reps.append(r)
    reps = np.array(reps)
    out = {"n_seeds": len(prep), "n_vehicles": int(V), "n_boot": n_boot, "discarded": disc, "stable": disc <= 0.05 * n_boot}
    for j, name in enumerate(("macro_f1", "weighted_f1", "accuracy")):
        out[name] = {"mean": float(point[:, j].mean()), "per_seed": point[:, j].tolist(),
                     "ci95": L.ci(reps[:, :, j].mean(axis=1)) if len(reps) else [float("nan")] * 2}
    return out


def run_classification_intervals(found, args, outdir):
    groups = {}
    for e in found.values():
        c = e.get("cfg")
        if c and c["exp"] == "X13" and e["result"].get("test") != "file_identity" and "metrics" in e["result"]:
            groups.setdefault((c["scenario"], c["scheme"], c["method"]), []).append(e)
    rows = []
    for (sc, scheme, meth), ents in sorted(groups.items()):
        ents = sorted(ents, key=lambda x: x["cfg"]["seed"])
        K = len(ents[0]["result"]["classes"])
        for es in HOLDOUTS:
            frames = []
            for e in ents:
                d = load_pred(e)
                d = d[(d.eval_set == es) & d.keep]
                frames.append({"y": d.y_true.to_numpy(), "yhat": d.y_pred.to_numpy(), "veh": d.vehicle_key.to_numpy()})
            res = classification_bootstrap(frames, K, args.n_boot, L.stable_seed("cls", sc, scheme, meth, es))
            row = dict(scenario=sc, scheme=scheme, method=meth, eval_set=es, n_seeds=res["n_seeds"], n_vehicles=res["n_vehicles"],
                       n_boot=res["n_boot"], discarded=res["discarded"], stable=res["stable"])
            for k in ("macro_f1", "weighted_f1", "accuracy"):
                row.update({f"{k}_seed_mean": res[k]["mean"], f"{k}_ci_lo": res[k]["ci95"][0], f"{k}_ci_hi": res[k]["ci95"][1],
                            f"{k}_per_seed": json.dumps(res[k]["per_seed"])})
            rows.append(row)
    T_ = pd.DataFrame(rows)
    T_.to_csv(os.path.join(outdir, "tables", "X13_classification_intervals.csv"), index=False)
    cls = os.path.join(outdir, "tables", "X13_classification.csv")
    if os.path.exists(cls) and len(T_):
        c = pd.read_csv(cls).merge(T_[["scenario", "scheme", "method", "eval_set", "macro_f1_ci_lo", "macro_f1_ci_hi", "discarded"]]
                                   .rename(columns={"macro_f1_ci_lo": "macro_f1_seedmean_ci_lo", "macro_f1_ci_hi": "macro_f1_seedmean_ci_hi",
                                                    "discarded": "macro_f1_ci_discarded"}),
                                   on=["scenario", "scheme", "method", "eval_set"], how="left")
        c.to_csv(cls, index=False)
    return T_


def _n_rows(p):
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return 0
    try:
        return len(pd.read_csv(p))
    except pd.errors.EmptyDataError:
        return 0


def required_outputs(found, outdir, checks, pairs_ran, args):
    """'Report completed' means every promised output exists with rows: the tables of every experiment present, the
    comparisons of every specification whose experiments are present (every scenario x hold-out), costs, figure data."""
    exps = {e["exp"] for e in found.values() if e["role"] == "main"}
    scen = sorted({e["scenario"] for e in found.values()})
    tb = os.path.join(outdir, "tables")
    need = []
    for name, flt, _ in TABLE_SPECS:          # a table is due when results of its experiment (and test) are present
        due = any(e["role"] == "main" and e["exp"] == flt["exp"] and ("test" not in flt or e["result"].get("test") == flt["test"])
                  and (not name.startswith("X6_local") or "local_routed_B1" in e["result"]) for e in found.values())
        if due:
            need.append(name + ".csv")
    need += [f for x, fs in (("X7", ["X7_per_attack.csv", "X7_per_attack_by_scenario.csv"]),
                             ("X3", ["X3_sybil_dos_check.csv", "X3_permutation.csv"]),
                             ("X13", ["X13_classification.csv", "X13_classification_intervals.csv", "X13_per_class.csv",
                                      "X13_confusion.csv", "X13_per_attack.csv", "X13_file_probe.csv", "X13_file_probe_lift.csv"]),
                             ("X8", ["federated_budget_evidence.csv"])) if x in exps for f in fs]
    if any(e["exp"] == "X6" and "local_every_message_B1" in e["result"] for e in found.values()):
        need.append("X6_local_every_client.csv")
    for f in need:
        p = os.path.join(tb, f)
        ok = _n_rows(p) > 0
        (checks.ok if ok else checks.fail)("required output", f"tables/{f}" + ("" if ok else " missing or empty"))
    for f, x in (("costs.csv", "X7"), ("figdata/learning_curves.csv", "X8"), ("figdata/fedprox_diagnostics.csv", "X8")):
        if x in exps:
            p = os.path.join(outdir, f)
            ok = _n_rows(p) > 0
            (checks.ok if ok else checks.fail)("required output", f + ("" if ok else " missing or empty"))
    cst = pd.read_csv(os.path.join(outdir, "costs.csv")) if os.path.exists(os.path.join(outdir, "costs.csv")) else pd.DataFrame()
    for x, meths in (("X7", ["B1", "B2", "B3", "B4", "B2-global"]), ("X8", ["B2-nn", "FedAvg", "FedProx"]),
                     ("X12", ["central-mlp", "FedAvg-IID"]), ("X13", ["B2", "B4"]), ("B5", ["B5-FedXgbBagging"])):
        if x in exps:
            have = set(cst[cst.exp == x].method) if len(cst) else set()
            (checks.ok if set(meths) <= have else checks.fail)("required costs", f"{x}: {sorted(set(meths) - have) or 'all methods'}"
                                                                 + (" missing" if not set(meths) <= have else " present"))
    if not pairs_ran:
        checks.note("required comparisons", "skipped (--skip-pairs)")
        return
    P_ = pd.concat([pd.read_csv(f) for f in glob_csv(os.path.join(outdir, "paired"))], ignore_index=True) \
        if glob_csv(os.path.join(outdir, "paired")) else pd.DataFrame(columns=["group", "comparison", "scenario", "eval_set"])
    for group, name, fa, fb, wt in pair_specs():
        if fa["exp"] in exps and fb["exp"] in exps:
            for sc in scen:
                for es in HOLDOUTS:
                    sel = P_[(P_.group == group) & (P_.comparison == name) & (P_.scenario == sc) & (P_.eval_set == es)
                             & (P_.weighting == (wt or "message"))] if len(P_) else P_
                    if not len(sel):
                        checks.fail("required comparison", f"{group} {name} {sc} {es} ({wt or 'message'}) missing")
    if "X3" in exps:
        p = os.path.join(outdir, "paired", "X3_population_sensitivity.csv")
        ok = _n_rows(p) == len(scen) * 4 * len(HOLDOUTS) * len(PAIR_METRICS)
        (checks.ok if ok else checks.fail)("required output", "paired/X3_population_sensitivity.csv (4 policy combinations per scenario and hold-out)")


def glob_csv(d):
    import glob as _g
    return sorted(f for f in _g.glob(os.path.join(d, "*.csv")) if not f.endswith("X3_population_sensitivity.csv"))


# ------------------------------------------------------------------------------------------
# 5. Communication and compute accounting (protocol section 5)
# ------------------------------------------------------------------------------------------
F32 = 4


def b1_fallback_pairs(stage2, sc, R, seed, eval_set):
    """Distinct (receiving RSU, client model) pairs among the fallback routes: each RSU downloads each model once."""
    S = L.Stage2(stage2, sc)
    q = S.con.execute(f"SELECT b1_view_rsu, b1_model_rsu FROM read_parquet('{os.path.join(S.d, f'routing_R{R}', '*.parquet')}') "
                      f"WHERE seed = {int(seed)} AND eval_set = '{eval_set}' AND b1_fallback").df()
    return q.drop_duplicates()


REQUIRED_COST = {"B1": ["fallback_download_bytes_in_area", "fallback_download_bytes_new_area"],
                 "single": ["upload_total", "download_per_client", "download_total", "extra_rsu_download"],
                 "rounds": ["upload_to_selected", "download_to_selected", "upload_spent", "download_spent"]}


def _fed_bytes(row, kf, P, d, sel, run):
    """FedAvg/FedProx/FedAvg-IID: round 0 standardization statistics (n, sum, sum of squares, 8 bytes each) up and
    means/SDs (float32) down; each round 4 bytes x params per client each way (round 1 carries the initialization);
    one final broadcast of the selected round's model."""
    per = kf * F32 * P
    up0, down0 = kf * (2 * d + 1) * 8, kf * 2 * d * F32
    row.update(k_clients=kf, params=P, rounds_selected=sel, rounds_run=run,
               upload_to_selected=up0 + sel * per, download_to_selected=down0 + sel * per + per,
               upload_spent=up0 + run * per, download_spent=down0 + run * per + per,
               note="round 0: standardization statistics; rounds: 4 bytes x params per client each way; "
                    "plus one final broadcast of the selected model")


def costs(found, args, checks):
    """Communication and compute per result (protocol section 5). A required payload that cannot be derived from
    the recorded result is a failed check, never a blank cell."""
    import stage3_fl as F
    rows, kcache, pcache = [], {}, {}

    def k_of(sc, R, seed):
        if (sc, R) not in kcache:
            kcache[(sc, R)] = L.Stage2(args.stage2, sc).clients(R)["clients_per_seed"]
        return int(kcache[(sc, R)][f"s{seed}"])

    def mlp_params(d):
        if d not in pcache:
            pcache[d] = int(F.n_params(F.make_model("mlp", d, 0)))
        return pcache[d]

    b4_sizes = {}
    for e in found.values():
        c = e.get("cfg")
        if c and c["exp"] == "X7" and c.get("method") == "B4" and c["role"] == "main":
            b4_sizes[(c["scenario"], c["R"], c["seed"])] = {str(x["client"]): x["model_bytes"] for x in e["result"].get("clients") or []}
    for e in sorted(found.values(), key=_sort_key):
        c, r = e.get("cfg"), e["result"]
        if c is None or c["exp"] not in ("X7", "X8", "B5", "X13", "X12") or r.get("test") == "file_identity":
            continue
        m, sc, R, seed = c.get("method"), c["scenario"], c.get("R") or 300, c.get("seed")
        k = k_of(sc, R, seed)
        row = dict(exp=c["exp"], scenario=sc, R=R, seed=seed, method=m, model=c.get("model"), mu=c.get("mu"),
                   scheme=c.get("scheme"), fs=c.get("fs"), role=c["role"], budget=c.get("budget"), k_clients=k,
                   kind="estimated (serialized payload)")
        cost, tim = r.get("cost") or {}, r.get("timing") or {}
        row.update(stored_upload_bytes=cost.get("upload_bytes"), inference_us_per_message=cost.get("inference_us_per_message"),
                   train_seconds=tim.get("train_seconds", tim.get("federated_seconds")), predict_seconds=tim.get("predict_seconds"))
        train = r.get("train") or {}
        d = len(r["features"]) if isinstance(r.get("features"), list) else None
        need = "single"
        if c["exp"] in ("X7", "X13") and m == "B1":
            need = "B1"
            sizes = b4_sizes.get((sc, R, seed), {})
            for es in HOLDOUTS:
                pairs = b1_fallback_pairs(args.stage2, sc, R, seed, es)
                missing = sorted(set(pairs.b1_model_rsu.astype(str)) - set(sizes))
                row[f"fallback_pairs_{es}"] = int(len(pairs))
                row[f"fallback_download_bytes_{es}"] = None if missing else int(sum(sizes[str(x)] for x in pairs.b1_model_rsu))
            row.update(upload_total=0, download_per_client=0, download_total=0, rounds=0,
                       note="no training communication; at fallback each receiving RSU downloads each routed client model once (cached)")
        elif c["exp"] in ("X7", "X13") and m in ("B2", "B3", "B4", "B2-global"):
            cl = r.get("clients") if isinstance(r.get("clients"), list) else []
            ens = sum(x["model_bytes"] for x in cl) if m == "B4" and cl and all(x.get("model_bytes") for x in cl) else None
            model_b = cost.get("model_bytes") or cost.get("download_bytes_per_rsu") or ens
            if m == "B4" and ens is not None and model_b != ens:
                checks.fail("costs", f"{c['exp']} B4 {sc} s{seed}: ensemble size {model_b} != sum of client models {ens}")
            if m == "B4":
                up, note = ens, "one model per client up; the full ensemble (all k models) to every client and extra RSU"
            elif m == "B2-global":
                rows_ = train.get("rows")
                up = rows_ * (F32 * d + 1 + F32) if rows_ and d else None
                note = "oracle: presumes network-wide report sharing; every training row (global view) uploaded; one model per client"
            else:
                views = train.get("views")
                up = views * (F32 * d + 1 + F32) if views and d else None
                note = {"B2": "training views: float32 features + label + float32 weight; one model per client",
                        "B3": "training views as B2; the k bagged models per client"}[m]
            row.update(upload_total=up, download_per_client=model_b, download_total=k * model_b if model_b else None,
                       extra_rsu_download=model_b, rounds=1 if m == "B4" else 0, note=note)
        elif c["exp"] == "X8" and m == "B2-nn":
            P, views = cost.get("params"), train.get("views")
            w = None if c.get("model") == "mlp" else int(str(c.get("model"))[4:])
            per_view = (F32 * d + 1 + F32) if w is None else (F32 * w * d + 1 + 1 + F32)
            row.update(params=P, upload_total=views * per_view if views and d else None,
                       download_per_client=F32 * P if P else None, download_total=k * F32 * P if P else None,
                       extra_rsu_download=F32 * P if P else None, rounds=0,
                       note="training views (MLP: features; LSTM: window + length byte) + label + weight up; one model per client")
        elif c["exp"] == "X8":
            need = "rounds"
            _fed_bytes(row, len(r.get("clients") or []) or k, cost.get("params"), d, r.get("selected_round"), r.get("rounds_run"))
            row["stored_bytes_to_selected"] = cost.get("bytes_to_selected_round")
        elif c["exp"] == "X12":
            dd = len(r.get("columns") or [])
            P = mlp_params(dd)
            if m == "central-mlp":
                n_rows = int(L.Stage2(args.stage2, sc).query("global", ["fit"], "count(*) AS n", f"t.trainpop_R{R}_s{seed}").n.iloc[0])
                row.update(params=P, upload_total=n_rows * (F32 * dd + 1 + F32), download_per_client=F32 * P,
                           download_total=k * F32 * P, extra_rsu_download=F32 * P, rounds=0,
                           note="prior setup, centralized: every training row's raw fields + label + weight up; one model per client")
            else:
                need = "rounds"
                _fed_bytes(row, int(r.get("k") or k), P, dd, r.get("selected_round"), r.get("rounds_run"))
                row["note"] = "prior setup, random IID clients: " + row["note"]
        elif c["exp"] == "B5":
            need = "rounds"
            up, down = cost.get("upload_bytes_per_round") or {}, cost.get("download_bytes_per_round") or {}
            kf = r["clients"] if isinstance(r.get("clients"), int) else (len(r.get("clients") or []) or k)
            fin = kf * (cost.get("model_json_bytes_selected") or 0)
            row.update(kind="measured (serialized payload)", k_clients=kf, rounds_selected=r.get("selected_round"),
                       rounds_run=r.get("rounds_run") or len(up),
                       upload_to_selected=cost.get("upload_bytes_to_selected_round"),
                       download_to_selected=None if cost.get("download_bytes_to_selected_round") is None
                       else cost["download_bytes_to_selected_round"] + fin,
                       upload_spent=int(sum(up.values())) if up else None, download_spent=int(sum(down.values())) + fin if down else None,
                       note="measured serialized bytes per round; plus one final broadcast of the selected model")
        else:
            continue
        miss = [f for f in REQUIRED_COST[need] if row.get(f) is None or (isinstance(row.get(f), float) and not np.isfinite(row[f]))]
        if miss:
            checks.fail("costs", f"{c['exp']} {m} {c.get('model') or c.get('scheme') or ''} {sc} R{R} s{seed}: {miss} unavailable")
        rows.append(row)
    return pd.DataFrame(rows)


def scoring_rsus(args):
    rows = []
    for sc in args.scenarios:
        S = L.Stage2(args.stage2, sc)
        for R in args.tree_radii:
            cl = S.clients(R)
            for es in HOLDOUTS:
                n = S.con.execute(f"SELECT count(DISTINCT primary_rsu) FROM read_parquet('{os.path.join(S.d, f'routing_R{R}', '*.parquet')}') "
                                  f"WHERE eval_set = '{es}'").fetchall()[0][0]
                rows.append(dict(scenario=sc, R=R, eval_set=es, scoring_rsus=int(n),
                                 clients_per_seed=json.dumps(cl.get("clients_per_seed"))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# 6. Figure data
# ------------------------------------------------------------------------------------------
def figdata(found, outdir):
    os.makedirs(os.path.join(outdir, "figdata"), exist_ok=True)
    lc, dg = [], []
    for e in found.values():
        c, r = e.get("cfg"), e["result"]
        if c is None or "learning_curve" not in r:
            continue
        base = {k: c.get(k) for k in ("exp", "scenario", "seed", "model", "method", "mu", "fs", "role", "budget")}
        for rd, v in r["learning_curve"].items():
            lc.append(dict(base, round=int(rd), **{k: v.get(k) for k in ("tune_auc", "in_area_auc", "new_area_auc")}))
        for rd, cl in (r.get("diagnostics") or {}).items():
            if not isinstance(cl, list) or not cl or "task_loss" not in cl[0]:
                continue
            w = np.array([x.get("client_weight", 1.0) for x in cl], dtype=float)
            agg = {k: float(np.average([x.get(k) or 0.0 for x in cl], weights=w)) for k in ("task_loss", "prox_penalty", "prox_to_task", "update_norm")}
            dg.append(dict(base, round=int(rd), clients=len(cl), **agg))
    pd.DataFrame(lc).to_csv(os.path.join(outdir, "figdata", "learning_curves.csv"), index=False)
    pd.DataFrame(dg).to_csv(os.path.join(outdir, "figdata", "fedprox_diagnostics.csv"), index=False)


def budget_evidence(found):
    """Per federated result: selected round at the cap, rounds run, tune AUC rise over the last 10 rounds at the cap."""
    rows = []
    for e in found.values():
        c, r = e.get("cfg"), e["result"]
        if c is None or "learning_curve" not in r or c["exp"] not in ("X8", "X12"):
            continue
        cap = r.get("rounds_max") or (e["fingerprint"]["config"].get("rounds_max") if e.get("fingerprint") else None)
        lc = {int(k): v["tune_auc"] for k, v in r["learning_curve"].items() if int(k) >= 1}
        end = max(lc) if lc else None
        rise = lc[end] - lc[end - 10] if (lc and r.get("rounds_run") == cap and (end - 10) in lc) else np.nan
        rows.append(dict(exp=c["exp"], scenario=c["scenario"], seed=c["seed"], model=c.get("model"), method=c.get("method"),
                         mu=c.get("mu"), fs=c.get("fs"), role=c["role"], budget=c.get("budget"), cap=cap,
                         selected_round=r.get("selected_round"), rounds_run=r.get("rounds_run"),
                         selected_at_cap=bool(cap and r.get("selected_round", 0) >= cap - 5), tune_rise_last10_at_cap=rise))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------
# Exact (1e-9) unless listed. Where scores are stored as float32 after the runner evaluated them in float64, AUCs are
# compared beyond their exact tie bound (tie_bound) and threshold counts beyond the messages whose stored score lies
# within float32 rounding of the threshold (near_threshold); scores stored as float64 get no allowance.
RECON_TOL = {"ap": 1e-5, "tpr_at_fpr1": 1e-3, "macro_ovr_auc": 1e-5}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default=None, help="JSON list of result sources (default: the cluster's folders)")
    ap.add_argument("--scenarios", nargs="+", default=L.SCENARIOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=L.SEEDS)
    ap.add_argument("--tree-radii", nargs="+", type=int, default=L.RADII)
    ap.add_argument("--run-n-boot", type=int, default=1000, help="n_boot the Stage 3 runs used (part of their fingerprints)")
    ap.add_argument("--run-device", default="cpu", help="device the Stage 3 runs used")
    ap.add_argument("--run-max-trees", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=1000, help="replicates of the Stage 4 paired bootstrap")
    ap.add_argument("--skip-pairs", action="store_true")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="processes for the bootstrap")
    ap.add_argument("--approved", default=None, help="JSON {file: sha256 prefix} (default: the approved final versions)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    checks = Checks()
    for f in ("checks.txt", "error.txt", "manifest.json"):          # never leave a previous run's verdict behind
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    try:
        return _run(a, checks)
    except ReportError as ex:
        checks.fail("report stopped", str(ex))
        _write_error(a.out, f"report stopped: {ex}")
        log(f"STOPPED: {ex}")
        return 2
    except Exception:
        import traceback
        tb = traceback.format_exc()
        checks.fail("report crashed", tb.strip().splitlines()[-1])
        _write_error(a.out, tb)
        log("CRASHED:\n" + tb)
        return 3
    finally:
        checks.write(os.path.join(a.out, "checks.txt"))


def _write_error(out, text):
    with open(os.path.join(out, "error.txt"), "w") as fh:
        fh.write(text + "\n")


def _run(a, checks):
    log(f"stage4_report {VERSION}")
    check_code(checks, json.load(open(a.approved)) if a.approved else APPROVED)
    checks.stop_if_failed("code")
    sources = json.load(open(a.sources)) if a.sources else DEFAULT_SOURCES
    expected = []
    for src in sources:
        t0 = time.time()
        try:
            ex = replay_source(src, a)
        except (ReplayForbidden, SystemExit) as err:
            checks.fail("replay", f"{src['folder']} {src['exps']}: {err}")
            continue
        expected += ex
        checks.ok("replay", f"{src['folder']} {src['exps']} {src.get('kinds') or ''}: {len(ex)} configurations ({time.time() - t0:.0f}s)")
    checks.stop_if_failed("replay")
    found = check_results(checks, expected, sources)
    checks.stop_if_failed("provenance")
    recon = {}
    M, A, C, FC, EV = collect(found, Stage2Ref(a.stage2, a.seeds), checks, recon, a.workers)
    checks.stop_if_failed("predictions")
    for (fam, k), v in sorted(recon.items()):
        tol = RECON_TOL.get(k, 1e-9)
        (checks.ok if v <= tol else checks.fail)("reconciliation", f"{fam} {k}: largest |recomputed - recorded| = {v:.3g} (tolerance {tol:g})")
    build_tables(M, A, C, FC, EV, found, a.out, checks)
    if len(C):
        run_classification_intervals(found, a, a.out)
    cst = costs(found, a, checks)
    cst.to_csv(os.path.join(a.out, "costs.csv"), index=False)
    scoring_rsus(a).to_csv(os.path.join(a.out, "scoring_rsus.csv"), index=False)
    budget_evidence(found).to_csv(os.path.join(a.out, "tables", "federated_budget_evidence.csv"), index=False)
    figdata(found, a.out)
    if not a.skip_pairs:
        run_pairs(found, a, checks, a.out)
        run_population_sensitivity(found, a, a.out)
    required_outputs(found, a.out, checks, not a.skip_pairs, a)
    manifest = {"stage4_report_version": VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a),
                "approved_code": APPROVED, "sources": sources,
                "results": [{k: e.get(k) for k in ("folder", "role", "budget", "family", "exp", "scenario", "cid", "fp_hash")}
                            | {"code": (e.get("fingerprint") or {}).get("code"), "predictions": e.get("pred_files")}
                            for e in sorted(found.values(), key=lambda x: (x["folder"], x["exp"], x["scenario"], x["cid"]))]}
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
    nfail = len(checks.failed)
    log(f"done: {len(found)} results, {sum(1 for r in checks.rows if r[0] == 'PASS')} checks passed, {nfail} failed"
        + ("" if not nfail else " - see checks.txt"))
    return 0 if not nfail else 1


if __name__ == "__main__":
    sys.exit(main())
