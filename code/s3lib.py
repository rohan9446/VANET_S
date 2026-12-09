"""
s3lib.py - shared stage-3 code (JDSIS #12314): data access to the stage-2 tables, feature sets, metrics with
vehicle-level bootstrap, result files. Used by the tree runner (stage3_trees.py) and the federated runner.

Definitions (revision plan v3.2, sections 7.2, 7.3, 7.5, 7.9; stage-2 schema 1.1):
  * Evaluation sets: fit (training), tune (all tuning: hyperparameters, thresholds), in_area (Validation hold-out),
    new_area (Test hold-out, primary). Hold-outs are never used for any choice.
  * Main metrics are computed on the seed's sampled set (keep_s<seed>: all normals, equal attack-type quotas,
    about 25% attacks), identical for every method (paired design). Per-attack-type detection rates and AUCs use
    every hold-out message of that type against every hold-out normal.
  * Decision threshold: chosen on the tune set so that the false-positive rate on tune normals is at most 1%
    (also 5%); scores above the threshold are flagged.
  * Uncertainty: 95% percentile intervals from B bootstrap resamples of VEHICLES (vehicle_key: a Sybil ghost
    belongs to its traced attacker), because messages of one vehicle are correlated. Method comparisons: paired
    resamples on identical messages (paired_delta).
"""
import hashlib
import json
import os
import time

import duckdb
import numpy as np
import pandas as pd

SCENARIOS = ["highway_2", "highway_7", "urban_2", "urban_7"]
SEEDS = [0, 1, 2, 3, 4]
RADII = [300, 500]
LEVELS = ["rx100", "rx75", "rx50", "rx25", "rv75", "rv50", "rv25", "rx1"]
RCV_STATS = ["n", "dist_mean", "dist_min", "dist_max"]
CONTENT = ["sender_spd", "sender_acl", "sender_hed", "sender_dist_to_road_edge"]
SEQ = ["dt", "dist", "v_implied", "spd_resid", "acl_resid", "hed_move_resid", "dhed", "pred_err"]
HIST = ["has_prev", "hist_len"]
RANGE = ["r_dist_claim_rsu", "r_range_ratio", "r_out_of_range"]
GROUPS = ["content", "seq", "hist", "rcv", "range"]
EVAL_SETS = ["tune", "in_area", "new_area"]
HOLDOUTS = ["in_area", "new_area"]
SPLIT_OF = {"fit": "Train", "tune": "Train", "in_area": "Validation", "new_area": "Test"}
ID_COLS = ["file", "sender_id", "messageID", "eval_set", "attack_type", "attacker", "vehicle_key"]
FPR_TARGETS = [0.01, 0.05]


def q(p):
    return str(p).replace("\\", "/").replace("'", "''")


def stable_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------------------------------
# Feature sets
# ------------------------------------------------------------------------------------------
def parse_spec(spec):
    g = [x for x in spec.split("+") if x]
    bad = [x for x in g if x not in GROUPS]
    if bad:
        raise ValueError(f"unknown feature groups {bad}; known: {GROUPS}")
    return g


def feature_map(view, spec, level):
    """Ordered (model feature name, table column) pairs. Receiver columns get level-free names (rcv_n, ...), so a
    model trained at one observability level can score data at another (train-full / test-reduced).
    view: 'global' (global table) or 'rsu' (RSU view table). level: one of LEVELS, required iff 'rcv' is used."""
    g = parse_spec(spec)
    pre = "g_" if view == "global" else "r_"
    out = []
    if "content" in g:
        out += [(c, c) for c in CONTENT]
    if "seq" in g:
        out += [(f"seq_{c}", pre + c) for c in SEQ]
    if "hist" in g:
        out += [(f"hist_{c}", pre + c) for c in HIST]
    if "rcv" in g:
        if level not in LEVELS:
            raise ValueError(f"feature set {spec} needs an observability level, got {level}")
        rp = "" if view == "global" else "rr_"
        out += [(f"rcv_{s}", f"{rp}{level}_{s}") for s in RCV_STATS]
    if "range" in g:
        if view != "rsu":
            raise ValueError("range plausibility exists only in RSU views")
        out += [(c, c) for c in RANGE]
    if not out:
        raise ValueError("empty feature set")
    return out


def group_of(name):
    if name.startswith("seq_"):
        return "seq"
    if name.startswith("hist_"):
        return "hist"
    if name.startswith("rcv_"):
        return "rcv"
    if name in RANGE:
        return "range"
    return "content"


# ------------------------------------------------------------------------------------------
# Data access
# ------------------------------------------------------------------------------------------
class Stage2:
    """Read-only access to one scenario of the stage-2 output."""

    def __init__(self, root, scenario):
        self.root, self.sc = root, scenario
        self.d = os.path.join(root, scenario)
        if not os.path.exists(os.path.join(self.d, "audit.json")):
            raise FileNotFoundError(f"no stage-2 output for {scenario} under {root}")
        self.audit = json.load(open(os.path.join(self.d, "audit.json")))
        self.con = duckdb.connect()

    def _files(self, kind, eval_sets):
        splits = sorted({SPLIT_OF[e] for e in eval_sets})
        return "[" + ", ".join(f"'{q(os.path.join(self.d, kind, s + '.parquet'))}'" for s in splits) + "]"

    def query(self, kind, eval_sets, select, where="true"):
        es = ", ".join(f"'{e}'" for e in eval_sets)
        sql = (f"SELECT {select} FROM read_parquet({self._files(kind, eval_sets)}) t "
               f"WHERE t.eval_set IN ({es}) AND ({where})")
        return self.con.execute(sql).df()

    def clients(self, R):
        return json.load(open(os.path.join(self.d, f"clients_R{R}.json")))


def select_features(fmap, alias="t"):
    return ", ".join(f'CAST({alias}."{col}" AS FLOAT) AS "{name}"' for name, col in fmap)


def ids_select(alias="t", extra=()):
    cols = ID_COLS + list(extra)
    return ", ".join(f'{alias}."{c}"' for c in cols)


def xy(df, fmap):
    names = [n for n, _ in fmap]
    return df[names].to_numpy(dtype=np.float32, na_value=np.nan)


# ------------------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------------------
class RankAUC:
    """Weighted AUC (ties count 1/2) for fixed labels and scores and varying row weights: O(n) per weighting after one
    sort. Used for point estimates and for every bootstrap resample."""

    def __init__(self, y, s):
        o = np.argsort(s, kind="mergesort")
        ss = s[o]
        self.o = o
        self.starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]]) if len(ss) else np.array([], dtype=int)
        self.ys = y[o].astype(np.float64)

    def auc(self, w=None):
        if len(self.o) == 0:
            return float("nan")
        ws = np.ones(len(self.o)) if w is None else w[self.o]
        P = np.add.reduceat(ws * self.ys, self.starts)
        N = np.add.reduceat(ws * (1.0 - self.ys), self.starts)
        tp, tn = P.sum(), N.sum()
        if tp <= 0 or tn <= 0:
            return float("nan")
        C = np.cumsum(N) - N
        return float((P * (C + 0.5 * N)).sum() / (tp * tn))


def threshold_at_fpr(y, s, target):
    """Threshold t with FPR(s > t) <= target on these normals (largest admissible FPR)."""
    neg = np.sort(s[y == 0])[::-1]
    if len(neg) == 0:
        return float("nan")
    k = int(np.floor(target * len(neg)))
    return float(neg[k]) if k < len(neg) else float(neg[-1]) - 1e-12


def tpr_at_fpr(y, s, target, w=None):
    """Hold-out TPR at the largest threshold set where the (weighted) FPR stays <= target."""
    w = np.ones(len(y)) if w is None else w
    neg, wn = s[y == 0], w[y == 0]
    pos, wp = s[y == 1], w[y == 1]
    if wn.sum() <= 0 or wp.sum() <= 0:
        return float("nan")
    o = np.argsort(-neg, kind="mergesort")
    ns, nw = neg[o], wn[o]
    # group ties: a threshold can only sit between distinct scores
    starts = np.flatnonzero(np.r_[True, ns[1:] != ns[:-1]])
    gw = np.add.reduceat(nw, starts)
    cum = np.cumsum(gw)                      # weight of negatives with score >= group score
    allowed = target * wn.sum()
    # threshold t = score of group g: flagged negatives are those strictly above t = cum[g-1]
    above = np.r_[0.0, cum[:-1]]
    ok = np.flatnonzero(above <= allowed + 1e-12)
    g = ok[-1]
    t = ns[starts[g]]
    return float(wp[pos > t].sum() / wp.sum())


class RankTPR:
    """tpr_at_fpr for fixed labels and scores and varying row weights, O(n) per weighting after one sort."""

    def __init__(self, y, s, target):
        self.target = target
        neg_idx, pos_idx = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        o = np.argsort(-s[neg_idx], kind="mergesort")
        self.neg = neg_idx[o]
        ns = s[self.neg]
        self.starts = np.flatnonzero(np.r_[True, ns[1:] != ns[:-1]]) if len(ns) else np.array([], dtype=int)
        self.gscore = ns[self.starts] if len(ns) else ns
        po = np.argsort(s[pos_idx], kind="mergesort")
        self.pos = pos_idx[po]
        self.ps = s[self.pos]

    def tpr(self, w=None):
        if len(self.neg) == 0 or len(self.pos) == 0:
            return float("nan")
        wn = np.ones(len(self.neg)) if w is None else w[self.neg]
        wp = np.ones(len(self.pos)) if w is None else w[self.pos]
        tn, tp = wn.sum(), wp.sum()
        if tn <= 0 or tp <= 0:
            return float("nan")
        gw = np.add.reduceat(wn, self.starts)
        above = np.r_[0.0, np.cumsum(gw)[:-1]]
        g = np.flatnonzero(above <= self.target * tn + 1e-12)[-1]
        t = self.gscore[g]
        k = np.searchsorted(self.ps, t, side="right")
        return float(wp[k:].sum() / tp)


def confusion_at(y, s, thr):
    p = s > thr
    tp = int(np.sum(p & (y == 1)))
    fp = int(np.sum(p & (y == 0)))
    fn = int(np.sum(~p & (y == 1)))
    tn = int(np.sum(~p & (y == 0)))
    rec = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (tp and prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "recall": rec, "fpr": fpr, "precision": prec, "f1": f1}


def average_precision(y, s):
    o = np.argsort(-s, kind="mergesort")
    ys = y[o]
    ss = s[o]
    npos = ys.sum()
    if npos == 0:
        return float("nan")
    # step-wise AP over distinct thresholds (ties scored together), as in sklearn
    last = np.r_[ss[1:] != ss[:-1], True]
    tps = np.cumsum(ys)[last]
    fps = np.cumsum(1 - ys)[last]
    prec = tps / (tps + fps)
    rec = tps / npos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def cluster_codes(clusters):
    _, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    return inv, int(inv.max()) + 1 if len(inv) else 0


def bootstrap_weights(codes, K, n_boot, seed):
    """Yields row weights for n_boot vehicle-level resamples (each vehicle drawn K times with replacement)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, K, K), minlength=K).astype(np.float64)
        yield cnt[codes]


def ci(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    if len(v) == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def evaluate_set(y, s, clusters, thr, n_boot, seed, row_w=None):
    """Main metrics on one evaluation set (the seed's sampled rows) with vehicle-level bootstrap intervals.
    row_w: optional row weights (e.g. receptions per message for reception-level metrics); default 1."""
    y = np.asarray(y, dtype=np.int8)
    s = np.asarray(s, dtype=np.float64)
    rw = np.ones(len(y)) if row_w is None else np.asarray(row_w, dtype=np.float64)
    ra = RankAUC(y, s)
    rt = RankTPR(y, s, 0.01)
    out = {"n": int(len(y)), "n_attack": int(y.sum()), "n_vehicles": int(len(set(clusters))),
           "auc": ra.auc(None if row_w is None else rw), "ap": average_precision(y, s) if row_w is None else None}
    for t in FPR_TARGETS:
        out[f"tpr_at_fpr{int(t * 100)}"] = tpr_at_fpr(y, s, t, None if row_w is None else rw)
    if row_w is None:
        out["at_threshold"] = {"threshold": thr["fpr1"], **confusion_at(y, s, thr["fpr1"])}
        out["at_threshold_fpr5"] = {"threshold": thr["fpr5"], **confusion_at(y, s, thr["fpr5"])}
    else:
        out["weighted_rows"] = float(rw.sum())
    if n_boot:
        codes, K = cluster_codes(clusters)
        pred = (s > thr["fpr1"]).astype(np.float64)
        yb = y.astype(np.float64)
        bs = {"auc": [], "recall": [], "fpr": [], "tpr_at_fpr1": []}
        for w in bootstrap_weights(codes, K, n_boot, seed):
            w = w * rw
            bs["auc"].append(ra.auc(w))
            wp, wn = (w * yb).sum(), (w * (1 - yb)).sum()
            bs["recall"].append((w * yb * pred).sum() / wp if wp else np.nan)
            bs["fpr"].append((w * (1 - yb) * pred).sum() / wn if wn else np.nan)
            bs["tpr_at_fpr1"].append(rt.tpr(w))
        out["ci95"] = {k: ci(v) for k, v in bs.items()}
        out["n_boot"] = n_boot
    return out


def per_type(y, s, types, thr):
    """Every attack type against every normal of the set (all rows, not only the sampled ones)."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    types = np.asarray(types)
    neg = y == 0
    res = {"normal": {"n": int(neg.sum()), "fpr": float(np.mean(s[neg] > thr["fpr1"])) if neg.any() else float("nan")}}
    sn = s[neg]
    for t in sorted(set(types[y == 1])):
        m = (types == t) & (y == 1)
        yy = np.r_[np.zeros(len(sn), dtype=np.int8), np.ones(m.sum(), dtype=np.int8)]
        ss = np.r_[sn, s[m]]
        res[t] = {"n": int(m.sum()), "auc": RankAUC(yy, ss).auc(), "detection_rate": float(np.mean(s[m] > thr["fpr1"])),
                  "detection_rate_fpr5": float(np.mean(s[m] > thr["fpr5"]))}
    return res


def thresholds(y_tune, s_tune):
    return {"fpr1": threshold_at_fpr(np.asarray(y_tune), np.asarray(s_tune, dtype=np.float64), 0.01),
            "fpr5": threshold_at_fpr(np.asarray(y_tune), np.asarray(s_tune, dtype=np.float64), 0.05)}


def evaluate_all(pred, n_boot, seed, extra_subsets=None, thr=None, row_w_col=None):
    """pred: DataFrame with eval_set, attacker, score, keep, vehicle_key, attack_type for every scored row.
    Threshold from the tune set (sampled rows) unless given (thr, e.g. from the source scenario in a transfer);
    main metrics per evaluation set on sampled rows; per-type metrics on all rows.
    extra_subsets: {name: (eval_set, boolean mask over pred)} evaluated like the main sets.
    row_w_col: also report row-weighted main metrics (key '<set>@weighted'), e.g. receptions per message."""
    if thr is None:
        tune = pred[(pred.eval_set == "tune") & pred.keep]
        thr = thresholds(tune.attacker.to_numpy(), tune.score.to_numpy())
    res = {"thresholds_from_tune": thr, "sets": {}}
    for e in EVAL_SETS:
        d = pred[pred.eval_set == e]
        if not len(d):
            continue
        k = d[d.keep]
        res["sets"][e] = evaluate_set(k.attacker.to_numpy(), k.score.to_numpy(), k.vehicle_key.to_numpy(), thr,
                                      n_boot if e in HOLDOUTS else 0, stable_seed("boot", e, seed))
        res["sets"][e]["per_type_all_rows"] = per_type(d.attacker.to_numpy(), d.score.to_numpy(),
                                                       d.attack_type.to_numpy(), thr)
        if row_w_col:
            res["sets"][e + "@weighted"] = evaluate_set(k.attacker.to_numpy(), k.score.to_numpy(),
                                                        k.vehicle_key.to_numpy(), thr, n_boot if e in HOLDOUTS else 0,
                                                        stable_seed("bootw", e, seed), row_w=k[row_w_col].to_numpy())
    for name, (e, mask) in (extra_subsets or {}).items():
        k = pred[mask & (pred.eval_set == e) & pred.keep]
        if len(k) and k.attacker.nunique() == 2:
            res["sets"][name] = evaluate_set(k.attacker.to_numpy(), k.score.to_numpy(), k.vehicle_key.to_numpy(), thr,
                                             n_boot, stable_seed("boot", name, seed))
    return res


def paired_delta(y, s1, s2, clusters, n_boot, seed):
    """Paired vehicle-level bootstrap of AUC(s1) - AUC(s2) on identical messages."""
    y = np.asarray(y, dtype=np.int8)
    a, b = RankAUC(y, np.asarray(s1, dtype=np.float64)), RankAUC(y, np.asarray(s2, dtype=np.float64))
    codes, K = cluster_codes(clusters)
    d = [a.auc(w) - b.auc(w) for w in bootstrap_weights(codes, K, n_boot, seed)]
    return {"delta_auc": a.auc() - b.auc(), "ci95": ci(d), "n_boot": n_boot}


# ------------------------------------------------------------------------------------------
# Results
# ------------------------------------------------------------------------------------------
def config_id(**kw):
    return "__".join(f"{k}={kw[k]}" for k in sorted(kw))


def result_path(out, exp, sc, cid):
    return os.path.join(out, exp, sc, cid + ".json")


def versions():
    v = {"numpy": np.__version__, "pandas": pd.__version__, "duckdb": duckdb.__version__}
    for mod in ("xgboost", "sklearn", "torch", "flwr"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            pass
    return v


PRED_COLS = ["eval_set", "file", "sender_id", "messageID", "attack_type", "attacker", "vehicle_key", "keep", "score",
             "route_model", "route_fallback", "client", "pol_matched", "pol_single", "n_receptions"]


def save_predictions(out, exp, sc, name, pred, extra_cols=()):
    """Scored rows for paired comparisons; returns the path relative to out."""
    pp = os.path.join(out, "predictions", exp, sc, name + ".parquet")
    os.makedirs(os.path.dirname(pp), exist_ok=True)
    cols = [c for c in PRED_COLS + list(extra_cols) if c in pred.columns]
    p2 = pred[cols].copy()
    for c in p2.columns:
        if c == "score" or c.startswith("score__"):
            p2[c] = p2[c].astype(np.float32)
    p2.to_parquet(pp, index=False)
    return os.path.relpath(pp, out)


def save_result(out, exp, sc, cid, obj, pred=None, fp=None, artifacts=(), extra_cols=()):
    """Writes the result JSON last (atomically), after every artifact it lists, together with the fingerprint of
    the code, inputs and configuration that produced it."""
    p = result_path(out, exp, sc, cid)
    obj.setdefault("versions", versions())
    os.makedirs(os.path.dirname(p), exist_ok=True)
    arts = list(artifacts)
    if pred is not None:
        obj["predictions"] = save_predictions(out, exp, sc, cid, pred, extra_cols)
        arts.append(obj["predictions"])
    obj["artifacts"] = sorted(set(arts))
    if fp is not None:
        obj["fingerprint"], obj["fingerprint_hash"] = fp
    obj["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = p + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1, default=_json_default)
    os.replace(tmp, p)


# ------------------------------------------------------------------------------------------
# Fingerprints: a finished configuration is reused only if code, inputs, configuration and artifacts all match
# ------------------------------------------------------------------------------------------
CODE_FILES = ("s3lib.py", "stage3_trees.py", "stage3_fl.py")
_HCACHE = {}


def file_hash(path):
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _HCACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _HCACHE[key] = h.hexdigest()
    return _HCACHE[key]


def code_hash(files=CODE_FILES):
    here = os.path.dirname(os.path.abspath(__file__))
    missing = [f for f in files if not os.path.exists(os.path.join(here, f))]
    if missing:
        raise RuntimeError(f"code files missing next to s3lib.py: {missing}")
    return {f: file_hash(os.path.join(here, f)) for f in files}


STAGE2_RECORDS = ("audit.json", "clients_R300.json", "clients_R500.json")
STAGE2_TABLES = ("global", "rsu_R300", "rsu_R500", "routing_R300", "routing_R500")
STAGE2_WINDOWS = ("windows_R300", "windows_R500")
STAGE2_SPLITS = ("Train", "Validation", "Test")


def stage2_identity(S, windows=False):
    """Content identity of the stage-2 inputs of a scenario: SHA-256 of the identity records AND of every input table a
    result can read (all Parquet files of the global, RSU-view and routing tables; with windows=True also the window
    tables and their audit). Every file must exist. A changed value in any table changes the identity, so a result
    computed from other data is never reused. (Hashes are cached per process by path, size and modification time.)"""
    names = list(STAGE2_RECORDS) + [f"{k}/{s}.parquet" for k in STAGE2_TABLES for s in STAGE2_SPLITS]
    if windows:
        names += ["windows_audit.json"] + [f"{k}/{s}.parquet" for k in STAGE2_WINDOWS for s in STAGE2_SPLITS]
    missing = [n for n in names if not os.path.exists(os.path.join(S.d, n))]
    if missing:
        raise FileNotFoundError(f"stage-2 input of {S.sc} incomplete under {S.d}: missing {missing}")
    return {n: file_hash(os.path.join(S.d, n)) for n in names}


def fingerprint(S, config, windows=False, code=CODE_FILES):
    """code: the scripts the result depends on (tree results do not depend on stage3_fl.py)."""
    d = {"code": code_hash(code), "stage2": stage2_identity(S, windows), "attacks": sorted(S.audit["attacks"]),
         "config": config}
    return d, hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def done(out, exp, sc, cid, fp=None, verbose=True):
    """True only if the result exists, was produced with the same fingerprint, and every artifact it lists
    (predictions, models) still exists. A stale result is recomputed and overwritten."""
    p = result_path(out, exp, sc, cid)
    if not os.path.exists(p):
        return False
    try:
        r = json.load(open(p))
    except Exception:
        return False
    why = None
    if fp is not None and r.get("fingerprint_hash") != fp[1]:
        why = "fingerprint differs (code, inputs or configuration changed)"
    elif any(not os.path.exists(os.path.join(out, a)) for a in r.get("artifacts", [])):
        why = "an artifact is missing"
    elif r.get("predictions") and not os.path.exists(os.path.join(out, r["predictions"])):
        why = "the predictions file is missing"
    if why and verbose:
        print(f"stale result {exp}/{sc}/{cid}: {why}; recomputing", flush=True)
    return why is None


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
