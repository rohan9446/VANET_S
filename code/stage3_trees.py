#!/usr/bin/env python3
"""
stage3_trees.py - tree-model experiments of the JDSIS #12314 revision on the stage-2 tables (stage2_build 1.1/1.2).

Experiments (revision plan v3.2, section 8; definitions 7.1-7.9):
  hparams  XGBoost depth and number of trees, chosen once per scenario on the TUNE set (B2, R = 300 m, RSU view,
           all RSU-local reports, seed 0) and frozen for every tree model of that scenario. Leave-one-attack-out
           selects its own hyperparameters per held-out attack, with that attack removed from training AND tune.
  X7       Baselines on identical training data (training population and weights from stage 2):
             B1  local-only: one model per client; each scored message goes to the B1 route of stage 2
                 (nearest hearing client on its own view; fallback: nearest client's model on the primary view);
             B2  centralized: one model on all client views (weights 1/m_train);
             B3  centralized bagging: k models on k random equal-size shards of the same views, sharded by message,
                 soft voting weighted by shard weight; k = number of clients;
             B4  one-shot federated ensemble: the k client models of B1, soft voting weighted by client weight,
                 broadcast to every RSU;
             B2-global (oracle): global view, all receivers, same messages.
           R = 300 and 500 m, 5 seeds, cost table (bytes; training, prediction and metric times measured
           separately). Saves B2 and B2-global models.
  X3       Shortcut and feature tests: file-matched vs single-file normals (2 x 2, global view); feature groups
           incl. without receiver features, history-availability only, no history-derived signals; permutation
           importance (feature groups and single features) of the X7 B2 and B2-global models.
  X5       Receiver observability: RSU-local reports at every level (and none), matched train/test levels and
           train-full / test-reduced, for B2 and B4 at R = 300 m.
  X6       Partitions on the global view with the same messages: RSU coverage (overlapping, weights 1/m), grid
           (cells of side sqrt(2)*R), K-Means (k = number of RSU clients, and 4/8/16; fit on fit positions only),
           random IID and Dirichlet label skew (alpha 0.1, 0.5); local models, one-shot ensemble, heterogeneity.
           A client whose training rows hold one class only gets a constant predictor of that class (XGBoost's
           logistic loss cannot be fit on one class).
  X2       Pipeline ablation on identical messages (global view): (a) one row per RECEPTION, i.e. every message's
           row repeated once per receiver (explicitly expanded, so row subsampling acts on receptions); (b)
           deduplicated, raw fields; (c) + receiver aggregates; (d) + sequence features, no receiver features;
           (e) full. Message-level and reception-weighted metrics.
  X9       Leave-one-attack-out (B2, definition 7.4; hyperparameters, fitting and threshold without the attack)
           and cross-scenario transfer of the saved X7 models.

Every result is one JSON file plus the scored rows (parquet) of every evaluated method or policy, for paired
comparisons. A finished configuration is reused only if its fingerprint (code, stage-2 inputs, attack scope,
configuration incl. hyperparameters and bootstrap count) matches and every artifact it lists exists; use a fresh
--out directory for the final run. Scored populations are checked: every expected message gets exactly one
finite score.

Usage (cluster):
  python stage3_trees.py --stage2 stage2 --out results_final --exp hparams
  python stage3_trees.py --stage2 stage2 --out results_final --exp X7 X3 X2 X5 X6 X9
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import s3lib as L

VERSION = "1.1.1"
RSU_FULL = "content+seq+hist+rcv+range"
GLOBAL_FULL = "content+seq+hist+rcv"
LEVEL = "rx100"
MIN_PARTITION_CLIENT = 100
HP_GRID = [4, 6, 8]
EK = ["eval_set", "file", "sender_id", "messageID"]


class Ctx:
    def __init__(self, a):
        self.stage2, self.out, self.n_boot, self.threads = a.stage2, a.out, a.n_boot, a.threads
        self.device, self.force, self.seeds, self.radii = a.device, a.force, a.seeds, a.radii
        self.max_trees = a.max_trees


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


CODE = ("s3lib.py", "stage3_trees.py")      # the code a tree result depends on (stage3_fl.py edits do not invalidate it)


def fingerprint(S, config, windows=False):
    return L.fingerprint(S, config, windows, CODE)


# ------------------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------------------
class ConstantModel:
    """Training rows of one class only: XGBoost's logistic loss cannot be fit (base_score must be in (0, 1)), so the
    model predicts the only label it has seen. Used only where single-class clients are allowed (X6 partitions)."""

    def __init__(self, value):
        self.value = float(value)

    def inplace_predict(self, X):
        return np.full(len(X), self.value)


def class_balanced(y, w):
    w1, w0 = w[y == 1].sum(), w[y == 0].sum()
    if w1 <= 0 or w0 <= 0:
        return w.copy()
    tot = w1 + w0
    return np.where(y == 1, w * tot / (2 * w1), w * tot / (2 * w0))


def xgb_params(hp, seed, ctx):
    return {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "max_depth": hp["max_depth"],
            "eta": hp["eta"], "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1, "seed": seed,
            "nthread": ctx.threads, "device": ctx.device, "verbosity": 0}


def train_xgb(X, y, w, hp, seed, ctx):
    """Returns (model, training seconds). One-class training rows give a ConstantModel."""
    t0 = time.time()
    if len(y) == 0:
        raise ValueError("empty training set")
    if y.min() == y.max():
        return ConstantModel(y[0]), time.time() - t0
    d = xgb.DMatrix(X, label=y, weight=class_balanced(y, w), missing=np.nan, nthread=ctx.threads)
    bst = xgb.train(xgb_params(hp, seed, ctx), d, num_boost_round=hp["n_trees"])
    return bst, time.time() - t0


def predict(bst, X):
    if len(X) == 0:
        return np.zeros(0)
    return np.asarray(bst.inplace_predict(X), dtype=np.float64)


def model_bytes(bst):
    return 8 if isinstance(bst, ConstantModel) else len(bst.save_raw("ubj"))


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------
def feat_sql(view, spec, level, alias="t"):
    """Feature SELECT list. level 'none' (receiver group requested, but no report available): rcv_n = 0 and the
    distance statistics missing, as at an RSU that receives no reports."""
    if "rcv" in L.parse_spec(spec) and level == "none":
        fm = L.feature_map(view, spec, "rx100")
        parts = []
        for name, col in fm:
            if name == "rcv_n":
                parts.append('CAST(0 AS FLOAT) AS "rcv_n"')
            elif name.startswith("rcv_"):
                parts.append(f'CAST(NULL AS FLOAT) AS "{name}"')
            else:
                parts.append(f'CAST({alias}."{col}" AS FLOAT) AS "{name}"')
        return fm, ", ".join(parts)
    fm = L.feature_map(view, spec, level if "rcv" in L.parse_spec(spec) else None)
    return fm, L.select_features(fm, alias)


IDS = "t.file, t.sender_id, t.messageID, t.eval_set, t.attack_type, t.attacker, t.vehicle_key"


def _files(S, kind):
    return "[" + ", ".join(f"'{L.q(os.path.join(S.d, kind, s + '.parquet'))}'" for s in ("Train", "Validation", "Test")) + "]"


def rsu_train(S, R, seed, fsql, where="true"):
    return S.query(f"rsu_R{R}", ["fit"], f"{IDS}, t.rsu_id, t.wtrain_s{seed} AS w, {fsql}",
                   f"t.train_s{seed} AND ({where})")


def rsu_eval(S, R, seed, fsql, where="true"):
    return S.query(f"rsu_R{R}", L.EVAL_SETS, f"{IDS}, t.keep_s{seed} AS keep, t.rsu_id, {fsql}",
                   f"t.is_primary AND ({where})")


def routing_rows(S, R, seed):
    return S.con.execute(f"SELECT eval_set, file, sender_id, messageID, b1_model_rsu, b1_view_rsu FROM "
                         f"read_parquet({_files(S, f'routing_R{R}')}) WHERE seed = {seed}").df()


def b1_eval(S, R, seed, fsql):
    sql = f"""SELECT {IDS}, r.keep, r.b1_model_rsu AS route_model, r.b1_fallback AS route_fallback, {fsql}
              FROM read_parquet({_files(S, f'routing_R{R}')}) r JOIN read_parquet({_files(S, f'rsu_R{R}')}) t
                ON t.eval_set = r.eval_set AND t.file = r.file AND t.sender_id = r.sender_id AND t.messageID = r.messageID
               AND t.rsu_id = r.b1_view_rsu
              WHERE r.seed = {seed}"""
    return S.con.execute(sql).df()


def glob_train(S, fsql, where, extra=""):
    return S.query("global", ["fit"], f"{IDS}{extra}, {fsql}", where)


def glob_eval(S, seed, fsql, where="t.sel_matched", extra=""):
    return S.query("global", L.EVAL_SETS, f"{IDS}, t.keep_s{seed} AS keep{extra}, {fsql}", where)


def names(fm):
    return [n for n, _ in fm]


def X_of(df, fm):
    return df[names(fm)].to_numpy(dtype=np.float32, na_value=np.nan)


def finish(pred):
    pred["keep"] = pred["keep"].astype(bool)
    return pred


def _key_col(x):
    """One key column in a canonical type: integers as int64 (also integral floats), anything else as str."""
    v = x.to_numpy()
    if v.dtype.kind in "iu":
        return v.astype(np.int64)
    if v.dtype.kind == "f" and np.isfinite(v).all() and np.array_equal(v, np.round(v)):
        return v.astype(np.int64)
    return x.astype(str).to_numpy()


def _sorted_keys(df):
    k = pd.DataFrame({c: _key_col(df[c]) for c in EK})
    return k.sort_values(EK, kind="mergesort").reset_index(drop=True)


_KEYS = {}


def expected_keys(S, where="t.sel_matched"):
    """The exact messages a scorer must score: the keys (eval_set, file, sender_id, messageID) of the global table
    under a selection, in the tune and hold-out sets, sorted. The default selection is cached per scenario."""
    ck = (S.d, where)
    if ck in _KEYS:
        return _KEYS[ck]
    df = S.con.execute(f"SELECT t.eval_set, t.file, t.sender_id, t.messageID FROM read_parquet({_files(S, 'global')}) t "
                       f"WHERE ({where}) AND t.eval_set IN ('tune', 'in_area', 'new_area')").df()
    keys = _sorted_keys(df)
    if keys.duplicated().any():
        raise RuntimeError(f"{S.sc}: duplicated message keys in the global table under {where}")
    if where == "t.sel_matched":
        _KEYS.clear()
        _KEYS[ck] = keys
    return keys


def check_scored(pred, what, expected):
    """Every scored row is one message (no duplicate keys) with a finite score, and the scored messages are EXACTLY
    the expected ones: the sorted key tables (eval_set, file, sender_id, messageID) must be identical. A count match
    is not enough (one message replaced by another keeps the count)."""
    if not isinstance(expected, pd.DataFrame):
        raise TypeError(f"{what}: check_scored needs the table of expected keys, not a count")
    if not np.isfinite(pred.score.to_numpy(dtype=np.float64)).all():
        raise RuntimeError(f"{what}: {int((~np.isfinite(pred.score.to_numpy(dtype=np.float64))).sum())} rows without a finite score")
    got = _sorted_keys(pred)
    if got.duplicated().any():
        raise RuntimeError(f"{what}: {int(got.duplicated().sum())} messages scored more than once")
    exp = expected if list(expected.columns) == EK and expected.index.equals(pd.RangeIndex(len(expected))) else _sorted_keys(expected)
    if len(got) == len(exp) and all(np.array_equal(got[c].to_numpy(), exp[c].to_numpy()) for c in EK):
        return
    m = exp.merge(got, on=EK, how="outer", indicator=True)
    raise RuntimeError(f"{what}: scored population differs from the expected one "
                       f"({int((m._merge == 'left_only').sum())} missing, {int((m._merge == 'right_only').sum())} extra; "
                       f"{len(got)} scored, {len(exp)} expected)")


# ------------------------------------------------------------------------------------------
# Hyperparameters (fingerprinted)
# ------------------------------------------------------------------------------------------
def hp_config(ctx, exclude_attack=None):
    return {"what": "hparams", "grid_depth": HP_GRID, "eta": 0.1, "max_trees": ctx.max_trees, "early_stopping": 50,
            "selected_on": "tune (sampled rows, primary views), B2, R=300, RSU view, rx100 local reports, seed 0",
            "exclude_attack": exclude_attack, "device": ctx.device, "version": VERSION}


def hp_path(ctx, sc, exclude_attack=None):
    return os.path.join(ctx.out, "hparams", f"{sc}.json" if exclude_attack is None else f"{sc}__loao__{exclude_attack}.json")


def select_hp(ctx, S, exclude_attack=None, compute=True):
    """Hyperparameters chosen on the tune set; with exclude_attack, that attack is removed from training and tune."""
    fp = fingerprint(S, hp_config(ctx, exclude_attack))
    p = hp_path(ctx, S.sc, exclude_attack)
    if os.path.exists(p) and not (ctx.force and compute):     # --force recomputes hparams only where they are computed
        hp = json.load(open(p))
        if hp.get("fingerprint_hash") == fp[1]:
            return hp
        log(f"{S.sc}: hyperparameters {os.path.basename(p)} are stale")
    if not compute:
        raise SystemExit(f"{p} missing or stale: run --exp hparams first (with the same --out)")
    fm, fs = feat_sql("rsu", RSU_FULL, LEVEL)
    ex = "true" if exclude_attack is None else f"t.attack_type <> '{exclude_attack}'"
    tr = rsu_train(S, 300, 0, fs, ex)
    ev = rsu_eval(S, 300, 0, fs, f"t.eval_set = 'tune' AND t.keep_s0 AND {ex}")
    dtr = xgb.DMatrix(X_of(tr, fm), label=tr.attacker.to_numpy(),
                      weight=class_balanced(tr.attacker.to_numpy(), tr.w.to_numpy()), missing=np.nan, nthread=ctx.threads)
    dtu = xgb.DMatrix(X_of(ev, fm), label=ev.attacker.to_numpy(), missing=np.nan, nthread=ctx.threads)
    grid = {}
    for depth in HP_GRID:
        hp = {"max_depth": depth, "eta": 0.1, "n_trees": ctx.max_trees}
        bst = xgb.train(xgb_params(hp, 0, ctx), dtr, num_boost_round=ctx.max_trees, evals=[(dtu, "tune")],
                        early_stopping_rounds=50, verbose_eval=False)
        grid[depth] = {"tune_auc": float(bst.best_score), "n_trees": int(bst.best_iteration) + 1}
    best = max(grid, key=lambda d: (grid[d]["tune_auc"], -d))
    out = {"scenario": S.sc, "max_depth": best, "eta": 0.1, "n_trees": grid[best]["n_trees"], "grid": grid,
           "exclude_attack": exclude_attack, "train_views": int(len(tr)), "tune_rows": int(len(ev)),
           "tune_attack_types": sorted(set(ev.attack_type)), "stage3_trees_version": VERSION,
           "fingerprint": fp[0], "fingerprint_hash": fp[1]}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p + ".tmp", "w"), indent=1, default=L._json_default)
    os.replace(p + ".tmp", p)
    log(f"{S.sc}: hyperparameters{'' if exclude_attack is None else ' without ' + exclude_attack}: depth {best}, "
        f"{out['n_trees']} trees (tune AUC {grid[best]['tune_auc']:.5f})")
    return out


def hp_core(hp):
    return {k: hp.get(k) for k in ("max_depth", "eta", "n_trees", "fingerprint_hash")}


def exp_hparams(ctx, sc):
    select_hp(ctx, L.Stage2(ctx.stage2, sc))


def get_hp(ctx, S, recorded_settings=False):
    """The tuned hyperparameters; raises if missing or stale. recorded_settings: check the file against the device and
    tree limit it was computed with (used by stage3_fl.py's B5, whose own --device refers to the neural models)."""
    if not recorded_settings:
        return select_hp(ctx, S, compute=False)
    p = hp_path(ctx, S.sc)
    if not os.path.exists(p):
        raise SystemExit(f"{p} missing: run stage3_trees.py --exp hparams first (with the same --out)")
    c = json.load(open(p)).get("fingerprint", {}).get("config", {})
    c2 = copy.copy(ctx)
    c2.device, c2.max_trees, c2.force = c.get("device"), c.get("max_trees"), False
    return select_hp(c2, S, compute=False)


# ------------------------------------------------------------------------------------------
# RSU-view suite: B1, B2, B3, B4
# ------------------------------------------------------------------------------------------
def client_models(ctx, tr, fm, hp, seed):
    models, info = {}, []
    X, y, w = X_of(tr, fm), tr.attacker.to_numpy(), tr.w.to_numpy()
    for c, idx in tr.groupby("rsu_id").indices.items():
        bst, sec = train_xgb(X[idx], y[idx], w[idx], hp, L.stable_seed("client", c, seed), ctx)
        models[c] = bst
        info.append({"client": c, "views": int(len(idx)), "weight": float(w[idx].sum()), "attack_views": int(y[idx].sum()),
                     "train_seconds": round(sec, 3)})
    for c in info:
        c["model_bytes"] = model_bytes(models[c["client"]])
    return models, info


def shard_by_message(tr, k, seed):
    """k random equal-size shards of the messages (sizes differ by at most one); every view of a message goes to
    the shard of its message."""
    msgs = tr[["file", "sender_id", "messageID"]].drop_duplicates().reset_index(drop=True)
    msgs["shard"] = np.random.default_rng(seed).permutation(len(msgs)) % k
    return tr.merge(msgs, on=["file", "sender_id", "messageID"])


def vote(models, weights, X):
    tot = sum(weights.values())
    s = np.zeros(len(X))
    for c, bst in models.items():
        s += weights[c] * predict(bst, X)
    return s / tot


def suite_config(ctx, hp, exp, R, seed, spec, level, m, le, tag, where_train, where_eval):
    return {"exp": exp, "method": m, "R": R, "seed": seed, "fs": spec, "train_level": level or "none",
            "test_level": le or "none", "tag": tag, "hp": hp_core(hp), "n_boot": ctx.n_boot, "device": ctx.device,
            "where_train": where_train, "where_eval": where_eval}


def suite_cid(m, R, seed, spec, level, le, tag):
    return L.config_id(method=m, R=R, seed=seed, fs=spec, train_level=level or "none", test_level=le or "none", **tag)


def run_rsu_suite(ctx, S, hp, exp, R, seed, spec, level, methods, eval_levels=None, tag=None, where_train="true",
                  where_eval="true", save_models=False):
    """Train the requested methods once and evaluate them at one or several observability levels."""
    sc = S.sc
    eval_levels = eval_levels or [level]
    tag = dict(tag or {})
    cids = {(m, le): suite_cid(m, R, seed, spec, level, le, tag) for m in methods for le in eval_levels}
    fps = {k: fingerprint(S, suite_config(ctx, hp, exp, R, seed, spec, level, k[0], k[1], tag, where_train, where_eval))
           for k in cids}
    todo = {k: v for k, v in cids.items() if ctx.force or not L.done(ctx.out, exp, sc, v, fps[k])}
    if not todo:
        return
    fm, fs = feat_sql("rsu", spec, level)
    tr = rsu_train(S, R, seed, fs, where_train)
    X, y, w = X_of(tr, fm), tr.attacker.to_numpy(), tr.w.to_numpy()
    train_vehicles = set(tr.vehicle_key)
    clients = sorted(tr.rsu_id.unique())
    k = len(clients)
    common = {"exp": exp, "scenario": sc, "R": R, "seed": seed, "feature_set": spec, "train_level": level or "none",
              "features": names(fm), "hparams": hp_core(hp), "stage3_trees_version": VERSION, **tag,
              "train": {"views": int(len(tr)), "messages": int(tr[["file", "sender_id", "messageID"]].drop_duplicates().shape[0]),
                        "weight": float(w.sum()), "attack_weight": float(w[y == 1].sum()), "clients": k}}
    need = {m for m, _ in todo}
    models, train_s, arts = {}, {}, {}
    if "B2" in need:
        models["B2"], train_s["B2"] = train_xgb(X, y, w, hp, seed, ctx)
        if save_models:
            d = os.path.join(ctx.out, "models", exp, sc)
            os.makedirs(d, exist_ok=True)
            mp = os.path.join(d, cids[("B2", eval_levels[0])] + ".ubj")
            models["B2"].save_model(mp)
            arts["B2"] = [os.path.relpath(mp, ctx.out)]
    cinfo = None
    if need & {"B1", "B4"}:
        models["clients"], cinfo = client_models(ctx, tr, fm, hp, seed)
        if set(models["clients"]) != set(clients):
            raise RuntimeError(f"{sc} R{R} s{seed}: client models {sorted(models['clients'])} differ from clients {clients}")
        train_s["B1"] = train_s["B4"] = sum(c["train_seconds"] for c in cinfo)
    if "B3" in need:
        trs = shard_by_message(tr, k, L.stable_seed("B3", sc, R, seed))
        sh, sw, tsec = {}, {}, 0.0
        Xs, ys, ws = X_of(trs, fm), trs.attacker.to_numpy(), trs.w.to_numpy()
        for j, idx in trs.groupby("shard").indices.items():
            sh[j], sec = train_xgb(Xs[idx], ys[idx], ws[idx], hp, L.stable_seed("shard", j, seed), ctx)
            sw[j] = float(ws[idx].sum())
            tsec += sec
        models["B3"], models["B3w"] = sh, sw
        train_s["B3"] = tsec
    # model sizes, measured outside every timer
    msize = {}
    if "B2" in models:
        msize["B2"] = model_bytes(models["B2"])
    if "B3" in models:
        msize["B3"] = sum(model_bytes(b) for b in models["B3"].values())
    if cinfo:
        msize["B4"] = sum(c["model_bytes"] for c in cinfo)
    nfeat = len(fm)
    # expected messages: the global selection (where_eval may only use columns shared by the RSU and global tables)
    exp_keys = expected_keys(S) if where_eval == "true" else expected_keys(S, f"t.sel_matched AND ({where_eval})")
    rt_exp = routing_rows(S, R, seed) if "B1" in need else None
    for le in eval_levels:
        _, fse = feat_sql("rsu", spec, le)
        ev = rsu_eval(S, R, seed, fse, where_eval)
        Xe = X_of(ev, fm)
        unseen = {"in_area_unseen_vehicles": ("in_area", ~ev.vehicle_key.isin(train_vehicles))}
        for m in [m for m in methods if (m, le) in todo]:
            res = dict(common, method=m, test_level=le or "none")
            if m == "B1":
                rv = b1_eval(S, R, seed, fse)
                bad = rv.route_model.isna() | ~rv.route_model.isin(list(models["clients"]))
                if bad.any():
                    raise RuntimeError(f"{sc} R{R} s{seed} B1: {int(bad.sum())} rows routed to no model or to an unknown model")
                Xr = X_of(rv, fm)
                sc_ = np.full(len(rv), np.nan)
                ti = time.time()
                for c, idx in rv.groupby("route_model").indices.items():
                    sc_[idx] = predict(models["clients"][c], Xr[idx])
                pt = time.time() - ti
                pred = finish(rv.assign(score=sc_))
                check_scored(pred, f"{sc} R{R} s{seed} B1 (routing table)", rt_exp)
                check_scored(pred, f"{sc} R{R} s{seed} B1", exp_keys)
                tm = time.time()
                subs = {f"{e}_nonfallback": (e, ~pred.route_fallback.astype(bool)) for e in L.HOLDOUTS}
                subs["in_area_unseen_vehicles"] = ("in_area", ~pred.vehicle_key.isin(train_vehicles))
                res["metrics"] = L.evaluate_all(pred, ctx.n_boot, seed, subs)
                res["routing"] = {e: {"fallback_share": float(pred[pred.eval_set == e].route_fallback.mean())}
                                  for e in L.EVAL_SETS}
                res["per_client_in_area"] = per_client(pred, "route_model", "in_area")
                res["clients"] = cinfo
                res["cost"] = {"upload_bytes": 0, "rounds": 0, "note": "no communication in training; at fallback the "
                               "routed client's model is shared with the scoring RSU",
                               "model_bytes_mean": float(np.mean([c["model_bytes"] for c in cinfo])),
                               "inference_us_per_message": pt / max(len(rv), 1) * 1e6}
            else:
                ti = time.time()
                if m == "B2":
                    s = predict(models["B2"], Xe)
                elif m == "B4":
                    s = vote(models["clients"], {c["client"]: c["weight"] for c in cinfo}, Xe)
                else:
                    s = vote(models["B3"], models["B3w"], Xe)
                pt = time.time() - ti
                pred = finish(ev.assign(score=s))
                check_scored(pred, f"{sc} R{R} s{seed} {m}", exp_keys)
                tm = time.time()
                res["metrics"] = L.evaluate_all(pred, ctx.n_boot, seed, unseen)
                if m == "B2":
                    cost = {"rounds": 0, "upload_bytes": int(len(tr) * (4 * nfeat + 1)), "model_bytes": msize["B2"],
                            "download_bytes_per_rsu": msize["B2"],
                            "upload_note": "every client uploads its training views (float32 features + label)"}
                elif m == "B4":
                    cost = {"rounds": 1, "upload_bytes": msize["B4"], "download_bytes_per_rsu": msize["B4"],
                            "model_bytes": msize["B4"], "upload_note": "one model upload per client; all k models broadcast"}
                    res["clients"] = cinfo
                else:
                    cost = {"rounds": 0, "upload_bytes": int(len(tr) * (4 * nfeat + 1)), "model_bytes": msize["B3"],
                            "download_bytes_per_rsu": msize["B3"], "upload_note": "centralized: training views uploaded"}
                cost["inference_us_per_message"] = pt / max(len(ev), 1) * 1e6
                res["cost"] = cost
            res["timing"] = {"train_seconds": round(train_s[m], 3), "predict_seconds": round(pt, 3),
                             "metrics_seconds": round(time.time() - tm, 3),
                             "note": "B1 and B4 share the client models (the same training time)" if m in ("B1", "B4") else ""}
            L.save_result(ctx.out, exp, sc, cids[(m, le)], res, pred, fps[(m, le)], arts.get(m, []))
            log(f"{exp} {sc} R{R} s{seed} {m} {spec} {level or 'none'}->{le or 'none'}: new_area AUC "
                f"{res['metrics']['sets'].get('new_area', {}).get('auc', float('nan')):.4f}")


def per_client(pred, col, e):
    out = []
    d = pred[(pred.eval_set == e) & pred.keep]
    for c, g in d.groupby(col):
        if g.attacker.nunique() == 2:
            out.append({"client": c, "n": int(len(g)), "auc": L.RankAUC(g.attacker.to_numpy(), g.score.to_numpy()).auc()})
        else:
            out.append({"client": c, "n": int(len(g)), "auc": None})
    a = [x["auc"] for x in out if x["auc"] is not None]
    return {"clients": out, "auc_mean": float(np.mean(a)) if a else None, "auc_min": float(np.min(a)) if a else None,
            "auc_max": float(np.max(a)) if a else None, "clients_with_both_classes": len(a)}


# ------------------------------------------------------------------------------------------
# Global view
# ------------------------------------------------------------------------------------------
def global_config(ctx, hp, exp, R, seed, spec, level, train_where, cid_tag, eval_where, reception_rows, eval_policies):
    return {"exp": exp, "method": "B2-global", "R": R, "seed": seed, "fs": spec, "level": level or "none",
            "tag": cid_tag, "train_where": train_where, "eval_where": eval_where, "reception_rows": reception_rows,
            "eval_policies": eval_policies, "hp": hp_core(hp), "n_boot": ctx.n_boot, "device": ctx.device}


def global_cid(R, seed, spec, level, cid_tag):
    return L.config_id(method="B2-global", R=R, seed=seed, fs=spec, level=level, **cid_tag)


def run_global(ctx, S, hp, exp, R, seed, spec, level, train_where, cid_tag, eval_where="t.sel_matched",
               reception_rows=False, save_model=False, eval_policies=None, row_w_col=None):
    """One centralized global-view model. reception_rows: train on one row per reception (X2 a)."""
    sc = S.sc
    cid = global_cid(R, seed, spec, level, cid_tag)
    fp = fingerprint(S, global_config(ctx, hp, exp, R, seed, spec, level, train_where, cid_tag, eval_where,
                                        reception_rows, eval_policies))
    if not ctx.force and L.done(ctx.out, exp, sc, cid, fp):
        return
    fm, fs = feat_sql("global", spec, level)
    tr = glob_train(S, fs, train_where, ", t.rx100_n AS n_receptions")
    X, y = X_of(tr, fm), tr.attacker.to_numpy()
    if reception_rows:
        rep = tr.n_receptions.to_numpy(dtype=np.int64)
        if (rep < 1).any():
            raise RuntimeError(f"{sc}: messages without receptions in the training rows")
        X, y = np.repeat(X, rep, axis=0), np.repeat(y, rep)
    w = np.ones(len(y))
    bst, tsec = train_xgb(X, y, w, hp, seed, ctx)
    arts = []
    if save_model:
        d = os.path.join(ctx.out, "models", exp, sc)
        os.makedirs(d, exist_ok=True)
        bst.save_model(os.path.join(d, cid + ".ubj"))
        arts.append(os.path.relpath(os.path.join(d, cid + ".ubj"), ctx.out))
    ev = glob_eval(S, seed, fs, eval_where, ", t.sel_matched AS pol_matched, t.sel_single AS pol_single, t.rx100_n AS n_receptions")
    Xe = X_of(ev, fm)
    ti = time.time()
    s = predict(bst, Xe)
    pt = time.time() - ti
    pred = finish(ev.assign(score=s))
    check_scored(pred, f"{sc} {exp} B2-global {cid_tag}", expected_keys(S, eval_where))
    tv = set(tr.vehicle_key)
    res = {"exp": exp, "scenario": sc, "R": R, "seed": seed, "method": "B2-global", "feature_set": spec, "level": level,
           "features": names(fm), "hparams": hp_core(hp), **cid_tag, "train_where": train_where,
           "train_rows": "one row per reception" if reception_rows else "one row per message",
           "train": {"rows": int(len(y)), "messages": int(len(tr)), "attack_rows": int(y.sum())},
           "cost": {"model_bytes": model_bytes(bst), "inference_us_per_message": pt / max(len(ev), 1) * 1e6},
           "stage3_trees_version": VERSION}
    tm = time.time()
    if eval_policies:
        res["metrics_by_test_policy"] = {}
        for pol in eval_policies:
            p = pred[pred[f"pol_{pol}"].astype(bool)].copy()
            if pol == "single":   # single-file normals: every normal kept, attacks as sampled
                p["keep"] = p["keep"] | (p.attacker == 0)
            res["metrics_by_test_policy"][pol] = L.evaluate_all(p, ctx.n_boot, seed)
        res["predictions_note"] = "rows of both test policies; pol_matched / pol_single select each policy's population"
    else:
        res["metrics"] = L.evaluate_all(pred, ctx.n_boot, seed,
                                        {"in_area_unseen_vehicles": ("in_area", ~pred.vehicle_key.isin(tv))},
                                        row_w_col=row_w_col)
    res["timing"] = {"train_seconds": round(tsec, 3), "predict_seconds": round(pt, 3), "metrics_seconds": round(time.time() - tm, 3)}
    L.save_result(ctx.out, exp, sc, cid, res, pred, fp, arts)
    m = res.get("metrics") or res["metrics_by_test_policy"][eval_policies[0]]
    log(f"{exp} {sc} R{R} s{seed} B2-global {spec} {cid_tag}: new_area AUC {m['sets']['new_area']['auc']:.4f}")


# ------------------------------------------------------------------------------------------
# Experiments
# ------------------------------------------------------------------------------------------
def x7_sources(ctx, S, hp, R, seed):
    """Config ids and fingerprints of the X7 B2 (RSU view) and B2-global models used by X3 and X9."""
    rsu = (suite_cid("B2", R, seed, RSU_FULL, LEVEL, LEVEL, {}),
           fingerprint(S, suite_config(ctx, hp, "X7", R, seed, RSU_FULL, LEVEL, "B2", LEVEL, {}, "true", "true")))
    glo = (global_cid(R, seed, GLOBAL_FULL, LEVEL, {}),
           fingerprint(S, global_config(ctx, hp, "X7", R, seed, GLOBAL_FULL, LEVEL, f"t.trainpop_R{R}_s{seed}", {},
                                          "t.sel_matched", False, None)))
    return {"rsu": rsu, "global": glo}


def exp_x7(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    hp = get_hp(ctx, S)
    for R in ctx.radii:
        for seed in ctx.seeds:
            run_rsu_suite(ctx, S, hp, "X7", R, seed, RSU_FULL, LEVEL, ["B2", "B1", "B4", "B3"], save_models=True)
            run_global(ctx, S, hp, "X7", R, seed, GLOBAL_FULL, LEVEL, f"t.trainpop_R{R}_s{seed}", {}, save_model=True)


RSU_SPECS = ["content", "content+seq", "content+seq+hist", "content+seq+hist+range", "content+rcv",
             "content+rcv+range", "hist", RSU_FULL]
GLOBAL_SPECS = ["content", "content+seq", "content+seq+hist", "content+rcv", "hist", GLOBAL_FULL]


def exp_x3(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    hp = get_hp(ctx, S)
    R = 300
    for seed in ctx.seeds:
        for pol in ("matched", "single"):
            run_global(ctx, S, hp, "X3", R, seed, GLOBAL_FULL, LEVEL, f"t.sel_{pol} AND t.keep_s{seed}",
                       {"test": "normals_policy", "train_policy": pol},
                       eval_where="(t.sel_matched OR t.sel_single)", eval_policies=["matched", "single"])
        for spec in RSU_SPECS:
            run_rsu_suite(ctx, S, hp, "X3", R, seed, spec, LEVEL if "rcv" in spec else None, ["B2"],
                          tag={"test": "feature_groups"})
        for spec in GLOBAL_SPECS:
            run_global(ctx, S, hp, "X3", R, seed, spec, LEVEL if "rcv" in spec else None,
                       f"t.trainpop_R{R}_s{seed}", {"test": "feature_groups"})
        permutation_importance(ctx, S, hp, R, seed)


def load_source_model(ctx, sc, cid, fp):
    """A saved X7 model, only if its X7 result is current (same fingerprint, artifacts present)."""
    if not L.done(ctx.out, "X7", sc, cid, fp, verbose=False):
        return None
    bst = xgb.Booster()
    bst.load_model(os.path.join(ctx.out, "models", "X7", sc, cid + ".ubj"))
    return bst


def permutation_importance(ctx, S, hp, R, seed, repeats=3):
    sc = S.sc
    src = x7_sources(ctx, S, hp, R, seed)
    for view in ("rsu", "global"):
        cid = L.config_id(test="permutation", view=view, R=R, seed=seed)
        scid, sfp = src[view]
        fp = fingerprint(S, {"exp": "X3", "test": "permutation", "view": view, "R": R, "seed": seed, "repeats": repeats,
                               "source": scid, "source_fingerprint": sfp[1]})
        if not ctx.force and L.done(ctx.out, "X3", sc, cid, fp):
            continue
        bst = load_source_model(ctx, sc, scid, sfp)
        if bst is None:
            log(f"X3 permutation {sc} {view} s{seed}: the X7 model is missing or stale; run X7 first")
            continue
        if view == "rsu":
            fm, fs = feat_sql("rsu", RSU_FULL, LEVEL)
            ev = rsu_eval(S, R, seed, fs, f"t.keep_s{seed} AND t.eval_set IN ('in_area', 'new_area')")
        else:
            fm, fs = feat_sql("global", GLOBAL_FULL, LEVEL)
            ev = glob_eval(S, seed, fs, f"t.sel_matched AND t.keep_s{seed} AND t.eval_set IN ('in_area', 'new_area')")
        res = {"exp": "X3", "scenario": sc, "test": "permutation", "view": view, "R": R, "seed": seed, "model": scid,
               "repeats": repeats, "sets": {}}
        rng = np.random.default_rng(L.stable_seed("perm", sc, view, seed))
        for e in L.HOLDOUTS:
            d = ev[ev.eval_set == e]
            X = X_of(d, fm)
            y = d.attacker.to_numpy()
            base = L.RankAUC(y, predict(bst, X)).auc()
            nm = names(fm)
            groups = {}
            for i, n in enumerate(nm):
                groups.setdefault(L.group_of(n), []).append(i)
            out = {"auc": base, "groups": {}, "features": {}}
            for label, cols in [(g, c) for g, c in groups.items()] + [(n, [i]) for i, n in enumerate(nm)]:
                drops = []
                for _ in range(repeats):
                    Xp = X.copy()
                    perm = rng.permutation(len(X))
                    Xp[:, cols] = X[perm][:, cols]       # one permutation for the whole group: keeps within-group structure
                    drops.append(base - L.RankAUC(y, predict(bst, Xp)).auc())
                key = "groups" if label in L.GROUPS else "features"
                out[key][label] = {"auc_drop_mean": float(np.mean(drops)), "auc_drop_sd": float(np.std(drops))}
            res["sets"][e] = out
        L.save_result(ctx.out, "X3", sc, cid, res, None, fp)
        log(f"X3 permutation {sc} {view} s{seed}: done")


def exp_x5(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    hp = get_hp(ctx, S)
    R = 300
    for seed in ctx.seeds:
        for lv in L.LEVELS:
            run_rsu_suite(ctx, S, hp, "X5", R, seed, RSU_FULL, lv, ["B2", "B4"], tag={"setting": "matched"})
        run_rsu_suite(ctx, S, hp, "X5", R, seed, "content+seq+hist+range", None, ["B2", "B4"], tag={"setting": "matched"})
        run_rsu_suite(ctx, S, hp, "X5", R, seed, RSU_FULL, LEVEL, ["B2", "B4"],
                      eval_levels=[lv for lv in L.LEVELS if lv != LEVEL] + ["none"], tag={"setting": "train_full"})


def js_divergence(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0))
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def exp_x6(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    hp = get_hp(ctx, S)
    R = 300
    s_grid = math.sqrt(2) * R
    fm, fs = feat_sql("global", GLOBAL_FULL, LEVEL)
    for seed in ctx.seeds:
        k_match = S.clients(R)["clients_per_seed"][f"s{seed}"]
        parts = list(dict.fromkeys([("rsu_overlap", None), ("grid", None), ("kmeans", k_match), ("kmeans", 4), ("kmeans", 8),
                                    ("kmeans", 16), ("iid", k_match), ("dirichlet0.1", k_match), ("dirichlet0.5", k_match)]))
        cfg = lambda p, k: {"exp": "X6", "partition": p, "k": k, "R": R, "seed": seed, "hp": hp_core(hp), "n_boot": ctx.n_boot,
                            "device": ctx.device, "min_client_rows": MIN_PARTITION_CLIENT, "single_class": "constant"}
        cidf = lambda p, k: L.config_id(partition=p, k=k or "-", R=R, seed=seed)
        fps = {pk: fingerprint(S, cfg(*pk)) for pk in parts}
        todo = [pk for pk in parts if ctx.force or not L.done(ctx.out, "X6", sc, cidf(*pk), fps[pk])]
        if not todo:
            continue
        tr = glob_train(S, fs, f"t.trainpop_R{R}_s{seed}", ", t.rx_pos_x, t.rx_pos_y")
        ev = finish(glob_eval(S, seed, fs, "t.sel_matched", ", t.rx_pos_x, t.rx_pos_y"))
        exp_keys = expected_keys(S)
        X, y = X_of(tr, fm), tr.attacker.to_numpy()
        Xe = X_of(ev, fm)
        classes = sorted(set(tr.attack_type))
        gdist = tr.attack_type.value_counts().reindex(classes, fill_value=0).to_numpy()
        for p, k in todo:
            cid = cidf(p, k)
            rng = np.random.default_rng(L.stable_seed("partition", sc, p, k, seed))
            route = None
            if p == "rsu_overlap":
                mem = S.query(f"rsu_R{R}", ["fit"], f"t.file, t.sender_id, t.messageID, t.rsu_id AS client, t.wtrain_s{seed} AS w",
                              f"t.train_s{seed}")
                mem = mem.merge(tr.reset_index()[["index", "file", "sender_id", "messageID"]], on=["file", "sender_id", "messageID"])
                rows, cl, w = mem["index"].to_numpy(), mem.client.to_numpy(), mem.w.to_numpy()
                rt = S.con.execute(f"""SELECT eval_set, file, sender_id, messageID, b1_model_rsu AS client, b1_fallback AS fb
                    FROM read_parquet({_files(S, f'routing_R{R}')}) WHERE seed = {seed}""").df()
                # message keys are unique within a split only (Test is a separate run): join on the evaluation set too
                route = ev[EK].merge(rt, how="left", on=EK, validate="one_to_one")
                if len(route) != len(ev):
                    raise RuntimeError(f"{sc} s{seed}: routing join changed the evaluation rows")
            else:
                rows = np.arange(len(tr))
                w = np.ones(len(tr))
                if p == "grid":
                    cl = np.array([f"{a}_{b}" for a, b in zip(np.floor(tr.rx_pos_x / s_grid).astype(int),
                                                              np.floor(tr.rx_pos_y / s_grid).astype(int))])
                elif p == "kmeans":
                    from sklearn.cluster import KMeans
                    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(tr[["rx_pos_x", "rx_pos_y"]].to_numpy())
                    cl = np.array([f"c{j}" for j in km.labels_])
                elif p == "iid":
                    cl = np.array([f"c{j}" for j in rng.permutation(len(tr)) % k])
                else:
                    alpha = float(p.replace("dirichlet", ""))
                    cl = np.empty(len(tr), dtype=object)
                    for c in classes:
                        idx = np.flatnonzero(tr.attack_type.to_numpy() == c)
                        pr = rng.dirichlet(alpha * np.ones(k))
                        cl[idx] = [f"c{j}" for j in rng.choice(k, size=len(idx), p=pr)]
                    cl = cl.astype(str)
            het_all = []
            for c in sorted(set(cl)):
                ri = rows[cl == c]
                cd = tr.attack_type.iloc[ri].value_counts().reindex(classes, fill_value=0).to_numpy()
                het_all.append(js_divergence(cd, gdist))
            sizes = pd.Series(cl).value_counts()
            valid = sorted(sizes[sizes >= MIN_PARTITION_CLIENT].index)
            keep = np.isin(cl, valid)
            models, info, W = {}, [], {}
            for c in valid:
                m = keep & (cl == c)
                ri = rows[m]
                bst, sec = train_xgb(X[ri], y[ri], w[m], hp, L.stable_seed("pclient", c, seed), ctx)
                models[c] = bst
                W[c] = float(w[m].sum())
                cd = tr.attack_type.iloc[ri].value_counts().reindex(classes, fill_value=0).to_numpy()
                info.append({"client": c, "rows": int(m.sum()), "weight": W[c], "attack_share": float(y[ri].mean()),
                             "single_class": bool(y[ri].min() == y[ri].max()), "constant_model": isinstance(bst, ConstantModel),
                             "js_to_global": js_divergence(cd, gdist), "train_seconds": round(sec, 3)})
            dropped = int((~keep).sum())
            het_all_s = {"clients": len(het_all), "js_mean": float(np.mean(het_all)), "js_max": float(np.max(het_all))}
            base = {"exp": "X6", "scenario": sc, "partition": p, "k_requested": k, "R": R, "seed": seed,
                    "n_clients": len(valid), "rows_in_small_clients_dropped": dropped, "heterogeneity_all_clients": het_all_s,
                    "stage3_trees_version": VERSION}
            if not valid:
                L.save_result(ctx.out, "X6", sc, cid, dict(base, note=f"no client reaches {MIN_PARTITION_CLIENT} rows"), None, fps[(p, k)])
                log(f"X6 {sc} s{seed} {p} k={k}: no client reaches {MIN_PARTITION_CLIENT} rows")
                continue
            ti = time.time()
            s = vote(models, W, Xe)
            pt = time.time() - ti
            pred = finish(ev.assign(score=s))
            check_scored(pred, f"X6 {sc} s{seed} {p} ensemble", exp_keys)
            res = dict(base, features=names(fm), view="global", hparams=hp_core(hp), clients=info,
                       heterogeneity={"js_mean": float(np.mean([c["js_to_global"] for c in info])),
                                      "js_max": float(np.max([c["js_to_global"] for c in info])),
                                      "size_cv": float(np.std([c["weight"] for c in info]) / np.mean([c["weight"] for c in info])),
                                      "single_class_clients": int(sum(c["single_class"] for c in info)),
                                      "attack_share_min": float(min(c["attack_share"] for c in info)),
                                      "attack_share_max": float(max(c["attack_share"] for c in info))})
            res["ensemble_B4"] = L.evaluate_all(pred, ctx.n_boot, seed)
            arts = []
            if p in ("grid", "kmeans", "rsu_overlap"):
                if p == "rsu_overlap":
                    rc, fb = route.client.to_numpy(), route.fb.to_numpy()
                    if pd.isna(rc).any() or pd.isna(fb).any():
                        raise RuntimeError(f"X6 {sc} s{seed}: {int(pd.isna(rc).sum())} evaluation rows without a route")
                    fb = fb.astype(bool)
                else:
                    cent = {c: tr.iloc[rows[keep & (cl == c)]][["rx_pos_x", "rx_pos_y"]].mean().to_numpy() for c in valid}
                    if p == "grid":
                        own = np.array([f"{a}_{b}" for a, b in zip(np.floor(ev.rx_pos_x / s_grid).astype(int),
                                                                   np.floor(ev.rx_pos_y / s_grid).astype(int))])
                    else:
                        own = np.array([f"c{j}" for j in km.predict(ev[["rx_pos_x", "rx_pos_y"]].to_numpy())])
                    C = np.array([cent[c] for c in valid])
                    P = ev[["rx_pos_x", "rx_pos_y"]].to_numpy()
                    near = np.empty(len(ev), dtype=object)
                    for i0 in range(0, len(ev), 100000):
                        near[i0:i0 + 100000] = np.array(valid)[np.argmin(((P[i0:i0 + 100000, None, :] - C[None]) ** 2).sum(-1), axis=1)]
                    fb = ~np.isin(own, valid)
                    rc = np.where(fb, near, own)
                if not np.isin(rc, valid).all():
                    raise RuntimeError(f"X6 {sc} s{seed} {p}: rows routed to a client without a model")
                sl = np.full(len(ev), np.nan)
                for c in valid:
                    i = np.flatnonzero(rc == c)
                    sl[i] = predict(models[c], Xe[i])
                pl = finish(ev.assign(score=sl, route_model=rc, route_fallback=fb))
                check_scored(pl, f"X6 {sc} s{seed} {p} local routed", exp_keys)
                res["local_routed_B1"] = L.evaluate_all(pl, ctx.n_boot, seed,
                                                        {f"{e}_nonfallback": (e, ~pl.route_fallback) for e in L.HOLDOUTS})
                res["local_routed_B1"]["fallback_share"] = {e: float(pl[pl.eval_set == e].route_fallback.mean()) for e in L.EVAL_SETS}
                res["local_routed_B1"]["predictions"] = L.save_predictions(ctx.out, "X6", sc, cid + "__local_routed", pl)
                arts.append(res["local_routed_B1"]["predictions"])
            else:
                spread, cols = {}, {}
                for c in valid:
                    cols[f"score__{c}"] = predict(models[c], Xe)
                pe = ev.assign(score=s, **cols)
                for e in L.HOLDOUTS:
                    d = pe[(pe.eval_set == e) & pe.keep]
                    a = [L.RankAUC(d.attacker.to_numpy(), d[f"score__{c}"].to_numpy()).auc() for c in valid]
                    spread[e] = {"auc_mean": float(np.nanmean(a)), "auc_min": float(np.nanmin(a)), "auc_max": float(np.nanmax(a))}
                spread["predictions"] = L.save_predictions(ctx.out, "X6", sc, cid + "__local_every_client", pe, list(cols))
                arts.append(spread["predictions"])
                res["local_every_message_B1"] = spread
            res["timing"] = {"train_seconds": round(sum(c["train_seconds"] for c in info), 3), "predict_seconds_ensemble": round(pt, 3)}
            L.save_result(ctx.out, "X6", sc, cid, res, pred, fps[(p, k)], arts)
            log(f"X6 {sc} s{seed} {p} k={k or len(valid)}: clients {len(valid)}, B4 new_area AUC "
                f"{res['ensemble_B4']['sets']['new_area']['auc']:.4f}")


X2_VARIANTS = {"a_reception_rows": ("content", True), "b_dedup_raw": ("content", False),
               "c_receiver_aggregates": ("content+rcv", False), "d_sequence_no_receiver": ("content+seq+hist", False),
               "e_full": (GLOBAL_FULL, False)}


def exp_x2(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    hp = get_hp(ctx, S)
    R = 300
    for seed in ctx.seeds:
        for v, (spec, rows) in X2_VARIANTS.items():
            run_global(ctx, S, hp, "X2", R, seed, spec, LEVEL if "rcv" in spec else None, f"t.trainpop_R{R}_s{seed}",
                       {"variant": v}, reception_rows=rows, row_w_col="n_receptions")


def exp_x9(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    hp_all = get_hp(ctx, S)
    R = 300
    fm, fs = feat_sql("rsu", RSU_FULL, LEVEL)
    attacks = sorted(set(S.audit["attacks"]))
    for seed in ctx.seeds:
        jobs = {}
        for a in attacks:
            hpa = select_hp(ctx, S, exclude_attack=a)      # hyperparameters chosen without attack a (training and tune)
            fp = fingerprint(S, {"exp": "X9", "test": "loao", "attack": a, "R": R, "seed": seed, "hp": hp_core(hpa),
                                   "n_boot": ctx.n_boot, "device": ctx.device})
            cid = L.config_id(test="loao", attack=a, R=R, seed=seed)
            if ctx.force or not L.done(ctx.out, "X9", sc, cid, fp):
                jobs[a] = (hpa, fp, cid)
        if jobs:
            tr_all = rsu_train(S, R, seed, fs)
            ev_all = rsu_eval(S, R, seed, fs)
            for a, (hpa, fp, cid) in jobs.items():
                tr = tr_all[tr_all.attack_type != a]
                if (tr.attack_type == a).any():
                    raise RuntimeError("leave-one-attack-out: the held-out attack is in the training rows")
                bst, tsec = train_xgb(X_of(tr, fm), tr.attacker.to_numpy(), tr.w.to_numpy(), hpa, seed, ctx)
                ev = ev_all[(ev_all.attack_type == "normal") | (ev_all.attack_type == a)]
                ti = time.time()
                s = predict(bst, X_of(ev, fm))
                pt = time.time() - ti
                pred = finish(ev.assign(score=s))
                check_scored(pred, f"X9 loao {sc} {a}", expected_keys(S, f"t.sel_matched AND t.attack_type IN ('normal', '{a}')"))
                tune = pred[(pred.eval_set == "tune") & pred.keep & (pred.attack_type != a)]
                thr = L.thresholds(tune.attacker.to_numpy(), tune.score.to_numpy())
                res = {"exp": "X9", "scenario": sc, "test": "loao", "attack": a, "R": R, "seed": seed, "features": names(fm),
                       "hparams": hp_core(hpa), "hparams_selected_without_attack": True,
                       "thresholds_from_tune_without_attack": thr, "sets": {},
                       "timing": {"train_seconds": round(tsec, 3), "predict_seconds": round(pt, 3)}}
                for e in L.HOLDOUTS:
                    d = pred[pred.eval_set == e]           # every hold-out normal and every hold-out message of attack a
                    res["sets"][e] = L.evaluate_set(d.attacker.to_numpy(), d.score.to_numpy(), d.vehicle_key.to_numpy(),
                                                    thr, ctx.n_boot, L.stable_seed("loao", e, seed))
                L.save_result(ctx.out, "X9", sc, cid, res, pred, fp)
                log(f"X9 loao {sc} s{seed} {a}: new_area AUC {res['sets']['new_area']['auc']:.4f} "
                    f"detection {res['sets']['new_area']['at_threshold']['recall']:.3f}")
    # cross-scenario transfer of the saved X7 models (this scenario = source)
    for tgt in L.SCENARIOS:
        if tgt == sc or not os.path.exists(os.path.join(ctx.stage2, tgt, "audit.json")):
            continue
        Tg = L.Stage2(ctx.stage2, tgt)
        for seed in ctx.seeds:
            src = x7_sources(ctx, S, hp_all, R, seed)
            for view in ("rsu", "global"):
                cid = L.config_id(test="cross", source=sc, target=tgt, view=view, R=R, seed=seed)
                scid, sfp = src[view]
                fp = fingerprint(S, {"exp": "X9", "test": "cross", "target": tgt, "target_stage2": L.stage2_identity(Tg),
                                       "view": view, "R": R, "seed": seed, "source": scid, "source_fingerprint": sfp[1],
                                       "n_boot": ctx.n_boot})
                if not ctx.force and L.done(ctx.out, "X9", sc, cid, fp):
                    continue
                bst = load_source_model(ctx, sc, scid, sfp)
                if bst is None:
                    log(f"X9 cross {sc}->{tgt} {view} s{seed}: the X7 model is missing or stale; run X7 first")
                    continue
                if view == "rsu":
                    fmv, fsv = feat_sql("rsu", RSU_FULL, LEVEL)
                    ev = rsu_eval(Tg, R, seed, fsv, "t.eval_set IN ('in_area', 'new_area')")
                else:
                    fmv, fsv = feat_sql("global", GLOBAL_FULL, LEVEL)
                    ev = glob_eval(Tg, seed, fsv, "t.sel_matched AND t.eval_set IN ('in_area', 'new_area')")
                thr = json.load(open(L.result_path(ctx.out, "X7", sc, scid)))["metrics"]["thresholds_from_tune"]
                pred = finish(ev.assign(score=predict(bst, X_of(ev, fmv))))
                check_scored(pred, f"X9 cross {sc}->{tgt} {view}",
                             expected_keys(Tg, "t.sel_matched AND t.eval_set IN ('in_area', 'new_area')"))
                res = {"exp": "X9", "test": "cross", "source": sc, "target": tgt, "view": view, "R": R, "seed": seed,
                       "model": scid, "threshold_from": "source tune set",
                       "metrics": L.evaluate_all(pred, ctx.n_boot, seed, thr=thr)}
                L.save_result(ctx.out, "X9", sc, cid, res, pred, fp)
                log(f"X9 cross {sc}->{tgt} {view} s{seed}: new_area AUC {res['metrics']['sets']['new_area']['auc']:.4f}")


EXPS = {"hparams": exp_hparams, "X7": exp_x7, "X3": exp_x3, "X2": exp_x2, "X5": exp_x5, "X6": exp_x6, "X9": exp_x9}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp", nargs="+", required=True, choices=list(EXPS))
    ap.add_argument("--scenarios", nargs="+", default=L.SCENARIOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=L.SEEDS)
    ap.add_argument("--radii", nargs="+", type=int, default=L.RADII)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="cpu or cuda (XGBoost)")
    ap.add_argument("--max-trees", type=int, default=2000, help="upper limit for the tuned number of trees")
    ap.add_argument("--force", action="store_true", help="recompute finished configurations")
    a = ap.parse_args()
    ctx = Ctx(a)
    os.makedirs(a.out, exist_ok=True)
    log(f"stage3_trees {VERSION} | xgboost {xgb.__version__} | {a.exp} | {a.scenarios} | seeds {a.seeds}")
    for e in a.exp:
        for sc in a.scenarios:
            t0 = time.time()
            EXPS[e](ctx, sc)
            log(f"== {e} {sc} finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
