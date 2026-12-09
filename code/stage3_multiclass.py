#!/usr/bin/env python3
"""Stage 3, part 3: multi-class detection with trees (centralized B2 and the one-shot federated ensemble B4), plus a
file-identity check for the shortcut that multi-class labels make possible.

Schemes (the classes of the v1.3 manuscript; timeDelayAttack is out of scope, so its 7-class "Time" class is empty
and the 7-class scheme becomes 6-class):
  tri  normal | single_parameter | multi_parameter
  six  normal | position | speed | heading | acceleration | multi_parameter
Labels: class 0 for every message with attacker = 0 (normal vehicles and an attacker's own label-0 messages);
otherwise the class of the message's attack type. An attack type outside the mapping stops the run.

Protocol (same population, views, weights, splits and keys as the binary RSU suite, R = 300 m by default):
  B2  one XGBoost multi:softprob model on all RSU training views (weights 1/m_train, then class-balanced so that every
      class present has the same total weight);
  B4  one model per RSU client, class probabilities averaged with client weights (sum of 1/m_train): the v1.3
      manuscript's single-shot prediction-level ensemble, now with K classes.
  Hyperparameters per scheme and scenario: depth from {4, 6, 8}, eta 0.1, number of trees by early stopping
  (multi-class log loss on the tune set, 50 rounds, at most --max-trees), chosen once on tune for B2 at R = 300,
  seed 0, and frozen for both methods, all radii and seeds.
Metrics per evaluation set (sampled rows): accuracy, macro-F1 and weighted F1 over the classes present, per-class
precision / recall / F1, the confusion matrix, macro one-vs-rest AUC; on the hold-outs a vehicle-level bootstrap
interval for macro-F1. Detection from the multi-class model: the attack score is log P(attack) - log P(normal),
evaluated exactly like the binary experiments (AUC, TPR at 1% FPR, recall and false alarms at the tune threshold,
per attack type). Per attack type (all rows): share predicted as its own class and share predicted as any attack.
Scores are computed in log space throughout (1.1): log-probabilities from the margins (log-softmax), the B4 mixture
by log-sum-exp of log(client weight) + log-probabilities, class-versus-rest scores as log P(k) - log P(not k), and the
attack score as log P(attack) - log P(normal). Probabilities that round to 1 or underflow to 0 therefore cannot tie
or vanish. The float64 log-odds are saved with the predictions (probabilities are saved too, for reading only).

File-identity check (filecheck): one model trained on normal messages only (fit set) to predict which attack file a
normal message belongs to, evaluated on normal messages of the tune set and the hold-outs. Reported per set: the
prediction vocabulary (files seen in training), the evaluation support per file, files absent from training,
accuracy, balanced accuracy over all files present and over the files seen in training, each with its own
uniform-guessing level: 1 / vocabulary for the seen files, and (seen files / files present) / vocabulary for all
files (a file absent from training cannot be predicted, so uniform guessing scores 0 on it) (1.1.1). Interpretation: near-chance performance provides no evidence of file identity in the
normal-message features under this probe; it does not exclude shortcuts specific to attacked messages. Its scored
population is checked against the exact keys of the normal messages.

Resume: a result is reused only if its fingerprint (code: s3lib.py, stage3_trees.py, stage3_multiclass.py; the
stage-2 content identity; the configuration) matches and its predictions exist.

Usage (cluster):
  python stage3_multiclass.py --stage2 stage2 --out results_mc --exp hparams_mc mc filecheck --threads 8
  (add --device cuda to train on the GPU; keep the same --device for every step of one output folder)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import s3lib as L
import stage3_trees as T

VERSION = "1.1.1"
CODE = ("s3lib.py", "stage3_trees.py", "stage3_multiclass.py")
EXP = "X13"

POSITION = ["constantPositionOffset", "randomPositionOffset", "positionMirroring"]
SPEED = ["constantSpeedOffset", "randomSpeedOffset", "zeroSpeedReport", "suddenConstantSpeed"]
HEADING = ["reversedHeading"]
ACCELERATION = ["feignedBraking", "accelerationMultiplication"]
MULTI = ["suddenStop", "dosAttack", "trafficCongestionSybil", "dataReplay"]
SCHEMES = {
    "tri": {"classes": ["normal", "single_parameter", "multi_parameter"],
            "map": {**{a: 1 for a in POSITION + SPEED + HEADING + ACCELERATION}, **{a: 2 for a in MULTI}}},
    "six": {"classes": ["normal", "position", "speed", "heading", "acceleration", "multi_parameter"],
            "map": {**{a: 1 for a in POSITION}, **{a: 2 for a in SPEED}, **{a: 3 for a in HEADING},
                    **{a: 4 for a in ACCELERATION}, **{a: 5 for a in MULTI}}},
}
log = T.log


def fingerprint(S, config):
    return L.fingerprint(S, config, False, CODE)


# ------------------------------------------------------------------------------------------
# Labels, weights, models
# ------------------------------------------------------------------------------------------
def labels(df, scheme):
    """Class per row: 0 when attacker = 0, else the class of the attack type."""
    mp = SCHEMES[scheme]["map"]
    atk = df["attacker"].to_numpy().astype(bool)
    types = df["attack_type"].to_numpy()
    unknown = sorted(set(types[atk]) - set(mp))
    if unknown:
        raise ValueError(f"attack types without a {scheme} class: {unknown}")
    y = np.zeros(len(df), dtype=np.int64)
    y[atk] = [mp[a] for a in types[atk]]
    return y


def class_balanced(y, w, K):
    """Every class present gets the same total weight; the total weight is unchanged."""
    out = w.astype(np.float64).copy()
    tot = w.sum()
    present = [k for k in range(K) if w[y == k].sum() > 0]
    for k in present:
        m = y == k
        out[m] = w[m] * tot / (len(present) * w[m].sum())
    return out


def mc_params(hp, K, seed, ctx):
    return {"objective": "multi:softprob", "num_class": K, "eval_metric": "mlogloss", "tree_method": "hist",
            "max_depth": hp["max_depth"], "eta": hp["eta"], "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_weight": 1, "seed": seed, "nthread": ctx.threads, "device": ctx.device, "verbosity": 0}


class ConstantClass:
    """Training rows of a single class: always predicts that class."""

    def __init__(self, k, K):
        self.k, self.K = int(k), int(K)

    def margins(self, X):
        m = np.full((len(X), self.K), -30.0)
        m[:, self.k] = 0.0
        return m


def train_mc(X, y, w, hp, K, seed, ctx):
    t0 = time.time()
    if len(y) == 0:
        raise ValueError("empty training set")
    if y.min() == y.max():
        return ConstantClass(y[0], K), time.time() - t0
    d = xgb.DMatrix(X, label=y, weight=class_balanced(y, w, K), missing=np.nan, nthread=ctx.threads)
    return xgb.train(mc_params(hp, K, seed, ctx), d, num_boost_round=hp["n_trees"]), time.time() - t0


def margins(model, X, K):
    """Per-class margins (float64)."""
    if len(X) == 0:
        return np.zeros((0, K))
    if isinstance(model, ConstantClass):
        return model.margins(X)
    return np.asarray(model.inplace_predict(X, predict_type="margin"), dtype=np.float64).reshape(len(X), K)


def logsumexp(a, axis=1):
    mx = np.max(a, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    return np.squeeze(mx + np.log(np.sum(np.exp(a - mx), axis=axis, keepdims=True)), axis=axis)


def log_softmax(m):
    """Class log-probabilities from margins (float64, exact in log space)."""
    return m - logsumexp(m)[:, None]


def mix_log(acc, logp, weight_share):
    """Adds weight_share * p to a mixture kept as log-probabilities (log-sum-exp; no underflow to 0)."""
    term = logp + np.log(weight_share)
    return term if acc is None else np.logaddexp(acc, term)


def class_logodds(logp):
    """log P(k) - log P(not k) for every class: the class-versus-rest score, monotone in P(k) without saturation."""
    out = np.empty_like(logp)
    for k in range(logp.shape[1]):
        out[:, k] = logp[:, k] - logsumexp(np.delete(logp, k, axis=1))
    return out


def attack_score(logp):
    """log P(attack) - log P(normal) from class log-probabilities (float64)."""
    return logsumexp(logp[:, 1:]) - logp[:, 0]


def softmax(m):
    return np.exp(log_softmax(m))


def model_bytes(model):
    return 8 if isinstance(model, ConstantClass) else len(model.save_raw("ubj"))


# ------------------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------------------
def confusion(y, yhat, K, w=None):
    return np.bincount(y * K + yhat, weights=w, minlength=K * K).reshape(K, K)


def f1_from_confusion(C):
    """Per-class precision, recall, F1 and the macro-F1 over the classes present in the true labels."""
    tp = np.diag(C)
    support = C.sum(axis=1)
    predicted = C.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    present = support > 0
    macro = float(f1[present].mean()) if present.any() else float("nan")
    weighted = float((f1 * support)[present].sum() / support[present].sum()) if present.any() else float("nan")
    return prec, rec, f1, macro, weighted


def ovr_auc(y, s, K):
    """Macro one-vs-rest AUC over the classes with both positives and negatives; s = class-versus-rest scores
    (class_logodds), never rounded probabilities."""
    out = {}
    for k in range(K):
        pos = y == k
        if 0 < pos.sum() < len(y):
            out[k] = L.RankAUC(pos.astype(int), s[:, k]).auc()
    return (float(np.mean(list(out.values()))) if out else float("nan")), out


def evaluate_mc(y, logp, vehicles, K, classes, n_boot, seed):
    yhat = logp.argmax(axis=1)
    C = confusion(y, yhat, K)
    prec, rec, f1, macro, weighted = f1_from_confusion(C)
    macro_auc, per_auc = ovr_auc(y, class_logodds(logp), K)
    res = {"n": int(len(y)), "support": {classes[k]: int(C[k].sum()) for k in range(K)},
           "accuracy": float(np.trace(C) / C.sum()) if C.sum() else float("nan"), "macro_f1": macro,
           "weighted_f1": weighted, "macro_ovr_auc": macro_auc,
           "per_class": {classes[k]: {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
                                      "ovr_auc": per_auc.get(k)} for k in range(K)},
           "confusion": {"rows_true_cols_pred": classes, "counts": C.astype(int).tolist()}}
    if n_boot:
        codes, nv = L.cluster_codes(vehicles)
        vals = []
        cell = y * K + yhat
        for bw in L.bootstrap_weights(codes, nv, n_boot, seed):
            Cb = np.bincount(cell, weights=bw, minlength=K * K).reshape(K, K)
            vals.append(f1_from_confusion(Cb)[3])
        res["ci95"] = {"macro_f1": L.ci(vals)}
        res["n_boot"] = n_boot
    return res


def per_attack(pred, y, logp, scheme):
    """Per attack type, all rows of the set: share predicted as its own class and as any attack class."""
    yhat = logp.argmax(axis=1)
    out = {}
    for a, idx in pred.groupby("attack_type").indices.items():
        if a == "normal":
            continue
        m = pred["attacker"].to_numpy()[idx].astype(bool)
        if not m.any():
            continue
        ii = idx[m]
        out[a] = {"n": int(len(ii)), "class": SCHEMES[scheme]["classes"][SCHEMES[scheme]["map"][a]],
                  "own_class_rate": float(np.mean(yhat[ii] == y[ii])), "any_attack_rate": float(np.mean(yhat[ii] > 0))}
    return out


def evaluate_all_mc(pred, y, logp, scheme, n_boot, seed):
    K = len(SCHEMES[scheme]["classes"])
    res = {"sets": {}}
    for e in L.EVAL_SETS:
        d = (pred.eval_set == e).to_numpy()
        if not d.any():
            continue
        k = d & pred.keep.to_numpy().astype(bool)
        res["sets"][e] = evaluate_mc(y[k], logp[k], pred.vehicle_key.to_numpy()[k], K, SCHEMES[scheme]["classes"],
                                     n_boot if e in L.HOLDOUTS else 0, L.stable_seed("mcboot", e, seed))
        idx = np.flatnonzero(d)
        res["sets"][e]["per_attack_all_rows"] = per_attack(pred.iloc[idx].reset_index(drop=True), y[idx], logp[idx], scheme)
    # detection from the multi-class model, evaluated exactly like the binary experiments
    res["binary_from_multiclass"] = L.evaluate_all(pred.assign(score=attack_score(logp)), n_boot, seed)
    return res


# ------------------------------------------------------------------------------------------
# Hyperparameters
# ------------------------------------------------------------------------------------------
class Ctx(T.Ctx):
    def __init__(self, a):
        super().__init__(a)
        self.schemes = a.schemes
        self.methods = a.methods


def hp_config(ctx, scheme):
    return {"what": "hparams_mc", "scheme": scheme, "classes": SCHEMES[scheme], "grid_depth": T.HP_GRID, "eta": 0.1,
            "max_trees": ctx.max_trees, "early_stopping": 50,
            "selected_on": "tune (sampled rows, primary views), multi-class log loss, B2, R=300, RSU view, rx100, seed 0",
            "device": ctx.device, "version": VERSION}


def hp_path(ctx, sc, scheme):
    return os.path.join(ctx.out, "hparams_mc", f"{sc}__{scheme}.json")


def select_hp(ctx, S, scheme, compute=True):
    fp = fingerprint(S, hp_config(ctx, scheme))
    p = hp_path(ctx, S.sc, scheme)
    if os.path.exists(p) and not (ctx.force and compute):
        hp = json.load(open(p))
        if hp.get("fingerprint_hash") == fp[1]:
            return hp
        log(f"{S.sc}: multi-class hyperparameters {os.path.basename(p)} are stale")
    if not compute:
        raise SystemExit(f"{p} missing or stale: run --exp hparams_mc first (with the same --out and --device)")
    K = len(SCHEMES[scheme]["classes"])
    fm, fs = T.feat_sql("rsu", T.RSU_FULL, T.LEVEL)
    tr = T.rsu_train(S, 300, 0, fs)
    ev = T.rsu_eval(S, 300, 0, fs, "t.eval_set = 'tune' AND t.keep_s0")
    ytr, yev = labels(tr, scheme), labels(ev, scheme)
    dtr = xgb.DMatrix(T.X_of(tr, fm), label=ytr, weight=class_balanced(ytr, tr.w.to_numpy(), K), missing=np.nan,
                      nthread=ctx.threads)
    # tune loss weighted like training (class-balanced), so that the rare classes count
    dtu = xgb.DMatrix(T.X_of(ev, fm), label=yev, weight=class_balanced(yev, np.ones(len(yev)), K), missing=np.nan,
                      nthread=ctx.threads)
    grid = {}
    for depth in T.HP_GRID:
        hp = {"max_depth": depth, "eta": 0.1, "n_trees": ctx.max_trees}
        bst = xgb.train(mc_params(hp, K, 0, ctx), dtr, num_boost_round=ctx.max_trees, evals=[(dtu, "tune")],
                        early_stopping_rounds=50, verbose_eval=False)
        grid[depth] = {"tune_mlogloss": float(bst.best_score), "n_trees": int(bst.best_iteration) + 1}
    best = min(grid, key=lambda d: (grid[d]["tune_mlogloss"], d))
    out = {"scenario": S.sc, "scheme": scheme, "max_depth": best, "eta": 0.1, "n_trees": grid[best]["n_trees"],
           "grid": grid, "train_views": int(len(tr)), "tune_rows": int(len(ev)),
           "train_class_counts": np.bincount(ytr, minlength=K).tolist(),
           "tune_class_counts": np.bincount(yev, minlength=K).tolist(), "stage3_multiclass_version": VERSION,
           "fingerprint": fp[0], "fingerprint_hash": fp[1]}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p + ".tmp", "w"), indent=1, default=L._json_default)
    os.replace(p + ".tmp", p)
    log(f"{S.sc} {scheme}: depth {best}, {out['n_trees']} rounds (tune log loss {grid[best]['tune_mlogloss']:.5f})")
    return out


def exp_hparams_mc(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    for scheme in ctx.schemes:
        select_hp(ctx, S, scheme)


# ------------------------------------------------------------------------------------------
# B2 and B4, multi-class
# ------------------------------------------------------------------------------------------
def mc_config(ctx, hp, scheme, method, R, seed):
    return {"exp": EXP, "scheme": scheme, "classes": SCHEMES[scheme], "method": method, "R": R, "seed": seed,
            "feature_set": T.RSU_FULL, "level": T.LEVEL, "hp": T.hp_core(hp), "n_boot": ctx.n_boot,
            "device": ctx.device, "version": VERSION}


def mc_cid(scheme, method, R, seed):
    return L.config_id(scheme=scheme, method=method, R=R, seed=seed)


def exp_mc(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    exp_keys = T.expected_keys(S)
    for scheme in ctx.schemes:
        hp = select_hp(ctx, S, scheme, compute=False)
        K = len(SCHEMES[scheme]["classes"])
        for R in ctx.radii:
            for seed in ctx.seeds:
                todo = {}
                for m in ctx.methods:
                    cid, fp = mc_cid(scheme, m, R, seed), fingerprint(S, mc_config(ctx, hp, scheme, m, R, seed))
                    if ctx.force or not L.done(ctx.out, EXP, sc, cid, fp):
                        todo[m] = (cid, fp)
                if not todo:
                    continue
                fm, fs = T.feat_sql("rsu", T.RSU_FULL, T.LEVEL)
                tr = T.rsu_train(S, R, seed, fs)
                X, y, w = T.X_of(tr, fm), labels(tr, scheme), tr.w.to_numpy()
                ev = T.finish(T.rsu_eval(S, R, seed, fs))
                Xe, ye = T.X_of(ev, fm), labels(ev, scheme)
                clients = sorted(tr.rsu_id.unique())
                common = {"exp": EXP, "scenario": sc, "scheme": scheme, "classes": SCHEMES[scheme]["classes"], "R": R,
                          "seed": seed, "feature_set": T.RSU_FULL, "features": T.names(fm), "hparams": T.hp_core(hp),
                          "stage3_multiclass_version": VERSION,
                          "train": {"views": int(len(tr)), "class_weight": [float(w[y == k].sum()) for k in range(K)],
                                    "class_views": np.bincount(y, minlength=K).tolist(), "clients": len(clients)}}
                for m, (cid, fp) in todo.items():
                    res = dict(common, method=m)
                    if m == "B2":
                        model, tsec = train_mc(X, y, w, hp, K, seed, ctx)
                        ti = time.time()
                        logp = log_softmax(margins(model, Xe, K))
                        psec = time.time() - ti
                        res["cost"] = {"upload_bytes": int(X.nbytes + len(y) * 5), "model_bytes": model_bytes(model),
                                       "note": "training views uploaded as float32 with label and weight; one model"}
                    elif m == "B4":
                        tsec, cinfo, models = 0.0, [], {}
                        for c, idx in tr.groupby("rsu_id").indices.items():
                            models[c], sec = train_mc(X[idx], y[idx], w[idx], hp, K, L.stable_seed("client", c, seed), ctx)
                            tsec += sec
                            cinfo.append({"client": c, "views": int(len(idx)), "weight": float(w[idx].sum()),
                                          "class_views": np.bincount(y[idx], minlength=K).tolist(),
                                          "constant_model": isinstance(models[c], ConstantClass)})
                        if sorted(models) != clients:
                            raise RuntimeError(f"{sc} R{R} s{seed}: client models differ from the clients")
                        tot = sum(c["weight"] for c in cinfo)
                        ti = time.time()
                        logp = None
                        for c in cinfo:
                            logp = mix_log(logp, log_softmax(margins(models[c["client"]], Xe, K)), c["weight"] / tot)
                        psec = time.time() - ti
                        sizes = {c: model_bytes(b) for c, b in models.items()}
                        for c in cinfo:
                            c["model_bytes"] = sizes[c["client"]]
                        res["clients"] = cinfo
                        res["cost"] = {"upload_bytes": int(sum(sizes.values())),
                                       "download_bytes_per_rsu": int(sum(sizes.values())), "rounds": 1,
                                       "note": "one model upload per client; every RSU downloads all k models"}
                    else:
                        raise ValueError(f"unknown method {m}")
                    lo = class_logodds(logp)
                    ascore = attack_score(logp)
                    pred = ev.assign(score=ascore, attack_logodds=ascore, y_true=ye, y_pred=logp.argmax(axis=1),
                                     **{f"logodds_c{k}": lo[:, k] for k in range(K)},
                                     **{f"score__p{k}": np.exp(logp[:, k]) for k in range(K)})
                    T.check_scored(pred, f"{EXP} {sc} {scheme} {m} R{R} s{seed}", exp_keys)
                    tm = time.time()
                    res["metrics"] = evaluate_all_mc(pred, ye, logp, scheme, ctx.n_boot, seed)
                    res["timing"] = {"train_seconds": round(tsec, 3), "predict_seconds": round(psec, 3),
                                     "metrics_seconds": round(time.time() - tm, 3)}
                    L.save_result(ctx.out, EXP, sc, cid, res, pred, fp,
                                  extra_cols=("y_true", "y_pred", "attack_logodds")
                                  + tuple(f"logodds_c{k}" for k in range(K)) + tuple(f"score__p{k}" for k in range(K)))
                    na = res["metrics"]["sets"]["new_area"]
                    log(f"{EXP} {sc} {scheme} {m} R{R} s{seed}: new_area macro-F1 {na['macro_f1']:.4f}, "
                        f"macro OvR AUC {na['macro_ovr_auc']:.4f}, detection AUC "
                        f"{res['metrics']['binary_from_multiclass']['sets']['new_area']['auc']:.4f}")


# ------------------------------------------------------------------------------------------
# File-identity check
# ------------------------------------------------------------------------------------------
def file_config(ctx, R, seed):
    return {"exp": EXP, "test": "file_identity", "R": R, "seed": seed, "feature_set": T.RSU_FULL, "level": T.LEVEL,
            "model": {"max_depth": 6, "eta": 0.1, "early_stopping": 50, "max_trees": ctx.max_trees},
            "device": ctx.device, "version": VERSION}


def file_metrics(y, yhat, vocab, eval_files, train_files):
    """y: index into eval_files; yhat: index into train_files (the prediction vocabulary)."""
    tf = {f: i for i, f in enumerate(train_files)}
    y_vocab = np.array([tf.get(eval_files[i], -1) for i in y])
    support = {f: int((y == i).sum()) for i, f in enumerate(eval_files) if (y == i).any()}
    rec = {f: float(np.mean(yhat[y == i] == y_vocab[y == i])) for i, f in enumerate(eval_files) if (y == i).any()}
    seen = [f for f in rec if f in tf]
    return {"n": int(len(y)), "vocabulary": int(vocab), "support": support,
            "files_absent_from_training": sorted(f for f in rec if f not in tf),
            "accuracy": float(np.mean(yhat == y_vocab)) if len(y) else float("nan"),
            "balanced_accuracy": float(np.mean(list(rec.values()))) if rec else float("nan"),
            "balanced_accuracy_seen_files": float(np.mean([rec[f] for f in seen])) if seen else float("nan"),
            "files_present": len(rec), "files_seen_in_training": len(seen),
            "chance_uniform_seen_files": 1.0 / vocab,                    # baseline for balanced_accuracy_seen_files
            "chance_uniform_all_files": len(seen) / len(rec) / vocab if rec else float("nan"),  # for balanced_accuracy
            "majority_rate": float(max(support.values()) / len(y)) if len(y) else float("nan"),
            "interpretation": "near-chance performance provides no evidence of file identity in the normal-message "
                              "features under this probe; it does not exclude shortcuts specific to attacked messages"}


def exp_filecheck(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    R = ctx.radii[0]
    exp_keys = T.expected_keys(S, "t.sel_matched AND t.attacker = 0")
    for seed in ctx.seeds:
        cid, fp = L.config_id(test="file_identity", R=R, seed=seed), fingerprint(S, file_config(ctx, R, seed))
        if not ctx.force and L.done(ctx.out, EXP, sc, cid, fp):
            continue
        fm, fs = T.feat_sql("rsu", T.RSU_FULL, T.LEVEL)
        tr = T.rsu_train(S, R, seed, fs, "t.attacker = 0")
        ev = T.finish(T.rsu_eval(S, R, seed, fs, "t.attacker = 0"))
        T.check_scored(ev.assign(score=0.0), f"{EXP} {sc} file identity s{seed}", exp_keys)
        train_files = sorted(set(tr.file))                       # the prediction vocabulary
        eval_files = sorted(set(ev.file))
        n = len(train_files)
        ytr = tr.file.map({f: i for i, f in enumerate(train_files)}).to_numpy()
        yev = ev.file.map({f: i for i, f in enumerate(eval_files)}).to_numpy()
        yev_vocab = ev.file.map({f: i for i, f in enumerate(train_files)}).fillna(-1).astype(int).to_numpy()
        keep = ev.keep.to_numpy()
        tune = (ev.eval_set == "tune").to_numpy() & keep & (yev_vocab >= 0)
        w = class_balanced(ytr, tr.w.to_numpy(), n)
        dtr = xgb.DMatrix(T.X_of(tr, fm), label=ytr, weight=w, missing=np.nan, nthread=ctx.threads)
        dtu = xgb.DMatrix(T.X_of(ev, fm)[tune], label=yev_vocab[tune], missing=np.nan, nthread=ctx.threads)
        hp = {"max_depth": 6, "eta": 0.1}
        t0 = time.time()
        bst = xgb.train(mc_params(hp, n, seed, ctx), dtr, num_boost_round=ctx.max_trees, evals=[(dtu, "tune")],
                        early_stopping_rounds=50, verbose_eval=False)
        tsec = time.time() - t0
        logp = log_softmax(np.asarray(bst.inplace_predict(T.X_of(ev, fm), predict_type="margin",
                                                          iteration_range=(0, bst.best_iteration + 1)),
                                      dtype=np.float64).reshape(len(ev), n))
        yhat = logp.argmax(axis=1)
        sets = {}
        for e in L.EVAL_SETS:
            m = (ev.eval_set == e).to_numpy() & keep
            if m.any():
                sets[e] = file_metrics(yev[m], yhat[m], n, eval_files, train_files)
        res = {"exp": EXP, "scenario": sc, "test": "file_identity", "R": R, "seed": seed, "train_files": train_files,
               "train_normal_views": int(len(tr)), "rounds": int(bst.best_iteration) + 1, "sets": sets,
               "timing": {"train_seconds": round(tsec, 3)}, "stage3_multiclass_version": VERSION}
        pred = ev.assign(score=logp.max(axis=1), y_true=yev_vocab, y_pred=yhat)
        L.save_result(ctx.out, EXP, sc, cid, res, pred, fp, extra_cols=("y_true", "y_pred"))
        na = sets.get("new_area", {})
        if na:
            log(f"{EXP} {sc} file identity s{seed} new_area (vocabulary {n}, {na['files_seen_in_training']} of "
                f"{na['files_present']} files seen in training): balanced accuracy, all files {na['balanced_accuracy']:.4f} "
                f"(uniform guessing {na['chance_uniform_all_files']:.4f}); seen files "
                f"{na['balanced_accuracy_seen_files']:.4f} (uniform guessing {na['chance_uniform_seen_files']:.4f})")


EXPS = {"hparams_mc": exp_hparams_mc, "mc": exp_mc, "filecheck": exp_filecheck}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp", nargs="+", required=True, choices=list(EXPS))
    ap.add_argument("--scenarios", nargs="+", default=L.SCENARIOS)
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    ap.add_argument("--methods", nargs="+", default=["B2", "B4"], choices=["B2", "B4"])
    ap.add_argument("--seeds", nargs="+", type=int, default=L.SEEDS)
    ap.add_argument("--radii", nargs="+", type=int, default=[300])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-trees", type=int, default=2000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ctx = Ctx(a)
    log(f"stage3_multiclass {VERSION} | xgboost {xgb.__version__} | {a.exp} | {a.schemes} | {a.scenarios} | seeds {a.seeds}")
    for e in a.exp:
        for sc in a.scenarios:
            t0 = time.time()
            EXPS[e](ctx, sc)
            log(f"== {e} {sc} finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
