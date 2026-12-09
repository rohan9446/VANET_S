#!/usr/bin/env python3
"""
stage3_fl.py - neural and federated experiments of the JDSIS #12314 revision (Flower 1.43 Message API, PyTorch).

Same training population, weights, evaluation sets, thresholds and metrics as stage3_trees.py (s3lib.py):
clients are the stage-2 RSU training clients of each seed; every training view carries weight 1/m_train; client
weights for aggregation are the sums of those weights; scored messages use the primary RSU view.

Models
  mlp      MLP (64-64) on the engineered RSU-view features of the tree models (content, per-RSU sequence and history,
           RSU-local reports rx100, range plausibility); standardized with training statistics, missing values 0
           (has_prev and rcv_n carry the missingness).
  lstm<w>  LSTM (64) over the sender's last w messages heard by the RSU (stage-2 windows), per step: time, x and y
           relative to the current message, speed, acceleration, heading (sin, cos), road-edge distance, distance to
           the RSU / R; packed by length (real masking). w = 1 is the old length-1 input.
  Training: Adam 1e-3, batch 256, class-balanced weighted BCE; centralized models use ONE Adam optimizer for the whole
  run and stop early on tune AUC (at most 50 epochs, patience 5); federated clients create a fresh Adam optimizer each
  round (its state is local and not aggregated) and run 1 local epoch; at least 20 and at most 50 rounds, stopping
  after 5 rounds without a better tune AUC (a development run showed the federated LSTM still improving at round 20).
  Centralized models can run on the GPU (--device cuda); federated clients run on CPU.

Experiments
  X8   FedAvg (B6, mu = 0) and FedProx (B7, mu in {0.001, 0.01, 0.1}) for mlp and lstm10 on the RSU clients, 20-50 rounds
       with the global model evaluated after every round (learning curves; 5/10/20 rounds read off the curve); the
       round and mu are chosen on tune; per-round, per-client diagnostics (task loss, proximal penalty, their ratio,
       update norm); centralized reference B2-nn on the pooled views; communication per round.
  X10  Centralized lstm with w = 1, 5, 10, 20 (and the federated lstm10 of X8).
  X12  Typical prior federated setup re-implemented on these splits: MLP on raw BSM fields (claimed position x, y,
       speed, acceleration, heading; and the same without position), random IID clients (k = number of RSU clients),
       FedAvg 20 rounds, global message rows; centralized MLP on the same fields for reference.
  B5   Flower FedXgbBagging (multi-round federated trees) on the RSU clients: one local boosting round per client per
       round, trees appended by the server (Flower's bagging aggregation), depth and learning rate from hparams,
       number of rounds chosen on tune (at most 60). B5 is the one exception to client-weighted aggregation: every
       client's tree is appended unweighted; the 1/m_train sample weights apply inside each client's training.
       Communication is measured: the bytes of the global model each client downloads and of the tree it uploads.
Every federated run uses Flower's simulation runtime (Ray). Every round must return exactly one valid update from each
client (checked in aggregate_train and again after the run); a missing or failed client aborts the run. Tests compare
a Flower FedAvg/FedProx run with an in-process loop that applies the same client training and weighted averaging.

Scores: neural models are scored by their logits and B5 by its margin (monotone in the probability). Float32
probabilities saturate at exactly 1.0 for confident models, which ties normals with attacks (1.1.1 and earlier).

Resume: a finished configuration is skipped only if its fingerprint (code, stage-2 identity, attack scope,
configuration: rounds, CFG, mu, model, window, n_boot, device) matches and its predictions and models exist; anything
else is recomputed. Use a fresh --out for the final run.

Usage (cluster; the windows must exist: stage2_build.py --windows-only):
  python stage3_fl.py --stage2 stage2 --out results_final --exp X8 X10 X12 B5 --threads 8
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import s3lib as L
import stage3_trees as T

VERSION = "1.1.2"
STEP = ["dt", "dx", "dy", "spd", "acl", "hed_sin", "hed_cos", "edge", "rng"]
WIN_COLS = ["w_t_abs_ns", "w_x_abs", "w_y_abs", "w_spd", "w_acl", "w_hed", "w_edge", "w_rng"]
MUS = [0.0, 0.001, 0.01, 0.1]
ROUNDS = 50                # at most; at least ROUNDS_MIN, then stop after PATIENCE rounds without a better tune AUC
ROUNDS_MIN = 20            # so that the 5/10/20-round points of the learning curve always exist
CFG = {"lr": 1e-3, "batch": 256, "local_epochs": 1, "hidden": 64, "max_epochs": 50, "patience": 5}
EK = ["eval_set", "file", "sender_id", "messageID"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def arrow_of(con, sql):
    rel = con.sql(sql)
    for m in ("to_arrow_table", "fetch_arrow_table", "arrow"):
        if hasattr(rel, m):
            return getattr(rel, m)()
    raise RuntimeError("no Arrow export in this DuckDB version")


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------
def _files(S, kind, splits):
    return "[" + ", ".join(f"'{L.q(os.path.join(S.d, kind, s + '.parquet'))}'" for s in splits) + "]"


def windows_from_arrow(tbl, w):
    """(n, w, 9) float32 step features (oldest first, zero padded at the end) and lengths, from stage-2 list columns."""
    cols = {}
    for c in WIN_COLS:
        a = tbl.column(c).combine_chunks()
        cols[c] = (np.asarray(a.offsets), np.asarray(a.values))
    off = cols["w_spd"][0]
    n = len(off) - 1
    full = np.diff(off)
    ln = np.minimum(full, w)
    end = off[1:]
    start = end - ln
    J = np.arange(w)[None, :]
    valid = J < ln[:, None]
    idx = np.where(valid, start[:, None] + J, 0)
    cur = end - 1
    g = lambda c: cols[c][1]
    t = (g("w_t_abs_ns")[idx].astype(np.float64) - g("w_t_abs_ns")[cur][:, None]) / 1e9
    x = g("w_x_abs")[idx] - g("w_x_abs")[cur][:, None]
    y = g("w_y_abs")[idx] - g("w_y_abs")[cur][:, None]
    hed = np.radians(g("w_hed")[idx].astype(np.float64))
    feats = [t, x, y, g("w_spd")[idx], g("w_acl")[idx], np.sin(hed), np.cos(hed), g("w_edge")[idx], g("w_rng")[idx]]
    X = np.stack([np.where(valid, np.nan_to_num(np.asarray(f, dtype=np.float64)), 0.0) for f in feats], axis=-1)
    return X.astype(np.float32), ln.astype(np.int64)


def load_rsu(S, R, seed, kind, w=None):
    """Training views (train_s<seed>) and primary eval views for model kind 'mlp' or 'lstm'.
    Returns (train_meta, Xtr, len_tr, eval_meta, Xev, len_ev, feature_names)."""
    splits = ["Train", "Validation", "Test"]
    sel_tr = f"v.train_s{seed}"
    sel_ev = f"v.is_primary AND v.eval_set IN ('tune', 'in_area', 'new_area')"
    base = (f"v.eval_set, v.file, v.sender_id, v.messageID, v.attack_type, v.attacker, v.vehicle_key, v.rsu_id, "
            f"v.wtrain_s{seed} AS w, v.keep_s{seed} AS keep")
    if kind == "mlp":
        fm, fs = T.feat_sql("rsu", T.RSU_FULL, T.LEVEL, alias="v")
        out = []
        for where, spl in ((sel_tr, ["Train"]), (sel_ev, splits)):
            df = S.con.execute(f"SELECT {base}, {fs} FROM read_parquet({_files(S, f'rsu_R{R}', spl)}) v WHERE {where}").df()
            out.append((df, T.X_of(df, fm), None))
        return out[0][0], out[0][1], None, out[1][0], out[1][1], None, T.names(fm)
    out = []
    wkey = "eval_set, file, sender_id, messageID, rsu_id"
    for where, spl in ((sel_tr, ["Train"]), (sel_ev, splits)):
        vf, wf = _files(S, f"rsu_R{R}", spl), _files(S, f"windows_R{R}", spl)
        # exactly one window per expected view: keys unique in the window table, every expected view matched
        dup = S.con.execute(f"SELECT count(*) - count(DISTINCT ({wkey})) FROM read_parquet({wf})").fetchall()[0][0]
        if dup:
            raise RuntimeError(f"{S.sc} R{R}: {dup} duplicated window keys in {spl}")
        n_exp, n_vk = S.con.execute(f"SELECT count(*), count(DISTINCT ({wkey})) FROM read_parquet({vf}) v "
                                    f"WHERE {where}").fetchall()[0]
        if n_vk != n_exp:      # with unique keys on both sides, equal join and view counts mean every view has its window
            raise RuntimeError(f"{S.sc} R{R}: {n_exp - n_vk} duplicated view keys in {spl}")
        tbl = arrow_of(S.con, f"""SELECT {base}, {', '.join('win.' + c for c in WIN_COLS)}
            FROM read_parquet({vf}) v JOIN read_parquet({wf}) win USING ({wkey})
            WHERE {where}""")
        if tbl.num_rows != n_exp:
            raise RuntimeError(f"{S.sc} R{R} {spl}: {n_exp - tbl.num_rows} expected views have no window")
        X, ln = windows_from_arrow(tbl, w)
        meta = tbl.drop_columns(WIN_COLS).to_pandas()
        out.append((meta, X, ln))
    return out[0][0], out[0][1], out[0][2], out[1][0], out[1][1], out[1][2], STEP


def standardizer(X, ln=None):
    """Per-feature mean and sd over training rows (over real steps for windows). Equal to the federated computation
    from client sums and sums of squares."""
    if X.ndim == 2:
        v = X.astype(np.float64)
        mu, sd = np.nanmean(v, 0), np.nanstd(v, 0)
    else:
        m = (np.arange(X.shape[1])[None, :] < ln[:, None])
        v = X[m].astype(np.float64)
        mu, sd = v.mean(0), v.std(0)
    sd = np.where(~np.isfinite(sd) | (sd < 1e-9), 1.0, sd)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_std(X, st, ln=None):
    Z = (X - st[0]) / st[1]
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim == 3:
        Z[~(np.arange(X.shape[1])[None, :] < ln[:, None])] = 0.0
    return Z.astype(np.float32)


def class_weights(y, w):
    w1, w0 = w[y == 1].sum(), w[y == 0].sum()
    return (w0 + w1) / (2 * w1), (w0 + w1) / (2 * w0)


# ------------------------------------------------------------------------------------------
# Models and local training (shared by centralized, Flower and the reference loop)
# ------------------------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d, h=CFG["hidden"]):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x, ln=None):
        return self.net(x).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, d, h=CFG["hidden"]):
        super().__init__()
        self.lstm = nn.LSTM(d, h, batch_first=True)
        self.head = nn.Linear(h, 1)

    def forward(self, x, ln):
        p = nn.utils.rnn.pack_padded_sequence(x, ln.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(p)
        return self.head(h[-1]).squeeze(-1)


def make_model(kind, d, seed):
    torch.manual_seed(seed)
    return MLP(d) if kind == "mlp" else LSTMNet(d)


def params_of(model):
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def set_params(model, p):
    model.load_state_dict({k: torch.as_tensor(np.asarray(v), dtype=torch.float32) for k, v in p.items()})


def n_params(model):
    return int(sum(v.numel() for v in model.state_dict().values()))


def make_optimizer(model, lr=CFG["lr"]):
    return torch.optim.Adam(model.parameters(), lr=lr)


def optimizer_steps(opt):
    st = [v.get("step") for v in opt.state.values() if "step" in v]
    return int(float(st[0])) if st else 0


def local_train(model, data, epochs, mu, seed, lr=CFG["lr"], batch=CFG["batch"], device="cpu"):
    """One federated client update: a fresh Adam optimizer for this round (optimizer state is not carried between
    rounds or sent to the server), then run_epochs."""
    return run_epochs(model, make_optimizer(model, lr), data, epochs, mu, seed, batch, device)


def run_epochs(model, opt, data, epochs, mu, seed, batch=CFG["batch"], device="cpu"):
    """Weighted BCE (sample weight x class weight) with the given optimizer; FedProx term (mu/2)||theta - theta_0||^2
    relative to the parameters at the start of the call. Returns diagnostics: mean task loss, mean proximal penalty,
    update norm."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g0 = [p.detach().clone() for p in model.parameters()]
    X, y, sw = torch.from_numpy(data["X"]), torch.from_numpy(data["y"].astype(np.float32)), torch.from_numpy(data["sw"])
    ln = torch.from_numpy(data["len"]) if data.get("len") is not None else None
    bce = nn.BCEWithLogitsLoss(reduction="none")
    task_sum = prox_sum = wsum = 0.0
    model.train()
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(y)), max(1, math.ceil(len(y) / batch))):
            ii = torch.from_numpy(idx)
            out = model(X[ii].to(device), ln[ii] if ln is not None else None)
            wb = sw[ii].to(device)
            task = (bce(out, y[ii].to(device)) * wb).sum() / wb.sum()
            prox = sum(((p - q) ** 2).sum() for p, q in zip(model.parameters(), g0)) * (mu / 2) if mu > 0 else torch.zeros(())
            opt.zero_grad()
            (task + prox).backward()
            opt.step()
            task_sum += float(task.detach()) * len(idx)
            prox_sum += float(prox.detach()) * len(idx)
            wsum += len(idx)
    upd = math.sqrt(sum(float(((p.detach() - q) ** 2).sum()) for p, q in zip(model.parameters(), g0)))
    t, pr = task_sum / max(wsum, 1), prox_sum / max(wsum, 1)
    return {"task_loss": t, "prox_penalty": pr, "prox_to_task": pr / t if t else None, "update_norm": upd}


@torch.no_grad()
def predict_nn(model, X, ln=None, batch=8192):
    """Scores are the model's logits (float64), not sigmoid probabilities: a float32 sigmoid saturates at exactly 1.0
    for logits above ~17, which ties confident normals and attacks and corrupts AUC, TPR at low FPR and thresholds.
    The logit is monotone in the probability, so rankings are otherwise unchanged."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(dev)
            lb = torch.from_numpy(ln[i:i + batch]) if ln is not None else None
            out.append(model(xb, lb).double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def client_datasets(meta, X, ln, cw):
    """Per-client arrays: features, labels, sample weights (1/m x class weight), client weight (sum of 1/m)."""
    y = meta.attacker.to_numpy().astype(np.int64)
    w = meta.w.to_numpy().astype(np.float64)
    sw = (w * np.where(y == 1, cw[0], cw[1])).astype(np.float32)
    out = {}
    for c, idx in meta.groupby("rsu_id").indices.items():
        out[c] = {"X": X[idx], "y": y[idx], "sw": sw[idx], "len": ln[idx] if ln is not None else None,
                  "weight": float(w[idx].sum()), "rows": int(len(idx)), "attack_rows": int(y[idx].sum())}
    return out


# ------------------------------------------------------------------------------------------
# Federated training: Flower simulation and the in-process reference loop
# ------------------------------------------------------------------------------------------
_CLIENT_CACHE = {}


def _client_data(path):
    if path not in _CLIENT_CACHE:
        z = np.load(path, allow_pickle=False)
        _CLIENT_CACHE[path] = {"X": z["X"], "y": z["y"], "sw": z["sw"], "len": z["len"] if z["len"].size else None,
                               "weight": float(z["weight"])}
    return _CLIENT_CACHE[path]


def checked_strategy(cls, n_expected, holder):
    """The Flower strategy with a completeness check: every round, each of the n_expected clients must return
    exactly one valid update (Flower would otherwise aggregate the valid replies and only log the failures)."""

    class Checked(cls):
        def aggregate_train(self, server_round, replies):
            replies = list(replies)
            errs = [m for m in replies if m.has_error()]
            ids = sorted(int(m.content["metrics"]["partition-id"]) for m in replies if not m.has_error())
            if errs or len(replies) != n_expected or ids != list(range(n_expected)):
                holder["error"] = (f"round {server_round}: {len(replies)} replies, {len(errs)} failed, partition ids "
                                   f"{ids}; {n_expected} expected")
                raise RuntimeError(holder["error"])
            return super().aggregate_train(server_round, replies)

    return Checked


def check_rounds(holder, diags, n_clients, what):
    """After a simulation: no reported error, consecutive rounds 0..last evaluated, one diagnostic per client and round."""
    if holder.get("error"):
        raise RuntimeError(f"{what}: federated run aborted: {holder['error']}")
    rounds = sorted(holder["eval"])
    if not rounds or rounds != list(range(rounds[-1] + 1)) or rounds[-1] < 1:
        raise RuntimeError(f"{what}: incomplete rounds {rounds}")
    for r in rounds[1:]:
        if sorted(x["pid"] for x in diags.get(r, [])) != list(range(n_clients)):
            raise RuntimeError(f"{what}: round {r} has updates from {sorted(x['pid'] for x in diags.get(r, []))}")


def run_flower(clients, kind, d, rounds, mu, seed, round_eval, n_cpus, workdir, fail_at=None):
    """FedAvg (mu = 0) or FedProx (mu > 0) with Flower's simulation runtime. clients: ordered dict name -> data.
    round_eval(round, params) -> metrics dict, called before round 1 and after every round (global model).
    fail_at = (round, partition id): test hook, that client fails in that round.
    Returns (per-round global params, per-round eval, per-round per-client diagnostics)."""
    from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
    from flwr.serverapp.strategy import FedAvg, FedProx
    from flwr.simulation import run_simulation

    names = list(clients)
    paths = []
    os.makedirs(workdir, exist_ok=True)
    for i, c in enumerate(names):
        p = os.path.join(workdir, f"client{i}.npz")
        cd = clients[c]
        np.savez(p, X=cd["X"], y=cd["y"], sw=cd["sw"], len=cd["len"] if cd["len"] is not None else np.zeros(0, np.int64),
                 weight=np.array(cd["weight"]))
        paths.append(p)
    diag_dir = os.path.join(workdir, "diag")
    os.makedirs(diag_dir, exist_ok=True)
    holder = {"params": {}, "eval": {}}
    init = make_model(kind, d, L.stable_seed("init", seed))
    epochs = CFG["local_epochs"]

    client_app = ClientApp()

    @client_app.train()
    def train(msg, context):
        torch.set_num_threads(1)
        pid = int(context.node_config["partition-id"])
        data = _client_data(paths[pid])
        model = make_model(kind, d, 0)
        model.load_state_dict({k: v.to(torch.float32) for k, v in msg.content["arrays"].to_torch_state_dict().items()})
        conf = msg.content["config"]
        rnd = int(conf["server-round"])
        m = float(conf.get("proximal-mu", 0.0)) if "proximal-mu" in conf else 0.0
        if fail_at is not None and (rnd, pid) == tuple(fail_at):
            raise RuntimeError(f"injected failure of client {pid} in round {rnd}")
        dg = local_train(model, data, epochs, m, L.stable_seed("local", seed, rnd, pid))
        dg.update({"round": rnd, "pid": pid, "client": names[pid], "client_weight": data["weight"]})
        json.dump(dg, open(os.path.join(diag_dir, f"r{rnd}_c{pid}.json"), "w"))
        return Message(RecordDict({"arrays": ArrayRecord(model.state_dict()),
                                   "metrics": MetricRecord({"client-weight": data["weight"], "partition-id": pid})}),
                       reply_to=msg)

    server_app = ServerApp()

    @server_app.main()
    def main(grid, context):
        n = len(names)
        kw = dict(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=n, min_evaluate_nodes=0,
                  min_available_nodes=n, weighted_by_key="client-weight")
        strat = (checked_strategy(FedProx, n, holder)(proximal_mu=mu, **kw) if mu > 0
                 else checked_strategy(FedAvg, n, holder)(**kw))

        def evaluate_fn(rnd, arrays):
            p = {k: v.numpy() for k, v in arrays.items()}
            holder["params"][rnd] = p
            holder["eval"][rnd] = round_eval(rnd, p)
            return MetricRecord({"tune_auc": float(holder["eval"][rnd].get("tune_auc", float("nan")))})

        def should_stop(rnd, result):
            if holder.get("error"):
                return True
            if rnd < min(ROUNDS_MIN, rounds):
                return False
            ev = holder["eval"]
            best = max((r for r in ev if r >= 1), key=lambda r: (ev[r]["tune_auc"], -r))
            return rnd - best >= CFG["patience"]

        strat.start(grid=grid, initial_arrays=ArrayRecord(init.state_dict()), num_rounds=rounds,
                    train_config=ConfigRecord({}), evaluate_fn=evaluate_fn, should_stop=should_stop)

    run_simulation(server_app=server_app, client_app=client_app, num_supernodes=len(names),
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0},
                                   "init_args": {"num_cpus": n_cpus, "include_dashboard": False}})
    diags = {}
    for f in os.listdir(diag_dir):
        dg = json.load(open(os.path.join(diag_dir, f)))
        diags.setdefault(dg["round"], []).append(dg)
    check_rounds(holder, diags, len(names), f"{kind} mu={mu}")
    return holder["params"], holder["eval"], {r: sorted(v, key=lambda x: x["client"]) for r, v in diags.items()}


def run_reference(clients, kind, d, rounds, mu, seed):
    """The same algorithm without Flower: every client trains from the global model (same seeds), the server averages
    with the client weights. Used to check the Flower wiring."""
    names = list(clients)
    glob = params_of(make_model(kind, d, L.stable_seed("init", seed)))
    hist = {0: glob}
    for rnd in range(1, rounds + 1):
        acc, tot = None, 0.0
        for pid, c in enumerate(names):
            m = make_model(kind, d, 0)
            set_params(m, glob)
            local_train(m, clients[c], CFG["local_epochs"], mu, L.stable_seed("local", seed, rnd, pid))
            p = params_of(m)
            wgt = clients[c]["weight"]
            acc = {k: v.astype(np.float64) * wgt for k, v in p.items()} if acc is None else {k: acc[k] + p[k] * wgt for k in acc}
            tot += wgt
        glob = {k: v / tot for k, v in acc.items()}
        hist[rnd] = glob
    return hist


# ------------------------------------------------------------------------------------------
# Experiments
# ------------------------------------------------------------------------------------------
def prepare(S, R, seed, kind, w):
    trm, Xtr, ltr, evm, Xev, lev, fnames = load_rsu(S, R, seed, "mlp" if kind == "mlp" else "lstm", w)
    st = standardizer(Xtr, ltr)
    Ztr, Zev = apply_std(Xtr, st, ltr), apply_std(Xev, st, lev)
    cw = class_weights(trm.attacker.to_numpy(), trm.w.to_numpy())
    evm["keep"] = evm["keep"].astype(bool)
    return trm, Ztr, ltr, evm, Zev, lev, fnames, cw


def tune_auc_fn(evm, Zev, lev, kind, d):
    tmask = ((evm.eval_set == "tune") & evm.keep).to_numpy()
    yt = evm.attacker.to_numpy()[tmask]
    Zt = Zev[tmask]
    lt = lev[tmask] if lev is not None else None

    def f(params, extra_sets=False):
        m = make_model(kind, d, 0)
        set_params(m, params)
        out = {"tune_auc": L.RankAUC(yt, predict_nn(m, Zt, lt)).auc()}
        if extra_sets:
            s = predict_nn(m, Zev, lev)
            for e in L.HOLDOUTS:
                k = ((evm.eval_set == e) & evm.keep).to_numpy()
                out[f"{e}_auc"] = L.RankAUC(evm.attacker.to_numpy()[k], s[k]).auc()
        return out
    return f


def score_and_save(ctx, exp, sc, cid, res, model, evm, Zev, lev, seed, fp, trv, exp_keys):
    ti = time.time()
    s = predict_nn(model, Zev, lev)
    pt = time.time() - ti
    pred = evm.assign(score=s)
    T.check_scored(pred, f"{exp} {sc} {cid}", exp_keys)
    subs = {}
    if trv is not None:
        subs["in_area_unseen_vehicles"] = ("in_area", ~pred.vehicle_key.isin(trv))
    tm = time.time()
    res["metrics"] = L.evaluate_all(pred, ctx.n_boot, seed, subs)
    res.setdefault("timing", {}).update({"predict_seconds": round(pt, 3), "metrics_seconds": round(time.time() - tm, 3)})
    L.save_result(ctx.out, exp, sc, cid, res, pred, fp)
    log(f"{exp} {sc} {cid}: new_area AUC {res['metrics']['sets']['new_area']['auc']:.4f}")


def train_centralized(ctx, kind, d, trm, Ztr, ltr, cw, f_tune, seed):
    """Centralized training: ONE Adam optimizer for the whole run (its state persists across epochs); early stopping
    on tune AUC."""
    y = trm.attacker.to_numpy().astype(np.int64)
    w = trm.w.to_numpy()
    data = {"X": Ztr, "y": y, "sw": (w * np.where(y == 1, cw[0], cw[1])).astype(np.float32), "len": ltr}
    dev = ctx.device if (ctx.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model = make_model(kind, d, L.stable_seed("init", seed)).to(dev)
    opt = make_optimizer(model)
    best, best_ep, curve, bad = (-1, None), 0, [], 0
    t0 = time.time()
    for ep in range(1, CFG["max_epochs"] + 1):
        run_epochs(model, opt, data, 1, 0.0, L.stable_seed("central", seed, ep), device=dev)
        a = f_tune(params_of(model))["tune_auc"]
        curve.append(a)
        if a > best[0]:
            best, best_ep, bad = (a, params_of(model)), ep, 0
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break
    steps = optimizer_steps(opt)
    model = make_model(kind, d, 0)
    set_params(model, best[1])
    return model, {"epochs_run": len(curve), "best_epoch": best_ep, "tune_auc_curve": curve, "device": dev,
                   "optimizer": "one Adam optimizer for the whole run", "optimizer_steps": steps,
                   "train_seconds": round(time.time() - t0, 1)}


CENTRALIZED = ("B2-nn", "central-mlp")     # trained by train_centralized on ctx.device; everything else is Flower on CPU


def fl_config(exp, method, kind, mu, R, seed, ctx, extra=None):
    central = method in CENTRALIZED
    return {"exp": exp, "method": method, "model": kind, "mu": mu, "R": R, "seed": seed, "rounds_max": ROUNDS,
            "rounds_min": ROUNDS_MIN, "cfg": CFG, "n_boot": ctx.n_boot, "engine": None if central else "flwr",
            "device": ctx.device if central else "cpu", "version": VERSION, **(extra or {})}


def exp_x8(ctx, sc, kinds=("mlp", "lstm10")):
    S = L.Stage2(ctx.stage2, sc)
    exp_keys = T.expected_keys(S)
    for R in ctx.radii:
        for seed in ctx.seeds:
            for kind in kinds:
                w = None if kind == "mlp" else int(kind[4:])
                mk = "mlp" if kind == "mlp" else "lstm"
                win = mk == "lstm"
                c_cid = L.config_id(method="B2-nn", model=kind, R=R, seed=seed)
                c_fp = L.fingerprint(S, fl_config("X8", "B2-nn", kind, 0.0, R, seed, ctx), windows=win)
                todo_c = ctx.force or not L.done(ctx.out, "X8", sc, c_cid, c_fp)
                fl = {}
                for mu in MUS:
                    meth = "FedAvg" if mu == 0 else "FedProx"
                    cid = L.config_id(method=meth, model=kind, mu=mu, R=R, seed=seed)
                    fp = L.fingerprint(S, fl_config("X8", meth, kind, mu, R, seed, ctx), windows=win)
                    if ctx.force or not L.done(ctx.out, "X8", sc, cid, fp):
                        fl[mu] = (meth, cid, fp)
                if not todo_c and not fl:
                    continue
                trm, Ztr, ltr, evm, Zev, lev, fn, cw = prepare(S, R, seed, mk, w)
                d = Ztr.shape[-1]
                f_tune = tune_auc_fn(evm, Zev, lev, mk, d)
                trv = set(trm.vehicle_key)
                common = {"scenario": sc, "R": R, "seed": seed, "model": kind, "features": fn, "cfg": CFG,
                          "stage3_fl_version": VERSION, "train": {"views": int(len(trm)), "weight": float(trm.w.sum())}}
                if todo_c:
                    model, info = train_centralized(ctx, mk, d, trm, Ztr, ltr, cw, f_tune, seed)
                    res = dict(common, exp="X8", method="B2-nn", training=info, timing={"train_seconds": info["train_seconds"]},
                               cost={"params": n_params(model), "upload_bytes": int(Ztr.nbytes + trm.shape[0] * 5)})
                    score_and_save(ctx, "X8", sc, c_cid, res, model, evm, Zev, lev, seed, c_fp, trv, exp_keys)
                if not fl:
                    continue
                clients = client_datasets(trm, Ztr, ltr, cw)
                for mu, (meth, cid, fp) in fl.items():
                    t0 = time.time()
                    wd = tempfile.mkdtemp(prefix="fl_", dir=ctx.tmp)
                    params, evals, diags = run_flower(clients, mk, d, ROUNDS, mu, seed,
                                                      lambda r, p: f_tune(p, extra_sets=True), ctx.threads, wd)
                    shutil.rmtree(wd, ignore_errors=True)
                    rounds = sorted(r for r in evals if r >= 1)
                    best_r = max(rounds, key=lambda r: (evals[r]["tune_auc"], -r))
                    model = make_model(mk, d, 0)
                    set_params(model, params[best_r])
                    npar = n_params(model)
                    res = dict(common, exp="X8", method=meth, mu=mu, rounds_max=ROUNDS, rounds_min=ROUNDS_MIN,
                               rounds_run=rounds[-1], selected_round=best_r,
                               learning_curve={r: evals[r] for r in sorted(evals)},
                               diagnostics={r: diags[r] for r in sorted(diags)},
                               clients=[{"client": c, "rows": v["rows"], "weight": v["weight"], "attack_rows": v["attack_rows"]}
                                        for c, v in clients.items()],
                               cost={"params": npar, "bytes_per_round": 2 * 4 * npar * len(clients),
                                     "bytes_to_selected_round": 2 * 4 * npar * len(clients) * best_r,
                                     "note": "every client downloads and uploads the float32 model once per round"},
                               timing={"federated_seconds": round(time.time() - t0, 1)}, framework="flwr",
                               client_optimizer="fresh Adam per client and round (state not carried between rounds)")
                    score_and_save(ctx, "X8", sc, cid, res, model, evm, Zev, lev, seed, fp, trv, exp_keys)


def exp_x10(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    exp_keys = T.expected_keys(S)
    R = 300
    for seed in ctx.seeds:
        for w in (1, 5, 10, 20):
            cid = L.config_id(method="B2-nn", model=f"lstm{w}", R=R, seed=seed)
            fp = L.fingerprint(S, fl_config("X10", "B2-nn", f"lstm{w}", 0.0, R, seed, ctx), windows=True)
            if not ctx.force and L.done(ctx.out, "X10", sc, cid, fp):
                continue
            trm, Ztr, ltr, evm, Zev, lev, fn, cw = prepare(S, R, seed, "lstm", w)
            f_tune = tune_auc_fn(evm, Zev, lev, "lstm", Ztr.shape[-1])
            model, info = train_centralized(ctx, "lstm", Ztr.shape[-1], trm, Ztr, ltr, cw, f_tune, seed)
            res = {"exp": "X10", "scenario": sc, "R": R, "seed": seed, "model": f"lstm{w}", "window": w, "features": fn,
                   "cfg": CFG, "training": info, "timing": {"train_seconds": info["train_seconds"]}, "stage3_fl_version": VERSION,
                   "window_lengths_train": {"mean": float(ltr.mean()), "share_full": float((ltr == w).mean())}}
            score_and_save(ctx, "X10", sc, cid, res, model, evm, Zev, lev, seed, fp, set(trm.vehicle_key), exp_keys)


RAW_WITH_POS = ["sender_pos_x", "sender_pos_y", "sender_spd", "sender_acl", "sender_hed"]
RAW_NO_POS = ["sender_spd", "sender_acl", "sender_hed"]


def exp_x12(ctx, sc):
    S = L.Stage2(ctx.stage2, sc)
    exp_keys = T.expected_keys(S)
    R = 300
    for seed in ctx.seeds:
        k = S.clients(R)["clients_per_seed"][f"s{seed}"]
        for fs_name, cols in (("raw_with_position", RAW_WITH_POS), ("raw_no_position", RAW_NO_POS)):
            jobs = {}
            for m in ("FedAvg-IID", "central-mlp"):
                cid = L.config_id(method=m, features=fs_name, R=R, seed=seed)
                fp = L.fingerprint(S, fl_config("X12", m, "mlp", 0.0, R, seed, ctx, {"columns": cols, "k": k}))
                if ctx.force or not L.done(ctx.out, "X12", sc, cid, fp):
                    jobs[m] = (cid, fp)
            if not jobs:
                continue
            sel = ", ".join(f'CAST(t."{c}" AS FLOAT) AS "{c}"' for c in cols)
            tr = T.glob_train(S, sel, f"t.trainpop_R{R}_s{seed}")
            ev = T.glob_eval(S, seed, sel)
            ev["keep"] = ev["keep"].astype(bool)
            Xtr, Xev = tr[cols].to_numpy(np.float32), ev[cols].to_numpy(np.float32)
            st = standardizer(Xtr)
            Ztr, Zev = apply_std(Xtr, st), apply_std(Xev, st)
            tr["w"] = 1.0
            cw = class_weights(tr.attacker.to_numpy(), tr.w.to_numpy())
            f_tune = tune_auc_fn(ev, Zev, None, "mlp", len(cols))
            common = {"exp": "X12", "scenario": sc, "R": R, "seed": seed, "features": fs_name, "columns": cols,
                      "model": "mlp", "cfg": CFG, "stage3_fl_version": VERSION,
                      "note": "typical prior setup: raw BSM fields, random IID clients, FedAvg; absolute claimed positions "
                              "are used only in the 'raw_with_position' variant, as in that setup"}
            if "central-mlp" in jobs:
                cid, fp = jobs["central-mlp"]
                model, info = train_centralized(ctx, "mlp", len(cols), tr, Ztr, None, cw, f_tune, seed)
                score_and_save(ctx, "X12", sc, cid, dict(common, method="central-mlp", training=info,
                                                         timing={"train_seconds": info["train_seconds"]}),
                               model, ev, Zev, None, seed, fp, None, exp_keys)
            if "FedAvg-IID" in jobs:
                cid, fp = jobs["FedAvg-IID"]
                rng = np.random.default_rng(L.stable_seed("x12iid", sc, seed))
                tr["rsu_id"] = [f"iid{j}" for j in rng.permutation(len(tr)) % k]
                clients = client_datasets(tr, Ztr, None, cw)
                t0 = time.time()
                wd = tempfile.mkdtemp(prefix="fl_", dir=ctx.tmp)
                params, evals, diags = run_flower(clients, "mlp", len(cols), ROUNDS, 0.0, seed,
                                                  lambda r, p: f_tune(p, extra_sets=True), ctx.threads, wd)
                shutil.rmtree(wd, ignore_errors=True)
                best_r = max((r for r in evals if r >= 1), key=lambda r: (evals[r]["tune_auc"], -r))
                model = make_model("mlp", len(cols), 0)
                set_params(model, params[best_r])
                score_and_save(ctx, "X12", sc, cid,
                               dict(common, method="FedAvg-IID", k=k, selected_round=best_r, rounds_run=max(evals),
                                    learning_curve={r: evals[r] for r in sorted(evals)},
                                    timing={"federated_seconds": round(time.time() - t0, 1)}),
                               model, ev, Zev, None, seed, fp, None, exp_keys)


B5_MAX_ROUNDS = 60


def exp_b5(ctx, sc):
    """Flower FedXgbBagging on the RSU clients (R = 300 m). Exception to the client-weighted aggregation of the other
    federated methods: Flower's bagging appends every client's new tree unweighted (its weighted_by_key affects only
    metric averaging); the 1/m_train sample weights still apply inside each client's training."""
    import xgboost as xgb
    from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
    from flwr.serverapp.strategy import FedXgbBagging
    from flwr.simulation import run_simulation

    S = L.Stage2(ctx.stage2, sc)
    tctx = T.Ctx(argparse.Namespace(stage2=ctx.stage2, out=ctx.out, n_boot=ctx.n_boot, threads=1, device="cpu",
                                    force=False, seeds=ctx.seeds, radii=[300], max_trees=None))
    hp = T.get_hp(tctx, S, recorded_settings=True)
    exp_keys = T.expected_keys(S)
    R = 300
    for seed in ctx.seeds:
        cid = L.config_id(method="B5-FedXgbBagging", R=R, seed=seed)
        fp = L.fingerprint(S, {"exp": "B5", "R": R, "seed": seed, "hp": T.hp_core(hp), "rounds_max": B5_MAX_ROUNDS,
                               "n_boot": ctx.n_boot, "local_rounds": 1, "base_score": 0.5, "version": VERSION})
        if not ctx.force and L.done(ctx.out, "B5", sc, cid, fp):
            continue
        t0 = time.time()
        fm, fs = T.feat_sql("rsu", T.RSU_FULL, T.LEVEL)
        tr = T.rsu_train(S, R, seed, fs)
        ev = T.rsu_eval(S, R, seed, fs)
        ev["keep"] = ev["keep"].astype(bool)
        Xe = T.X_of(ev, fm)
        tmask = ((ev.eval_set == "tune") & ev.keep).to_numpy()
        params = dict(T.xgb_params(hp, seed, tctx), base_score=0.5)     # one CPU thread per simulated client
        names = sorted(tr.rsu_id.unique())
        wd = tempfile.mkdtemp(prefix="fx_", dir=ctx.tmp)
        ddir = os.path.join(wd, "bytes")
        os.makedirs(ddir)
        paths = []
        for i, c in enumerate(names):
            d = tr[tr.rsu_id == c]
            p = os.path.join(wd, f"c{i}.npz")
            np.savez(p, X=T.X_of(d, fm), y=d.attacker.to_numpy(), w=T.class_balanced(d.attacker.to_numpy(), d.w.to_numpy()))
            paths.append(p)
        holder = {"bst": {}, "eval": {}}
        client_app = ClientApp()

        @client_app.train()
        def train(msg, context):
            pid = int(context.node_config["partition-id"])
            rnd = int(msg.content["config"]["server-round"])
            z = np.load(paths[pid])
            dtr = xgb.DMatrix(z["X"], label=z["y"], weight=z["w"], missing=np.nan, nthread=1)
            gm = msg.content["arrays"]["0"].numpy().tobytes()
            if gm == b"":
                bst = xgb.train(params, dtr, num_boost_round=1)
            else:
                bst = xgb.Booster(params=params)
                bst.load_model(bytearray(gm))
                bst.update(dtr, bst.num_boosted_rounds())
                bst = bst[bst.num_boosted_rounds() - 1: bst.num_boosted_rounds()]
            raw = bytes(bst.save_raw("json"))
            json.dump({"round": rnd, "pid": pid, "download_bytes": len(gm), "upload_bytes": len(raw)},
                      open(os.path.join(ddir, f"r{rnd}_c{pid}.json"), "w"))
            return Message(RecordDict({"arrays": ArrayRecord([np.frombuffer(raw, dtype=np.uint8)]),
                                       "metrics": MetricRecord({"num-examples": int(len(z["y"])), "partition-id": pid})}),
                           reply_to=msg)

        server_app = ServerApp()

        @server_app.main()
        def main(grid, context):
            n = len(names)
            strat = checked_strategy(FedXgbBagging, n, holder)(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=n,
                                                               min_evaluate_nodes=0, min_available_nodes=n)

            def evaluate_fn(rnd, arrays):
                raw = arrays["0"].numpy().tobytes()
                if raw == b"":
                    holder["eval"][rnd] = {"tune_auc": float("nan"), "trees": 0}
                    return MetricRecord({"tune_auc": 0.5})
                b = xgb.Booster(params=params)
                b.load_model(bytearray(raw))
                holder["bst"][rnd] = raw
                s = b.inplace_predict(Xe, predict_type="margin")       # margins: no float32 saturation at 1.0
                out = {"tune_auc": L.RankAUC(ev.attacker.to_numpy()[tmask], s[tmask]).auc(), "trees": b.num_boosted_rounds(),
                       "global_model_bytes": len(raw)}
                for e in L.HOLDOUTS:
                    k = ((ev.eval_set == e) & ev.keep).to_numpy()
                    out[f"{e}_auc"] = L.RankAUC(ev.attacker.to_numpy()[k], s[k]).auc()
                holder["eval"][rnd] = out
                return MetricRecord({"tune_auc": float(out["tune_auc"])})

            strat.start(grid=grid, initial_arrays=ArrayRecord([np.frombuffer(b"", dtype=np.uint8)]),
                        num_rounds=B5_MAX_ROUNDS, train_config=ConfigRecord({}), evaluate_fn=evaluate_fn)

        run_simulation(server_app=server_app, client_app=client_app, num_supernodes=len(names),
                       backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0},
                                       "init_args": {"num_cpus": ctx.threads, "include_dashboard": False}})
        diags = {}
        for f in os.listdir(ddir):
            dg = json.load(open(os.path.join(ddir, f)))
            diags.setdefault(dg["round"], []).append(dg)
        shutil.rmtree(wd, ignore_errors=True)
        check_rounds(holder, diags, len(names), f"B5 {sc} s{seed}")
        rounds = sorted(r for r in holder["eval"] if r >= 1)
        best_r = max(rounds, key=lambda r: (holder["eval"][r]["tune_auc"], -r))
        b = xgb.Booster()
        b.load_model(bytearray(holder["bst"][best_r]))
        ti = time.time()
        pred = ev.assign(score=np.asarray(b.inplace_predict(Xe, predict_type="margin"), dtype=np.float64))
        pt = time.time() - ti
        T.check_scored(pred, f"B5 {sc} s{seed}", exp_keys)
        up = {r: sum(x["upload_bytes"] for x in diags[r]) for r in rounds}
        down = {r: sum(x["download_bytes"] for x in diags[r]) for r in rounds}
        md = os.path.join(ctx.out, "models", "B5", sc)
        os.makedirs(md, exist_ok=True)
        open(os.path.join(md, cid + ".json"), "wb").write(holder["bst"][best_r])
        open(os.path.join(md, cid + "__last_round.json"), "wb").write(holder["bst"][rounds[-1]])
        tm = time.time()
        res = {"exp": "B5", "scenario": sc, "R": R, "seed": seed, "method": "B5-FedXgbBagging", "framework": "flwr",
               "hparams": T.hp_core(hp), "clients": len(names), "rounds_max": B5_MAX_ROUNDS, "selected_round": best_r,
               "aggregation": "Flower bagging: every client's new tree appended unweighted (exception to the client-weighted "
                              "aggregation of FedAvg/FedProx); 1/m_train sample weights inside each client's training",
               "learning_curve": {r: holder["eval"][r] for r in sorted(holder["eval"])},
               "cost": {"upload_bytes_per_round": up, "download_bytes_per_round": down,
                        "upload_bytes_to_selected_round": int(sum(up[r] for r in rounds if r <= best_r)),
                        "download_bytes_to_selected_round": int(sum(down[r] for r in rounds if r <= best_r)),
                        "model_json_bytes_selected": len(holder["bst"][best_r]),
                        "note": "measured payloads: each client downloads the previous global model and uploads its new tree"},
               "timing": {"federated_seconds": round(time.time() - t0, 1), "predict_seconds": round(pt, 3)},
               "stage3_fl_version": VERSION, "metrics": L.evaluate_all(pred, ctx.n_boot, seed)}
        res["timing"]["metrics_seconds"] = round(time.time() - tm, 3)
        arts = [os.path.relpath(os.path.join(md, cid + ".json"), ctx.out),
                os.path.relpath(os.path.join(md, cid + "__last_round.json"), ctx.out)]
        L.save_result(ctx.out, "B5", sc, cid, res, pred, fp, arts)
        log(f"B5 {sc} s{seed}: round {best_r} of {B5_MAX_ROUNDS}, new_area AUC {res['metrics']['sets']['new_area']['auc']:.4f}")


EXPS = {"X8": exp_x8, "X10": exp_x10, "X12": exp_x12, "B5": exp_b5}


class Ctx:
    def __init__(self, a):
        self.stage2, self.out, self.n_boot, self.threads = a.stage2, a.out, a.n_boot, a.threads
        self.force, self.seeds, self.radii = a.force, a.seeds, a.radii
        self.device = a.device
        self.tmp = a.tmp or os.path.join(a.out, "_tmp")
        os.makedirs(self.tmp, exist_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp", nargs="+", required=True, choices=list(EXPS))
    ap.add_argument("--scenarios", nargs="+", default=L.SCENARIOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=L.SEEDS)
    ap.add_argument("--radii", nargs="+", type=int, default=[300])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--device", default="cpu", help="cpu or cuda, for the centralized neural models only")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ctx = Ctx(a)
    import flwr
    log(f"stage3_fl {VERSION} | torch {torch.__version__} | flwr {flwr.__version__} | {a.exp} | {a.scenarios} | seeds {a.seeds}")
    for e in a.exp:
        for sc in a.scenarios:
            t0 = time.time()
            EXPS[e](ctx, sc)
            log(f"== {e} {sc} finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
