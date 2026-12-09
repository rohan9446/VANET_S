#!/usr/bin/env python3
"""
stage2_build.py - experiment-ready tables from local_reduce outputs (VeReMi NextGen, JDSIS #12314).

Implements the fixed protocol of the revision plan (v3.2, sections 6 and 7):
  * Gate: stage-1 readiness.json must be version 2.8, or 2.7 together with audit/history_recheck.json from
    recheck_compare.py (the 2.8 re-check of the history files, with outputs identical to 2.7). Every
    in-scope file must be ready, and its manifest must list exactly one message-level and one reception
    output per split, each with the row count found on disk. Missing entries fail the gate.
  * Scope: the 14 attacks other than timeDelayAttack.
  * File-matched normals: every (run, sender) is assigned by a fixed hash to one in-scope attack file and
    contributes its label-0 messages from that file only (sel_matched). The single-file policy (all normals
    from accelerationMultiplication) is kept only for the shortcut comparison (sel_single).
  * Source events and partitioning. Every row carries the ground-truth event it derives from (src_sender_id,
    src_messageID) and that event's true send time (part_time_ns). Generated copies are traced to their
    original: Sybil ghost k of message m has ID m + 2,000,000 + k and send time t_m + f * (2,000,000 + k);
    a DoS copy has ID m + 2,000,000 + k and send time t_m + round(5e8 / amount) * (k + 1). The Train split
    is cut into fit (part_time_ns before 85% of the window) and tune by the SOURCE event's time, so a copy
    always falls on the same side as its original, in every file. Copies that cannot be traced have no
    trusted time; in Train they are set aside (eval_set 'untraced') and counted. Claimed times stay the
    input of the sequence features. Validation -> in_area hold-out; Test -> new_area hold-out (primary).
  * Reception position (decides which virtual RSU hears a message): the sender's true position; a traced
    Sybil ghost is delivered to the receivers of its original, so it is received at the attacker's true
    position at the original send time; other messages without ground truth use the same vehicle's
    nearest-in-time true position (DoS copies: <= 0.375 s); otherwise the claimed position (counted).
  * Virtual RSUs: square grid, spacing sqrt(2)*R, anchored at (0, 0); R = 300 m and 500 m; an RSU hears a
    message if the reception position lies within R (1-4 RSUs per message, m_hear). The nearest RSU is the
    primary (responsible) RSU.
  * Training clients and population, per R and per seed (after the fit/tune cut and downsampling):
    an RSU is a client for seed s if it hears at least 100 kept fit messages including both classes.
    Training views = kept fit views at clients; each message in the population is weighted 1/m_train,
    where m_train counts its CLIENT views only, so its weights sum to 1. Kept fit messages no client hears
    are outside the population (counted). Every baseline (B1-B7, global-view partitions) uses this
    population: RSU views with wtrain_s<s>, or the global rows flagged trainpop_R<R>_s<s>.
  * Inference: every non-fit message is scored once. Global models (B2-B7) use the primary RSU's view.
    B1 (local-only): routing_R<R> gives, per seed, the model (nearest client that hears the message) and
    the view whose features are used (that client's own view). If no client hears it (fallback), the
    primary RSU applies the nearest client's model to its own view (model sharing); b1_view_rsu is then
    the primary RSU. Every routed view exists in the RSU table.
  * Receiver information. RSU views carry RSU-LOCAL reception aggregates (rr_<level>_*): only reports of
    receiving vehicles inside that RSU's coverage, i.e. receivers forward reception reports to an RSU
    they are in range of; no report sharing between RSUs. The global table keeps the stage-1 aggregates
    over ALL receivers (L-all), valid only for the global view (oracle reference). Both at the 8
    observability levels; a model uses exactly one level; delay is never used.
  * Other features (never absolute positions or times): message content; sequence features per sender
    over the whole file (global view) and per sender as heard by each RSU (no state handed over); history
    availability as its own group; range plausibility of the claimed position w.r.t. the RSU.
  * Downsampling (vehicle-stratified sampling, seeded, 5 seeds): all normals kept; each attack type gets
    the same quota so attacks make up about 25% of each split; every attacker vehicle (Sybil ghosts grouped
    by their traced attacker) keeps an evenly spaced share of its attack messages, ordered by source time.
    Vehicles with few messages can keep none; vehicle coverage is measured and reported, not guaranteed.
    Sequence features are computed on the full files before any row is dropped. Stored as keep_s<seed>.

Outputs (one folder per scenario):
  global/<Split>.parquet         one row per selected message (global view, source event, partition flags)
  rsu_R<R>/<Split>.parquet       one row per (message, hearing RSU) for sel_matched messages, with client,
                                 training and weight columns per seed
  routing_R<R>/<Split>.parquet   per seed and non-fit message: primary RSU, B1 model RSU, B1 view RSU, fallback
  clients_R<R>.json              RSU centres, coverage and kept-fit counts, client flags per seed
  audit.json                     gate, tracing, partition, coverage, clients, population, routing, invariants
plus schema.json (feature groups and contracts) and summary.csv at the top level.

Usage (cluster):
  python stage2_build.py --in /path/to/stage1/out --out /path/to/stage2 [--scenarios highway_2 ...]
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

VERSION = "1.2"
VERSION_TABLES = "1.1"            # the tables of 1.2 are identical to 1.1; 1.2 adds the --windows-only mode
STAGE1_VERSIONS = ("2.7", "2.8")       # 2.7 needs audit/history_recheck.json (recheck_compare.py)
RECHECK_VERSION = "2.8"
HISTORY_ATTACKS = ["zeroSpeedReport", "reversedHeading"]
SPLITS = ["Train", "Validation", "Test"]
RUN = {"Train": "trainval", "Validation": "trainval", "Test": "test"}
ALL_ATTACKS = ["accelerationMultiplication", "constantPositionOffset", "constantSpeedOffset", "dataReplay",
               "dosAttack", "feignedBraking", "positionMirroring", "randomPositionOffset", "randomSpeedOffset",
               "reversedHeading", "suddenConstantSpeed", "suddenStop", "timeDelayAttack", "trafficCongestionSybil",
               "zeroSpeedReport"]
OUT_OF_SCOPE = ["timeDelayAttack"]
IN_SCOPE = [a for a in ALL_ATTACKS if a not in OUT_OF_SCOPE]
SINGLE_FILE_NORMALS = "accelerationMultiplication"
RADII = [300, 500]
MIN_CLIENT_MSGS = 100             # kept fit messages an RSU must hear to train a model
MIN_CLIENT_PER_CLASS = 1          # and at least this many of each class (a supervised model needs both)
FIT_SHARE = 0.85
SEEDS = [0, 1, 2, 3, 4]
ATTACK_SHARE = 0.25
ASSIGN_SALT = "jdsis12314-file-matched-normals-v1"
LEVELS = ["rx100", "rx75", "rx50", "rx25", "rv75", "rv50", "rv25", "rx1"]
OBS_BIT = {"rx100": None, "rx75": 1, "rx50": 2, "rx25": 4, "rv75": 8, "rv50": 16, "rv25": 32, "rx1": 64}  # stage-1 obs_mask
RCV_STATS = ["n", "dist_mean", "dist_min", "dist_max"]
CONTENT = ["sender_spd", "sender_acl", "sender_hed", "sender_dist_to_road_edge"]
SEQ = ["dt", "dist", "v_implied", "spd_resid", "acl_resid", "hed_move_resid", "dhed", "pred_err"]
HIST = ["has_prev", "hist_len"]
RANGE = ["r_dist_claim_rsu", "r_range_ratio", "r_out_of_range"]
SYBIL_K = 6                       # ghost index k = 0..amount-1, amount in 4..6  [traffic_congestion_sybil]
SYBIL_FREQ = (1000, 100000)       # frequency in ns per ID step                 [set_up_misbehavior_config]
EVAL_SCORED = ("tune", "in_area", "new_area")
WINDOW_MAX = 20                   # longest per-RSU message window stored for the sequence models (X10)


def _q(p):
    return p.replace("\\", "/").replace("'", "''")


def _register(con, name, df):
    """Register a DataFrame as an Arrow table, after draining any pending result.
    Arrow avoids the pandas string dtype, which older DuckDB releases cannot read."""
    con.execute("SELECT 1").fetchall()
    con.register(name, pa.Table.from_pandas(df, preserve_index=False))


def assign_file(scenario, run, sender_id):
    """Fixed, machine-independent assignment of a normal sender to one in-scope attack file."""
    h = hashlib.sha256(f"{ASSIGN_SALT}|{scenario}|{run}|{sender_id}".encode()).hexdigest()
    return IN_SCOPE[int(h[:12], 16) % len(IN_SCOPE)]


def seq_sql(part, prefix):
    """Sequence features over rows ordered by claimed send time within `part` (a PARTITION BY list).
    Heading convention (checked on ground truth): degrees clockwise from north, bearing = atan2(dx, dy)."""
    w = f"OVER (PARTITION BY {part} ORDER BY sendTime_ns, messageID)"
    lag = lambda c: f"lag({c}) {w}"
    return f"""
        {lag('sendTime_ns')} AS _pt, {lag('sender_pos_x')} AS _px, {lag('sender_pos_y')} AS _py,
        {lag('sender_spd')} AS _ps, {lag('sender_acl')} AS _pa, {lag('sender_hed')} AS _ph,
        (row_number() {w}) - 1 AS {prefix}hist_len"""


def seq_finish(prefix):
    dt = "((sendTime_ns - _pt) / 1e9)"
    dist = "sqrt(pow(sender_pos_x - _px, 2) + pow(sender_pos_y - _py, 2))"
    ang = lambda a, b: f"abs(fmod(fmod(({a}) - ({b}) + 180, 360) + 360, 360) - 180)"
    bearing = "fmod(degrees(atan2(sender_pos_x - _px, sender_pos_y - _py)) + 360, 360)"
    px = "(_px + _ps * {dt} * sin(radians(_ph)))".format(dt=dt)
    py = "(_py + _ps * {dt} * cos(radians(_ph)))".format(dt=dt)
    return f"""
        CAST(_pt IS NOT NULL AS INTEGER) AS {prefix}has_prev,
        CASE WHEN _pt IS NULL THEN NULL ELSE {dt} END AS {prefix}dt,
        CASE WHEN _pt IS NULL THEN NULL ELSE {dist} END AS {prefix}dist,
        CASE WHEN _pt IS NULL OR {dt} <= 0 THEN NULL ELSE {dist} / {dt} END AS {prefix}v_implied,
        CASE WHEN _pt IS NULL OR {dt} <= 0 THEN NULL ELSE abs({dist} / {dt} - (sender_spd + _ps) / 2) END AS {prefix}spd_resid,
        CASE WHEN _pt IS NULL OR {dt} <= 0 THEN NULL ELSE abs((sender_spd - _ps) / {dt} - (sender_acl + _pa) / 2) END AS {prefix}acl_resid,
        CASE WHEN _pt IS NULL OR {dist} < 1.0 THEN NULL ELSE {ang('sender_hed', bearing)} END AS {prefix}hed_move_resid,
        CASE WHEN _pt IS NULL THEN NULL ELSE {ang('sender_hed', '_ph')} END AS {prefix}dhed,
        CASE WHEN _pt IS NULL THEN NULL ELSE sqrt(pow(sender_pos_x - {px}, 2) + pow(sender_pos_y - {py}, 2)) END AS {prefix}pred_err"""


def rcv_aggs(prefix):
    """Reception aggregates at the 8 observability levels over rows (rx_id, obs_mask, d)."""
    out = []
    for l in LEVELS:
        c = "" if OBS_BIT[l] is None else f" FILTER (WHERE (obs_mask & {OBS_BIT[l]}) <> 0)"
        out += [f"count(DISTINCT rx_id){c} AS {prefix}{l}_n", f"avg(d){c} AS {prefix}{l}_dist_mean",
                f"min(d){c} AS {prefix}{l}_dist_min", f"max(d){c} AS {prefix}{l}_dist_max"]
    return ", ".join(out)


# ------------------------------------------------------------------------------------------
# Gate
# ------------------------------------------------------------------------------------------
def gate(stage1, scenarios, attacks):
    """Stage-1 readiness and output integrity for the requested scenarios and attacks."""
    rpath = os.path.join(stage1, "audit", "readiness.json")
    if not os.path.exists(rpath):
        raise SystemExit(f"missing {rpath}")
    rd = json.load(open(rpath))
    ver = rd.get("version")
    problems, info = [], {"stage1_version": ver, "thresholds": {k: rd.get(k) for k in (
        "max_quarantine_rate", "max_verified_exclusion_rate", "max_compatible_rate")}}
    if ver not in STAGE1_VERSIONS:
        problems.append(f"readiness.json is version {ver}, expected one of {STAGE1_VERSIONS}")
    if ver == "2.7":
        hp = os.path.join(stage1, "audit", "history_recheck.json")
        hr = json.load(open(hp)) if os.path.exists(hp) else None
        if hr is None:
            problems.append("stage-1 2.7 needs audit/history_recheck.json: re-run the history files with "
                            "local_reduce 2.8 and certify them with recheck_compare.py")
        else:
            info["history_recheck"] = {k: v.get("passed") for k, v in hr.get("files", {}).items()}
            if hr.get("recheck_version") != RECHECK_VERSION:
                problems.append(f"history_recheck.json is from re-check version {hr.get('recheck_version')}")
            for sc in scenarios:
                for f in HISTORY_ATTACKS:
                    if f in attacks and not hr.get("files", {}).get(f"{sc}/{f}", {}).get("passed"):
                        problems.append(f"{sc}/{f}: not certified by the 2.8 history re-check")
    for sc in scenarios:
        for f in attacks:
            v = rd["files"].get(f"{sc}/{f}")
            if not v or not v.get("ready"):
                problems.append(f"{sc}/{f}: not ready in stage 1 ({(v or {}).get('issues', 'not evaluated')})")
                continue
            mp = os.path.join(stage1, "audit", "files", f"{sc}__{f}.json")
            if not os.path.exists(mp):
                problems.append(f"{sc}/{f}: stage-1 manifest missing")
                continue
            man = json.load(open(mp))
            if man.get("scenario") != sc or man.get("file") != f or man.get("version") != ver:
                problems.append(f"{sc}/{f}: manifest is for {man.get('scenario')}/{man.get('file')} "
                                f"version {man.get('version')}")
            outs = {}
            for o in man.get("outputs") or []:
                outs.setdefault(o["path"].replace("\\", "/"), []).append(o)
            for kind in ("message_level", "receptions"):
                for sp in SPLITS:
                    p = f"{kind}/{sc}/{f}/{sp}.parquet"
                    ent = outs.get(p, [])
                    if len(ent) != 1:
                        problems.append(f"{p}: {len(ent)} manifest entries, exactly 1 required")
                        continue
                    full = os.path.join(stage1, p)
                    if not os.path.exists(full):
                        problems.append(f"{p}: missing")
                        continue
                    n = duckdb.execute(f"SELECT count(*) FROM read_parquet('{_q(full)}')").fetchone()[0]
                    if n != ent[0]["rows"]:
                        problems.append(f"{p}: {n} rows, stage-1 manifest says {ent[0]['rows']}")
        for sp in SPLITS:
            if not os.path.exists(os.path.join(stage1, "ground_truth", sc, f"{sp}.parquet")):
                problems.append(f"{sc}: ground truth {sp} missing")
    return problems, info


# ------------------------------------------------------------------------------------------
# One attack file and split
# ------------------------------------------------------------------------------------------
def _trace_sql(f, gen):
    """Candidate source events of generated copies (one row per copy and candidate original)."""
    if f == "trafficCongestionSybil":
        # ghost k of original m: ID = m + 2,000,000 + k, sendTime = t_m + freq * (2,000,000 + k)
        return "sybil", f"""
            SELECT q.sender_id, q.messageID, g.sender_id AS src_sender_id, g.messageID AS src_messageID,
                   g.true_sendTime_ns AS src_time, g.true_pos_x AS ox, g.true_pos_y AS oy,
                   (q.sendTime_ns - g.true_sendTime_ns) // (2000000 + k.k) AS freq,
                   (q.sendTime_ns - g.true_sendTime_ns) / 1e9 AS offset_s
            FROM (SELECT sender_id, messageID, sendTime_ns FROM m WHERE {gen}) q,
                 (SELECT unnest(range({SYBIL_K})) AS k) k, gs g
            WHERE g.messageID = q.messageID - 2000000 - k.k
              AND q.sendTime_ns > g.true_sendTime_ns
              AND (q.sendTime_ns - g.true_sendTime_ns) % (2000000 + k.k) = 0
              AND (q.sendTime_ns - g.true_sendTime_ns) // (2000000 + k.k) BETWEEN {SYBIL_FREQ[0]} AND {SYBIL_FREQ[1]}"""
    if f == "dosAttack":
        # copy k of original m (same sender): ID = m + 2,000,000 + k, sendTime = t_m + round(5e8 / amount) * (k + 1),
        # amount in 2..4, k <= amount - 2  [dos_attack]
        return "dos", f"""
            SELECT q.sender_id, q.messageID, g.sender_id AS src_sender_id, g.messageID AS src_messageID,
                   g.true_sendTime_ns AS src_time, NULL::DOUBLE AS ox, NULL::DOUBLE AS oy,
                   NULL::BIGINT AS freq, (q.sendTime_ns - g.true_sendTime_ns) / 1e9 AS offset_s
            FROM (SELECT sender_id, messageID, sendTime_ns FROM m WHERE {gen}) q,
                 (VALUES (2), (3), (4)) am(n), (VALUES (0), (1), (2)) kk(k), gs g
            WHERE kk.k <= am.n - 2 AND g.sender_id = q.sender_id AND g.messageID = q.messageID - 2000000 - kk.k
              AND q.sendTime_ns = g.true_sendTime_ns + CAST(round(500000000.0 / am.n) AS BIGINT) * (kk.k + 1)"""
    return "none", ("SELECT NULL::VARCHAR AS sender_id, NULL::BIGINT AS messageID, NULL::VARCHAR AS src_sender_id, "
                    "NULL::BIGINT AS src_messageID, NULL::BIGINT AS src_time, NULL::DOUBLE AS ox, NULL::DOUBLE AS oy, "
                    "NULL::BIGINT AS freq, NULL::DOUBLE AS offset_s WHERE false")


def build_file_split(con, stage1, sc, f, sp, assign_tbl, tmp, t_cut, windows_only=False):
    """One attack file and split -> global part and RSU-view parts. Returns audit counts.
    windows_only: write only the per-RSU message windows (see build_windows), from the same rows and RSU views."""
    mpath = os.path.join(stage1, "message_level", sc, f, f"{sp}.parquet")
    rpath = os.path.join(stage1, "receptions", sc, f, f"{sp}.parquet")
    con.execute(f"CREATE OR REPLACE TEMP TABLE m AS SELECT * FROM read_parquet('{_q(mpath)}')")
    a = {"rows_in": con.execute("SELECT count(*) FROM m").fetchone()[0]}
    in_gt = "coalesce(in_ground_truth, false)"
    gen = f"NOT {in_gt} AND messageID >= 2000000"

    # ---- source event of every row: itself (ground truth) or the traced original (generated copies)
    kind, cand = _trace_sql(f, gen)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE trace AS
        SELECT sender_id, messageID, count(DISTINCT (src_sender_id, src_messageID)) AS n_match,
               any_value(src_sender_id) AS src_sender_id, any_value(src_messageID) AS src_messageID,
               any_value(src_time) AS src_time, any_value(ox) AS ox, any_value(oy) AS oy,
               any_value(freq) AS freq, any_value(offset_s) AS offset_s
        FROM ({cand}) c GROUP BY 1, 2""")
    n_gen = con.execute(f"SELECT count(*) FROM m WHERE {gen}").fetchone()[0]
    t = con.execute("SELECT count(*) FILTER (WHERE n_match = 1), count(*) FILTER (WHERE n_match > 1) FROM trace").fetchone()
    off = con.execute("SELECT median(offset_s), max(offset_s) FROM trace WHERE n_match = 1").fetchone()
    a["source_tracing"] = {"kind": kind, "generated_copies": n_gen, "traced": t[0], "ambiguous": t[1],
                           "untraced": n_gen - t[0] - t[1],
                           "other_rows_without_ground_truth": con.execute(
                               f"SELECT count(*) FROM m WHERE NOT {in_gt} AND NOT ({gen})").fetchone()[0],
                           "copy_time_offset_s": {"median": off[0], "max": off[1]}}
    if kind == "sybil":
        a["source_tracing"]["attackers_with_several_frequencies"] = con.execute(
            "SELECT count(*) FROM (SELECT src_sender_id FROM trace WHERE n_match = 1 GROUP BY 1 "
            "HAVING count(DISTINCT freq) > 1)").fetchone()[0]
    ok_tr = "coalesce(tr.n_match = 1, false)"
    syb = f"({ok_tr} AND '{kind}' = 'sybil')"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE mv AS SELECT m.*,
        CASE WHEN {in_gt} THEN m.sender_id WHEN {ok_tr} THEN tr.src_sender_id END AS src_sender_id,
        CASE WHEN {in_gt} THEN m.messageID WHEN {ok_tr} THEN tr.src_messageID END AS src_messageID,
        CASE WHEN {in_gt} THEN m.true_sendTime_ns WHEN {ok_tr} THEN tr.src_time END AS part_time_ns,
        CASE WHEN {in_gt} THEN 'self' WHEN {ok_tr} THEN '{kind}' ELSE 'untraced' END AS src_kind,
        CASE WHEN {syb} THEN tr.src_sender_id ELSE m.sender_id END AS vehicle_key,
        {syb} AS sybil_traced, tr.ox AS sybil_ox, tr.oy AS sybil_oy
        FROM m LEFT JOIN trace tr USING (sender_id, messageID)""")

    # ---- reception position: truth, traced Sybil origin, nearest-in-time truth of the same vehicle, claimed
    con.execute(f"""CREATE OR REPLACE TEMP TABLE near AS
        WITH q AS (SELECT sender_id, messageID, vehicle_key, sendTime_ns FROM mv
                   WHERE NOT {in_gt} AND NOT sybil_traced),
             b AS (SELECT q.*, g.true_pos_x AS bx, g.true_pos_y AS by_, g.true_sendTime_ns AS bt FROM q
                   ASOF LEFT JOIN gs g ON q.vehicle_key = g.sender_id AND q.sendTime_ns >= g.true_sendTime_ns),
             c AS (SELECT b.*, g.true_pos_x AS ax, g.true_pos_y AS ay, g.true_sendTime_ns AS at_ FROM b
                   ASOF LEFT JOIN gs g ON b.vehicle_key = g.sender_id AND b.sendTime_ns <= g.true_sendTime_ns)
        SELECT sender_id, messageID,
               CASE WHEN bt IS NULL AND at_ IS NULL THEN NULL
                    WHEN at_ IS NULL OR (bt IS NOT NULL AND sendTime_ns - bt <= at_ - sendTime_ns) THEN bx ELSE ax END AS nx,
               CASE WHEN bt IS NULL AND at_ IS NULL THEN NULL
                    WHEN at_ IS NULL OR (bt IS NOT NULL AND sendTime_ns - bt <= at_ - sendTime_ns) THEN by_ ELSE ay END AS ny,
               least(CASE WHEN bt IS NULL THEN NULL ELSE (sendTime_ns - bt) / 1e9 END,
                     CASE WHEN at_ IS NULL THEN NULL ELSE (at_ - sendTime_ns) / 1e9 END) AS gap_s
        FROM c""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE mp AS
        SELECT mv.*,
          CASE WHEN {in_gt} THEN 'truth' WHEN sybil_traced THEN 'sybil_origin'
               WHEN n.nx IS NOT NULL THEN 'nearest_time' ELSE 'claimed' END AS pos_source,
          CASE WHEN {in_gt} THEN true_pos_x WHEN sybil_traced THEN sybil_ox
               WHEN n.nx IS NOT NULL THEN n.nx ELSE sender_pos_x END AS rx_pos_x,
          CASE WHEN {in_gt} THEN true_pos_y WHEN sybil_traced THEN sybil_oy
               WHEN n.nx IS NOT NULL THEN n.ny ELSE sender_pos_y END AS rx_pos_y,
          CASE WHEN {in_gt} OR sybil_traced THEN 0.0 ELSE n.gap_s END AS pos_gap_s,
          a.file_assigned
        FROM mv LEFT JOIN near n USING (sender_id, messageID)
        LEFT JOIN {assign_tbl} a ON a.sender_id = mv.sender_id""")
    a["pos_source"] = dict(con.execute("SELECT pos_source, count(*) FROM mp GROUP BY 1").fetchall())
    g = con.execute("SELECT median(pos_gap_s), quantile_cont(pos_gap_s, 0.95), max(pos_gap_s) FROM mp "
                    "WHERE pos_source = 'nearest_time'").fetchone()
    a["nearest_time_gap_s"] = {"median": g[0], "p95": g[1], "max": g[2]}

    # ---- receptions: the stage-1 all-receiver aggregates must be reproducible from the reception table
    con.execute(f"CREATE OR REPLACE TEMP TABLE rec AS SELECT sender_id, messageID, rx_id, rx_x, rx_y, obs_mask "
                f"FROM read_parquet('{_q(rpath)}')")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE recagg AS SELECT sender_id, messageID, {rcv_aggs('c_')} FROM (
        SELECT rec.sender_id, rec.messageID, rx_id, obs_mask,
               sqrt(pow(m.sender_pos_x - rec.rx_x, 2) + pow(m.sender_pos_y - rec.rx_y, 2)) AS d
        FROM rec JOIN m USING (sender_id, messageID)) GROUP BY 1, 2""")
    diffs = []
    for l in LEVELS:
        diffs.append(f"m.{l}_n IS DISTINCT FROM c.c_{l}_n")
        for s in RCV_STATS[1:]:
            x, y = f"m.{l}_{s}", f"c.c_{l}_{s}"
            diffs.append(f"NOT ({x} IS NOT DISTINCT FROM {y} OR abs({x} - {y}) <= 1e-6 * greatest(1, abs({x})))")
    r = con.execute(f"""SELECT count(*) FILTER (WHERE c.sender_id IS NULL),
            count(*) FILTER (WHERE c.sender_id IS NOT NULL AND ({' OR '.join(diffs)})),
            (SELECT count(*) FROM rec ANTI JOIN m USING (sender_id, messageID))
        FROM m LEFT JOIN recagg c USING (sender_id, messageID)""").fetchone()
    a["receptions_check"] = {"messages_without_receptions": r[0], "messages_whose_aggregates_differ": r[1],
                             "receptions_without_message": r[2]}
    if any(r):
        raise RuntimeError(f"{sc}/{f}/{sp}: reception table does not reproduce the stage-1 aggregates: "
                           f"{a['receptions_check']}")

    # ---- selection, evaluation set (by SOURCE event time), global sequence features (over ALL rows)
    attack_type = f"CASE WHEN attacker = 1 THEN '{f}' ELSE 'normal' END"
    if sp == "Train":
        eval_set = (f"CASE WHEN part_time_ns IS NULL THEN 'untraced' WHEN part_time_ns < {t_cut} THEN 'fit' "
                    f"ELSE 'tune' END")
        a["partition"] = dict(zip(["fit", "tune", "untraced", "claimed_time_would_differ"], con.execute(f"""
            SELECT count(*) FILTER (WHERE part_time_ns < {t_cut}), count(*) FILTER (WHERE part_time_ns >= {t_cut}),
                   count(*) FILTER (WHERE part_time_ns IS NULL),
                   count(*) FILTER (WHERE part_time_ns IS NOT NULL AND (sendTime_ns < {t_cut}) <> (part_time_ns < {t_cut}))
            FROM mp""").fetchone()))
    else:
        eval_set = "'in_area'" if sp == "Validation" else "'new_area'"
    lvl_cols = ", ".join(f"{l}_{s}" for l in LEVELS for s in RCV_STATS)
    sel = f"(attacker = 1 OR file_assigned = '{f}')"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE gl AS
        SELECT scenario, '{RUN[sp]}' AS run, split, {eval_set} AS eval_set, '{f}' AS file, {attack_type} AS attack_type,
               sender_id, messageID, vehicle_key, src_sender_id, src_messageID, src_kind, part_time_ns, sendTime_ns,
               attacker, deviates_from_truth, pos_source, pos_gap_s, rx_pos_x, rx_pos_y, sender_pos_x, sender_pos_y,
               {sel} AS sel_matched, (attacker = 1 OR '{f}' = '{SINGLE_FILE_NORMALS}') AS sel_single,
               {', '.join(CONTENT)}, {lvl_cols}, {seq_finish('g_')}, g_hist_len
        FROM (SELECT *, {seq_sql('sender_id', 'g_')} FROM mp)""")
    a["unassigned_label0"] = con.execute(
        f"SELECT count(*) FROM mp WHERE attacker = 0 AND file_assigned IS NULL").fetchone()[0]
    if windows_only:
        for R in RADII:
            s = f"CAST({math.sqrt(2) * R!r} AS DOUBLE)"
            con.execute(f"""CREATE OR REPLACE TEMP TABLE v2 AS
                SELECT *, CAST(ri AS DOUBLE) * {s} AS rsu_x, CAST(rj AS DOUBLE) * {s} AS rsu_y FROM (
                    SELECT mp.*, CAST(floor(rx_pos_x / {s}) AS BIGINT) + c.di AS ri,
                           CAST(floor(rx_pos_y / {s}) AS BIGINT) + c.dj AS rj
                    FROM mp, (VALUES (0, 0), (0, 1), (1, 0), (1, 1)) c(di, dj))
                WHERE sqrt(pow(rx_pos_x - ri * {s}, 2) + pow(rx_pos_y - rj * {s}, 2)) <= {R}""")
            # the last W messages of the sender heard by this RSU (all rows of the file, any label), oldest first;
            # time and position lists are absolute and must be taken relative to the current message before use
            con.execute(f"""CREATE OR REPLACE TEMP TABLE wv AS
                SELECT {eval_set} AS eval_set, '{f}' AS file, sender_id, messageID,
                       CAST(ri AS VARCHAR) || '_' || CAST(rj AS VARCHAR) AS rsu_id, {sel} AS sel_matched,
                       list(sendTime_ns) OVER w AS w_t_abs_ns, list(sender_pos_x) OVER w AS w_x_abs,
                       list(sender_pos_y) OVER w AS w_y_abs, list(sender_spd) OVER w AS w_spd,
                       list(sender_acl) OVER w AS w_acl, list(sender_hed) OVER w AS w_hed,
                       list(sender_dist_to_road_edge) OVER w AS w_edge,
                       list(sqrt(pow(sender_pos_x - rsu_x, 2) + pow(sender_pos_y - rsu_y, 2)) / {R}) OVER w AS w_rng
                FROM v2
                WINDOW w AS (PARTITION BY sender_id, ri, rj ORDER BY sendTime_ns, messageID
                             ROWS BETWEEN {WINDOW_MAX - 1} PRECEDING AND CURRENT ROW)""")
            d = os.path.join(tmp, f"W{R}", sp)
            os.makedirs(d, exist_ok=True)
            con.execute(f"COPY (SELECT * EXCLUDE (sel_matched) FROM wv WHERE sel_matched) "
                        f"TO '{_q(os.path.join(d, f + '.parquet'))}' (FORMAT parquet)")
        return a

    # ---- RSU views: all rows of the file (an RSU hears every broadcast in coverage), then selected rows kept
    for R in RADII:
        s = f"CAST({math.sqrt(2) * R!r} AS DOUBLE)"   # a bare decimal literal would make the RSU centres DECIMAL
        con.execute(f"""CREATE OR REPLACE TEMP TABLE v AS
            SELECT mp.*, CAST(floor(rx_pos_x / {s}) AS BIGINT) + c.di AS ri, CAST(floor(rx_pos_y / {s}) AS BIGINT) + c.dj AS rj
            FROM mp, (VALUES (0, 0), (0, 1), (1, 0), (1, 1)) c(di, dj)""")
        con.execute(f"""CREATE OR REPLACE TEMP TABLE v2 AS
            SELECT *, CAST(ri AS DOUBLE) * {s} AS rsu_x, CAST(rj AS DOUBLE) * {s} AS rsu_y,
                   sqrt(pow(rx_pos_x - ri * {s}, 2) + pow(rx_pos_y - rj * {s}, 2)) AS d_rx_rsu
            FROM v WHERE sqrt(pow(rx_pos_x - ri * {s}, 2) + pow(rx_pos_y - rj * {s}, 2)) <= {R}""")
        # RSU-local reception reports: receivers inside this RSU's coverage
        con.execute(f"""CREATE OR REPLACE TEMP TABLE rr AS SELECT sender_id, messageID, ri, rj, {rcv_aggs('rr_')} FROM (
            SELECT v2.sender_id, v2.messageID, v2.ri, v2.rj, rec.rx_id, rec.obs_mask,
                   sqrt(pow(v2.sender_pos_x - rec.rx_x, 2) + pow(v2.sender_pos_y - rec.rx_y, 2)) AS d
            FROM v2 JOIN rec USING (sender_id, messageID)
            WHERE {sel} AND sqrt(pow(rec.rx_x - v2.rsu_x, 2) + pow(rec.rx_y - v2.rsu_y, 2)) <= {R})
            GROUP BY 1, 2, 3, 4""")
        rr_cols = ", ".join((f"coalesce(rr.rr_{l}_{st}, 0) AS rr_{l}_{st}" if st == "n" else f"rr.rr_{l}_{st}")
                            for l in LEVELS for st in RCV_STATS)
        con.execute(f"""CREATE OR REPLACE TEMP TABLE rv AS
            SELECT scenario, '{RUN[sp]}' AS run, split, {eval_set} AS eval_set, '{f}' AS file, {attack_type} AS attack_type,
                   sender_id, messageID, vehicle_key, part_time_ns, sendTime_ns, attacker,
                   CAST(ri AS VARCHAR) || '_' || CAST(rj AS VARCHAR) AS rsu_id, rsu_x, rsu_y, d_rx_rsu,
                   count(*) OVER (PARTITION BY sender_id, messageID) AS m_hear,
                   row_number() OVER (PARTITION BY sender_id, messageID ORDER BY d_rx_rsu, ri, rj) = 1 AS is_primary,
                   {sel} AS sel_matched,
                   {', '.join(CONTENT)}, {rr_cols}, {seq_finish('r_')}, r_hist_len,
                   sqrt(pow(sender_pos_x - rsu_x, 2) + pow(sender_pos_y - rsu_y, 2)) AS r_dist_claim_rsu,
                   sqrt(pow(sender_pos_x - rsu_x, 2) + pow(sender_pos_y - rsu_y, 2)) / {R} AS r_range_ratio,
                   CAST(sqrt(pow(sender_pos_x - rsu_x, 2) + pow(sender_pos_y - rsu_y, 2)) > {R} AS INTEGER) AS r_out_of_range
            FROM (SELECT *, {seq_sql('sender_id, ri, rj', 'r_')} FROM v2) x LEFT JOIN rr USING (sender_id, messageID, ri, rj)""")
        a[f"R{R}"] = dict(zip(["views", "messages", "mean_m_hear", "max_m_hear", "min_m_hear", "primaries"], con.execute(
            "SELECT count(*), count(DISTINCT (sender_id, messageID)), avg(m_hear), max(m_hear), min(m_hear), "
            "count(*) FILTER (WHERE is_primary) FROM rv").fetchone()))
        if a[f"R{R}"]["messages"] != a["rows_in"] or a[f"R{R}"]["primaries"] != a["rows_in"] or a[f"R{R}"]["min_m_hear"] < 1:
            raise RuntimeError(f"{sc}/{f}/{sp}: RSU coverage invariant failed: {a[f'R{R}']}")
        a[f"R{R}"]["rsu_local_reports_mean"] = con.execute(
            "SELECT avg(rr_rx100_n) FROM rv WHERE sel_matched").fetchone()[0]
        d = os.path.join(tmp, f"R{R}", sp)
        os.makedirs(d, exist_ok=True)
        con.execute(f"COPY (SELECT * FROM rv WHERE sel_matched) TO '{_q(os.path.join(d, f + '.parquet'))}' (FORMAT parquet)")
        con.execute(f"""CREATE OR REPLACE TEMP TABLE gl AS SELECT gl.*, p.rsu_id AS rsu{R}_primary FROM gl
            LEFT JOIN (SELECT sender_id, messageID, rsu_id FROM rv WHERE is_primary) p USING (sender_id, messageID)""")
    d = os.path.join(tmp, "global", sp)
    os.makedirs(d, exist_ok=True)
    con.execute(f"COPY (SELECT * FROM gl WHERE sel_matched OR sel_single) TO '{_q(os.path.join(d, f + '.parquet'))}' (FORMAT parquet)")
    a["selected"] = dict(zip(["matched_label0", "matched_label1", "single_label0"], con.execute(
        "SELECT count(*) FILTER (WHERE sel_matched AND attacker = 0), count(*) FILTER (WHERE sel_matched AND attacker = 1), "
        "count(*) FILTER (WHERE sel_single AND attacker = 0) FROM gl").fetchone()))
    return a


# ------------------------------------------------------------------------------------------
# Scenario level: downsampling, clients, training population, routing, invariants
# ------------------------------------------------------------------------------------------
def downsample_masks(con, tbl, seeds):
    """Vehicle-stratified sampling. All label-0 rows are kept. For attack type t with A_t messages and quota
    Q = N0 * share / (1 - share) / 14, every attacker vehicle keeps an evenly spaced share p_t = min(1, Q / A_t)
    of its attack messages ordered by source time, with a random phase per (seed, type, vehicle). A vehicle with
    fewer than about 1 / p_t messages can keep none, so vehicle coverage is measured (vehicles_kept), not
    guaranteed. Untraced Train copies (eval_set 'untraced') take no part.
    Creates table keepm (file, sender_id, messageID, keep_s<seed>...) for the attack rows."""
    base = f"{tbl}.sel_matched AND {tbl}.attacker = 1 AND {tbl}.eval_set <> 'untraced'"
    n0 = con.execute(f"SELECT count(*) FROM {tbl} WHERE sel_matched AND attacker = 0").fetchone()[0]
    quota = n0 * ATTACK_SHARE / (1 - ATTACK_SHARE) / max(len(IN_SCOPE), 1)
    avail = dict(con.execute(f"SELECT attack_type, count(*) FROM {tbl} WHERE {base} GROUP BY 1").fetchall())
    p = {t: min(1.0, quota / a) for t, a in avail.items()}
    grp = con.execute(f"SELECT DISTINCT attack_type, vehicle_key FROM {tbl} WHERE {base}").df()
    for seed in seeds:
        grp[f"u{seed}"] = [int(hashlib.sha256(f"{seed}|{t}|{v}".encode()).hexdigest()[:13], 16) / 16 ** 13
                           for t, v in zip(grp.attack_type, grp.vehicle_key)]
    grp["p"] = grp.attack_type.map(p).astype(float)
    _register(con, "grp_df", grp)
    con.execute("CREATE OR REPLACE TEMP TABLE grp AS SELECT * FROM grp_df")
    con.unregister("grp_df")
    # message i of a vehicle is kept when the running count floor(i*p + u) steps up: exactly p per message on average
    cols = ", ".join(f"floor((i + 1) * p + u{s}) > floor(i * p + u{s}) AS keep_s{s}" for s in seeds)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE keepm AS
        SELECT file, sender_id, messageID, {cols} FROM (
            SELECT {tbl}.file, {tbl}.sender_id, {tbl}.messageID, g.*,
                   row_number() OVER (PARTITION BY {tbl}.attack_type, {tbl}.vehicle_key
                                      ORDER BY coalesce({tbl}.part_time_ns, {tbl}.sendTime_ns), {tbl}.file,
                                               {tbl}.sender_id, {tbl}.messageID) - 1 AS i
            FROM {tbl} JOIN grp g USING (attack_type, vehicle_key) WHERE {base})""")
    stats = {}
    for seed in seeds:
        r = con.execute(f"""SELECT t.attack_type, count(*) AS available, count(*) FILTER (WHERE k.keep_s{seed}) AS kept,
                count(DISTINCT t.vehicle_key) AS vehicles, count(DISTINCT t.vehicle_key) FILTER (WHERE k.keep_s{seed}) AS vehicles_kept
            FROM {tbl} t JOIN keepm k USING (file, sender_id, messageID) GROUP BY 1 ORDER BY 1""").df()
        tot = int(r.kept.sum())
        stats[f"s{seed}"] = {"label0": n0, "label1_kept": tot, "attack_share": tot / (tot + n0) if tot + n0 else None,
                             "per_type": {row.attack_type: {"available": int(row.available), "kept": int(row.kept),
                                                            "vehicles": int(row.vehicles),
                                                            "vehicles_kept": int(row.vehicles_kept)}
                                          for row in r.itertuples()}}
    return stats, quota


def keep_cols(seeds, alias="t"):
    return ", ".join(f"({alias}.attacker = 0 OR coalesce(km.keep_s{s}, false)) AS keep_s{s}" for s in seeds)


def compute_clients(con, R, seeds):
    """Clients per seed from the ACTUAL kept fit views of the Train split (table vk). Creates table cl_R<R>."""
    per = []
    for s in seeds:
        kf = f"eval_set = 'fit' AND keep_s{s}"
        per += [f"count(*) FILTER (WHERE {kf}) AS fit_kept_s{s}",
                f"count(*) FILTER (WHERE {kf} AND attacker = 1) AS fit_kept_attack_s{s}",
                f"count(*) FILTER (WHERE {kf} AND attacker = 0) AS fit_kept_normal_s{s}"]
    con.execute(f"""CREATE OR REPLACE TABLE cl0 AS SELECT rsu_id, any_value(rsu_x) AS rsu_x, any_value(rsu_y) AS rsu_y,
            count(*) AS heard_train, count(*) FILTER (WHERE eval_set = 'fit') AS heard_fit, {', '.join(per)}
        FROM vk GROUP BY 1""")
    flags = ", ".join(f"(fit_kept_s{s} >= {MIN_CLIENT_MSGS} AND fit_kept_attack_s{s} >= {MIN_CLIENT_PER_CLASS} "
                      f"AND fit_kept_normal_s{s} >= {MIN_CLIENT_PER_CLASS}) AS client_s{s}" for s in seeds)
    con.execute(f"CREATE OR REPLACE TABLE cl_R{R} AS SELECT *, {flags} FROM cl0 ORDER BY rsu_id")
    return con.execute(f"SELECT * FROM cl_R{R}").df()


def build_scenario(stage1, out, sc, attacks, seeds, threads, mem):
    t0 = time.time()
    sd = os.path.join(out, sc)
    tmp = os.path.join(sd, "_parts")
    shutil.rmtree(sd, ignore_errors=True)
    os.makedirs(tmp)
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.execute(f"SET memory_limit='{mem}'")
    con.execute(f"SET temp_directory='{_q(os.path.join(sd, '_duck_tmp'))}'")
    audit = {"scenario": sc, "stage2_version": VERSION_TABLES, "script_version": VERSION, "attacks": attacks,
             "out_of_scope": OUT_OF_SCOPE,
             "protocol": {"fit_share": FIT_SHARE, "fit_tune_cut_by": "true send time of the source event",
                          "radii_m": RADII, "grid_spacing": "sqrt(2)*R anchored at (0,0)",
                          "client_rule": f">= {MIN_CLIENT_MSGS} kept fit messages heard, >= {MIN_CLIENT_PER_CLASS} "
                                         f"of each class, per seed",
                          "training_weight": "1 / number of CLIENT views of the message (sums to 1)",
                          "attack_share": ATTACK_SHARE, "seeds": seeds,
                          "normals": "file-matched (sha256 of salt|scenario|run|sender_id)", "salt": ASSIGN_SALT},
             "splits": {}}

    # normal-sender assignment per run, from ground-truth senders
    rows = []
    for run, sps in (("trainval", ["Train", "Validation"]), ("test", ["Test"])):
        senders = set()
        for sp in sps:
            senders |= set(duckdb.execute(f"SELECT DISTINCT sender_id FROM read_parquet('"
                                          f"{_q(os.path.join(stage1, 'ground_truth', sc, sp + '.parquet'))}')").df().sender_id)
        rows += [(run, s, assign_file(sc, run, s)) for s in sorted(senders)]
    asg = pd.DataFrame(rows, columns=["run", "sender_id", "file_assigned"])
    _register(con, "asg_df", asg)
    con.execute("CREATE TABLE asg AS SELECT * FROM asg_df")
    con.unregister("asg_df")
    audit["normal_assignment"] = {run: asg[asg.run == run].file_assigned.value_counts().sort_index().to_dict()
                                  for run in ("trainval", "test")}

    keys = {}
    for sp in SPLITS:
        gpath = os.path.join(stage1, "ground_truth", sc, f"{sp}.parquet")
        con.execute(f"CREATE OR REPLACE TABLE gs AS SELECT * FROM read_parquet('{_q(gpath)}') ORDER BY sender_id, true_sendTime_ns")
        lo, hi = con.execute("SELECT min(true_sendTime_ns), max(true_sendTime_ns) FROM gs").fetchone()
        t_cut = int(lo + FIT_SHARE * (hi - lo))
        con.execute(f"CREATE OR REPLACE TABLE gk_{sp} AS SELECT sender_id, messageID, true_sendTime_ns FROM gs")
        con.execute(f"CREATE OR REPLACE TEMP VIEW asg_sp AS SELECT sender_id, file_assigned FROM asg WHERE run = '{RUN[sp]}'")
        sa = {"time_window_s": [lo / 1e9, hi / 1e9], "fit_tune_cut_s": t_cut / 1e9 if sp == "Train" else None,
              "files": {}}
        for f in attacks:
            sa["files"][f] = build_file_split(con, stage1, sc, f, sp, "asg_sp", tmp, t_cut)
        audit["splits"][sp] = sa
        print(f"  {sc}/{sp}: {len(attacks)} files built ({time.time() - t0:.0f}s)", flush=True)
    # Train and Validation are consecutive windows of one run: no source event may belong to both
    ov = con.execute("SELECT count(*) FROM gk_Train t JOIN gk_Validation v USING (sender_id, messageID)").fetchone()[0]
    audit["train_validation_shared_ground_truth_events"] = ov
    if ov:
        raise RuntimeError(f"{sc}: {ov} ground-truth events in both Train and Validation")

    clients = {}
    for sp in SPLITS:
        con.execute(f"CREATE OR REPLACE TABLE g0 AS SELECT * FROM read_parquet('{_q(os.path.join(tmp, 'global', sp, '*.parquet'))}')")
        ds, quota = downsample_masks(con, "g0", seeds)
        con.execute(f"CREATE OR REPLACE TABLE g AS SELECT t.*, {keep_cols(seeds)} FROM g0 t "
                    f"LEFT JOIN keepm km USING (file, sender_id, messageID)")
        con.execute("DROP TABLE g0")
        inv = {"duplicate_rows": con.execute(
            "SELECT count(*) - count(DISTINCT (file, sender_id, messageID)) FROM g").fetchone()[0],
            "label0_base_messages_more_than_once_matched": con.execute(
            "SELECT count(*) FROM (SELECT sender_id, messageID FROM g WHERE sel_matched AND attacker = 0 "
            "GROUP BY 1, 2 HAVING count(*) > 1)").fetchone()[0]}
        if sp == "Train":
            # a source event (original and all its copies, in every file) lies entirely in fit or in tune
            inv["source_events_in_both_fit_and_tune"] = con.execute(
                "SELECT count(*) FROM (SELECT src_sender_id, src_messageID FROM g WHERE eval_set IN ('fit', 'tune') "
                "GROUP BY 1, 2 HAVING count(DISTINCT eval_set) > 1)").fetchone()[0]
        pop, routing = {}, {}
        for R in RADII:
            vpath = _q(os.path.join(tmp, f"R{R}", sp, "*.parquet"))
            con.execute(f"CREATE OR REPLACE TABLE vk AS SELECT t.*, {keep_cols(seeds)} FROM read_parquet('{vpath}') t "
                        f"LEFT JOIN keepm km USING (file, sender_id, messageID)")
            if sp == "Train":
                cl = compute_clients(con, R, seeds)
                clients[R] = cl
                json.dump({"R": R, "spacing": math.sqrt(2) * R,
                           "client_rule": audit["protocol"]["client_rule"],
                           "rsus_with_train_traffic": int(len(cl)),
                           "clients_per_seed": {f"s{s}": int(cl[f"client_s{s}"].sum()) for s in seeds},
                           "rsus": json.loads(cl.to_json(orient="records"))},
                          open(os.path.join(sd, f"clients_R{R}.json"), "w"), indent=1, default=float)
            cflags = ", ".join(f"coalesce(c.client_s{s}, false) AS client_s{s}" for s in seeds)
            train = ", ".join(
                f"(t.eval_set = 'fit' AND t.keep_s{s} AND coalesce(c.client_s{s}, false)) AS train_s{s}" for s in seeds)
            con.execute(f"CREATE OR REPLACE TABLE vk2 AS SELECT t.*, {cflags}, {train} "
                        f"FROM vk t LEFT JOIN cl_R{R} c USING (rsu_id)")
            wcols = ", ".join(f"CASE WHEN train_s{s} THEN 1.0 / sum(CAST(train_s{s} AS INTEGER)) OVER "
                              f"(PARTITION BY file, sender_id, messageID) END AS wtrain_s{s}" for s in seeds)
            con.execute(f"CREATE OR REPLACE TABLE vk3 AS SELECT *, {wcols} FROM vk2")
            rdir = os.path.join(sd, f"rsu_R{R}")
            os.makedirs(rdir, exist_ok=True)
            con.execute(f"COPY (SELECT * FROM vk3 ORDER BY rsu_id, file, sender_id, sendTime_ns, messageID) "
                        f"TO '{_q(os.path.join(rdir, sp + '.parquet'))}' (FORMAT parquet, COMPRESSION zstd)")
            # message-level population flags for the global table (same population for global-view baselines)
            tp = ", ".join(f"bool_or(train_s{s}) AS trainpop_R{R}_s{s}" for s in seeds)
            con.execute(f"CREATE OR REPLACE TABLE tp_R{R} AS SELECT file, sender_id, messageID, {tp} FROM vk3 GROUP BY 1, 2, 3")

            vinv = dict(zip(["messages", "messages_without_exactly_one_primary", "m_hear_not_view_count"], con.execute(
                """SELECT count(*), count(*) FILTER (WHERE np <> 1), count(*) FILTER (WHERE mh <> nv) FROM (
                       SELECT file, sender_id, messageID, count(*) FILTER (WHERE is_primary) AS np,
                              any_value(m_hear) AS mh, count(*) AS nv FROM vk3 GROUP BY 1, 2, 3)""").fetchone()))
            vinv["matched_messages_in_global"] = con.execute("SELECT count(*) FROM g WHERE sel_matched").fetchone()[0]
            pst = {}
            for s in seeds:
                r = con.execute(f"""SELECT count(*), max(abs(ws - 1)) FILTER (WHERE nt > 0), count(*) FILTER (WHERE nt = 0),
                        count(*) FILTER (WHERE nt > 0 AND attacker = 1)
                    FROM (SELECT file, sender_id, messageID, any_value(attacker) AS attacker,
                                 count(*) FILTER (WHERE train_s{s}) AS nt, coalesce(sum(wtrain_s{s}), 0) AS ws
                          FROM vk3 WHERE eval_set = 'fit' AND keep_s{s} GROUP BY 1, 2, 3)""").fetchone()
                n_fk, max_err, no_client, pop_att = r
                pm = n_fk - no_client
                bad_view = con.execute(f"""SELECT count(*) FROM vk3 WHERE train_s{s} AND NOT (eval_set = 'fit' AND keep_s{s}
                    AND client_s{s})""").fetchone()[0]
                bad_client = con.execute(f"""SELECT count(*) FROM (SELECT rsu_id, count(*) AS n,
                        count(*) FILTER (WHERE attacker = 1) AS na, count(*) FILTER (WHERE attacker = 0) AS nn
                    FROM vk3 WHERE train_s{s} GROUP BY 1) WHERE n < {MIN_CLIENT_MSGS} OR na < {MIN_CLIENT_PER_CLASS}
                    OR nn < {MIN_CLIENT_PER_CLASS}""").fetchone()[0]
                csize = con.execute(f"""SELECT count(*), min(w), median(w), max(w) FROM (
                    SELECT rsu_id, sum(wtrain_s{s}) AS w FROM vk3 WHERE train_s{s} GROUP BY 1)""").fetchone()
                pst[f"s{s}"] = {"fit_kept_messages": int(n_fk), "population_messages": int(pm),
                                "no_client_view_messages": int(no_client),
                                "no_client_view_share": (no_client / n_fk) if n_fk else None,
                                "population_attack_share": (pop_att / pm) if pm else None,
                                "max_weight_sum_error": float(max_err or 0.0) if pm else 0.0,
                                "training_views_outside_rule": int(bad_view), "clients_violating_rule": int(bad_client),
                                "clients": int(csize[0]), "client_weight_min": csize[1],
                                "client_weight_median": csize[2], "client_weight_max": csize[3]}
            pop[f"R{R}"] = pst

            # B1 routing for every scored (non-fit) message and seed
            parts = []
            for s in seeds:
                con.execute(f"""CREATE OR REPLACE TEMP TABLE hear AS
                    SELECT file, sender_id, messageID, first(rsu_id ORDER BY d_rx_rsu, rsu_id) AS b1
                    FROM vk3 WHERE client_s{s} AND eval_set IN {EVAL_SCORED} GROUP BY 1, 2, 3""")
                con.execute(f"""CREATE OR REPLACE TEMP TABLE far AS
                    SELECT g.file, g.sender_id, g.messageID,
                           first(c.rsu_id ORDER BY sqrt(pow(g.rx_pos_x - c.rsu_x, 2) + pow(g.rx_pos_y - c.rsu_y, 2)), c.rsu_id) AS b1
                    FROM g, (SELECT * FROM cl_R{R} WHERE client_s{s}) c
                    WHERE g.sel_matched AND g.eval_set IN {EVAL_SCORED}
                      AND NOT EXISTS (SELECT 1 FROM hear h WHERE h.file = g.file AND h.sender_id = g.sender_id
                                      AND h.messageID = g.messageID)
                    GROUP BY 1, 2, 3""")
                con.execute(f"""CREATE OR REPLACE TEMP TABLE rt_s{s} AS
                    SELECT g.file, g.sender_id, g.messageID, g.eval_set, {s} AS seed, g.attacker, g.keep_s{s} AS keep,
                           g.rsu{R}_primary AS primary_rsu, coalesce(h.b1, fa.b1) AS b1_model_rsu,
                           coalesce(h.b1, g.rsu{R}_primary) AS b1_view_rsu, h.b1 IS NULL AS b1_fallback
                    FROM g LEFT JOIN hear h USING (file, sender_id, messageID) LEFT JOIN far fa USING (file, sender_id, messageID)
                    WHERE g.sel_matched AND g.eval_set IN {EVAL_SCORED}""")
                parts.append(f"SELECT * FROM rt_s{s}")
            con.execute(f"CREATE OR REPLACE TABLE rt AS {' UNION ALL '.join(parts)}")
            ddir = os.path.join(sd, f"routing_R{R}")
            os.makedirs(ddir, exist_ok=True)
            con.execute(f"COPY (SELECT * FROM rt ORDER BY seed, file, sender_id, messageID) "
                        f"TO '{_q(os.path.join(ddir, sp + '.parquet'))}' (FORMAT parquet, COMPRESSION zstd)")
            cl_long = " UNION ALL ".join(f"SELECT {s} AS seed, rsu_id FROM cl_R{R} WHERE client_s{s}" for s in seeds)
            rinv = dict(zip(["rows", "view_missing", "model_not_a_client", "fallback_flag_wrong", "no_model",
                             "nonfallback_view_differs_from_model"], con.execute(f"""
                SELECT count(*),
                       count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM vk3 v WHERE v.file = rt.file AND v.sender_id = rt.sender_id
                                        AND v.messageID = rt.messageID AND v.rsu_id = rt.b1_view_rsu)),
                       count(*) FILTER (WHERE b1_model_rsu IS NOT NULL AND NOT EXISTS (SELECT 1 FROM ({cl_long}) c
                                        WHERE c.seed = rt.seed AND c.rsu_id = rt.b1_model_rsu)),
                       count(*) FILTER (WHERE b1_model_rsu IS NOT NULL AND b1_fallback = EXISTS (SELECT 1 FROM vk3 v
                                        WHERE v.file = rt.file AND v.sender_id = rt.sender_id AND v.messageID = rt.messageID
                                        AND v.rsu_id = rt.b1_model_rsu)),
                       count(*) FILTER (WHERE b1_model_rsu IS NULL),
                       count(*) FILTER (WHERE NOT b1_fallback AND b1_view_rsu <> b1_model_rsu)
                FROM rt""").fetchone()))
            rinv["expected_rows"] = con.execute(
                f"SELECT count(*) FROM g WHERE sel_matched AND eval_set IN {EVAL_SCORED}").fetchone()[0] * len(seeds)
            routing[f"R{R}"] = {"invariants": rinv, "fallback_share": {
                f"s{s}": dict(con.execute(f"SELECT eval_set, avg(CAST(b1_fallback AS DOUBLE)) FROM rt WHERE seed = {s} "
                                          f"GROUP BY 1 ORDER BY 1").fetchall()) for s in seeds}}
            inv[f"R{R}"] = {"views": vinv, "population": {k: {kk: v[kk] for kk in (
                "max_weight_sum_error", "training_views_outside_rule", "clients_violating_rule")} for k, v in pst.items()},
                "routing": rinv}

        # global table with keep masks and the population flags of every (R, seed)
        tpj = " ".join(f"LEFT JOIN tp_R{R} USING (file, sender_id, messageID)" for R in RADII)
        tpc = ", ".join(f"coalesce(trainpop_R{R}_s{s}, false) AS trainpop_R{R}_s{s}" for R in RADII for s in seeds)
        gdir = os.path.join(sd, "global")
        os.makedirs(gdir, exist_ok=True)
        con.execute(f"COPY (SELECT g.* , {tpc} FROM g {tpj} ORDER BY file, sender_id, sendTime_ns, messageID) "
                    f"TO '{_q(os.path.join(gdir, sp + '.parquet'))}' (FORMAT parquet, COMPRESSION zstd)")
        counts = con.execute("""SELECT eval_set, attack_type, count(*) FILTER (WHERE sel_matched) AS matched,
                count(*) FILTER (WHERE sel_single) AS single FROM g GROUP BY 1, 2 ORDER BY 1, 2""").df()
        audit["splits"][sp].update({"counts": counts.to_dict(orient="records"), "downsampling": ds,
                                    "type_quota": quota, "training_population": pop if sp == "Train" else None,
                                    "b1_routing": routing, "invariants": inv})
        bad = _failed(inv, sp)
        if bad:
            raise RuntimeError(f"{sc}/{sp}: invariants failed: {bad}: {json.dumps(inv, default=float)}")
        print(f"  {sc}/{sp}: finalized ({time.time() - t0:.0f}s)", flush=True)
    for R in RADII:
        cl = clients[R]
        audit[f"clients_R{R}"] = {"rsus_with_train_traffic": int(len(cl)),
                                  "rsus_with_fit_traffic": int((cl.heard_fit > 0).sum()),
                                  "clients_per_seed": {f"s{s}": int(cl[f"client_s{s}"].sum()) for s in seeds}}
    con.close()
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(os.path.join(sd, "_duck_tmp"), ignore_errors=True)
    audit["seconds"] = round(time.time() - t0, 1)
    json.dump(audit, open(os.path.join(sd, "audit.json"), "w"), indent=1, default=float)
    return audit


def _failed(inv, sp):
    bad = [k for k in ("duplicate_rows", "label0_base_messages_more_than_once_matched",
                       "source_events_in_both_fit_and_tune") if inv.get(k)]
    for R in RADII:
        v = inv[f"R{R}"]
        if (v["views"]["messages"] != v["views"]["matched_messages_in_global"]
                or v["views"]["messages_without_exactly_one_primary"] or v["views"]["m_hear_not_view_count"]):
            bad.append(f"R{R}.views")
        for s, p in v["population"].items():
            if p["max_weight_sum_error"] > 1e-9 or p["training_views_outside_rule"] or p["clients_violating_rule"]:
                bad.append(f"R{R}.population.{s}")
        r = v["routing"]
        if (r["rows"] != r["expected_rows"] or r["view_missing"] or r["model_not_a_client"] or r["fallback_flag_wrong"]
                or r["nonfallback_view_differs_from_model"]):
            bad.append(f"R{R}.routing")
    return bad


SCHEMA = {
    "version": VERSION,
    "id_columns": ["scenario", "run", "split", "eval_set", "file", "attack_type", "sender_id", "messageID",
                   "vehicle_key", "src_sender_id", "src_messageID", "src_kind", "part_time_ns", "sendTime_ns"],
    "label": "attacker",
    "selection": {"sel_matched": "file-matched normals (primary)", "sel_single": "single-file normals (shortcut test only)",
                  "keep_s<seed>": "vehicle-stratified sampling for seed (all label-0 rows kept; vehicle coverage "
                                  "measured, not guaranteed)"},
    "eval_sets": {"fit": "Train, source event before 85% of the time window",
                  "tune": "Train, source event in the last 15% (all tuning)",
                  "untraced": "Train generated copies without a traceable source event: never used",
                  "in_area": "Validation hold-out", "new_area": "Test hold-out (primary)"},
    "source_event": "src_sender_id, src_messageID: the ground-truth event a row derives from (itself, or the original "
                    "of a Sybil ghost or DoS copy); part_time_ns: its true send time, used only for the fit/tune cut "
                    "and sampling order; one source event never spans fit and tune",
    "groups": {
        "content": CONTENT,
        "receiver_all": {"columns": {l: [f"{l}_{s}" for s in RCV_STATS] for l in LEVELS},
                         "table": "global",
                         "assumption": "reports of ALL receiving vehicles reach one analyser (network-wide report "
                                       "sharing); global view only (B2-global oracle, global-view partitions)"},
        "receiver_rsu_local": {"columns": {l: [f"rr_{l}_{s}" for s in RCV_STATS] for l in LEVELS},
                               "table": "rsu_R<R>",
                               "assumption": "receiving vehicles inside an RSU's coverage forward their reception "
                                             "reports to that RSU; no report sharing between RSUs; n = 0 when no "
                                             "reporting receiver is in coverage"},
        "receiver_rule": "exactly one observability level per model, renamed to rcv_n, rcv_dist_mean, rcv_dist_min, "
                         "rcv_dist_max; delay never used; L0 models use no receiver group",
        "sequence_global": [f"g_{c}" for c in SEQ], "history_global": [f"g_{c}" for c in HIST],
        "sequence_rsu": [f"r_{c}" for c in SEQ], "history_rsu": [f"r_{c}" for c in HIST],
        "range_rsu": RANGE},
    "missing_values": "sequence features are NULL without a previous message; trees: native missing handling; "
                      "neural models: zero imputation plus has_prev as the indicator",
    "never_features": ["rx_pos_x", "rx_pos_y", "sender_pos_x", "sender_pos_y", "sendTime_ns", "part_time_ns", "messageID",
                       "sender_id", "vehicle_key", "src_sender_id", "src_messageID", "src_kind", "deviates_from_truth",
                       "pos_source", "pos_gap_s", "rsu_x", "rsu_y", "rsu_id", "d_rx_rsu", "m_hear", "file", "attack_type"],
    "training_population": "per R and seed s: RSU views with train_s<s> (kept fit views at clients), sample weight "
                           "wtrain_s<s> = 1 / number of client views of the message (sums to 1 per message); client "
                           "weights (FedAvg/FedProx, B4) = sum of wtrain_s<s>; B2/B3 pool the same views and weights; "
                           "global-view baselines use the global rows with trainpop_R<R>_s<s>; unweighted duplication "
                           "(weight 1 per training view) is the sensitivity analysis",
    "clients": f"per R and seed: an RSU hearing >= {MIN_CLIENT_MSGS} kept fit messages with >= {MIN_CLIENT_PER_CLASS} "
               f"of each class (client_s<s>); every client can therefore train a supervised model; the runner must "
               f"train exactly these clients and stop if one fails",
    "inference": {"global_models": "the primary RSU's view (rsu table, is_primary) of every scored message",
                  "B1": "routing_R<R>: b1_model_rsu = nearest client hearing the message, scored on that client's "
                        "own view (b1_view_rsu = b1_model_rsu); if no client hears it (b1_fallback), the primary RSU "
                        "applies the nearest client's model to its own view (b1_view_rsu = primary_rsu)",
                  "global_view": "global table rows (oracle and global-view partitions)"},
    "partition_only": {"rx_pos_x, rx_pos_y": "reception position (true or traced) for K-Means, grid and routing",
                       "rsu<R>_primary": "nearest RSU (responsible RSU for global models)",
                       "rsu view: rsu_id, d_rx_rsu, m_hear, is_primary, client_s, train_s, wtrain_s":
                           "client data, training population and weights, responsible RSU"},
    "rsu_view_note": "views are built for sel_matched messages only; sequence features use only the sender's messages "
                     "heard by that RSU (no state handed over)",
}


def build_windows(stage1, out, sc, attacks, threads, mem):
    """Adds windows_R<R>/<Split>.parquet to an existing stage-2 scenario folder without changing any other file: for
    every exported RSU view, the last WINDOW_MAX messages of the same sender heard by the same RSU in the same file
    (all rows of the file, selected or not, any label), oldest first, the current message last. Built from the same
    rows, reception positions and RSU membership as the views, and checked against them: the keys match the RSU
    table one to one and every window holds min(r_hist_len, WINDOW_MAX - 1) earlier messages."""
    t0 = time.time()
    sd = os.path.join(out, sc)
    ap_ = os.path.join(sd, "audit.json")
    if not os.path.exists(ap_) or json.load(open(ap_)).get("stage2_version") != VERSION_TABLES:
        raise SystemExit(f"{sc}: windows need an existing stage-2 {VERSION_TABLES} output in {sd}")
    tmp = os.path.join(sd, "_wparts")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.execute(f"SET memory_limit='{mem}'")
    con.execute(f"SET temp_directory='{_q(os.path.join(sd, '_duck_tmp'))}'")
    rows = []
    for run, sps in (("trainval", ["Train", "Validation"]), ("test", ["Test"])):
        senders = set()
        for sp in sps:
            senders |= set(duckdb.execute(f"SELECT DISTINCT sender_id FROM read_parquet('"
                                          f"{_q(os.path.join(stage1, 'ground_truth', sc, sp + '.parquet'))}')").df().sender_id)
        rows += [(run, s, assign_file(sc, run, s)) for s in sorted(senders)]
    _register(con, "asg_df", pd.DataFrame(rows, columns=["run", "sender_id", "file_assigned"]))
    con.execute("CREATE TABLE asg AS SELECT * FROM asg_df")
    con.unregister("asg_df")
    audit = {"scenario": sc, "script_version": VERSION, "tables_version": VERSION_TABLES, "window_max": WINDOW_MAX,
             "splits": {}}
    for sp in SPLITS:
        gpath = os.path.join(stage1, "ground_truth", sc, f"{sp}.parquet")
        con.execute(f"CREATE OR REPLACE TABLE gs AS SELECT * FROM read_parquet('{_q(gpath)}') ORDER BY sender_id, true_sendTime_ns")
        lo, hi = con.execute("SELECT min(true_sendTime_ns), max(true_sendTime_ns) FROM gs").fetchone()
        t_cut = int(lo + FIT_SHARE * (hi - lo))
        con.execute(f"CREATE OR REPLACE TEMP VIEW asg_sp AS SELECT sender_id, file_assigned FROM asg WHERE run = '{RUN[sp]}'")
        for f in attacks:
            build_file_split(con, stage1, sc, f, sp, "asg_sp", tmp, t_cut, windows_only=True)
        audit["splits"][sp] = {}
        for R in RADII:
            con.execute(f"CREATE OR REPLACE TABLE w AS SELECT * FROM read_parquet('{_q(os.path.join(tmp, f'W{R}', sp, '*.parquet'))}')")
            rt = _q(os.path.join(sd, f"rsu_R{R}", sp + ".parquet"))
            chk = dict(zip(["windows", "views", "unmatched_windows", "unmatched_views", "length_mismatch", "last_not_current",
                            "duplicate_keys"], con.execute(f"""
                SELECT (SELECT count(*) FROM w), (SELECT count(*) FROM read_parquet('{rt}')),
                       (SELECT count(*) FROM w ANTI JOIN read_parquet('{rt}') v USING (eval_set, file, sender_id, messageID, rsu_id)),
                       (SELECT count(*) FROM read_parquet('{rt}') v ANTI JOIN w USING (eval_set, file, sender_id, messageID, rsu_id)),
                       (SELECT count(*) FROM w JOIN read_parquet('{rt}') v USING (eval_set, file, sender_id, messageID, rsu_id)
                        WHERE len(w.w_spd) - 1 <> least(v.r_hist_len, {WINDOW_MAX - 1})),
                       (SELECT count(*) FROM w JOIN read_parquet('{rt}') v USING (eval_set, file, sender_id, messageID, rsu_id)
                        WHERE w.w_t_abs_ns[len(w.w_t_abs_ns)] <> v.sendTime_ns),
                       (SELECT count(*) - count(DISTINCT (eval_set, file, sender_id, messageID, rsu_id)) FROM w)""").fetchone()))
            audit["splits"][sp][f"R{R}"] = chk
            if (chk["windows"] != chk["views"] or chk["unmatched_windows"] or chk["unmatched_views"] or chk["length_mismatch"]
                    or chk["last_not_current"] or chk["duplicate_keys"]):
                raise RuntimeError(f"{sc}/{sp}/R{R}: windows do not match the RSU views: {chk}")
            d = os.path.join(sd, f"windows_R{R}")
            os.makedirs(d, exist_ok=True)
            con.execute(f"COPY (SELECT * FROM w ORDER BY rsu_id, file, sender_id, messageID) "
                        f"TO '{_q(os.path.join(d, sp + '.parquet'))}' (FORMAT parquet, COMPRESSION zstd)")
        print(f"  {sc}/{sp}: windows written and checked ({time.time() - t0:.0f}s)", flush=True)
    con.close()
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(os.path.join(sd, "_duck_tmp"), ignore_errors=True)
    audit["seconds"] = round(time.time() - t0, 1)
    json.dump(audit, open(os.path.join(sd, "windows_audit.json"), "w"), indent=1, default=float)
    return audit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="stage1", required=True, help="stage-1 output folder (local_reduce --out)")
    ap.add_argument("--out", required=True, help="stage-2 output folder")
    ap.add_argument("--scenarios", nargs="+", default=["highway_2", "highway_7", "urban_2", "urban_7"])
    ap.add_argument("--attacks", nargs="+", default=IN_SCOPE,
                    help="development only: a subset of the in-scope attacks (recorded in audit.json)")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mem", default="8GB")
    ap.add_argument("--windows-only", action="store_true",
                    help="add windows_R<R>/ (per-RSU message windows for the sequence models) to an existing stage-2 "
                         "output without changing it")
    args = ap.parse_args()
    bad = [a for a in args.attacks if a not in IN_SCOPE]
    if bad:
        ap.error(f"not in scope: {bad}")
    print(f"stage2_build {VERSION} | stage-1 {' or '.join(STAGE1_VERSIONS)} | attacks {len(args.attacks)}/{len(IN_SCOPE)}")
    problems, info = gate(args.stage1, args.scenarios, args.attacks)
    if problems:
        print("GATE FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    if args.windows_only:
        for sc in args.scenarios:
            build_windows(args.stage1, args.out, sc, args.attacks, args.threads, args.mem)
        print(f"done: windows for {len(args.scenarios)} scenarios -> {args.out}")
        return
    os.makedirs(args.out, exist_ok=True)
    json.dump(SCHEMA, open(os.path.join(args.out, "schema.json"), "w"), indent=1)
    rows = []
    for sc in args.scenarios:
        a = build_scenario(args.stage1, args.out, sc, args.attacks, args.seeds, args.threads, args.mem)
        a["gate"] = info
        json.dump(a, open(os.path.join(args.out, sc, "audit.json"), "w"), indent=1, default=float)
        for sp, s in a["splits"].items():
            for c in s["counts"]:
                rows.append({"scenario": sc, "split": sp, **c})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(f"done: {len(args.scenarios)} scenarios -> {args.out}")


if __name__ == "__main__":
    main()
