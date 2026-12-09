#!/usr/bin/env python3
"""
Pipeline v2 - Stage 1 (run on the laptop): reduce the VeReMi NextGen zips to a compact
message-level dataset plus a compact reception table, both uploadable to the cluster.

The raw logs hold one row per (receiving vehicle, message); the number of copies per message
varies by scenario (about 2 in highway_2, more in denser scenarios). This script
  1. validates every record (labels, duplicate receptions, sender-field consistency across
     copies, ground-truth key uniqueness) and quarantines messages that fail;
  2. writes one row per valid unique message with sender values, label, true values and
     global receiver summaries;
  3. writes every valid reception without loss of precision (receiver ID, position as float64,
     delay in integer nanoseconds, observability mask), so receiver-dependent features -
     including RSU-specific ones - can be rebuilt exactly without reading the raw archives again.
Receiver kinematics (speed, heading, ...) and other receiver fields are not kept.
Processing status ("completed"/"error") is separate from data readiness: a completed file is
eligible for experiments only if every split has valid messages (and attack messages for
attack files), ground truth is present and consistent, and quarantine stays below a threshold.

Raw layout (verified on the Zenodo files of record 19665762):
  InTAS_<scenario>[_<attack>].zip
    InTAS_<scenario>[_<attack>]/<Split>/<same>.zip     Split in {Train, Validation, Test}
      <folder>/veh_<id>.json                           one file per RECEIVING vehicle
  InTAS_<scenario>_{Train_groundTruth,Validation_groundTruth,Test_ground_truth}.json
  Train and Validation come from one simulation run; Test from a separate run.

Outputs under --out (upload message_level/, receptions/, ground_truth/, audit/; quarantine/ is
small and useful for review):
  message_level/<scenario>/<file>/<Split>.parquet   one row per valid unique message
  receptions/<scenario>/<file>/<Split>.parquet      one row per valid reception (lossless)
  quarantine/<scenario>/<file>/<Split>.parquet      messages excluded, with the failed checks
  quarantine/<scenario>/<file>/<Split>_records.parquet  their raw reception records
  quarantine/<scenario>/<file>/<Split>_variants.parquet distinct copy variants with their class
  ground_truth/<scenario>/<Split>.parquet           true sender values, unique per message
  audit/files/<scenario>__<file>.json               checks and status per file and split
  audit/splits/<scenario>.json                      ground-truth split overlap per scenario
  audit/summary.csv                                 one row per (scenario, file, split)
  audit/readiness.json                              eligibility of every file for experiments
  columns.json                                      role of every output column (stage 2 uses
                                                    it as the feature allowlist)

Observability masks. Each reception gets two fixed pseudo-random numbers in [0, 1) from
BLAKE2b, namespaced by scenario and run (Train/Validation = run "trainval", Test = run "test";
vehicle IDs are not assumed to identify the same vehicle across runs). The namespace does not
include the attack file, so the same reception is kept or dropped identically in every attack
variant of a scenario.
  Reception-level loss: u per (message, receiver); level p keeps receptions with u < p.
    rx100_* all receptions; rx75_*, rx50_*, rx25_*; rx1_* one reception (smallest u).
  Vehicle-level participation: v per receiving vehicle; level p keeps vehicles with v < p.
    rv75_*, rv50_*, rv25_*.
  Both families are nested. Per level: _n (distinct receivers), _dist_mean/_min/_max
  (claimed sender position to receiver position, m), _delay_ms (mean rcvTime - sendTime).
  The reception table stores the same masks as bits in obs_mask:
    1 rx75, 2 rx50, 4 rx25, 8 rv75, 16 rv50, 32 rv25, 64 rx1.

Validation rules (a message is quarantined, not silently merged, when any rule fails):
  - exact duplicate reception records are removed and counted;
  - two different records for the same (receiver, message) quarantine that message;
  - any retained sender field or the label differing across copies quarantines the message;
  - labels, IDs and timestamps are validated before conversion (0.9 is not a label, 12.5 is not
    a message ID): a violation fails the file; non-finite numeric values (NaN, inf) or a missing
    driver profile quarantine the message; attack files must give distance_to_road_edge;
  - attack files must label every record 0 or 1, otherwise the file fails;
    base (attack-free) files must have no label (stored as -1);
  - ground-truth keys must be unique (identical duplicates are dropped and counted;
    conflicting duplicates fail the scenario); the ground-truth join must keep the row count.

Generator exceptions (rules read from VeReMi-NextGen Generator/attackGenerator/attackGenerator.py at
commit acda994, 2026-08-09, byte-identical to the copy these rules were written from; the revision that
produced the Zenodo archives is not stated, so the script checks the documented exception conditions against the
data). Each exception gets one of three statuses:
  verified    - transformation AND label reproduced, with the generator state traced in the data:
                every retained sender field that ground truth carries (position x/y/z, position noise,
                speed/acceleration/heading and their noise, alias, driver profile) equals the reference
                record except the fields the attack sets (float tolerance 1e-6, exact for alias/profile);
                road-edge distance (absent from ground truth) equals every other record of the sender with
                the same claimed position; constant per-attacker factor; ONE frozen speed per attacker
                (suddenConstantSpeed) or ONE frozen message per attacker (suddenStop: every frozen field -
                position x/y/z, position noise, heading, speed/acceleration/heading noise, driver profile -
                identical across published messages and quarantined copies), equal to an EARLIER true
                record; a replay's alias equals the CURRENT record's (the generator takes it from the
                current message); DoS copy traced to its original by full payload, ID and time offset;
  compatible  - transformation reproduced, but the label depends on the order in which the generator
                processed receiver files, which the data cannot show, or a road-edge reference is missing.
                For zeroSpeedReport / reversedHeading every copy's label is checked against its receiver
                file (the sender's previous row there decides it); only a sender's FIRST copy in a file is
                undetermined, and only messages with such a copy stay compatible;
  unexplained - anything else.
Label-0 messages that deviate from ground truth: unexplained -> not ready; compatible counts against
--max-compatible-rate. Quarantined messages (copies disagree): verified may use --max-verified-rate;
compatible uses --max-compatible-rate (default 1%) and unexplained uses
--max-quarantine-rate; an unexplained label conflict, or any copy contradicting the label its receiver
file determines (zeroSpeedReport, reversedHeading) -> not ready.
quarantine/<file>/<Split>_variants.parquet holds every distinct copy with its class, for the
supplementary reconstruction analysis (stage 2). Ground-truth files may be nested or flat; the layout
is recorded per split in ground_truth/<scenario>/_manifest.json.

Usage (Windows PowerShell):
  py -m pip install duckdb pyarrow orjson pandas psutil
  py local_reduce.py --raw "C:\\path\\to\\zips" --out "C:\\vanet_v2" --inspect --scenarios urban_7   # sizes only
  py local_reduce.py --raw "C:\\path\\to\\zips" --out "C:\\vanet_v2" --scenarios highway_2   # quick test
  py local_reduce.py --raw "C:\\path\\to\\zips" --out "C:\\vanet_v2" --resume                 # everything
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import orjson
    _loads = orjson.loads
except ImportError:
    _loads = json.loads

VERSION = "2.8"
SPLITS = ["Train", "Validation", "Test"]
RUN_OF = {"Train": "trainval", "Validation": "trainval", "Test": "test"}
SCENARIOS = ["highway_2", "highway_7", "urban_2", "urban_7"]
ATTACKS = [
    "accelerationMultiplication", "constantPositionOffset", "constantSpeedOffset", "dataReplay",
    "dosAttack", "feignedBraking", "positionMirroring", "randomPositionOffset", "randomSpeedOffset",
    "reversedHeading", "suddenConstantSpeed", "suddenStop", "timeDelayAttack",
    "trafficCongestionSybil", "zeroSpeedReport",
]
GT_NAMES = {"Train": "Train_groundTruth", "Validation": "Validation_groundTruth",
            "Test": "Test_ground_truth"}
KIN = ["spd", "spd_noise", "acl", "acl_noise", "hed", "hed_noise"]
KNOWN_TOP = {"rcvTime", "sendTime", "sender_id", "sender_alias", "messageID", "attacker",
             "receiver", "sender"}
KNOWN_VEH = {"pos", "pos_noise", "driversProfile", "distance_to_road_edge", *KIN}
LEVELS = [(100, 1.0), (75, 0.75), (50, 0.5), (25, 0.25)]   # reception-level loss
VEH_LEVELS = [(75, 0.75), (50, 0.5), (25, 0.25)]           # vehicle-level participation
FLUSH_ROWS = 250_000

SENDER_FIELDS = (["sender_alias", "sendTime_ns"] +
                 [f"sender_{a}_{c}" for a in ("pos", "pos_noise") for c in "xyz"] +
                 [f"sender_{k}" for k in KIN] + ["sender_driversProfile", "sender_dist_to_road_edge"])
CHECKED_FIELDS = ["attacker"] + SENDER_FIELDS

# ------------------------------------------------------------------------------------------
# Generator-explained exceptions. Every rule below is taken from the dataset's own generator,
# VeReMi-NextGen Generator/attackGenerator/attackGenerator.py at commit acda994 (function names in brackets).
# Anything not covered by a rule still blocks readiness.
# ------------------------------------------------------------------------------------------
_TOL = "1e-6"
_DEV = {  # deviation of a published message from the attack-free ground truth
    "pos": f"(abs(sender_pos_x - true_pos_x) > {_TOL} OR abs(sender_pos_y - true_pos_y) > {_TOL})",
    "spd": f"abs(sender_spd - true_spd) > {_TOL}",
    "acl": f"abs(sender_acl - true_acl) > {_TOL}",
    "hed": f"abs(sender_hed - true_hed) > {_TOL}",
    "time": "sendTime_ns <> true_sendTime_ns",
}
DEV_ANY = "(" + " OR ".join(_DEV.values()) + ")"


def _only(*fields):
    """Every deviation outside `fields` is absent."""
    return "NOT (" + " OR ".join(v for k, v in _DEV.items() if k not in fields) + ")"


_DISP = "sqrt(pow(sender_pos_x - true_pos_x, 2) + pow(sender_pos_y - true_pos_y, 2))"
# Label 0 with manipulated content. The generator labels a manipulated message 1 only under a condition:
#   accelerationMultiplication: every message of an attacker is scaled; label 1 only if |true acl| > 0.5
#   feignedBraking: only positive acceleration is changed; label 1 only if true acl > 0.25
#   zeroSpeedReport / reversedHeading: every message is changed; label 1 only if true spd > 1 AND (no earlier
#     processed reception of the sender OR it moved > 1 m since the previously PROCESSED reception, which can
#     come from another receiver file)
#   suddenConstantSpeed / suddenStop: only after a trigger drawn per reception (p = 0.05); see the rules.
# LABEL0_RULES are output PATTERNS (necessary conditions). _label0_status adds the state checks that make a
# match "verified"; a pattern match alone is never reported as an explanation.
LABEL0_RULES = {
    # [acl_multiplication] acl *= k, k in [2, 4]; label 1 only if |acl| > 0.5
    "accelerationMultiplication": f"{_only('acl')} AND true_acl <> 0 AND abs(true_acl) <= 0.5 + 1e-9 "
                                  f"AND sender_acl / true_acl BETWEEN 2 - {_TOL} AND 4 + {_TOL}",
    # [feigned_braking] if acl > 0: acl *= -k, k in [2, 4]; label 1 only if acl > 0.25
    "feignedBraking": f"{_only('acl')} AND true_acl > 0 AND true_acl <= 0.25 + 1e-9 "
                      f"AND sender_acl / true_acl BETWEEN -4 - {_TOL} AND -2 + {_TOL}",
    # [zero_speed_report] spd = 0; label 1 only if true spd > 1 and the sender moved > 1 m
    "zeroSpeedReport": f"{_only('spd')} AND sender_spd = 0",
    # [reversed_heading] hed = (hed + 180) % 360; label 1 only if spd > 1 and the sender moved > 1 m
    "reversedHeading": f"{_only('hed')} AND abs(fmod(fmod(sender_hed - true_hed, 360) + 360, 360) - 180) <= {_TOL}",
    # [sudden_stop_speed] spd frozen at a saved value; label 1 only if true spd - saved > 1
    "suddenConstantSpeed": f"{_only('spd')} AND true_spd - sender_spd <= 1 + 1e-9",
    # [sudden_stop] two branches: trigger message: spd = acl = 0, label 1 only if spd > 1 AND acl >= 0;
    # later messages replay the frozen message, label 1 only if true spd > 1 OR displacement >= 20 m (3-D)
    "suddenStop": f"NOT ({_DEV['time']}) AND sender_spd = 0 AND sender_acl = 0 AND "
                  f"(({_DISP} < 20 AND true_spd <= 1 + 1e-9) OR (NOT {_DEV['pos']} AND NOT ({_DEV['hed']}) AND true_acl < 0))",
}
_SUDDEN_STOP_FIELDS = {"attacker", "sender_pos_x", "sender_pos_y", "sender_pos_z", "sender_pos_noise_x",
                       "sender_pos_noise_y", "sender_pos_noise_z", "sender_spd", "sender_spd_noise", "sender_acl",
                       "sender_acl_noise", "sender_hed", "sender_hed_noise", "sender_dist_to_road_edge"}
_PER_FILE = ("the generator processes one receiver file at a time with attack state shared across files, so "
             "copies of one broadcast message can differ between receivers")
# Exception statuses (reported separately; only "verified" may use the --max-verified-rate allowance):
#   verified    - the transformation AND the label are reproduced from the data, including the generator state
#                 (per-attacker factor, frozen value or frozen message traced to an earlier true record,
#                 DoS copy traced to its original by payload, ID offset and time offset);
#   compatible  - the transformation is reproduced but the label depends on generator state that the data
#                 cannot reconstruct (processing order of receiver files); counted against the strict
#                 --max-quarantine-rate budget;
#   unexplained - anything else.
# Quarantine: "allowed" = checks that may fail; "variants" = copy classes allowed (see _classify_quarantine).
QUARANTINE_RULES = {
    "zeroSpeedReport": {"allowed": {"attacker"}, "variants": {"transformed"}, "status": "history",
                        "mechanism": "label depends on the sender's previously processed reception; " + _PER_FILE},
    "reversedHeading": {"allowed": {"attacker"}, "variants": {"transformed"}, "status": "history",
                        "mechanism": "label depends on the sender's previously processed reception; " + _PER_FILE},
    "suddenConstantSpeed": {"allowed": {"attacker", "sender_spd"}, "variants": {"truth", "frozen_speed"},
                            "status": "verified",
                            "mechanism": "speed-freeze trigger drawn per reception; " + _PER_FILE},
    "suddenStop": {"allowed": _SUDDEN_STOP_FIELDS, "variants": {"truth", "stop_trigger", "stop_replay"},
                   "status": "verified", "mechanism": "stop trigger drawn per reception; " + _PER_FILE},
    "dosAttack": {"allowed": (set(SENDER_FIELDS) - {"sender_driversProfile"}) | {"conflicting_duplicate_reception"},
                  "variants": {"generated_copy"}, "status": "verified",
                  "mechanism": "two generated transmissions share one message ID (original + 2,000,000 + i) when the "
                               "same attacker's originals have IDs at most 2 apart"},
}
RUN_SPLITS = {"Train": ["Train"], "Validation": ["Train", "Validation"], "Test": ["Test"]}  # earlier records of a run
# [zero_speed_report / reversed_heading] the generator sorts each receiver file by rcvTime and labels a copy 1 iff
# true spd > 1 AND (the sender has no processed reception yet OR it moved > 1 m (3-D) since the previously
# PROCESSED reception). Inside a receiver file that reception is the sender's previous row in the same file, so
# the label of every copy except a sender's FIRST copy in a file is determined by the data. First copies depend on
# the order in which the generator processed files, which the data does not show.
HISTORY_ATTACKS = {"zeroSpeedReport", "reversedHeading"}


def _rx_schema():
    cols = [("rx_id", pa.string()), ("sender_id", pa.string()), ("sender_alias", pa.int64()),
            ("messageID", pa.int64()), ("sendTime_ns", pa.int64()), ("rcvTime_ns", pa.int64()),
            ("attacker", pa.int8())]
    for a in ("pos", "pos_noise"):
        cols += [(f"sender_{a}_{c}", pa.float64()) for c in "xyz"]
    cols += [(f"sender_{k}", pa.float64()) for k in KIN]
    cols += [("sender_driversProfile", pa.string()), ("sender_dist_to_road_edge", pa.float64()),
             ("receiver_pos_x", pa.float64()), ("receiver_pos_y", pa.float64()),
             ("rx_u", pa.float64()), ("rv_u", pa.float64()), ("bad_value", pa.bool_())]
    return pa.schema(cols)


RX_SCHEMA = _rx_schema()
GT_SCHEMA = pa.schema([("sender_id", pa.string()), ("messageID", pa.int64()), ("true_sendTime_ns", pa.int64())] +
                      [(f"true_pos_{c}", pa.float64()) for c in "xyz"] +
                      [(f"true_{k}", pa.float64()) for k in ("spd", "acl", "hed")] +
                      [("true_driversProfile", pa.string())] +
                      # full payload, so a manipulated copy can be checked field by field
                      [(f"true_pos_noise_{c}", pa.float64()) for c in "xyz"] +
                      [(f"true_{k}_noise", pa.float64()) for k in ("spd", "acl", "hed")] +
                      [("true_alias", pa.int64())])
# copy field -> ground-truth field (every retained sender field that ground truth carries)
PAYLOAD_GT = {f"sender_pos_{c}": f"true_pos_{c}" for c in "xyz"}
PAYLOAD_GT.update({f"sender_pos_noise_{c}": f"true_pos_noise_{c}" for c in "xyz"})
PAYLOAD_GT.update({f"sender_{k}": f"true_{k}" for k in ("spd", "acl", "hed")})
PAYLOAD_GT.update({f"sender_{k}_noise": f"true_{k}_noise" for k in ("spd", "acl", "hed")})
PAYLOAD_GT.update({"sender_alias": "true_alias", "sender_driversProfile": "true_driversProfile"})


def _decode(b):
    """Strict fast parser first; the standard parser accepts NaN/Infinity tokens (then quarantined).
    Genuine syntax errors still raise."""
    try:
        return _loads(b)
    except Exception:
        return json.loads(b)


def _u(text):
    """Fixed pseudo-random number in [0, 1) from a string (BLAKE2b, platform independent)."""
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big") / 2.0 ** 64


def _xyz(v):
    a = v.split(",") if isinstance(v, str) else v
    if len(a) != 3:
        raise ValueError(f"position must have 3 components: {v!r}")
    return float(a[0]), float(a[1]), float(a[2])


_INT_RE = re.compile(r"-?\d+")


def _sint(v, field):
    """Integer without silent truncation: accepts ints and digit strings only."""
    if isinstance(v, bool):
        raise ValueError(f"{field}: boolean is not an integer: {v!r}")
    if isinstance(v, int):
        return v
    if isinstance(v, str) and _INT_RE.fullmatch(v.strip()):
        return int(v.strip())
    raise ValueError(f"{field}: not an integer: {v!r}")


def _label(r):
    if "attacker" not in r or r["attacker"] is None:
        return -1
    a = _sint(r["attacker"], "attacker")
    if a not in (0, 1):
        raise ValueError(f"attacker: invalid label {r['attacker']!r}")
    return a


def _q(path):
    return path.replace("\\", "/").replace("'", "''")


def _try_remove(path):
    try:
        os.remove(path)
    except OSError:
        pass  # removed with the whole work folder at the end


def _peak_rss_mb():
    """True peak memory of this process, or None if the platform cannot report a peak."""
    if sys.platform == "win32":
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / 2 ** 20, 1)
        except Exception:
            return None
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(v / (2 ** 20 if sys.platform == "darwin" else 1024), 1)
    except Exception:
        return None


def _fingerprint(path):
    st = os.stat(path)
    return {"path": os.path.basename(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------
# Parsing
# ------------------------------------------------------------------------------------------
def _empty():
    return {n: [] for n in RX_SCHEMA.names}


def _parse(recs, rx_id, ns, cols, unexpected):
    rv = _u(f"vehicle|{ns}|{rx_id}")  # one value per receiving vehicle within a scenario run
    for r in recs:
        for k in set(r) - KNOWN_TOP:
            unexpected[f"top:{k}"] = unexpected.get(f"top:{k}", 0) + 1
        sid, mid = str(r["sender_id"]), _sint(r["messageID"], "messageID")
        s, q = r["sender"], r["receiver"]
        for p, d in (("sender", s), ("receiver", q)):
            for k in set(d) - KNOWN_VEH:
                unexpected[f"{p}:{k}"] = unexpected.get(f"{p}:{k}", 0) + 1
        cols["rx_id"].append(rx_id); cols["sender_id"].append(sid)
        cols["sender_alias"].append(_sint(r["sender_alias"], "sender_alias")); cols["messageID"].append(mid)
        cols["sendTime_ns"].append(_sint(r["sendTime"], "sendTime"))
        cols["rcvTime_ns"].append(_sint(r["rcvTime"], "rcvTime"))
        cols["attacker"].append(_label(r))
        x, y, z = _xyz(s["pos"]); nx, ny, nz = _xyz(s["pos_noise"])
        kin = [float(s[k]) for k in KIN]
        cols["sender_pos_x"].append(x); cols["sender_pos_y"].append(y); cols["sender_pos_z"].append(z)
        cols["sender_pos_noise_x"].append(nx); cols["sender_pos_noise_y"].append(ny)
        cols["sender_pos_noise_z"].append(nz)
        for k, v in zip(KIN, kin):
            cols[f"sender_{k}"].append(v)
        prof = s.get("driversProfile")
        cols["sender_driversProfile"].append(prof)
        e = s.get("distance_to_road_edge")
        e = None if e is None else float(e)
        cols["sender_dist_to_road_edge"].append(e)
        rx, ry, _ = _xyz(q["pos"])
        cols["receiver_pos_x"].append(rx); cols["receiver_pos_y"].append(ry)
        cols["rx_u"].append(_u(f"{ns}|{sid}|{mid}|{rx_id}"))
        cols["rv_u"].append(rv)
        finite = all(math.isfinite(v) for v in (x, y, z, nx, ny, nz, rx, ry, *kin)) and (e is None or math.isfinite(e))
        cols["bad_value"].append(not (finite and isinstance(prof, str) and prof != ""))


# ------------------------------------------------------------------------------------------
# Ground truth
# ------------------------------------------------------------------------------------------
def convert_ground_truth(raw, out, scenario):
    """Convert the three ground-truth JSONs; unique keys enforced; reused only if sources match."""
    gdir = os.path.join(out, "ground_truth", scenario)
    os.makedirs(gdir, exist_ok=True)
    man_path = os.path.join(gdir, "_manifest.json")
    srcs = {sp: os.path.join(raw, f"InTAS_{scenario}_{nm}.json") for sp, nm in GT_NAMES.items()}
    fps = {sp: _fingerprint(p) for sp, p in srcs.items() if os.path.exists(p)}
    want = {"version": VERSION, "script": SCRIPT_SHA, "sources": fps}
    old = json.load(open(man_path)) if os.path.exists(man_path) else None
    paths = {sp: os.path.join(gdir, f"{sp}.parquet") for sp in fps}
    if (old and old.get("status") == "ok" and old.get("fingerprint") == want
            and all(os.path.exists(p) for p in paths.values())):
        return paths, old.get("checks", {})
    try:
        checks = _convert_gt_splits(srcs, fps, paths)
    except Exception as e:  # record the failure so an older successful conversion is never reused
        for p in paths.values():
            _try_remove(p)
        json.dump({"status": "error", "error": f"{type(e).__name__}: {e}", "fingerprint": want},
                  open(man_path, "w"), indent=2)
        raise
    json.dump({"status": "ok", "fingerprint": want, "checks": checks}, open(man_path, "w"), indent=2)
    return paths, checks


def _convert_gt_splits(srcs, fps, paths):
    checks = {}
    for sp in SPLITS:
        if sp not in fps:
            print(f"  [warn] ground truth missing: {srcs[sp]}")
            continue
        with open(srcs[sp], "rb") as fh:
            recs = _decode(fh.read())
        seen, c, dup_same = {}, {n: [] for n in GT_SCHEMA.names}, 0
        layouts = set()
        for r in recs:
            # two layouts occur in the published files: nested ({"sender": {...}, "receiver": {...}})
            # and flat (sender fields at the top level, no receiver block)
            if isinstance(r.get("sender"), dict):
                s = r["sender"]; layouts.add("nested")
            elif "pos" in r and "spd" in r:
                s = r; layouts.add("flat")
            else:
                raise RuntimeError(f"ground truth {srcs[sp]}: record without sender fields: keys {sorted(r)[:12]}")
            key = (str(r["sender_id"]), _sint(r["messageID"], "messageID"))
            px, py, pz = _xyz(s["pos"])
            nx, ny, nz = _xyz(s["pos_noise"]) if s.get("pos_noise") is not None else (None, None, None)
            fl = lambda k: float(s[k]) if s.get(k) is not None else None
            alias = r.get("sender_alias", s.get("sender_alias"))
            vals = (_sint(r["sendTime"], "sendTime"), px, py, pz, float(s["spd"]), float(s["acl"]), float(s["hed"]),
                    s.get("driversProfile"), nx, ny, nz, fl("spd_noise"), fl("acl_noise"), fl("hed_noise"),
                    _sint(alias, "sender_alias") if alias is not None else None)
            if not all(math.isfinite(v) for v in vals[1:7]) or \
                    not all(v is None or math.isfinite(v) for v in vals[8:14]):
                raise RuntimeError(f"ground truth {srcs[sp]}: non-finite value for key {key}")
            if key in seen:
                if seen[key] == vals:
                    dup_same += 1
                    continue
                raise RuntimeError(f"ground truth {srcs[sp]}: conflicting records for key {key}")
            seen[key] = vals
            c["sender_id"].append(key[0]); c["messageID"].append(key[1])
            for name, v in zip(["true_sendTime_ns", "true_pos_x", "true_pos_y", "true_pos_z", "true_spd",
                                "true_acl", "true_hed", "true_driversProfile", "true_pos_noise_x", "true_pos_noise_y",
                                "true_pos_noise_z", "true_spd_noise", "true_acl_noise", "true_hed_noise",
                                "true_alias"], vals):
                c[name].append(v)
        del recs, seen
        pq.write_table(pa.Table.from_pydict(c, schema=GT_SCHEMA), paths[sp] + ".partial")
        os.replace(paths[sp] + ".partial", paths[sp])
        if len(layouts) > 1:
            raise RuntimeError(f"ground truth {srcs[sp]}: mixed record layouts {sorted(layouts)}")
        checks[sp] = {"records": len(c["sender_id"]) + dup_same, "unique_keys": len(c["sender_id"]),
                      "identical_duplicates_dropped": dup_same, "layout": "".join(layouts) or None}
    return checks


def split_audit(out, scenario, gt_paths, gt_checks):
    con = duckdb.connect()
    res = {"ground_truth_checks": gt_checks}
    for sp, p in gt_paths.items():
        r = con.execute(f"SELECT count(*), count(DISTINCT (sender_id, messageID)), count(DISTINCT sender_id), "
                        f"min(true_sendTime_ns)/1e9, max(true_sendTime_ns)/1e9, min(true_pos_x), max(true_pos_x), "
                        f"min(true_pos_y), max(true_pos_y) FROM read_parquet('{_q(p)}')").fetchone()
        res[sp] = {"rows": r[0], "unique_keys": r[1], "senders": r[2], "time_s": [r[3], r[4]],
                   "x_range": [r[5], r[6]], "y_range": [r[7], r[8]]}
    for a, b in [("Train", "Validation"), ("Train", "Test"), ("Validation", "Test")]:
        if a in gt_paths and b in gt_paths:
            r = con.execute(
                f"WITH A AS (SELECT sender_id, messageID, true_driversProfile FROM read_parquet('{_q(gt_paths[a])}')), "
                f"B AS (SELECT sender_id, messageID, true_driversProfile FROM read_parquet('{_q(gt_paths[b])}')), "
                f"SA AS (SELECT sender_id, any_value(true_driversProfile) p FROM A GROUP BY 1), "
                f"SB AS (SELECT sender_id, any_value(true_driversProfile) p FROM B GROUP BY 1) "
                f"SELECT (SELECT count(*) FROM A JOIN B USING (sender_id, messageID)), "
                f"(SELECT count(*) FROM SA JOIN SB USING (sender_id)), "
                f"(SELECT avg(CASE WHEN SA.p = SB.p THEN 1.0 ELSE 0.0 END) FROM SA JOIN SB USING (sender_id))").fetchone()
            res[f"{a}&{b}"] = {"shared_messages": r[0], "shared_sender_ids": r[1],
                               "same_driver_profile_share_of_shared_ids": r[2]}
    path = os.path.join(out, "audit", "splits", f"{scenario}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"), indent=2, default=float)


# ------------------------------------------------------------------------------------------
# Per split: validate, aggregate, write
# ------------------------------------------------------------------------------------------
def _build_split(con, rx_path, gt_path, scenario, tag, split, msg_dst, rec_dst, qua_dst, qrec_dst,
                 run_gt_paths=(), var_dst=None):
    a = {}
    # ground truth of this split (gs) and of this split plus the earlier splits of the same run (rg),
    # used to trace generator state (frozen values, frozen messages, DoS originals) to earlier true records
    con.execute("DROP TABLE IF EXISTS gs"); con.execute("DROP TABLE IF EXISTS rg")
    if gt_path:
        con.execute(f"CREATE TABLE gs AS SELECT * FROM read_parquet('{_q(gt_path)}')")
        con.execute("CREATE TABLE rg AS " + " UNION ALL ".join(
            f"SELECT * FROM read_parquet('{_q(p)}')" for p in (list(run_gt_paths) or [gt_path])))
    n_raw = con.execute(f"SELECT count(*) FROM read_parquet('{_q(rx_path)}')").fetchone()[0]
    con.execute("DROP TABLE IF EXISTS r")
    con.execute(f"CREATE TABLE r AS SELECT DISTINCT * FROM read_parquet('{_q(rx_path)}')")
    n = con.execute("SELECT count(*) FROM r").fetchone()[0]
    a["raw_rows"], a["exact_duplicate_rows_removed"] = n_raw, n_raw - n

    # labels
    if tag == "base":
        bad = con.execute("SELECT count(*) FROM r WHERE attacker <> -1").fetchone()[0]
        if bad:
            raise RuntimeError(f"{scenario}/{tag}/{split}: {bad} base-file records carry a label")
    else:
        bad = con.execute("SELECT count(*) FROM r WHERE attacker NOT IN (0, 1)").fetchone()[0]
        if bad:
            raise RuntimeError(f"{scenario}/{tag}/{split}: {bad} records without a valid 0/1 attacker label")

    # conflicting duplicate receptions: same (receiver, message), different content
    con.execute("DROP TABLE IF EXISTS dupkey")
    con.execute("CREATE TABLE dupkey AS SELECT DISTINCT sender_id, messageID, true AS conflicting_duplicate_reception FROM "
                "(SELECT rx_id, sender_id, messageID FROM r GROUP BY ALL HAVING count(*) > 1)")
    a["messages_with_conflicting_duplicate_receptions"] = con.execute("SELECT count(*) FROM dupkey").fetchone()[0]

    # message aggregation with consistency flags over every retained sender field and the label
    flags = [f"count(DISTINCT coalesce(CAST({f} AS VARCHAR), '<NULL>')) > 1 AS bad_{f}" for f in CHECKED_FIELDS]
    lv = []
    for name, p in LEVELS:
        f = "" if p >= 1.0 else f" FILTER (WHERE rx_u < {p})"
        lv += [f"count(DISTINCT rx_id){f} AS rx{name}_n", f"avg(d){f} AS rx{name}_dist_mean",
               f"min(d){f} AS rx{name}_dist_min", f"max(d){f} AS rx{name}_dist_max",
               f"avg(delay_ms){f} AS rx{name}_delay_ms"]
    for name, p in VEH_LEVELS:
        f = f" FILTER (WHERE rv_u < {p})"
        lv += [f"count(DISTINCT rx_id){f} AS rv{name}_n", f"avg(d){f} AS rv{name}_dist_mean",
               f"min(d){f} AS rv{name}_dist_min", f"max(d){f} AS rv{name}_dist_max",
               f"avg(delay_ms){f} AS rv{name}_delay_ms"]
    flags += ["bool_or(bad_value) AS bad_invalid_value",
              ("count(*) FILTER (WHERE sender_dist_to_road_edge IS NULL) > 0" if tag != "base" else "false")
              + " AS bad_missing_road_edge"]
    lv += ["1 AS rx1_n", "arg_min(d, rx_u) AS rx1_dist_mean", "arg_min(d, rx_u) AS rx1_dist_min",
           "arg_min(d, rx_u) AS rx1_dist_max", "arg_min(delay_ms, rx_u) AS rx1_delay_ms", "arg_min(rx_id, rx_u) AS rx1_id"]
    con.execute("DROP TABLE IF EXISTS m0")
    con.execute("CREATE TABLE m0 AS SELECT sender_id, messageID, "
                + ", ".join(f"min({f}) AS {f}" for f in CHECKED_FIELDS) + ", "   # deterministic representative
                + ", ".join(lv) + ", min(rcvTime_ns) AS rcv_min_ns, "
                + "(max(rcvTime_ns) - min(rcvTime_ns)) > 0 AS rcv_varies, "
                + ", ".join(flags) + " "
                "FROM (SELECT *, sqrt(pow(sender_pos_x - receiver_pos_x, 2) + pow(sender_pos_y - receiver_pos_y, 2)) AS d, "
                "(rcvTime_ns - sendTime_ns) / 1e6 AS delay_ms FROM r) GROUP BY sender_id, messageID")
    reasons = [f"bad_{f}" for f in CHECKED_FIELDS] + ["bad_invalid_value", "bad_missing_road_edge"]
    any_bad = " OR ".join(reasons)
    con.execute("DROP TABLE IF EXISTS qkeys")
    con.execute(f"CREATE TABLE qkeys AS SELECT sender_id, messageID FROM m0 WHERE {any_bad} "
                f"UNION SELECT sender_id, messageID FROM dupkey")
    nq = con.execute("SELECT count(*) FROM qkeys").fetchone()[0]
    a["quarantined_messages"] = nq
    names = ["inconsistent_or_invalid_any"] + [r[4:] for r in reasons] + ["conflicting_duplicate_reception"]
    vals = con.execute(f"SELECT sum(CASE WHEN {any_bad} THEN 1 ELSE 0 END), "
                       + ", ".join(f"sum(CASE WHEN {r} THEN 1 ELSE 0 END)" for r in reasons)
                       + ", (SELECT count(*) FROM dupkey) FROM m0").fetchone()
    a["quarantine_reasons"] = {k: int(v or 0) for k, v in zip(names, vals)}
    # quarantine by label: exclusions must not silently change the class distribution
    lab = "CASE WHEN bad_attacker THEN 'conflict' ELSE CAST(attacker AS VARCHAR) END"
    tot = dict(con.execute(f"SELECT {lab}, count(*) FROM m0 GROUP BY 1").fetchall())
    qn = dict(con.execute(f"SELECT {lab}, count(*) FROM m0 SEMI JOIN qkeys USING (sender_id, messageID) GROUP BY 1").fetchall())
    a["quarantine_by_label"] = {k: {"quarantined": int(qn.get(k, 0)), "total": int(v),
                                    "rate": (qn.get(k, 0) / v) if v else 0.0} for k, v in tot.items()}
    # classification of every quarantined message: verified / compatible / unexplained (finalised below)
    a["label_history_check"] = _history_check(con, tag, bool(gt_path))
    _classify_quarantine(con, tag, bool(gt_path), reasons)
    if con.execute("SELECT count(*) FROM qx").fetchone()[0] != nq:
        raise RuntimeError(f"{tag}: quarantine classification lost or duplicated messages")
    if nq:
        con.execute(f"COPY (SELECT * EXCLUDE (rx_u, rv_u) FROM r SEMI JOIN qkeys USING (sender_id, messageID) "
                    f"ORDER BY sender_id, messageID, rx_id) TO '{_q(qrec_dst)}.partial' (FORMAT parquet, COMPRESSION zstd)")
        os.replace(qrec_dst + ".partial", qrec_dst)

    # clean messages + ground truth (join must not change the row count)
    keep = [c for c in con.execute("SELECT * FROM m0 LIMIT 0").df().columns
            if not c.startswith("bad_") and c != "rcv_varies"]
    con.execute("DROP TABLE IF EXISTS msg")
    if gt_path:
        con.execute(f"CREATE TABLE msg AS SELECT '{scenario}' AS scenario, '{tag}' AS file, '{split}' AS split, "
                    + ", ".join(f"m.{c}" for c in keep) +
                    ", g.true_sendTime_ns, g.true_pos_x, g.true_pos_y, g.true_spd, g.true_acl, g.true_hed, "
                    "(g.sender_id IS NOT NULL) AS in_ground_truth, "
                    # audit column (a label proxy, never a feature): any ground-truth-carried field differs;
                    # NULL when the message has no ground truth
                    f"CASE WHEN g.sender_id IS NULL THEN NULL ELSE (NOT {_payload_eq('m', 'g')} "
                    f"OR m.sendTime_ns <> g.true_sendTime_ns) END AS deviates_from_truth "
                    f"FROM (SELECT * FROM m0 ANTI JOIN qkeys USING (sender_id, messageID)) m "
                    f"LEFT JOIN read_parquet('{_q(gt_path)}') g USING (sender_id, messageID)")
    else:
        con.execute(f"CREATE TABLE msg AS SELECT '{scenario}' AS scenario, '{tag}' AS file, '{split}' AS split, "
                    + ", ".join(keep) +
                    ", NULL::BIGINT AS true_sendTime_ns, NULL::DOUBLE AS true_pos_x, NULL::DOUBLE AS true_pos_y, "
                    "NULL::DOUBLE AS true_spd, NULL::DOUBLE AS true_acl, NULL::DOUBLE AS true_hed, "
                    "NULL::BOOLEAN AS in_ground_truth, NULL::BOOLEAN AS deviates_from_truth "
                    "FROM (SELECT * FROM m0 ANTI JOIN qkeys USING (sender_id, messageID))")
    n_m0 = con.execute("SELECT count(*) FROM m0").fetchone()[0]
    n_msg = con.execute("SELECT count(*) FROM msg").fetchone()[0]
    if n_msg != n_m0 - nq:
        raise RuntimeError(f"{scenario}/{tag}/{split}: ground-truth join changed the row count ({n_m0 - nq} -> {n_msg})")
    a["unique_messages_valid"] = n_msg
    # one freeze per attacker, across published messages and quarantined copies; then final statuses
    a["state_consistency"] = {"senders_with_several_frozen_states": _frozen_state_check(con, tag) if gt_path else 0,
                              "checked": tag in _FROZEN_STATE_ATTACKS and bool(gt_path)}
    if not gt_path:
        con.execute("DROP TABLE IF EXISTS bad_state"); con.execute("CREATE TABLE bad_state (sender_id VARCHAR)")
    a["quarantine_explanation"] = _quarantine_stats(con, tag, lab, tot)
    if nq:
        con.execute(f"COPY (SELECT * FROM qx) TO '{_q(qua_dst)}.partial' (FORMAT parquet, COMPRESSION zstd)")
        os.replace(qua_dst + ".partial", qua_dst)
        if var_dst:
            con.execute(f"COPY (SELECT * FROM qv ORDER BY sender_id, messageID, sendTime_ns) "
                        f"TO '{_q(var_dst)}.partial' (FORMAT parquet, COMPRESSION zstd)")
            os.replace(var_dst + ".partial", var_dst)

    # outputs
    con.execute(f"COPY (SELECT * FROM msg ORDER BY sender_id, sendTime_ns, messageID) "
                f"TO '{_q(msg_dst)}.partial' (FORMAT parquet, COMPRESSION zstd)")
    os.replace(msg_dst + ".partial", msg_dst)
    con.execute(
        "COPY (SELECT sender_id, messageID, rx_id, receiver_pos_x AS rx_x, "
        "receiver_pos_y AS rx_y, (rcvTime_ns - sendTime_ns) AS delay_ns, "
        "CAST((rx_u < 0.75)::INT + 2 * (rx_u < 0.5)::INT + 4 * (rx_u < 0.25)::INT + 8 * (rv_u < 0.75)::INT "
        "+ 16 * (rv_u < 0.5)::INT + 32 * (rv_u < 0.25)::INT "
        "+ 64 * (rx_u = min(rx_u) OVER (PARTITION BY sender_id, messageID))::INT AS UTINYINT) AS obs_mask "
        "FROM r ANTI JOIN qkeys USING (sender_id, messageID) ORDER BY sender_id, messageID, rx_id) "
        f"TO '{_q(rec_dst)}.partial' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 9)")
    os.replace(rec_dst + ".partial", rec_dst)
    a["receptions_valid"] = con.execute(f"SELECT count(*) FROM read_parquet('{_q(rec_dst)}')").fetchone()[0]
    a.update(_audit(con, tag))
    return a


_EQ = {"pos": "abs({a}sender_pos_x - {b}true_pos_x) <= 1e-6 AND abs({a}sender_pos_y - {b}true_pos_y) <= 1e-6",
       "spd": "abs({a}sender_spd - {b}true_spd) <= 1e-6", "acl": "abs({a}sender_acl - {b}true_acl) <= 1e-6",
       "hed": "abs({a}sender_hed - {b}true_hed) <= 1e-6", "time": "{a}sendTime_ns = {b}true_sendTime_ns"}


def _eq(*fields, a="", b=""):
    return "(" + " AND ".join(_EQ[f].format(a=a, b=b) for f in fields) + ")"


def _payload_eq(c, g, skip=()):
    """Every retained sender field of copy `c` that ground truth carries equals ground-truth row `g`,
    except the fields in `skip` (the ones the attack sets). NULL never counts as equal for numbers."""
    parts = []
    for cf, gf in PAYLOAD_GT.items():
        if cf in skip:
            continue
        if cf in ("sender_alias", "sender_driversProfile"):
            parts.append(f"{c}.{cf} IS NOT DISTINCT FROM {g}.{gf}")
        else:
            parts.append(f"coalesce(abs({c}.{cf} - {g}.{gf}) <= 1e-6, false)")
    return "(" + " AND ".join(parts) + ")"


_ROT180 = f"abs(fmod(fmod(sender_hed - true_hed, 360) + 360, 360) - 180) <= {_TOL}"
_DISP3 = "sqrt(pow(sender_pos_x - true_pos_x, 2) + pow(sender_pos_y - true_pos_y, 2) + pow(sender_pos_z - true_pos_z, 2))"
# a reported speed equal to an EARLIER true speed of the same sender in the same run (frozen value)
_FROZEN_SPD = ("EXISTS (SELECT 1 FROM rg WHERE rg.sender_id = {t}.sender_id AND rg.true_sendTime_ns < {t}.sendTime_ns "
               "AND abs(rg.true_spd - {t}.sender_spd) <= 1e-9)")
# [sudden_stop] replay: the copy IS the frozen message, i.e. an EARLIER true record of the same sender in every
# frozen field (spd = acl = 0 are set). The generator takes sender_alias, sendTime, messageID and the receiver
# fields from the CURRENT message, so the alias is compared with the current record, not the frozen one.
_STOP_SET = ("sender_spd", "sender_acl")
_FROZEN_MSG = ("(SELECT min(rg.messageID) FROM rg WHERE rg.sender_id = {t}.sender_id AND rg.true_sendTime_ns < {t}.sendTime_ns "
               "AND " + _payload_eq("{t}", "rg", skip=_STOP_SET + ("sender_alias",)) + ")")
_REPLAY_ALIAS = "{t}.sender_alias IS NOT DISTINCT FROM {t}.true_alias"
# [dos_attack] copy k of original m: ID = m + 2,000,000 + k, sendTime = t_m + round(5e8 / amount) * (k + 1),
# amount in {2, 3, 4}, k <= amount - 2, every retained field equal to the original's
_DOS_ORIGIN = ("(SELECT min(rg.messageID) FROM rg, (VALUES (2), (3), (4)) am(n), (VALUES (0), (1), (2)) kk(k) "
               "WHERE kk.k <= am.n - 2 AND rg.sender_id = {t}.sender_id AND rg.messageID = {t}.messageID - 2000000 - kk.k "
               "AND {t}.sendTime_ns = rg.true_sendTime_ns + CAST(round(500000000.0 / am.n) AS BIGINT) * (kk.k + 1) "
               "AND " + _payload_eq("{t}", "rg") + ")")
_VARIANT_COLS = ["attacker"] + SENDER_FIELDS          # the complete payload of a copy
# signature of the frozen state: every field the generator freezes. sudden_stop_speed freezes the speed only;
# sudden_stop freezes the whole sender payload of the trigger message (spd = acl = 0 are checked separately),
# except sender_alias, which it takes from the current message.
_FROZEN_STATE_ATTACKS = {"suddenConstantSpeed": ["sender_spd"],
                         "suddenStop": [c for c in PAYLOAD_GT if c not in _STOP_SET + ("sender_alias",)]}


def _history_check(con, tag, have_gt):
    """Receiver-file history check for zeroSpeedReport / reversedHeading (tables r, gs).
    Creates khist (per message: any copy contradicting its determined label; any copy undetermined) and returns
    file-wide counts over every transformed copy of a moving sender, published or quarantined."""
    con.execute("DROP TABLE IF EXISTS khist")
    if tag not in HISTORY_ATTACKS or not have_gt:
        con.execute("CREATE TABLE khist (sender_id VARCHAR, messageID BIGINT, contradiction BOOLEAN, undetermined BOOLEAN)")
        return {"checked": False}
    tr = ("s.sender_spd = 0" if tag == "zeroSpeedReport" else
          "abs(fmod(fmod(s.sender_hed - g.true_hed, 360) + 360, 360) - 180) <= 1e-6")
    con.execute(f"""CREATE TEMP TABLE hist AS
        WITH s AS (SELECT rx_id, sender_id, messageID, rcvTime_ns, attacker, sender_spd, sender_hed,
                          lag(messageID) OVER (PARTITION BY rx_id, sender_id ORDER BY rcvTime_ns, messageID) AS prev_mid
                   FROM r)
        SELECT s.sender_id, s.messageID, s.rx_id, s.attacker, g.true_spd, ({tr}) AS transformed,
               CASE WHEN g.true_spd <= 1 THEN 0
                    WHEN s.prev_mid IS NULL OR p.sender_id IS NULL THEN NULL
                    WHEN sqrt(pow(g.true_pos_x - p.true_pos_x, 2) + pow(g.true_pos_y - p.true_pos_y, 2)
                              + pow(g.true_pos_z - p.true_pos_z, 2)) > 1.0 THEN 1 ELSE 0 END AS pred
        FROM s JOIN gs g USING (sender_id, messageID)
        LEFT JOIN gs p ON p.sender_id = s.sender_id AND p.messageID = s.prev_mid""")
    con.execute("CREATE TABLE khist AS SELECT sender_id, messageID, "
                "bool_or(pred IS NOT NULL AND attacker <> pred) AS contradiction, bool_or(pred IS NULL) AS undetermined "
                "FROM hist WHERE transformed GROUP BY 1, 2")
    # the contradiction count covers exactly the copies khist covers: every transformed copy, moving or not
    # (a stationary sender's transformed copy is determined label 0). Until 2.7 it counted moving copies only,
    # so a published label-1 copy of a stationary sender was not counted and did not block readiness.
    r = con.execute("SELECT count(*) FILTER (WHERE true_spd > 1), "
                    "count(*) FILTER (WHERE true_spd > 1 AND pred IS NULL), "
                    "count(*) FILTER (WHERE true_spd > 1 AND pred IS NOT NULL AND attacker = pred), "
                    "count(*) FILTER (WHERE pred IS NOT NULL AND attacker <> pred), "
                    "count(*) FILTER (WHERE true_spd > 1 AND pred IS NOT NULL AND attacker <> pred), "
                    "count(*) FILTER (WHERE true_spd <= 1), "
                    "count(*) FILTER (WHERE true_spd <= 1 AND attacker <> 0) "
                    "FROM hist WHERE transformed").fetchone()
    con.execute("DROP TABLE hist")
    return {"checked": True, "moving_transformed_copies": r[0], "first_in_receiver_file": r[1],
            "label_determined_and_matching": r[2], "contradictions": r[3], "contradictions_moving": r[4],
            "stationary_transformed_copies": r[5], "contradictions_stationary": r[6]}


def _classify_quarantine(con, tag, have_gt, reasons):
    """Copy-level check of every quarantined message (tables r, m0, qkeys, dupkey, gs, rg).
    Creates qv (one row per distinct complete payload, with its class and road-edge check) and
    qx (quarantined messages with their status)."""
    rule = QUARANTINE_RULES.get(tag)
    con.execute("DROP TABLE IF EXISTS qv")
    base = (f"SELECT sender_id, messageID, {', '.join(_VARIANT_COLS)}, count(*) AS copies, "
            f"count(DISTINCT rx_id) AS receivers FROM r SEMI JOIN qkeys USING (sender_id, messageID) GROUP BY ALL")
    if have_gt:
        extra = ", ".join(f"g.{c}" for c in GT_SCHEMA.names if c not in ("sender_id", "messageID"))
        con.execute(f"CREATE TEMP TABLE qv0 AS SELECT v.*, {extra}, (g.sender_id IS NOT NULL) AS in_gt "
                    f"FROM ({base}) v LEFT JOIN gs g USING (sender_id, messageID)")
        order = ["truth", "transformed", "frozen_speed", "stop_trigger", "stop_replay", "generated_copy"]
        # a copy matching both sudden-stop branches (stationary sender, same label) is reported as the trigger
        use = [c for c in order if c == "truth" or (rule and c in rule["variants"])]
        t_mid = _FROZEN_MSG.format(t="qv0") if "stop_replay" in use else "NULL::BIGINT"
        o_mid = _DOS_ORIGIN.format(t="qv0") if "generated_copy" in use else "NULL::BIGINT"
        con.execute(f"CREATE TEMP TABLE qv1 AS SELECT *, {t_mid} AS frozen_from_mid, {o_mid} AS origin_mid FROM qv0")
        P = lambda skip=(): _payload_eq("qv1", "qv1", skip)
        tm = _eq("time", a="qv1.", b="qv1.")
        transformed = "false"
        if tag == "zeroSpeedReport":
            transformed = f"in_gt AND {P(('sender_spd',))} AND {tm} AND sender_spd = 0 AND (attacker = 0 OR true_spd > 1)"
        elif tag == "reversedHeading":
            transformed = f"in_gt AND {P(('sender_hed',))} AND {tm} AND {_ROT180} AND (attacker = 0 OR true_spd > 1)"
        classes = {
            "truth": f"in_gt AND {P()} AND {tm} AND attacker = 0",
            "transformed": transformed,
            "frozen_speed": f"in_gt AND {P(('sender_spd',))} AND {tm} AND NOT {_eq('spd')} "
                            f"AND attacker = CAST(true_spd - sender_spd > 1 AS INTEGER) AND {_FROZEN_SPD.format(t='qv1')}",
            "stop_trigger": f"in_gt AND sender_spd = 0 AND sender_acl = 0 AND {tm} AND {P(('sender_spd', 'sender_acl'))} "
                            f"AND attacker = CAST(true_spd > 1 AND true_acl >= 0 AS INTEGER)",
            # a replay may coincide with the current position and heading (stationary sender)
            "stop_replay": f"in_gt AND sender_spd = 0 AND sender_acl = 0 AND {tm} AND frozen_from_mid IS NOT NULL "
                           f"AND {_REPLAY_ALIAS.format(t='qv1')} "
                           f"AND attacker = CAST(true_spd > 1 OR {_DISP3} >= 20 AS INTEGER)",
            "generated_copy": "NOT in_gt AND messageID >= 2000000 AND attacker = 1 AND copies = receivers "
                              "AND origin_mid IS NOT NULL",
        }
        # only the mechanisms of THIS attack are tested, so a copy cannot be credited to another attack's rule
        cls = "CASE " + " ".join(f"WHEN {classes[c]} THEN '{c}'" for c in use) + " ELSE 'other' END"
        con.execute(f"CREATE TEMP TABLE qv2 AS SELECT *, {cls} AS variant_class FROM qv1")
        # sender_dist_to_road_edge is not in ground truth. It is derived from the claimed position, so every record
        # of the sender in this split with the same claimed position must carry the same value; a manipulated copy
        # with no such record outside its own copies has no reference
        same = ("FROM r x WHERE x.sender_id = qv2.sender_id AND abs(x.sender_pos_x - qv2.sender_pos_x) <= 1e-6 "
                "AND abs(x.sender_pos_y - qv2.sender_pos_y) <= 1e-6")
        con.execute(f"CREATE TABLE qv AS SELECT sender_id, messageID, {', '.join(_VARIANT_COLS)}, copies, receivers, "
                    f"variant_class, frozen_from_mid, origin_mid, "
                    f"CASE WHEN variant_class IN ('truth', 'other') THEN 'not_applicable' "
                    f"WHEN variant_class = 'transformed' THEN 'no_reference' "
                    f"WHEN abs(sender_dist_to_road_edge - re_min) > 1e-6 OR abs(sender_dist_to_road_edge - re_max) > 1e-6 "
                    f"THEN 'differs' WHEN n_same <= copies THEN 'no_reference' ELSE 'equal' END AS road_edge_check "
                    f"FROM (SELECT *, (SELECT count(*) {same}) AS n_same, (SELECT min(x.sender_dist_to_road_edge) {same}) "
                    f"AS re_min, (SELECT max(x.sender_dist_to_road_edge) {same}) AS re_max FROM qv2)")
        for t in ("qv0", "qv1", "qv2"):
            con.execute(f"DROP TABLE {t}")
    else:
        con.execute(f"CREATE TABLE qv AS SELECT *, 'no_ground_truth' AS variant_class, NULL::BIGINT AS frozen_from_mid, "
                    f"NULL::BIGINT AS origin_mid, 'not_applicable' AS road_edge_check FROM ({base})")
    all_reasons = [x[4:] for x in reasons] + ["conflicting_duplicate_reception"]
    if rule:
        disallowed = [("bad_" + x if x != "conflicting_duplicate_reception" else x)
                      for x in all_reasons if x not in rule["allowed"]]
        ok_classes = ", ".join(f"'{c}'" for c in sorted(rule["variants"]))
        if rule["status"] == "history":
            # every copy whose label the receiver file determines must carry that label; copies that are the
            # sender's first in their file leave the message compatible
            status = (f"CASE WHEN ({' OR '.join(disallowed)}) OR NOT k.all_ok OR k.re_bad "
                      f"OR coalesce(h.contradiction, false) THEN 'unexplained' "
                      f"WHEN coalesce(h.undetermined, true) THEN 'compatible' ELSE 'verified' END")
        else:
            status = (f"CASE WHEN ({' OR '.join(disallowed)}) OR NOT k.all_ok OR k.re_bad THEN 'unexplained' "
                      + ("WHEN k.re_missing THEN 'compatible' " if rule["status"] == "verified" else "")
                      + f"ELSE '{rule['status']}' END")
    else:
        ok_classes, status = "'-'", "'unexplained'"
    con.execute("DROP TABLE IF EXISTS qx")
    con.execute(f"CREATE TABLE qx AS SELECT q.*, {status} AS exception_status, k.variant_classes FROM "
                f"(SELECT m0.*, coalesce(dk.conflicting_duplicate_reception, false) AS conflicting_duplicate_reception "
                f" FROM m0 SEMI JOIN qkeys USING (sender_id, messageID) LEFT JOIN dupkey dk USING (sender_id, messageID)) q "
                f"JOIN (SELECT sender_id, messageID, bool_and(variant_class IN ({ok_classes})) AS all_ok, "
                f"      bool_or(road_edge_check = 'differs') AS re_bad, bool_or(road_edge_check = 'no_reference') AS re_missing, "
                f"      string_agg(DISTINCT variant_class, ',' ORDER BY variant_class) AS variant_classes "
                f"      FROM qv GROUP BY 1, 2) k USING (sender_id, messageID) "
                f"LEFT JOIN khist h USING (sender_id, messageID)")


def _frozen_state_check(con, tag):
    """One freeze per attacker [misbehavior_config is set once per sender]: the frozen value / message must be
    the same in every published deviating message AND every manipulated quarantined copy of the sender.
    Fills table bad_state; senders in it lose 'verified' everywhere. Returns the number of such senders."""
    con.execute("DROP TABLE IF EXISTS bad_state")
    cols = _FROZEN_STATE_ATTACKS.get(tag)
    if not cols or not con.execute("SELECT count(*) FROM msg WHERE in_ground_truth").fetchone()[0]:
        con.execute("CREATE TABLE bad_state (sender_id VARCHAR)")
        return 0
    sel = ", ".join(cols)
    rng = " OR ".join(f"count(DISTINCT {c}) > 1" if c == "sender_driversProfile" else
                      f"count(*) FILTER (WHERE {c} IS NULL) > 0 OR max({c}) - min({c}) > {'1e-9' if c == 'sender_spd' else '1e-6'}"
                      for c in cols)
    man = "('frozen_speed')" if tag == "suddenConstantSpeed" else "('stop_trigger', 'stop_replay')"
    # published messages that carry this attack's manipulation (any label): speed-only change / stopped copy
    pub = (_payload_eq("m", "g", skip=("sender_spd",)) + " AND abs(m.sender_spd - g.true_spd) > 1e-6"
           if tag == "suddenConstantSpeed" else "m.sender_spd = 0 AND m.sender_acl = 0 AND m.deviates_from_truth")
    con.execute(f"CREATE TABLE bad_state AS SELECT sender_id FROM ("
                f"SELECT m.sender_id, {', '.join('m.' + c for c in cols)} FROM msg m JOIN gs g USING (sender_id, messageID) "
                f"WHERE m.sendTime_ns = g.true_sendTime_ns AND {pub} "
                f"UNION ALL SELECT sender_id, {sel} FROM qv WHERE variant_class IN {man}) GROUP BY 1 HAVING {rng}")
    con.execute("UPDATE qx SET exception_status = 'unexplained' "
                "WHERE exception_status = 'verified' AND sender_id IN (SELECT sender_id FROM bad_state)")
    return con.execute("SELECT count(*) FROM bad_state").fetchone()[0]


def _quarantine_stats(con, tag, lab, tot):
    rule = QUARANTINE_RULES.get(tag)
    cnt = dict(con.execute("SELECT exception_status, count(*) FROM qx GROUP BY 1").fetchall())
    by = lambda st: {k: int(v) for k, v in con.execute(
        f"SELECT {lab}, count(*) FROM qx WHERE exception_status = '{st}' GROUP BY 1").fetchall()}
    return {"mechanism": rule["mechanism"] if rule else None, "verified": int(cnt.get("verified", 0)),
            "compatible": int(cnt.get("compatible", 0)), "unexplained": int(cnt.get("unexplained", 0)),
            "unexplained_by_label": by("unexplained"), "compatible_by_label": by("compatible"),
            "label_conflicts": int(tot.get("conflict", 0)),
            "variant_classes": {k: int(v) for k, v in con.execute(
                "SELECT variant_class, count(*) FROM qv GROUP BY 1 ORDER BY 1").fetchall()},
            "road_edge_checks": {k: int(v) for k, v in con.execute(
                "SELECT road_edge_check, count(*) FROM qv GROUP BY 1 ORDER BY 1").fetchall()}}


def _label0_status(con, tag):
    """Status of every label-0 message that deviates from ground truth (tables msg, gs, rg, bad_state).
    Verified = output pattern + every other retained field equal to ground truth + generator state traced.
    sender_dist_to_road_edge cannot be checked here: it is absent from ground truth and a single-version message
    has no reference copy."""
    pat = LABEL0_RULES.get(tag)
    P = lambda skip=(): _payload_eq("l0", "l0", skip)
    tm = _eq("time")
    ok_state = "sender_id NOT IN (SELECT sender_id FROM bad_state)"
    verified, compatible = "false", "false"
    if pat and tag in ("accelerationMultiplication", "feignedBraking"):
        # one factor per attacker [misbehavior_config[...]["accelerationMult" / "feigned_braking"]]
        verified = f"({pat}) AND {P(('sender_acl',))} AND {tm} AND ks.khi - ks.klo <= 1e-9 * abs(ks.khi)"
    elif pat and tag in ("zeroSpeedReport", "reversedHeading"):
        f = "sender_spd" if tag == "zeroSpeedReport" else "sender_hed"
        base = f"({pat}) AND {P((f,))} AND {tm}"
        # label 0 is determined when true speed <= 1, or when every copy's label is determined by its receiver
        # file (see HISTORY_ATTACKS); a contradiction makes the message unexplained
        ok = "NOT coalesce(h.contradiction, false)"
        verified = f"{base} AND {ok} AND (true_spd <= 1 OR NOT coalesce(h.undetermined, true))"
        compatible = f"{base} AND {ok}"
    elif pat and tag == "suddenConstantSpeed":
        verified = f"({pat}) AND {P(('sender_spd',))} AND {tm} AND {_FROZEN_SPD.format(t='l0')} AND {ok_state}"
    elif pat and tag == "suddenStop":
        # two branches; a replay may coincide with the current position and heading (stationary sender)
        verified = (f"{tm} AND sender_spd = 0 AND sender_acl = 0 AND {ok_state} AND ("
                    f"({P(('sender_spd', 'sender_acl'))} AND NOT (true_spd > 1 AND true_acl >= 0)) OR "
                    f"({_FROZEN_MSG.format(t='l0')} IS NOT NULL AND {_REPLAY_ALIAS.format(t='l0')} "
                    f"AND NOT (true_spd > 1 OR {_DISP3} >= 20)))")
    extra = ", ".join(f"g.{c}" for c in GT_SCHEMA.names
                      if c not in ("sender_id", "messageID", "true_sendTime_ns", "true_pos_x", "true_pos_y",
                                   "true_spd", "true_acl", "true_hed"))
    con.execute("DROP TABLE IF EXISTS l0")
    con.execute(f"CREATE TEMP TABLE l0 AS SELECT msg.*, {extra} FROM msg JOIN gs g USING (sender_id, messageID) "
                f"WHERE msg.attacker = 0 AND msg.deviates_from_truth")
    con.execute("DROP TABLE IF EXISTS ks")
    con.execute("CREATE TEMP TABLE ks AS SELECT sender_id, min(sender_acl / true_acl) AS klo, max(sender_acl / true_acl) AS khi "
                "FROM msg WHERE in_ground_truth AND deviates_from_truth AND true_acl <> 0 GROUP BY 1")
    r = con.execute(f"SELECT count(*), count(*) FILTER (WHERE {verified}), "
                    f"count(*) FILTER (WHERE NOT ({verified}) AND {compatible}) "
                    f"FROM l0 LEFT JOIN ks USING (sender_id) LEFT JOIN khist h USING (sender_id, messageID)").fetchone()
    return {"verified": r[1], "compatible": r[2], "unexplained": r[0] - r[1] - r[2]}


def _audit(con, tag):
    a = {}
    r = con.execute("SELECT count(DISTINCT rx_id), min((rcvTime_ns - sendTime_ns) / 1e6), "
                    "approx_quantile((rcvTime_ns - sendTime_ns) / 1e6, 0.5), approx_quantile((rcvTime_ns - sendTime_ns) / 1e6, 0.99), "
                    "max((rcvTime_ns - sendTime_ns) / 1e6), count(*) FILTER (WHERE rcvTime_ns < sendTime_ns) FROM r").fetchone()
    a.update({"receivers": r[0], "tx_delay_ms": {"min": r[1], "median": r[2], "p99": r[3], "max": r[4],
                                                 "negative_rows": r[5]}})
    r = con.execute("SELECT avg(rx100_n), median(rx100_n), max(rx100_n), count(DISTINCT sender_id), "
                    "min(sendTime_ns) / 1e9, max(sendTime_ns) / 1e9, min(sender_pos_x), max(sender_pos_x), "
                    "min(sender_pos_y), max(sender_pos_y), "
                    "100.0 * avg(CASE WHEN sender_dist_to_road_edge IS NULL THEN 1 ELSE 0 END) FROM msg").fetchone()
    a.update({"copies_per_message": {"mean": r[0], "median": r[1], "max": r[2]}, "senders": r[3],
              "time_s": [r[4], r[5]], "x_range": [r[6], r[7]], "y_range": [r[8], r[9]],
              "dist_to_road_edge_null_pct": r[10]})
    a["rcvTime_varies_pct_of_multi_copy_msgs"] = con.execute(
        "SELECT 100.0 * avg(CASE WHEN rcv_varies THEN 1 ELSE 0 END) FROM m0 "
        "ANTI JOIN qkeys USING (sender_id, messageID) WHERE rx100_n > 1").fetchone()[0]
    # cached attack copies reuse the first receiver's rcvTime in every receiver file: a label leak
    # for any feature that compares reception times across receivers
    a["rcvTime_varies_pct_by_label"] = {str(k): v for k, v in con.execute(
        "SELECT attacker, 100.0 * avg(CASE WHEN rcv_varies THEN 1 ELSE 0 END) FROM m0 "
        "ANTI JOIN qkeys USING (sender_id, messageID) WHERE rx100_n > 1 GROUP BY 1 ORDER BY 1").fetchall()}
    a["attacker_unique_msgs"] = {str(k): v for k, v in con.execute("SELECT attacker, count(*) FROM msg GROUP BY 1 ORDER BY 1").fetchall()}
    # messages whose sender has no earlier message in this split (history-availability shortcut, e.g. Sybil ghosts)
    a["first_message_of_sender_pct_by_label"] = {str(k): v for k, v in con.execute(
        "SELECT attacker, 100.0 * avg(CASE WHEN prev IS NULL THEN 1 ELSE 0 END) FROM (SELECT attacker, "
        "lag(sendTime_ns) OVER (PARTITION BY sender_id ORDER BY sendTime_ns, messageID) AS prev FROM msg) "
        "GROUP BY 1 ORDER BY 1").fetchall()}
    a["beacon_interval_s_median"] = con.execute(
        "SELECT median(gap) FROM (SELECT (sendTime_ns - lag(sendTime_ns) OVER (PARTITION BY sender_id ORDER BY sendTime_ns)) / 1e9 AS gap FROM msg) WHERE gap IS NOT NULL").fetchone()[0]
    cov = {}
    for n_, _ in LEVELS:
        cov[f"rx{n_}"] = con.execute(f"SELECT 100.0 * avg(CASE WHEN rx{n_}_n > 0 THEN 1 ELSE 0 END) FROM msg").fetchone()[0]
    for n_, _ in VEH_LEVELS:
        cov[f"rv{n_}"] = con.execute(f"SELECT 100.0 * avg(CASE WHEN rv{n_}_n > 0 THEN 1 ELSE 0 END) FROM msg").fetchone()[0]
    a["level_coverage_pct_msgs_with_any_receiver"] = cov

    has_gt = con.execute("SELECT count(*) FILTER (WHERE in_ground_truth IS NOT NULL) FROM msg").fetchone()[0]
    if not has_gt:
        a["ground_truth"] = "not available"
        return a
    normal = "attacker = -1" if tag == "base" else "attacker = 0"
    a["ground_truth_match"] = {str(k): {"matched": m, "unmatched": u} for k, m, u in con.execute(
        "SELECT attacker, count(*) FILTER (WHERE in_ground_truth), count(*) FILTER (WHERE NOT in_ground_truth) "
        "FROM msg GROUP BY 1 ORDER BY 1").fetchall()}
    a["true_value_nulls_in_matched"] = con.execute(
        "SELECT count(*) FROM msg WHERE in_ground_truth AND (true_pos_x IS NULL OR true_pos_y IS NULL OR "
        "true_spd IS NULL OR true_acl IS NULL OR true_hed IS NULL OR true_sendTime_ns IS NULL)").fetchone()[0]
    cmp = {"pos_x": "abs(sender_pos_x - true_pos_x) > 1e-6", "pos_y": "abs(sender_pos_y - true_pos_y) > 1e-6",
           "spd": "abs(sender_spd - true_spd) > 1e-6", "acl": "abs(sender_acl - true_acl) > 1e-6",
           "hed": "abs(sender_hed - true_hed) > 1e-6", "sendTime": "sendTime_ns <> true_sendTime_ns"}
    r = con.execute("SELECT count(*), " + ", ".join(f"count(*) FILTER (WHERE {c})" for c in cmp.values()) +
                    ", count(*) FILTER (WHERE deviates_from_truth AND NOT (" + " OR ".join(cmp.values()) + ")), "
                    "count(*) FILTER (WHERE deviates_from_truth) "
                    f"FROM msg WHERE {normal} AND in_ground_truth").fetchone()
    st = _label0_status(con, tag) if tag != "base" else {"verified": 0, "compatible": 0, "unexplained": r[-1]}
    if st["verified"] + st["compatible"] + st["unexplained"] != r[-1]:
        raise RuntimeError(f"{tag}: label-0 status counts do not add up")
    a["normal_vs_truth"] = {"normal_matched": r[0], **{f"differs_{k}": v for k, v in zip(cmp, r[1:-2])},
                            "differs_only_noise_alias_z_or_profile": r[-2], "differs_any": r[-1], **{f"label0_{k}": v for k, v in st.items()},
                            "normal_unmatched": con.execute(f"SELECT count(*) FROM msg WHERE {normal} AND NOT in_ground_truth").fetchone()[0]}
    if tag != "base":
        a["attack_label_unmodified"] = con.execute(
            "SELECT count(*) FROM msg WHERE attacker = 1 AND in_ground_truth AND NOT deviates_from_truth").fetchone()[0]
        mods = {}
        for k, c in [("pos_x", "abs(sender_pos_x - true_pos_x)"), ("pos_y", "abs(sender_pos_y - true_pos_y)"),
                     ("spd", "abs(sender_spd - true_spd)"), ("acl", "abs(sender_acl - true_acl)"),
                     ("hed", "least(abs(sender_hed - true_hed) % 360, 360 - abs(sender_hed - true_hed) % 360)"),
                     ("sendTime_s", "abs(sendTime_ns - true_sendTime_ns) / 1e9")]:
            r = con.execute(f"SELECT 100.0 * avg(CASE WHEN {c} > 1e-6 THEN 1 ELSE 0 END), median({c}) FILTER (WHERE {c} > 1e-6) "
                            f"FROM msg WHERE in_ground_truth AND attacker = 1").fetchone()
            mods[k] = {"pct_changed": r[0], "median_abs_change": r[1]}
        r = con.execute("SELECT median(sqrt(pow(sender_pos_x - true_pos_x, 2) + pow(sender_pos_y - true_pos_y, 2))), "
                        "approx_quantile(sqrt(pow(sender_pos_x - true_pos_x, 2) + pow(sender_pos_y - true_pos_y, 2)), 0.95) "
                        "FROM msg WHERE in_ground_truth AND attacker = 1").fetchone()
        mods["position_displacement_m"] = {"median": r[0], "p95": r[1]}
        a["attack_modifications_vs_truth"] = mods
    return a


def _file_split_checks(con, msg_paths):
    """Overlap between the splits of one processed file.
    Within one simulation run (Train & Validation) a shared message key is always a problem.
    Across runs (with Test) a shared key is a repeated observation only if the content is identical;
    otherwise it is a reused identifier, reported but not treated as leakage."""
    res = {}
    for a, b in [("Train", "Validation"), ("Train", "Test"), ("Validation", "Test")]:
        if a in msg_paths and b in msg_paths:
            A, B = _q(msg_paths[a]), _q(msg_paths[b])
            same = (" AND x.sendTime_ns = y.sendTime_ns AND x.sender_pos_x = y.sender_pos_x "
                    "AND x.sender_pos_y = y.sender_pos_y AND x.attacker = y.attacker")
            r = con.execute(
                f"SELECT (SELECT count(*) FROM read_parquet('{A}') x JOIN read_parquet('{B}') y USING (sender_id, messageID)), "
                f"(SELECT count(*) FROM read_parquet('{A}') x JOIN read_parquet('{B}') y "
                f"ON x.sender_id = y.sender_id AND x.messageID = y.messageID{same}), "
                f"(SELECT count(*) FROM (SELECT DISTINCT sender_id FROM read_parquet('{A}')) JOIN "
                f"(SELECT DISTINCT sender_id FROM read_parquet('{B}')) USING (sender_id))").fetchone()
            res[f"{a}&{b}"] = {"same_run": RUN_OF[a] == RUN_OF[b], "shared_messages": r[0],
                               "shared_identical_content": r[1], "reused_identifiers": r[0] - r[1],
                               "shared_sender_ids": r[2]}
    return res


def process_file(raw, out, scenario, tag, tmp_root, gt_paths, mem_limit, fingerprint):
    t0 = time.time()
    name = f"InTAS_{scenario}" + ("" if tag == "base" else f"_{tag}")
    outer_path = os.path.join(raw, name + ".zip")
    audit = {"scenario": scenario, "file": tag, "version": VERSION, "fingerprint": fingerprint,
             "status": "error", "splits": {}, "outputs": []}
    man_path = os.path.join(out, "audit", "files", f"{scenario}__{tag}.json")
    os.makedirs(os.path.dirname(man_path), exist_ok=True)
    workdir = tempfile.mkdtemp(dir=tmp_root, prefix=f"{scenario}_{tag}_")
    con = None
    try:
        con = duckdb.connect(os.path.join(workdir, "duck.db"))
        con.execute(f"SET memory_limit='{mem_limit}'; SET threads=2; "
                    f"SET temp_directory='{_q(os.path.join(workdir, 'spill'))}'; SET preserve_insertion_order=false")
        unexpected, msg_paths = {}, {}
        with zipfile.ZipFile(outer_path) as outer:
            inner = {}
            for m in outer.namelist():
                parts = m.replace("\\", "/").split("/")
                if m.lower().endswith(".zip") and len(parts) >= 3 and parts[-2] in SPLITS:
                    inner[parts[-2]] = m
            missing = [s for s in SPLITS if s not in inner]
            if missing:
                raise RuntimeError(f"{name}: inner zips missing for splits {missing}")
            for split in SPLITS:
                ns = f"{scenario}|{RUN_OF[split]}"
                inner_path = os.path.join(workdir, f"inner_{split}.zip")
                rx_path = os.path.join(workdir, f"rx_{split}.parquet")
                with outer.open(inner[split]) as src, open(inner_path, "wb") as fh:
                    shutil.copyfileobj(src, fh, 16 << 20)
                writer = pq.ParquetWriter(rx_path, RX_SCHEMA, compression="zstd")
                cols, n_files = _empty(), 0
                with zipfile.ZipFile(inner_path) as iz:
                    for jm in iz.namelist():
                        norm = jm.replace("\\", "/")
                        if not norm.lower().endswith(".json"):
                            continue
                        rx_id = os.path.splitext(os.path.basename(norm))[0]
                        try:
                            recs = _decode(iz.read(jm))
                            for i in range(0, len(recs), FLUSH_ROWS):  # bounded memory for very large logs
                                _parse(recs[i:i + FLUSH_ROWS], rx_id, ns, cols, unexpected)
                                if len(cols["rx_id"]) >= FLUSH_ROWS:
                                    writer.write_table(pa.Table.from_pydict(cols, schema=RX_SCHEMA)); cols = _empty()
                            del recs
                        except Exception as e:  # stop loudly: a parsing problem must be fixed, not skipped
                            raise RuntimeError(f"{name}/{split}/{jm}: {type(e).__name__}: {e}") from e
                        n_files += 1
                if cols["rx_id"]:
                    writer.write_table(pa.Table.from_pydict(cols, schema=RX_SCHEMA))
                writer.close()
                _try_remove(inner_path)
                dsts = {}
                for kind in ("message_level", "receptions", "quarantine"):
                    dsts[kind] = os.path.join(out, kind, scenario, tag, f"{split}.parquet")
                    os.makedirs(os.path.dirname(dsts[kind]), exist_ok=True)
                dsts["quarantine_records"] = os.path.join(out, "quarantine", scenario, tag, f"{split}_records.parquet")
                dsts["quarantine_variants"] = os.path.join(out, "quarantine", scenario, tag, f"{split}_variants.parquet")
                for p_ in dsts.values():
                    _try_remove(p_)  # never leave an output from an older run next to a new one
                s = _build_split(con, rx_path, gt_paths.get(split), scenario, tag, split,
                                 dsts["message_level"], dsts["receptions"], dsts["quarantine"],
                                 dsts["quarantine_records"],
                                 [gt_paths[x] for x in RUN_SPLITS[split] if x in gt_paths], dsts["quarantine_variants"])
                s["receiver_files"] = n_files
                audit["splits"][split] = s
                msg_paths[split] = dsts["message_level"]
                for p_ in dsts.values():
                    if os.path.exists(p_):
                        pf = pq.ParquetFile(p_)
                        audit["outputs"].append({"path": os.path.relpath(p_, out), "rows": pf.metadata.num_rows,
                                                 "columns": pf.schema_arrow.names})
                _try_remove(rx_path)
            audit["file_split_checks"] = _file_split_checks(con, msg_paths)
        audit["unexpected_keys"] = unexpected
        audit["status"] = "completed"
    except Exception as e:
        audit["error"] = f"{type(e).__name__}: {e}"
    finally:
        if con is not None:
            con.close()
        shutil.rmtree(workdir, ignore_errors=True)
    audit["seconds"] = round(time.time() - t0, 1)
    audit["peak_rss_mb"] = _peak_rss_mb()
    json.dump(audit, open(man_path + ".partial", "w"), indent=2, default=float)
    os.replace(man_path + ".partial", man_path)
    return audit


def _file_fingerprint(raw, scenario, tag, gt_fps):
    name = f"InTAS_{scenario}" + ("" if tag == "base" else f"_{tag}") + ".zip"
    p = os.path.join(raw, name)
    return {"version": VERSION, "script": SCRIPT_SHA, "source": _fingerprint(p) if os.path.exists(p) else None,
            "ground_truth": gt_fps, "levels": LEVELS, "veh_levels": VEH_LEVELS}


def _done(out, scenario, tag, fp):
    man = os.path.join(out, "audit", "files", f"{scenario}__{tag}.json")
    if not os.path.exists(man):
        return False
    a = json.load(open(man))
    return (a.get("status") == "completed" and a.get("fingerprint") == json.loads(json.dumps(fp))
            and set(a.get("splits", {})) == set(SPLITS) and _outputs_valid(out, a))


def _outputs_valid(out, a):
    """Outputs must exist, be readable Parquet, and match the recorded schema and row count."""
    if not a.get("outputs"):
        return False
    try:
        for o in a["outputs"]:
            pf = pq.ParquetFile(os.path.join(out, o["path"]))
            if pf.metadata.num_rows != o["rows"] or pf.schema_arrow.names != o["columns"]:
                return False
    except Exception:
        return False
    return True


def _mark_stale(out, scenario, tag, reason):
    man = os.path.join(out, "audit", "files", f"{scenario}__{tag}.json")
    if os.path.exists(man):
        a = json.load(open(man))
        if a.get("status") == "completed":
            a["status"], a["stale_reason"] = "stale", reason
            json.dump(a, open(man + ".partial", "w"), indent=2, default=float)
            os.replace(man + ".partial", man)


def assess_readiness(a, allow_missing_gt, max_q, max_verified=0.05, max_compatible=0.01):
    """Eligibility for experiments, separate from processing status. Returns (ready, issues, notes).
    Exceptions have three statuses: verified (may use the max_verified allowance), compatible (state not
    verifiable: counted against the strict max_q budget) and unexplained (strict budget; none allowed for
    label-0 deviations or label conflicts)."""
    if a.get("status") != "completed":
        return False, [f"processing {a.get('status')}: {a.get('error', '')}"], []
    max_c = max_q if max_compatible is None else max_compatible
    issues, notes = [], []
    fsc = a.get("file_split_checks") or {}
    if not fsc or any("same_run" not in v for v in fsc.values()):
        issues.append("split overlap checks unavailable (re-run with this version)")
    for pair, v in fsc.items():
        if v.get("same_run") and v.get("shared_messages", 0):
            issues.append(f"{pair}: {v['shared_messages']} message keys shared within the same simulation run")
        if not v.get("same_run") and v.get("shared_identical_content", 0):
            issues.append(f"{pair}: {v['shared_identical_content']} identical messages repeated across runs")
    for sp in SPLITS:
        s = a["splits"].get(sp, {})
        n, q = s.get("unique_messages_valid", 0), s.get("quarantined_messages", 0)
        if n == 0:
            issues.append(f"{sp}: no valid messages")
        if a["file"] != "base" and int(s.get("attacker_unique_msgs", {}).get("1", 0)) == 0:
            issues.append(f"{sp}: no attack messages")
        total = n + q
        qe = s.get("quarantine_explanation")
        if qe is None or "verified" not in qe:
            issues.append(f"{sp}: quarantine classification unavailable (re-run with this version)")
            qe = {"verified": 0, "compatible": 0, "unexplained": q, "unexplained_by_label": {}, "mechanism": None}
        qu, qc, qv = qe["unexplained"], qe["compatible"], qe["verified"]
        if total and qu / total > max_q:
            issues.append(f"{sp}: {qu} unexplained quarantined messages ({qu / total:.4%}) above {max_q:.4%}")
        ub = qe.get("unexplained_by_label", {})
        for lab in ("0", "1"):
            d = s.get("quarantine_by_label", {}).get(lab)
            if d and d["total"] and ub.get(lab, 0) / d["total"] > max_q:
                issues.append(f"{sp}: unexplained quarantine for label {lab} is {ub[lab] / d['total']:.4%}")
        if ub.get("conflict", 0):
            issues.append(f"{sp}: {ub['conflict']} label conflicts across receivers not explained by the generator")
        if total and qc / total > max_c:
            issues.append(f"{sp}: {qc} quarantined messages only compatible with the generator ({qc / total:.4%}), "
                          f"above {max_c:.4%}")
        elif qc:
            notes.append(f"{sp}: {qc} messages ({qc / total:.3%}) excluded; COMPATIBLE with the generator, state not "
                         f"verifiable: {qe['mechanism']}")
        if total and qv / total > max_verified:
            issues.append(f"{sp}: {qv} verified generator exclusions ({qv / total:.2%}) above {max_verified:.1%}")
        elif qv:
            notes.append(f"{sp}: {qv} messages ({qv / total:.2%}) excluded; VERIFIED against the documented conditions: {qe['mechanism']}")
        if "ground_truth_match" not in s:
            if not allow_missing_gt:
                issues.append(f"{sp}: ground truth missing")
            continue
        nv = s.get("normal_vs_truth", {})
        if nv.get("normal_unmatched", 0):
            issues.append(f"{sp}: {nv['normal_unmatched']} normal messages not in ground truth")
        if "label0_unexplained" not in nv:
            issues.append(f"{sp}: label-0 classification unavailable (re-run with this version)")
        un = nv.get("label0_unexplained", nv.get("differs_any", 0))
        if un:
            issues.append(f"{sp}: {un} label-0 messages differ from ground truth without a verified generator mechanism")
        lm = max(nv.get("normal_matched", 0), 1)
        lc, lv = nv.get("label0_compatible", 0), nv.get("label0_verified", 0)
        if lc / lm > max_c:
            issues.append(f"{sp}: {lc} label-0 deviations only compatible with the generator ({lc / lm:.4%} of label 0)")
        elif lc:
            notes.append(f"{sp}: {lc} label-0 deviations ({lc / lm:.3%} of label 0) COMPATIBLE with the labeling rule; "
                         f"the label depends on processing order and is not verifiable")
        if lv:
            notes.append(f"{sp}: {lv} label-0 messages ({lv / lm:.2%} of label 0) carry a VERIFIED below-threshold "
                         f"manipulation (kept as label 0)")
        lh = s.get("label_history_check")
        if a["file"] in HISTORY_ATTACKS and not (lh or {}).get("checked"):
            issues.append(f"{sp}: receiver-file history check unavailable (re-run with this version)")
        elif lh and lh.get("contradictions", 0):
            issues.append(f"{sp}: {lh['contradictions']} transformed copies contradict their determined label "
                          f"({lh.get('contradictions_moving', '?')} moving, receiver-file history; "
                          f"{lh.get('contradictions_stationary', '?')} stationary, true speed <= 1 gives label 0)")
        sc_ = s.get("state_consistency")
        if a["file"] in _FROZEN_STATE_ATTACKS and sc_ is None:
            issues.append(f"{sp}: frozen-state check unavailable (re-run with this version)")
        elif sc_ and sc_.get("senders_with_several_frozen_states", 0):
            issues.append(f"{sp}: {sc_['senders_with_several_frozen_states']} senders with more than one frozen state "
                          f"(one freeze per attacker expected); their exceptions are unexplained")
        if s.get("true_value_nulls_in_matched", 0):
            issues.append(f"{sp}: null true values in matched messages")
    return not issues, issues, notes


def inspect(raw, scenarios, files):
    """Sizes only (no parsing): receiver files per split and the largest one, to size memory before a run."""
    rows = []
    for sc in scenarios:
        for tag in files:
            path = os.path.join(raw, f"InTAS_{sc}" + ("" if tag == "base" else f"_{tag}") + ".zip")
            if not os.path.exists(path):
                rows.append({"scenario": sc, "file": tag, "split": "-", "note": "missing"}); continue
            with zipfile.ZipFile(path) as outer:
                for m in outer.namelist():
                    parts = m.replace("\\", "/").split("/")
                    if not (m.lower().endswith(".zip") and len(parts) >= 3 and parts[-2] in SPLITS):
                        continue
                    with outer.open(m) as fh, zipfile.ZipFile(fh) as iz:
                        js = [i for i in iz.infolist() if i.filename.lower().endswith(".json")]
                    rows.append({"scenario": sc, "file": tag, "split": parts[-2], "receiver_files": len(js),
                                 "json_total_MB": round(sum(i.file_size for i in js) / 1e6, 1),
                                 "largest_json_MB": round(max((i.file_size for i in js), default=0) / 1e6, 1)})
        for sp, nm in GT_NAMES.items():
            p = os.path.join(raw, f"InTAS_{sc}_{nm}.json")
            if os.path.exists(p):
                rows.append({"scenario": sc, "file": "ground_truth", "split": sp,
                             "json_total_MB": round(os.path.getsize(p) / 1e6, 1)})
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(df.to_string(index=False))
    big = df["largest_json_MB"].max() if "largest_json_MB" in df else 0
    gtb = df.loc[df["file"] == "ground_truth", "json_total_MB"].max() if (df["file"] == "ground_truth").any() else 0
    print(f"\nLargest receiver JSON: {big} MB; largest ground-truth JSON: {gtb} MB. Decoded JSON in Python typically "
          f"needs several times its file size, so keep --workers 1 until peak_rss_mb from a first run is known.")


COLUMN_ROLES = {
    "id": ["scenario", "file", "split", "sender_id", "messageID", "sender_alias", "sendTime_ns", "rcv_min_ns"],
    "label": ["attacker"],
    "feature_inputs": ["sender_pos_x", "sender_pos_y", "sendTime_ns", "sender_spd", "sender_acl", "sender_hed",
                       "sender_dist_to_road_edge"],
    "never_direct_features": ["sender_pos_x", "sender_pos_y", "sendTime_ns"],
    "receiver_common_schema": ["rcv_n", "rcv_dist_mean", "rcv_dist_min", "rcv_dist_max"],
    "receiver_levels": {lvl: {c: f"{lvl}_{c[4:]}" for c in ["rcv_n", "rcv_dist_mean", "rcv_dist_min", "rcv_dist_max"]}
                        for lvl in [f"rx{n}" for n, _ in LEVELS] + [f"rv{n}" for n, _ in VEH_LEVELS] + ["rx1"]},
    "rule": "A model uses features derived from feature_inputs plus exactly ONE receiver level, renamed to "
            "receiver_common_schema (or none, for the no-receiver ablation). Levels are never mixed. Absolute "
            "positions and times are used only through derived features or for partitioning.",
    "audit_only": ["sender_pos_z", "sender_pos_noise_x", "sender_pos_noise_y", "sender_pos_noise_z",
                   "sender_spd_noise", "sender_acl_noise", "sender_hed_noise", "sender_driversProfile", "rx1_id",
                   "true_sendTime_ns", "true_pos_x", "true_pos_y", "true_spd", "true_acl", "true_hed", "in_ground_truth",
                   "deviates_from_truth"]
                  + [f"{lvl}_delay_ms" for lvl in [f"rx{n}" for n, _ in LEVELS] + [f"rv{n}" for n, _ in VEH_LEVELS] + ["rx1"]],
    "notes": {"sender_*_noise": "simulation-internal noise terms, not part of a real message: never a feature",
              "sender_driversProfile": "simulation metadata: never a feature",
              "true_*": "ground truth: never a feature; used for audits and for RSU reception in stage 2",
              "deviates_from_truth": "label proxy (message differs from the attack-free run): never a feature; used for "
                                     "the label-definition sensitivity analysis",
              "sender_dist_to_road_edge": "provided by the dataset generator from the road map",
              "receptions table": "sender_id, messageID, rx_id, rx_x, rx_y (float64), delay_ns (int64), obs_mask bits "
                                  "(1 rx75, 2 rx50, 4 rx25, 8 rv75, 16 rv50, 32 rv25, 64 rx1)"},
    "generator_artifacts": {
        "*_delay_ms, delay_ns": "excluded from features. The explicit time-delay transformation shifts both "
                                "timestamps equally, while cached copies (randomPositionOffset, randomSpeedOffset, "
                                "dataReplay, trafficCongestionSybil) corrupt receiver-specific timing: they reuse one "
                                "receiver's rcvTime in every receiver file (highway_2: rcvTime varies across receivers "
                                "for 0% of those attack messages vs 99.9% of normal ones).",
        "messageID": "generated messages (dosAttack, trafficCongestionSybil) have IDs >= 2,000,000: never a feature",
        "sender_id, sender_alias": "Sybil ghosts get a new random ID per message (highway_2: 99.9% of Sybil attack "
                                   "messages are their sender's first message vs 2.5% of normal ones). Never a feature; "
                                   "history availability, sequence length, padding masks and missing-previous defaults "
                                   "expose the same shortcut: run a history-availability-only baseline and a sensitivity "
                                   "run without history-derived signals",
        "label threshold": "label 0 can carry a below-threshold manipulation (see readiness notes); official labels are "
                           "primary, deviates_from_truth supports the label-definition sensitivity analysis",
        "receiver-dependent copies": "copies of one message can differ between receivers (suddenStop, suddenConstantSpeed: "
                                     "verified; zeroSpeedReport, reversedHeading: compatible). They are excluded in the "
                                     "primary analysis; *_variants.parquet supports the supplementary reconstruction",
        "first_message_of_sender_pct_by_label, rcvTime_varies_pct_by_label": "per-split audit values quantifying the "
                                                                              "two shortcuts above",
    },
}


def summarize(out, requested, current_fps, gt_failures, allow_missing_gt=False, max_q=0.001, max_verified=0.05,
              max_compatible=0.01):
    """Readiness is judged only for the files requested in this run, against their current fingerprints."""
    d = os.path.join(out, "audit", "files")
    rows, ready_all = [], {}
    for sc, tag in requested:
        key, man = f"{sc}/{tag}", os.path.join(d, f"{sc}__{tag}.json")
        a = json.load(open(man)) if os.path.exists(man) else None
        notes = []
        if sc in gt_failures:
            ok, issues = False, [f"ground truth failed in this run: {gt_failures[sc]}"]
        elif a is None:
            ok, issues = False, ["not processed"]
        elif a.get("fingerprint") != json.loads(json.dumps(current_fps[(sc, tag)])):
            ok, issues = False, ["stale: produced from different sources, settings or script version"]
        elif a.get("status") == "completed" and not _outputs_valid(out, a):
            ok, issues = False, ["outputs missing or changed since processing"]
        else:
            ok, issues, notes = assess_readiness(a, allow_missing_gt, max_q, max_verified, max_compatible)
        ready_all[key] = {"ready": ok, "issues": issues, "notes": notes}
        if a is None:
            rows.append({"scenario": sc, "file": tag, "split": "-", "status": "missing", "ready": False,
                         "error": "; ".join(issues)})
            continue
        if not a.get("splits"):
            rows.append({"scenario": a.get("scenario"), "file": a.get("file"), "split": "-",
                         "status": a.get("status"), "ready": ok, "error": a.get("error", "") or "; ".join(issues)})
        for split, s in a.get("splits", {}).items():
            nv = s.get("normal_vs_truth", {})
            qe = s.get("quarantine_explanation", {})
            rows.append({"scenario": a["scenario"], "file": a["file"], "split": split, "status": a.get("status"),
                         "ready": ok,
                         "raw_rows": s.get("raw_rows"), "exact_dups": s.get("exact_duplicate_rows_removed"),
                         "valid_msgs": s.get("unique_messages_valid"),
                         "quarantined": s.get("quarantined_messages"),
                         "q_verified": qe.get("verified"), "q_compatible": qe.get("compatible"),
                         "q_unexplained": qe.get("unexplained"), "label_conflicts": qe.get("label_conflicts"),
                         "label0_verified": nv.get("label0_verified"), "label0_compatible": nv.get("label0_compatible"),
                         "label0_unexplained": nv.get("label0_unexplained"),
                         "attack_unmodified": s.get("attack_label_unmodified"),
                         "copies_mean": round(s.get("copies_per_message", {}).get("mean") or 0, 2),
                         "copies_max": s.get("copies_per_message", {}).get("max"),
                         "attack_msgs": s.get("attacker_unique_msgs", {}).get("1", 0),
                         "rcv_varies_pct": round(s.get("rcvTime_varies_pct_of_multi_copy_msgs") or 0, 1),
                         "gt_unmatched": sum(v["unmatched"] for v in s.get("ground_truth_match", {}).values()) if "ground_truth_match" in s else None,
                         "normal_differs_gt": nv.get("differs_any"), "normal_unmatched": nv.get("normal_unmatched"),
                         "unexpected_keys": ";".join(a.get("unexpected_keys", {})),
                         "seconds": a.get("seconds"), "peak_rss_mb": a.get("peak_rss_mb"),
                         "error": a.get("error", "")})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(out, "audit"), exist_ok=True)
    df.to_csv(os.path.join(out, "audit", "summary.csv"), index=False)
    others = sorted(fn[:-5].replace("__", "/") for fn in (os.listdir(d) if os.path.isdir(d) else [])
                    if fn.endswith(".json") and tuple(fn[:-5].split("__", 1)) not in set(requested))
    json.dump({"version": VERSION, "allow_missing_ground_truth": allow_missing_gt, "max_quarantine_rate": max_q,
               "max_verified_exclusion_rate": max_verified,
               "max_compatible_rate": max_q if max_compatible is None else max_compatible,
               "files": ready_all, "not_evaluated_in_this_run": others},
              open(os.path.join(out, "audit", "readiness.json"), "w"), indent=2)
    return df, ready_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder with the Zenodo zips and ground-truth JSONs")
    ap.add_argument("--out", required=True, help="output folder (keep it outside OneDrive)")
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--files", nargs="+", default=ATTACKS, help="attack names; add 'base' for the attack-free run")
    ap.add_argument("--workers", type=int, default=1, help="files processed in parallel (start with 1, see peak_rss_mb)")
    ap.add_argument("--mem", default="3GB", help="DuckDB memory limit per worker, e.g. 2GB or 1500MB")
    ap.add_argument("--tmp", default=None, help="temp folder (default: <out>/tmp)")
    ap.add_argument("--resume", "--skip-existing", dest="resume", action="store_true",
                    help="skip files already completed with the same sources, settings and script version")
    ap.add_argument("--inspect", action="store_true", help="only report archive and JSON sizes, then exit")
    ap.add_argument("--max-quarantine-rate", type=float, default=0.001,
                    help="readiness threshold for UNEXPLAINED quarantine, per split and per label (default 0.1%%)")
    ap.add_argument("--max-compatible-rate", type=float, default=0.01,
                    help="readiness threshold for COMPATIBLE exceptions per split (default 1%%; recorded in "
                         "readiness.json). Compatible = transformation and every determined label verified; only "
                         "labels that depend on the generator's file order remain open. Such messages stay excluded.")
    ap.add_argument("--max-verified-rate", type=float, default=0.05,
                    help="readiness allowance for exclusions VERIFIED as generator artifacts, per split "
                         "(default 5%%); compatible and unexplained exceptions use --max-quarantine-rate")
    ap.add_argument("--allow-missing-ground-truth", action="store_true",
                    help="documented exception: files without ground truth may still be marked ready")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    if not re.fullmatch(r"\d+(\.\d+)?\s*(GB|MB|GiB|MiB)", args.mem):
        ap.error("--mem must look like 3GB or 1500MB")
    if not os.path.isdir(args.raw):
        ap.error(f"--raw folder not found: {args.raw}")
    if not 0 <= args.max_quarantine_rate <= 1:
        ap.error("--max-quarantine-rate must be between 0 and 1")
    if args.max_compatible_rate is not None and not 0 <= args.max_compatible_rate <= 1:
        ap.error("--max-compatible-rate must be between 0 and 1")
    if not 0 <= args.max_verified_rate <= 1:
        ap.error("--max-verified-rate must be between 0 and 1")
    if args.inspect:
        inspect(args.raw, args.scenarios, args.files)
        return

    tmp_root = args.tmp or os.path.join(args.out, "tmp")
    os.makedirs(tmp_root, exist_ok=True)
    json.dump(COLUMN_ROLES, open(os.path.join(args.out, "columns.json"), "w"), indent=2)
    print(f"local_reduce {VERSION} | JSON parser: {'orjson' if _loads is not json.loads else 'json'} | workers {args.workers}")

    gt, gt_fps, gt_failures = {}, {}, {}
    for sc in args.scenarios:
        gt_fps[sc] = {sp: _fingerprint(os.path.join(args.raw, f"InTAS_{sc}_{nm}.json"))
                      for sp, nm in GT_NAMES.items() if os.path.exists(os.path.join(args.raw, f"InTAS_{sc}_{nm}.json"))}
        print(f"[ground truth] {sc}")
        try:
            paths, checks = convert_ground_truth(args.raw, args.out, sc)
        except Exception as e:
            print(f"  [FAIL] ground truth {sc}: {e}"); gt_failures[sc] = str(e); continue
        gt[sc] = paths
        if paths:
            split_audit(args.out, sc, paths, checks)

    requested = [(sc, tag) for sc in args.scenarios for tag in args.files]
    current_fps = {(sc, tag): _file_fingerprint(args.raw, sc, tag, gt_fps.get(sc, {})) for sc, tag in requested}
    tasks = []
    for sc, tag in requested:
        if sc in gt_failures:
            _mark_stale(args.out, sc, tag, f"ground truth failed: {gt_failures[sc]}")
            continue
        fp = current_fps[(sc, tag)]
        if args.resume and _done(args.out, sc, tag, fp):
            continue
        tasks.append((sc, tag, fp))
    print(f"{len(tasks)} files to process, {args.workers} at a time")
    failures, t0 = [], time.time()
    try:
        ex = ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1)  # fresh process per file
    except TypeError:  # Python < 3.11
        ex = ProcessPoolExecutor(max_workers=args.workers)
    with ex:
        futs = {ex.submit(process_file, args.raw, args.out, sc, tag, tmp_root, gt.get(sc, {}), args.mem, fp): (sc, tag)
                for sc, tag, fp in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            sc, tag = futs[f]
            try:
                a = f.result()
            except Exception as e:
                a = {"status": "error", "error": str(e), "splits": {}}
            if a["status"] == "error":
                failures.append((sc, tag)); print(f"  [FAIL] {sc}/{tag}: {a.get('error')}")
            else:
                m = sum(s.get("unique_messages_valid", 0) for s in a["splits"].values())
                q = sum(s.get("quarantined_messages", 0) for s in a["splits"].values())
                ok, issues, notes = assess_readiness(a, args.allow_missing_ground_truth, args.max_quarantine_rate,
                                                     args.max_verified_rate, args.max_compatible_rate)
                state = ("READY" + (f" ({len(notes)} documented exceptions)" if notes else "")) if ok \
                    else "NOT READY: " + "; ".join(issues)
                print(f"  [{i}/{len(tasks)}] {sc}/{tag}: {m:,} valid, {q:,} quarantined, {state}, {a['seconds']}s, "
                      f"peak {a.get('peak_rss_mb')} MB (elapsed {(time.time() - t0) / 60:.1f} min)")
    df, ready = summarize(args.out, requested, current_fps, gt_failures,
                          args.allow_missing_ground_truth, args.max_quarantine_rate, args.max_verified_rate,
                          args.max_compatible_rate)
    if len(df):
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(df.drop(columns=[c for c in ("unexpected_keys", "error") if c in df.columns]).to_string(index=False))
    else:
        print("No files processed.")
    print("\nOutput sizes:")
    for sub in ("message_level", "receptions", "quarantine", "ground_truth", "audit"):
        root = os.path.join(args.out, sub)
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(root) for f in fs) if os.path.isdir(root) else 0
        print(f"  {sub:14s} {size / 1e9:6.2f} GB")
    not_ready = [k for k, v in ready.items() if not v["ready"]]
    print(f"\nReady for experiments: {len(ready) - len(not_ready)} of {len(ready)} files (details: audit/readiness.json)")
    if failures or gt_failures:
        print(f"{len(failures)} file failures, {len(gt_failures)} ground-truth failures - fix, then rerun with --resume")
        sys.exit(1)


if __name__ == "__main__":
    main()
