"""SN21 miner model entrypoint: episodes (NDJSON) on stdin -> predictions (NDJSON) on stdout.

No network, deterministic, streams in small batches. Any episode that fails feature
building gets a safe fallback prediction (never an abstention, which costs a full-weight zero).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json  # noqa: E402
import sys  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import episode_features  # noqa: E402

ART = os.path.join(HERE, "artifacts")
META = json.load(open(os.path.join(ART, "meta.json")))
FEAT = META["features"]
HIDX = FEAT.index("horizon")
METRICS = ("cost_delta_pct", "conversions_delta_pct", "efficiency_delta_pct")
QS = (10, 50, 90)
BOOST = {(m, q): lgb.Booster(model_file=os.path.join(ART, f"{m}_q{q}.txt")) for m in METRICS for q in QS}
BASE_H = (7, 14, 28)
BATCH = 256
# fallback = reference-style persistence with corpus spreads
FALLBACK = {"cost_delta_pct": (-0.28, 0.0, 0.28), "conversions_delta_pct": (-0.36, 0.0, 0.36),
            "efficiency_delta_pct": (-0.31, 0.0, 0.31)}


def horizons_of(ep):
    p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
    hs = ((p.get("episode_metadata") or {}).get("outcome_horizons_days")) or []
    out = list(BASE_H)
    for h in hs:
        try:
            h = int(h)
        except (TypeError, ValueError):
            continue
        if h not in out:
            out.append(h)
    return out


def block(trios):
    b = {m: {"p10": round(t[0], 6), "p50": round(t[1], 6), "p90": round(t[2], 6)} for m, t in trios.items()}
    b["goal_miss_probability"] = 0.5
    b["instability_risk"] = 0.3
    return b


def flush(batch, out):
    rows, owners = [], []
    for i, (ep, hs, feats) in enumerate(batch):
        if feats is None:
            continue
        base = [float(feats.get(f, float("nan"))) for f in FEAT]
        for h in hs:
            r = list(base)
            r[HIDX] = float(min(h, 28))
            rows.append(r)
            owners.append((i, h))
    preds = {}
    if rows:
        X = np.array(rows, dtype=np.float64)
        for key, bst in BOOST.items():
            preds[key] = bst.predict(X, num_threads=1)
    got = {}
    for j, (i, h) in enumerate(owners):
        trios = {}
        for m in METRICS:
            v = sorted(float(preds[(m, q)][j]) for q in QS)
            v = [min(max(x, -1.0), 4.0) for x in v]
            trios[m] = v
        got[(i, h)] = trios
    for i, (ep, hs, feats) in enumerate(batch):
        hz = {}
        for h in hs:
            trios = got.get((i, h)) or {m: list(FALLBACK[m]) for m in METRICS}
            hz[str(h)] = block(trios)
        out.write(json.dumps({"episode_id": ep.get("episode_id"), "horizons": hz}) + "\n")
    out.flush()


def main():
    out = sys.stdout
    batch = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            ep = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ep, dict) or ep.get("episode_id") is None:
            continue
        try:
            hs = horizons_of(ep)
        except Exception:  # noqa: BLE001
            hs = list(BASE_H)
        try:
            feats = episode_features(ep)
        except Exception:  # noqa: BLE001
            feats = None
        batch.append(({"episode_id": ep.get("episode_id")}, hs, feats))
        if len(batch) >= BATCH:
            flush(batch, out)
            batch = []
    if batch:
        flush(batch, out)


if __name__ == "__main__":
    main()
