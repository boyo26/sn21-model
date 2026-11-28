"""SN21 miner model v2 entrypoint: episodes (NDJSON) on stdin -> predictions (NDJSON) on stdout.

Blend of a plain and a scale-weighted quantile model, gated by the predicted size of the change, plus a goal-aware
efficiency median and a direction classifier (settings in artifacts/meta.json, tuned offline on a holdout set).
No network, deterministic, streams in small batches. Any episode that fails feature building gets a safe fallback
prediction (never an abstention, which costs a full-weight zero).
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
from features_x import extra_features  # noqa: E402

ART = os.environ.get("SN21_ART", os.path.join(HERE, "artifacts"))
META = json.load(open(os.path.join(ART, "meta.json")))
FEAT = META["features"]
HIDX = FEAT.index("horizon")
POST = META["post"]
MED = float(META["med"])
METRICS = ("cost_delta_pct", "conversions_delta_pct", "efficiency_delta_pct")
QS = (10, 50, 90)


def _load(path):
    return lgb.Booster(model_file=os.path.join(ART, path))


PLAIN = {(m, q): _load(f"plain/{m}_q{q}.txt") for m in METRICS for q in QS}
NORM = [{(m, q): _load(f"norm_{v}/{m}_q{q}.txt") for m in METRICS for q in QS} for v in META["variants"]]
GOAL = _load("goal600.txt")
SIGN = _load("sign.txt")
SIGN_V = [_load(f"norm_{v}/sign.txt") for v in META["variants"]] if POST.get("sgn") == "N" else []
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


def predict_matrix(X):
    """Rows of features -> {metric: (p10, p50, p90) arrays}. Same maths as tune_post3.build()."""
    P = {k: b.predict(X, num_threads=1) for k, b in PLAIN.items()}
    N = {k: np.mean([nv[k].predict(X, num_threads=1) for nv in NORM], axis=0) for k in PLAIN}
    sh = np.mean([np.mean([np.abs(P[(m, q)]) for q in QS], axis=0) for m in METRICS], axis=0)
    if POST.get("gs", "absq") == "absq":
        sig = np.log(np.maximum(sh, 1e-3))
    else:
        wd = np.mean([P[(m, 90)] - P[(m, 10)] for m in METRICS], axis=0)
        sig = np.log(np.maximum(wd, 1e-3)) - np.log(2.56)
    rel = np.maximum(sh, 1e-3) / MED
    out = {}
    for m in METRICS:
        c = POST["c"] + POST.get("dc_" + m, 0.0)
        if POST["t"] > 0:
            alpha = 1.0 / (1.0 + np.exp((sig - c) / POST["t"]))
        else:
            alpha = np.full(len(sig), min(1.0, max(0.0, c)))
        q10, q50, q90 = (alpha * N[(m, q)] + (1 - alpha) * P[(m, q)] for q in QS)
        if m == METRICS[2]:
            goal = P[(m, 50)] + GOAL.predict(X, num_threads=1)
            p50 = (1 - POST["a"]) * q50 + POST["a"] * goal
            if POST["fix"]:
                pr = (np.mean([b.predict(X, num_threads=1) for b in SIGN_V], axis=0) if SIGN_V
                      else SIGN.predict(X, num_threads=1))
                sgn = np.where(pr[:, 2] >= pr[:, 0], 1.0, -1.0)
                flat_best = 0.5 * pr[:, 1] > np.maximum(pr[:, 0], pr[:, 2])
                p50 = np.where((np.abs(p50) < 0.005) & ~flat_best, sgn * 0.006, p50)
        else:
            p50 = POST["s_" + m] * q50
        k = POST["k_" + m] * rel ** POST.get("g_" + m, 0.0)
        lo = p50 - k * np.maximum(q50 - q10, 0)
        hi = p50 + k * np.maximum(q90 - q50, 0)
        arr = np.clip(np.sort(np.vstack([lo, p50, hi]), axis=0), -1.0, 4.0)
        out[m] = arr
    return out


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
    got = {}
    if rows:
        try:
            pm = predict_matrix(np.array(rows, dtype=np.float64))
            for j, (i, h) in enumerate(owners):
                got[(i, h)] = {m: [float(pm[m][0][j]), float(pm[m][1][j]), float(pm[m][2][j])] for m in METRICS}
        except Exception:  # noqa: BLE001
            got = {}
    for i, (ep, hs, feats) in enumerate(batch):
        hz = {}
        for h in hs:
            trios = got.get((i, h))
            if trios is None or not all(all(x == x for x in t) for t in trios.values()):
                trios = {m: list(FALLBACK[m]) for m in METRICS}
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
            try:
                feats.update(extra_features(ep))
            except Exception:  # noqa: BLE001
                pass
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
