"""SN21 miner model v6 entrypoint: episodes (NDJSON) on stdin -> predictions (NDJSON) on stdout.

Quantile trees (plain and scale-weighted), neural nets trained on the entry score itself (nnp.py, artifacts/nets) and a
small net that combines them under the same score. If the nets cannot run, the trees alone answer (hand-set blend,
artifacts/meta.json).
Two complete model sets answer and their average is sent (share of the second one: artifacts_f/share, else one half): artifacts/ reads a combined change as one block, artifacts_f/ reads
every action inside it (features_f.py). If the second set cannot run, the first one answers alone.
With a file artifacts_f/answers_alone the second set answers by itself and the first one is only the safety net.
artifacts_f/month holds one more tree family that also knows where the change lies in the calendar month (month.py).
Small campaigns (fewer than 3 conversions expected): a count bet on the conversions forecast where it pays
(artifacts/countbet), else no conversions forecast; campaign pauses always get one (measured on the whole account).
No network, deterministic, streams in small batches. Any episode that fails feature building gets a safe fallback
prediction (never an abstention, which costs a full-weight zero).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json  # noqa: E402
import sys  # noqa: E402
from datetime import date  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import episode_features  # noqa: E402
from features_f import features_f, key_of  # noqa: E402
from features_x import extra_features  # noqa: E402
from month import month_inputs  # noqa: E402
from nnp import Nets  # noqa: E402
from season import calendar, put_back  # noqa: E402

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


try:
    NETS = Nets(os.path.join(ART, "nets"))
except Exception:  # noqa: BLE001
    NETS = None  # trees alone


class Month:
    """Trees with eight more inputs: the place of the change in the calendar month (month.py)."""

    def __init__(self, d):
        meta = json.load(open(os.path.join(d, "meta.json")))
        self.feat, self.curve = meta["features"], meta["curve"]
        self.trees = {(m, q): lgb.Booster(model_file=os.path.join(d, f"{m}_q{q}.txt")) for m in METRICS for q in QS}

    def answers(self, fe, S, we):
        """n x 3 horizons x 3 metrics x 3; blank where the inputs of an episode are missing"""
        out = np.full((len(fe), 3, 3, 3), np.nan)
        sel = [k for k, f in enumerate(fe) if f is not None and we[k] is not None]
        if sel:
            X = np.full((len(sel) * 3, len(self.feat)), np.nan)  # horizon, the inputs of the second set, eight month inputs
            X[:, 0] = np.tile(np.array(BASE_H, dtype=np.float64), len(sel))
            X[:, 1:-8] = np.repeat(np.array([[_num(fe[k].get(c)) for c in self.feat[1:-8]] for k in sel], dtype=np.float64), 3, 0)
            X[:, -8:] = np.concatenate([month_inputs(S[k][:, 0], we[k], self.curve) for k in sel])
            X = X.astype(np.float32)
            P = np.stack([np.stack([self.trees[(m, q)].predict(X, num_threads=1) for q in QS], 1) for m in METRICS], 1)
            out[sel] = np.sort(P.reshape(len(sel), 3, 3, 3), -1)
        return out


class View:
    """A second complete model set (trees, nets, combining net) in the layout of artifacts/."""

    def __init__(self, d):
        meta = json.load(open(os.path.join(d, "meta.json")))

        def ld(path):
            return lgb.Booster(model_file=os.path.join(d, path))

        self.feat = meta["features"]
        self.h = self.feat.index("horizon")
        self.plain = {(m, q): ld(f"plain/{m}_q{q}.txt") for m in METRICS for q in QS}
        self.norm = [{(m, q): ld(f"norm_{v}/{m}_q{q}.txt") for m in METRICS for q in QS} for v in meta["variants"]]
        self.goal, self.sign = ld("goal600.txt"), ld("sign.txt")
        self.nets = Nets(os.path.join(d, "nets"))
        f = os.path.join(d, "share")
        self.share = 1.0 if os.path.exists(os.path.join(d, "answers_alone")) else float(open(f).read()) if os.path.exists(f) else 0.5
        if not 0.0 <= self.share <= 1.0:
            raise ValueError("share")
        self.month = Month(os.path.join(d, "month")) if os.path.isdir(os.path.join(d, "month")) else None

    def trees(self, X):
        P = {k: b.predict(X, num_threads=1) for k, b in self.plain.items()}
        NV = {k: np.stack([nv[k].predict(X, num_threads=1) for nv in self.norm]) for k in self.plain}
        return P, NV, self.goal.predict(X, num_threads=1), self.sign.predict(X, num_threads=1)


try:
    VIEW = View(os.environ.get("SN21_ART_F", os.path.join(HERE, "artifacts_f"))) if NETS is not None else None
except Exception:  # noqa: BLE001
    VIEW = None  # first model set alone
PZ = META.get("pause") or {}
CAL = META.get("calendar") or {}

SMALL_E_MAX = 3.0  # rule 4: fewer than 3 conversions expected -> no conversion result, count score instead


def small_rate(ep):
    """Expected conversions per day after the change, as the operator computes it for rule 4: the changed campaign's
    conversions over the last 28 pre-window days, averaged over the days with impressions (E = rate x horizon).
    Reproduces the null conversion labels of v7+v8 exactly (33,804 of 33,804). None when it cannot be computed."""
    try:
        p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
        camps = (p.get("pre_window") or {}).get("campaigns") or {}
        if not isinstance(camps, dict) or len(camps) != 1:
            return None
        c = next(iter(camps.values()))
        conv = list(c.get("conversions") or [])[-28:]
        imp = list(c.get("impressions") or [])[-28:]
        if not conv or len(conv) != len(imp):
            return None
        n = sum(1 for x in imp if float(x or 0) > 0)
        return sum(float(x or 0) for x in conv) / n if n else 0.0
    except Exception:  # noqa: BLE001
        return None


# ---- budget bundles: a COMPOSITE bundle that carries a budget amount is read as a plain budget change ---------------
# features.py blanks every per-action field on COMPOSITE rows, which drops the budget amount (the main cost signal).
def _bud_bucket(x):
    if x >= 0.30:
        return "up_large"
    if x >= 0.05:
        return "up"
    if x > -0.05:
        return "flat"
    if x > -0.30:
        return "down"
    return "down_large"


def rekey_budget(ep):
    try:
        p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
        tk = ep.get("transition_key") or (((p.get("action_bundle") or {}).get("bundle_summary") or {}).get("transition_key")) or ""
        if not str(tk).startswith("COMPOSITE:"):
            return ep
        bp = bn = 0.0
        for a in (p.get("action_bundle") or {}).get("actions") or []:
            m = a.get("magnitude") or {}
            if a.get("type") == "BUDGET_CHANGE" and m.get("previous_amount_micros") and m.get("new_amount_micros"):
                bp += float(m["previous_amount_micros"])
                bn += float(m["new_amount_micros"])
        if not (bp > 0 and bn > 0):
            return ep
        ep2 = dict(ep)
        ep2["transition_key"] = "BUDGET:" + _bud_bucket(bn / bp - 1)
        return ep2
    except Exception:  # noqa: BLE001
        return ep


def is_pause(ep):
    """CAMPAIGN_PAUSE is measured on the whole account from BD-2026-11-06 (SN21_SCORING.md, "Campaign pauses"), so the
    changed campaign's own expected count does not say whether conversions are measured: always send the forecast."""
    try:
        tk = ep.get("transition_key")
        if not tk:
            p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
            tk = (((p.get("action_bundle") or {}).get("bundle_summary") or {}).get("transition_key"))
        return str(tk or "").startswith("CAMPAIGN_PAUSE")
    except Exception:  # noqa: BLE001
        return False


# ---- small-campaign count bets ("Small campaigns: conversions as a count") -----------------------------------------
# On a small result (0 < E < 3) the entry is S/2 + C/2 when a conversions forecast is sent and S when it is left out.
# C = D(y,E) / (D(y,mu) + D(y,E)), mu = E (1 + p50), D = Poisson deviance; in r = y/E units E cancels.
# countbet/: P(y = 0) and quantiles of log r (y > 0), learned from the pre-window days of the training episodes.
# Send the p50 with the best expected C only when that beats the expected S by a margin; else leave it out.
CB_DIR = os.path.join(ART, "countbet")
try:
    CB_META = json.load(open(os.path.join(CB_DIR, "meta.json")))
    CB_P0 = lgb.Booster(model_file=os.path.join(CB_DIR, "p0.txt"))
    CB_LR = [lgb.Booster(model_file=os.path.join(CB_DIR, f"lr_q{int(round(q * 100)):02d}.txt")) for q in CB_META["qs"]]
    CB_GRID = np.array(CB_META["grid"], dtype=np.float64)
    CB_SHAT = {int(k): float(v) for k, v in CB_META["s_hat"].items()}
    CB_MARGIN = {int(k): float(v) for k, v in CB_META["margin"].items()}
    # no bet near the rule-4 line: conversions credited late can lift the scorer's E to 3 or more (then the
    # conversions result IS measured and a count bet would be scored as a forecast)
    CB_EMAX = float(CB_META.get("e_max_bet", 3.0))
except Exception:  # noqa: BLE001
    CB_META = None  # no count models: leave the conversions forecast out on every small result
# bar.txt: expected cost score of OUR answer on this very row (a count bet takes half of the entry, so it has to beat
# that number, not an average); bar.json: its inputs and the correction of the expected count score per time span.
try:
    CB_BAR = json.load(open(os.path.join(CB_DIR, "bar.json")))
    CB_BAR_M = lgb.Booster(model_file=os.path.join(CB_DIR, "bar.txt"))
    assert CB_BAR_M.num_feature() == 13 + len(CB_BAR["cols"])
except Exception:  # noqa: BLE001
    CB_BAR = None  # one fixed bar per time span (countbet/meta.json)


def small_feats(ep):
    """Count-bet features from the changed campaign's pre-window days (the same maths as training, at the change)."""
    try:
        p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
        camps = (p.get("pre_window") or {}).get("campaigns") or {}
        if not isinstance(camps, dict) or len(camps) != 1:
            return None
        c = next(iter(camps.values()))
        conv = np.array([float(x or 0) for x in (c.get("conversions") or [])])
        imp = np.array([float(x or 0) for x in (c.get("impressions") or [])])
        clicks = np.array([float(x or 0) for x in (c.get("clicks") or [])])
        cost = np.array([float(x or 0) for x in (c.get("cost_micros") or [])])
        t = len(conv)
        if t < 28 or len(imp) != t or len(clicks) != t or len(cost) != t:
            return None
        c28, i28 = conv[t - 28:t], imp[t - 28:t]
        n28 = int(np.sum(i28 > 0))
        if n28 == 0:
            return None
        k28 = float(np.sum(c28))
        c7, i7 = conv[t - 7:t], imp[t - 7:t]
        c14 = conv[t - 14:t]
        nz = np.where(conv[:t] > 0)[0]
        cl28, co28 = float(np.sum(clicks[t - 28:t])), float(np.sum(cost[t - 28:t])) / 1e6
        return dict(
            rate=k28 / n28, k28=k28, n28=n28, act_frac=n28 / 28.0,
            k7=float(np.sum(c7)), n7=int(np.sum(i7 > 0)), k14=float(np.sum(c14)),
            cd28=int(np.sum(c28 > 0)), cd7=int(np.sum(c7 > 0)), cd14=int(np.sum(c14 > 0)),
            dsl=float(t - 1 - nz[-1]) if len(nz) else float(t + 30),
            frac_conv=float(np.any((c28 > 0) & (np.abs(c28 - np.round(c28)) > 1e-6))),
            max_day=float(np.max(c28)),
            clicks28=cl28, cost28=co28, cvr28=k28 / cl28 if cl28 > 0 else np.nan,
            clicks_trend=float(np.sum(clicks[t - 7:t])) * 4 / cl28 if cl28 > 0 else np.nan,
            cost_trend=float(np.sum(cost[t - 7:t])) / 1e6 * 4 / co28 if co28 > 0 else np.nan,
            imp_trend=float(np.sum(imp[t - 7:t])) * 4 / max(float(np.sum(i28)), 1.0),
        )
    except Exception:  # noqa: BLE001
        return None


def _dev(r, a):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(r > 0, r * np.log(np.where(r > 0, r, 1.0) / np.where(a > 0, a, 1e-300)), 0.0)
    return 2.0 * (t - (r - a))


def _cscore(r, p50):
    a = np.maximum(0.0, 1.0 + p50)
    d1 = _dev(r, np.ones_like(r))
    da = _dev(r, a)
    tot = d1 + da
    return np.where(tot == 0, 0.5, d1 / np.where(tot == 0, 1.0, tot))


def row_bars(R, E, fe):
    """Expected cost score of our answers R (tasks x 3 time spans x 3 numbers x 3) on the small rows -> tasks x 3 (nan = no bar)."""
    out = np.full(E.shape, np.nan)
    k, j = np.where((E > 0) & (E < SMALL_E_MAX) & np.isfinite(R).all(axis=(2, 3)))
    if CB_BAR is None or not len(k):
        return out
    a = R[k, j].reshape(len(k), 9)
    x = np.array([[_num(fe[i].get(c)) if fe[i] is not None else np.nan for c in CB_BAR["cols"]] for i in k], dtype=np.float64)
    X = np.column_stack([a, a[:, 2] - a[:, 0], np.abs(a[:, 1]), np.array(BASE_H, dtype=np.float64)[j], E[k, j], x]).astype(np.float32)
    out[k, j] = CB_BAR_M.predict(X, num_threads=1)
    return out


def over_bar(h, best, bar, e):
    """Send the count bet? The expected count score, corrected per time span, against the expected cost score of the row."""
    c = CB_BAR["cal"].get(str(int(h)))
    if c is None or not np.isfinite(best) or not e < CB_BAR["e_max"]:
        return False
    x = min(max(float(best), CB_BAR["clip"][0]), CB_BAR["clip"][1])
    return c[0] + c[1] * x + c[2] * max(x - CB_BAR["knee"], 0.0) > bar + CB_BAR["margin"]


def count_bets(rows, bars=None):
    """rows: [(h, small_feats, kept)] of small results -> p50 to send for each, or None = leave the conversions forecast out.
    kept = share of normal conversions in the result window (holiday calendar): the models see the lower expected level.
    bars = expected cost score of our own answer on each row (nan = unknown: the fixed bar per time span decides)."""
    if CB_META is None or not rows:
        return [None] * len(rows)
    try:
        lv = {"rate", "k28", "k7", "k14"}
        X = np.array([[float(h) if f == "h" else (fe["rate"] * h * kv if f == "E" else float(fe.get(f, np.nan)) * (kv if f in lv else 1.0))
                       for f in CB_META["feat"]] for h, fe, kv in rows], dtype=np.float64)
        p0 = CB_P0.predict(X, num_threads=1)
        rs = np.exp(np.sort(np.column_stack([m.predict(X, num_threads=1) for m in CB_LR]), axis=1)) * np.array([[r[2]] for r in rows])
        ec = np.empty((len(rows), len(CB_GRID)))
        for j, g in enumerate(CB_GRID):
            c0 = 1.0 / (1.0 + max(0.0, 1.0 + g))
            ec[:, j] = p0 * c0 + (1 - p0) * _cscore(rs, np.full(rs.shape, g)).mean(axis=1)
        jb = np.argmax(ec, axis=1)
        best = ec[np.arange(len(jb)), jb]
        out = []
        for k, (h, _fe, _kv) in enumerate(rows):
            m, s = CB_MARGIN.get(int(h)), CB_SHAT.get(int(h))
            ok = (m is not None and s is not None and np.isfinite(best[k]) and best[k] > s + m
                  and _fe["rate"] * h < CB_EMAX)
            if CB_BAR is not None and bars is not None and np.isfinite(bars[k]):
                ok = over_bar(h, best[k], float(bars[k]), _fe["rate"] * h)
            out.append(float(CB_GRID[jb[k]]) if ok else None)
        return out
    except Exception:  # noqa: BLE001
        return [None] * len(rows)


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


def ad_days(ep):
    """Days with ads in a week after the change: campaigns that ran every day, or on the same weekdays in each of the last
    four weeks, keep doing so. None for every other campaign (their number of days is not known beforehand)."""
    try:
        p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
        camps = (p.get("pre_window") or {}).get("campaigns") or {}
        if not isinstance(camps, dict) or len(camps) != 1:
            return None
        on = [float(x or 0) > 0 for x in (next(iter(camps.values())).get("impressions") or [])][-28:]
        if len(on) != 28 or any(on[i] != on[i + 7] for i in range(21)):
            return None
        return sum(on[:7]) or None
    except Exception:  # noqa: BLE001
        return None


STEP_OUT = 0.0005  # the low and high number go a hair outside their step


def whole_steps(t, h, rate, days):
    """Conversions are counted: the measured result is round(k / N, 4) / rate - 1 with k = conversions in the h days after
    the change, N = days with ads among them, rate = expected conversions per day. Moves the low, middle and high number
    to the nearest result that can happen. Only where the conversions result is measured (3 or more expected)."""
    try:
        if not rate or not days or h % 7 or not rate * h >= SMALL_E_MAX:
            return t
        n = days * h / 7.0
        v = [round(max(round((1.0 + x) * rate * n), 0) / n, 4) / rate - 1.0 for x in t[METRICS[1]]]
        v = sorted((v[0] - STEP_OUT, v[1], v[2] + STEP_OUT))
        return dict(t, **{METRICS[1]: [min(max(x, -1.0), 4.0) for x in v]}) if all(x == x for x in v) else t
    except Exception:  # noqa: BLE001
        return t


def block(trios):
    b = {m: {"p10": round(t[0], 6), "p50": round(t[1], 6), "p90": round(t[2], 6)} for m, t in trios.items()}
    b["goal_miss_probability"] = 0.5
    b["instability_risk"] = 0.3
    return b


def series60(ep):
    """Last 60 days of the changed campaign (cost, conversions, value, clicks, impressions) and the weekday code."""
    p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
    camps = (p.get("pre_window") or {}).get("campaigns") or {}
    c = next(iter(camps.values()))
    S = np.zeros((60, 5))
    for j, (k, div) in enumerate((("cost_micros", 1e6), ("conversions", 1.0), ("conversion_value_micros", 1e6),
                                  ("clicks", 1.0), ("impressions", 1.0))):
        a = [0.0 if x is None else float(x) / div for x in (c.get(k) or [])][-60:]
        if a:
            S[60 - len(a):, j] = a
    S = np.where(np.isfinite(S), S, 0.0)
    di = p.get("date_index") or (p.get("pre_window") or {}).get("date_index") or []
    if di:
        wd = date.fromisoformat(str(di[-1])[:10]).toordinal() % 7
    else:
        ws = str((p.get("episode_metadata") or {}).get("action_window_start") or "")
        wd = (date.fromisoformat(ws[:10]).toordinal() - 1) % 7
    return S, wd


def window_end(ep):
    """Last day of the change window as an ordinal (None when it is not given)."""
    try:
        p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
        x = (p.get("episode_metadata") or {}).get("action_window_end") or (p.get("action_bundle") or {}).get("window_end")
        return date.fromisoformat(str(x)[:10]).toordinal()
    except Exception:  # noqa: BLE001
        return None


def pause_shares(ep):
    """Share of the account's spend and conversions held by the paused campaign (blast_radius of the pause action)."""
    try:
        p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
        for a in (p.get("action_bundle") or {}).get("actions") or []:
            if a.get("type") == "CAMPAIGN_PAUSE":
                b = a.get("blast_radius") or {}
                sc, cc = b.get("spend_contribution"), b.get("conversion_contribution")
                if sc is None or b.get("is_default"):
                    return None
                return (min(max(float(sc), 0.0), 1.0), min(max(float(cc if cc is not None else sc), 0.0), 1.0))
    except Exception:  # noqa: BLE001
        pass
    return None


def pause_adjust(t, h, shares):
    """CAMPAIGN_PAUSE is measured on the whole account: steadier than one campaign (narrower ranges), and spend and
    conversions fall by about the paused campaign's share of them. t: {metric: [p10, p50, p90]}."""
    if not PZ:
        return t
    k = str(min((7, 14, 28), key=lambda x: abs(x - h)))
    out = {}
    for m in METRICS:
        lo, mid, hi = t[m]
        c = PZ["const"][k][m]
        a, w = PZ["mix"][m], PZ["width"][m]
        nm = (1 - a) * mid + a * c[1]
        lo2 = nm - w * ((1 - a) * (mid - lo) + a * (c[1] - c[0]))
        hi2 = nm + w * ((1 - a) * (hi - mid) + a * (c[2] - c[1]))
        out[m] = [lo2, nm, hi2]
    if shares is not None and PZ.get("e", 0) > 0:
        fs, fc = 1 - PZ["e"] * (shares[0] - PZ["s0"]), 1 - PZ["e"] * (shares[1] - PZ["c0"])
        f = {METRICS[0]: fs, METRICS[1]: fc, METRICS[2]: min(max(fs / max(fc, 0.2), 0.5), 2.0)}
        out = {m: [(1 + x) * f[m] - 1 for x in out[m]] for m in METRICS}
        # the more the account leaned on this campaign, the wider the range (it may also be switched on again)
        for m, sh in zip(METRICS, (shares[0], shares[1], max(shares))):
            out[m][0] -= PZ["lo"][m] * sh
            out[m][2] += PZ["hi"][m] * sh
    return {m: [min(max(x, -1.0), 4.0) for x in sorted(v)] for m, v in out.items()}


def tree_outputs(X):
    P = {k: b.predict(X, num_threads=1) for k, b in PLAIN.items()}
    NV = {k: np.stack([nv[k].predict(X, num_threads=1) for nv in NORM]) for k in PLAIN}  # variants x rows
    return P, NV, GOAL.predict(X, num_threads=1), SIGN.predict(X, num_threads=1)


def combined(nets, tr, n, XN, S, wd, small, pause, extra=None):
    """All models of one set together; rows of the trees are n episodes x (7, 14, 28)."""
    P, NV, g, sp = tr
    tP = np.stack([np.stack([P[(m, q)] for q in QS], 1) for m in METRICS], 1).reshape(n, 3, 3, 3)
    tV = np.stack([np.stack([NV[(m, q)] for q in QS], -1) for m in METRICS], -2)  # variants x rows x metrics x 3
    tV = np.moveaxis(tV, 0, 1).reshape(n, 3, -1, 3, 3)
    goal = (P[(METRICS[2], 50)] + g).reshape(n, 3)
    XN = XN.astype(np.float32)
    return nets.combine(tP, tV, goal, sp.reshape(n, 3, 3), nets.nets_out(XN, S, wd), XN[:, nets.ridx], small, pause, extra)


def finish(A):
    m = A[..., 2, 1]  # a flat efficiency guess pays only when the truth is flat
    A[..., 2, 1] = np.where(np.abs(m) < 0.0055, np.where(m >= 0, 0.006, -0.006), m)
    return np.clip(np.sort(A, -1), -1.0, 4.0)


def _num(v):
    return float("nan") if v is None else float(v)


def second(fe, S, wd, small, pause, extra=None):
    """Answers of the second model set, n x 3 horizons x 3 metrics x 3 (blank rows where its features are missing)."""
    out = np.full((len(fe), 3, 3, 3), np.nan)
    sel = np.array([k for k, f in enumerate(fe) if f is not None], dtype=int)
    if len(sel):
        X = np.repeat(np.array([[_num(fe[k].get(c)) for c in VIEW.feat] for k in sel], dtype=np.float64), 3, 0)
        X[:, VIEW.h] = np.tile(np.array(BASE_H, dtype=np.float64), len(sel))
        XN = np.array([[_num(fe[k].get(c)) for c in VIEW.nets.cols] for k in sel])
        out[sel] = combined(VIEW.nets, VIEW.trees(X), len(sel), XN, S[sel], wd[sel], small[sel], pause[sel], None if extra is None else extra[sel])
    return out


def predict_matrix(X, tr=None):
    """Trees alone: rows of features -> {metric: (p10, p50, p90) arrays}. Same maths as tune_post3.build()."""
    P, NV, G_, SG = tr if tr is not None else tree_outputs(X)
    N = {k: np.mean(v, axis=0) for k, v in NV.items()}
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
            goal = P[(m, 50)] + G_
            p50 = (1 - POST["a"]) * q50 + POST["a"] * goal
            if POST["fix"]:
                pr = (np.mean([b.predict(X, num_threads=1) for b in SIGN_V], axis=0) if SIGN_V
                      else SG)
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
    rows, own = [], []
    for i, (ep, hs, feats, rate, _sfe, _pause, _ser, _shr, _cal, _bas, _f2) in enumerate(batch):
        if feats is None:
            continue
        base = [float(feats.get(f, float("nan"))) for f in FEAT]
        for h in BASE_H:
            r = list(base)
            r[HIDX] = float(h)
            rows.append(r)
        own.append(i)
    got, bars = {}, {}
    if rows:
        try:
            X = np.array(rows, dtype=np.float64)
            tr = tree_outputs(X)
            pm = predict_matrix(X, tr)
            A = np.stack([np.stack([pm[m][q] for q in range(3)], 1) for m in METRICS], 1).reshape(len(own), 3, 3, 3)
            # pauses stay with the trees: the training labels measure the paused campaign, live results the whole account
            ok = [k for k, i in enumerate(own) if batch[i][6] is not None and not batch[i][5]] if NETS is not None else []
            if ok:
                try:
                    sel = np.array(ok)
                    idx = (sel[:, None] * 3 + np.arange(3)).reshape(-1)
                    sub = ({k: v[idx] for k, v in tr[0].items()}, {k: v[:, idx] for k, v in tr[1].items()}, tr[2][idx], tr[3][idx])
                    bi = [batch[own[k]] for k in ok]
                    XN = np.array([[float(b[2].get(c, float("nan"))) if b[2].get(c) is not None else float("nan")
                                    for c in NETS.cols] for b in bi])
                    E = np.array([[(b[3] * h if b[3] is not None else np.nan) for h in BASE_H] for b in bi], dtype=np.float64)
                    small = np.where(np.isnan(E) | (E < SMALL_E_MAX), 1.0, 0.0)
                    ser, wd, pz = np.stack([b[6][0] for b in bi]), np.array([b[6][1] for b in bi]), np.array([bool(b[5]) for b in bi])
                    ext = None
                    if VIEW is not None and VIEW.month is not None:
                        try:
                            ext = VIEW.month.answers([b[10] for b in bi], ser, [b[6][2] for b in bi])
                        except Exception:  # noqa: BLE001
                            ext = None  # the plain trees stand in (nnp.py)
                    R = combined(NETS, sub, len(ok), XN, ser, wd, small, pz, ext)
                    if VIEW is not None:
                        try:
                            R2 = second([b[10] for b in bi], ser, wd, small, pz, ext)
                            g2 = np.isfinite(R2).all(axis=(1, 2, 3))
                            R[g2] = R2[g2] if VIEW.share == 1.0 else (1.0 - VIEW.share) * R[g2] + VIEW.share * R2[g2]
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        q = row_bars(np.sort(R, -1), E, [b[10] if b[10] is not None else b[2] for b in bi])
                        bars = {(own[k], h): q[a, c] for a, k in enumerate(ok) for c, h in enumerate(BASE_H)}
                    except Exception:  # noqa: BLE001
                        bars = {}
                    R = finish(R)
                    good = np.isfinite(R).all(axis=(1, 2, 3))
                    A[sel[good]] = R[good]
                except Exception:  # noqa: BLE001
                    pass
            for k, i in enumerate(own):
                for h in batch[i][1]:
                    hi = BASE_H.index(h) if h in BASE_H else int(np.argmin([abs(h - x) for x in BASE_H]))
                    t = {m: [float(x) for x in A[k, hi, j]] for j, m in enumerate(METRICS)}
                    if batch[i][5]:
                        t = pause_adjust(t, h, batch[i][7])
                    if h in batch[i][8]:
                        t = put_back(t, batch[i][8][h], batch[i][9], CAL.get("widen", 0.0))
                    if not batch[i][5]:
                        t = whole_steps(t, h, batch[i][3], batch[i][0].get("ad_days"))
                    got[(i, h)] = t
        except Exception:  # noqa: BLE001
            got, bars = {}, {}
    small = [(i, h) for i, (ep, hs, feats, rate, sfe, pause, _s, _p, _c, _b, _f) in enumerate(batch) for h in hs
             if rate is not None and 0.0 < rate * h < SMALL_E_MAX and not pause and sfe is not None]
    bets = dict(zip(small, count_bets([(h, batch[i][4], batch[i][8].get(h, (1.0, 1.0))[1]) for i, h in small],
                                      [bars.get(x, float("nan")) for x in small])))
    for i, (ep, hs, feats, rate, sfe, pause, _ser, _shr, _cal, _bas, _f2) in enumerate(batch):
        hz = {}
        for h in hs:
            trios = got.get((i, h))
            if trios is None or not all(all(x == x for x in t) for t in trios.values()):
                trios = {m: list(FALLBACK[m]) for m in METRICS}
            b = block(trios)
            # Small campaign (0 < E < 3): no conversion result is measured; the conversions forecast is scored only as
            # a count (half the entry). Send the count bet when it pays, else leave the forecast out so the result
            # keeps its cost score (SN21_SCORING.md, "Small campaigns: conversions as a count"). A pause is measured
            # on the whole account, so its forecast is always sent.
            if rate is not None and 0.0 < rate * h < SMALL_E_MAX and not pause:
                g = bets.get((i, h))
                if g is None:
                    b.pop("conversions_delta_pct", None)
                else:
                    cb = b["conversions_delta_pct"]
                    cb["p50"] = round(g, 6)
                    cb["p10"] = min(cb["p10"], cb["p50"])
                    cb["p90"] = max(cb["p90"], cb["p50"])
            hz[str(h)] = b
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
        ep0, ep = ep, rekey_budget(ep)
        rekeyed = ep is not ep0
        try:
            hs = horizons_of(ep)
        except Exception:  # noqa: BLE001
            hs = list(BASE_H)
        raw, cal = ep, {}
        try:
            ep, cal = calendar(raw, float(CAL.get("strength", 0.0)), hs)
        except Exception:  # noqa: BLE001
            ep, cal = raw, {}
        extra = {}
        try:
            feats = episode_features(ep)
            try:
                extra = extra_features(ep)
                feats.update(extra)
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            feats = None
        try:
            ser = series60(ep) + (window_end(ep),)
        except Exception:  # noqa: BLE001
            ser = None
        pz = is_pause(ep)
        feats2 = None
        if VIEW is not None and feats is not None and ser is not None and not pz:
            try:
                tk = key_of(ep0)
                own = dict(episode_features(dict(ep, transition_key=tk)), **extra) if rekeyed else feats
                feats2 = features_f(ep, tk, own)
            except Exception:  # noqa: BLE001
                feats2 = None
        st = ((ep.get("payload") if isinstance(ep.get("payload"), dict) else ep).get("account_state") or {})
        basis = (st.get("goal_basis") or {}).get("basis") if isinstance(st, dict) else None
        # the operator counts expected conversions on the days as they were (raw), not on the holiday-free series
        batch.append(({"episode_id": raw.get("episode_id"), "ad_days": ad_days(raw)}, hs, feats, small_rate(raw), small_feats(raw), pz, ser,
                      pause_shares(raw) if pz else None, cal, basis, feats2))
        if len(batch) >= BATCH:
            flush(batch, out)
            batch = []
    if batch:
        flush(batch, out)


if __name__ == "__main__":
    main()
