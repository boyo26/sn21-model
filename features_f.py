"""Second reading of an episode: combined changes opened up (their per-action fields kept), a combined change that carries a budget
read as a budget change, and every budget change measured from the first old amount to the last new amount.

The models in artifacts_f/ are trained on exactly this reading (versions/ab_test tables F). Stdlib + features.py only."""
import math

from features import NAN, episode_features

_PRE = ("budget_", "tgt_", "bid_from", "bid_to", "bid_learning", "pause_", "br_", "desc_", "neg_", "bs_")
_TK = ("tk_family", "tk_full", "tk_sub1", "tk_sub2")


def _per(k):
    return k.startswith(_PRE) or k in ("risk_tier", "impact_class") or (k.startswith("n_") and k not in ("n_actions", "n_archetypes"))


def _keep_old(k):
    return k.startswith(("br_", "desc_", "neg_")) or k == "bs_weighted_impact_ratio"


def _bucket(x):
    if x >= 0.30:
        return "up_large"
    if x >= 0.05:
        return "up"
    if x > -0.05:
        return "flat"
    if x > -0.30:
        return "down"
    return "down_large"


def key_of(ep):
    p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
    return str(ep.get("transition_key") or (((p.get("action_bundle") or {}).get("bundle_summary") or {}).get("transition_key")) or "")


def _budget(acts):
    """(first old amount, last new amount, sum of old amounts) of the budget edits, or None."""
    b = [a for a in acts if a.get("type") == "BUDGET_CHANGE" and isinstance(a.get("magnitude"), dict)
         and a["magnitude"].get("previous_amount_micros") and a["magnitude"].get("new_amount_micros")]
    if not b:
        return None
    b.sort(key=lambda a: str(a.get("timestamp")))
    p0, n1 = float(b[0]["magnitude"]["previous_amount_micros"]), float(b[-1]["magnitude"]["new_amount_micros"])
    sp = sum(float(a["magnitude"]["previous_amount_micros"]) for a in b)
    return (p0, n1, sp) if p0 > 0 and n1 > 0 else None


def features_f(ep, tk, base):
    """ep: the episode (holiday already taken out of the series); tk: its own change key, before any re-keying;
    base: features of the episode under that key, extra features included. Returns a new dict."""
    p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
    acts = (p.get("action_bundle") or {}).get("actions") or []
    comp = tk.startswith("COMPOSITE:")
    b = _budget(acts)
    out = dict(base)
    rek = False
    if comp:
        sub = tk.split(":")[1]
        old = len(set(str(a.get("type")) for a in acts)) == 1 and len(acts) > 1  # form before 2026-12-01: every action carries the lead type
        rek = b is not None and (not old or sub.split("+")[0] == "BUDGET_CHANGE")
        o = episode_features(dict(ep, transition_key="BUDGET:" + _bucket(b[1] / b[0] - 1) if rek else "ZZOPEN:" + sub))
        for k in list(dict.fromkeys(list(base) + list(o))):
            if k in _TK:
                take = rek
            elif not _per(k):
                take = False
            elif _keep_old(k):
                take = True
            elif k.startswith("budget_"):
                take = not old or rek
            else:
                take = not old
            if take:
                out[k] = o.get(k, NAN)
        if old and rek:
            out["bs_net_capacity_delta"] = b[1] / b[0] - 1
    if b is not None and (not comp or rek):
        out["budget_log_ratio"] = math.log(b[1] / b[0])
        out["budget_prev_daily"] = b[0] / 1e6
        for k in ("budget_util7", "budget_util28"):
            v = out.get(k, NAN)
            out[k] = v * b[2] / b[0] if v == v else NAN
    return out
