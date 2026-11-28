"""Extra test features (not in the live model yet): level and swing versus the 60-day baseline the labels use.

label = (post-window daily avg - 60-day pre-window daily avg) / 60-day avg, so for each series and h in 7/14/28:
  vs60_h   = avg(last h days) / avg(60 days) - 1          (where the level already is vs the baseline)
  swing_h  = median |avg(h-day window) / avg(60) - 1| over all h-day windows in the 60 days  (normal size of an h-day delta)
  swmax_h  = 90th percentile of the same
Series: first campaign (as the live features) and the sum of all campaigns; cost, conversions, value, CPA, ROAS.
"""
import math

NAN = float("nan")


def _f(x):
    try:
        v = float(x)
        return v if v == v else 0.0
    except (TypeError, ValueError):
        return 0.0


def _pct(xs, q):
    if not xs:
        return NAN
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def _ratio_series(num, den):
    return num, den  # kept as pair; windows use sum(num)/sum(den)


def _feats(prefix, num, den, out):
    """num/den daily lists (den None = plain series). Window value = sum(num)/sum(den) (or mean of num)."""
    n = len(num)
    if n < 28:
        return

    def val(a, b):
        sn = sum(num[a:b])
        if den is None:
            return sn / (b - a)
        sd = sum(den[a:b])
        return sn / sd if sd > 0 else NAN

    base = val(0, n)
    if not base or base != base or base <= 0:
        out[prefix + "_zero60"] = 1.0
        return
    out[prefix + "_zero60"] = 0.0
    for h in (7, 14, 28):
        last = val(n - h, n)
        out[f"{prefix}_vs60_{h}"] = last / base - 1 if last == last else NAN
        devs = []
        for t in range(h, n + 1):
            v = val(t - h, t)
            if v == v:
                devs.append(abs(v / base - 1))
        out[f"{prefix}_swing_{h}"] = _pct(devs, 0.5)
        out[f"{prefix}_swmax_{h}"] = _pct(devs, 0.9)


def extra_features(inp):
    p = inp.get("payload") or inp
    pw = p.get("pre_window") or {}
    camps = list((pw.get("campaigns") or {}).values())
    out = {}
    if not camps:
        return out
    out["x_n_campaigns"] = float(len(camps))

    def series(c, k, div=1.0):
        return [_f(x) / div for x in (c.get(k) or [])]

    groups = [("x1", [camps[0]])]
    if len(camps) > 1:
        groups.append(("xa", camps))
    for tag, cs in groups:
        n = max(len(c.get("cost_micros") or []) for c in cs)
        if n < 28:
            continue

        def tot(k, div=1.0):
            s = [0.0] * n
            for c in cs:
                a = series(c, k, div)
                off = n - len(a)
                for i, v in enumerate(a):
                    s[off + i] += v
            return s

        cost, conv, val = tot("cost_micros", 1e6), tot("conversions"), tot("conversion_value_micros", 1e6)
        _feats(tag + "_cost", cost, None, out)
        _feats(tag + "_conv", conv, None, out)
        _feats(tag + "_cpa", cost, conv, out)
        if sum(val) > 0:
            _feats(tag + "_val", val, None, out)
            _feats(tag + "_roas", val, cost, out)
    if "x1_cost_swing_7" in out and "x1_conv_swing_7" in out:
        for h in (7, 14, 28):
            a = [out.get(f"x1_{k}_swing_{h}", NAN) for k in ("cost", "conv", "cpa")]
            a = [x for x in a if x == x]
            out[f"x1_scale_{h}"] = sum(a) / len(a) if a else NAN
    return out
