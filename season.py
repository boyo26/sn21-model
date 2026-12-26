"""Holiday calendar: how much of normal daily spend / conversions an account keeps around Christmas and New Year.

Sizes come from the 12-month index the episodes carry (2,233 campaigns, 1,162 accounts, winter 2025/26, by currency, against
each group's own trend); the day shape follows the public-holiday drops seen in the daily series. Applied below full strength.
Accounts differ a lot (some close, some do not notice the holiday), so the size is read from the account's own holiday days as soon
as they are in the daily series; until then the country's average size is assumed.
Use: take the holiday out of the series the models read, then put the holiday days of the result window back in.
"""
from datetime import date, timedelta

# month-day: (spend, conversions) kept
US = {"12-21": (1.0, .97), "12-22": (.98, .95), "12-23": (.95, .87), "12-24": (.80, .65), "12-25": (.62, .45), "12-26": (.85, .70),
      "12-27": (.95, .82), "12-28": (.97, .87), "12-29": (.97, .87), "12-30": (.97, .87), "12-31": (.85, .70), "01-01": (.75, .60),
      "01-02": (.92, .85), "01-03": (.95, .90)}
UK = {"12-18": (.97, .95), "12-19": (.92, .90), "12-20": (.92, .90), "12-21": (.88, .85), "12-22": (.82, .80), "12-23": (.72, .70),
      "12-24": (.50, .50), "12-25": (.25, .25), "12-26": (.35, .35), "12-27": (.45, .45), "12-28": (.50, .45), "12-29": (.60, .55),
      "12-30": (.60, .55), "12-31": (.50, .50), "01-01": (.45, .45), "01-02": (.70, .70), "01-03": (.80, .80), "01-04": (.93, .90),
      "01-05": (.97, .95)}
AU = {"12-19": (.93, .90), "12-20": (.93, .90), "12-21": (.88, .83), "12-22": (.82, .77), "12-23": (.72, .65), "12-24": (.50, .45),
      "12-25": (.25, .22), "12-26": (.35, .32), "12-27": (.45, .42), "12-28": (.50, .45), "12-29": (.55, .50), "12-30": (.55, .50),
      "12-31": (.50, .45), "01-01": (.40, .35), "01-02": (.55, .50), "01-03": (.60, .55), "01-04": (.75, .70)}
AU.update({f"01-{d:02d}": (.85, .80) for d in range(5, 10)})
AU.update({f"01-{d:02d}": (.92, .88) for d in range(10, 17)})
AU.update({f"01-{d:02d}": (.97, .95) for d in range(17, 24)})
NZ = {"12-19": (.93, .85), "12-20": (.93, .85), "12-21": (.85, .75), "12-22": (.80, .68), "12-23": (.70, .55), "12-24": (.50, .35),
      "12-25": (.25, .15), "12-26": (.35, .20), "12-27": (.45, .25), "12-28": (.45, .30), "12-29": (.50, .35), "12-30": (.50, .35),
      "12-31": (.45, .30), "01-01": (.35, .25), "01-02": (.40, .30), "01-03": (.50, .35)}
NZ.update({f"01-{d:02d}": (.70, .50) for d in range(4, 9)})
NZ.update({f"01-{d:02d}": (.78, .60) for d in range(9, 16)})
NZ.update({f"01-{d:02d}": (.85, .75) for d in range(16, 23)})
NZ.update({f"01-{d:02d}": (.93, .88) for d in range(23, 32)})
GROUP = {"USD": (US, 1.0), "CAD": (US, 1.0), "GBP": (UK, 1.0), "EUR": (UK, .8), "SEK": (UK, .8), "DKK": (UK, .8), "NOK": (UK, .8),
         "CHF": (UK, .8), "PLN": (UK, .8), "AUD": (AU, 1.0), "ZAR": (AU, 1.0), "NZD": (NZ, 1.0)}
OTHER = (US, .6)


def factors(ccy, vertical, days, strength):
    """[(spend kept, conversions kept)] per calendar day (ordinals)."""
    tab, s = GROUP.get(str(ccy or "").upper(), OTHER)
    s *= strength
    if tab is US:
        s *= 0.4 if str(vertical or "") == "real_estate" else 1.2  # US housing kept its December level last winter
    out = []
    for o in days:
        a, b = tab.get(date.fromordinal(o).strftime("%m-%d"), (1.0, 1.0))
        out.append((max(1 - s * (1 - a), 0.1), max(1 - s * (1 - b), 0.1)))
    return out


TAU, SHIFT = 0.4, 0.2  # prior spread of the account's holiday size, and of a level change that began with the holiday
START = {"GBP": 1.15, "AUD": 0.9, "NZD": 0.9, "EUR": 0.9, "SEK": 0.9, "DKK": 0.9, "NOK": 0.9, "CHF": 0.9, "PLN": 0.9, "ZAR": 0.9}  # start size by currency: Christmas is deeper outside the US than the common strength


def weekday_level(vals, use, days):
    """{weekday: normal level}, drawn a little to the overall mean."""
    m = sum(vals[i] for i in use) / len(use)
    out = {}
    for w in range(7):
        x = [vals[i] for i in use if days[i] % 7 == w]
        out[w] = (sum(x) + m) / (len(x) + 1.0)
    return out


def own_size(vals, act, days, tab, s0):
    """The account's own holiday size (1 = the full country table) from the holiday days already in its daily spend.
    The drop of each holiday day is read as size * table drop + a level change; both have priors, so the day pattern tells them apart."""
    n = len(vals)
    hol = [i for i in range(n) if tab[i][0] < 0.97 and act[i]]
    nor = [i for i in range(max(0, n - 49), n) if tab[i][0] > 0.985 and act[i]]
    if not hol or len(nor) < 10 or sum(vals[i] for i in nor) <= 0:
        return s0
    dow = weekday_level(vals, nor, days)
    rec = nor[-10:]
    lev = sum(vals[i] for i in rec) / max(sum(dow[days[i] % 7] for i in rec), 1e-9)
    lev = min(max(lev, 0.3), 3.0) ** 0.6
    norm = [dow[d % 7] * lev for d in days]
    res = [vals[i] / norm[i] - 1.0 for i in nor[-28:] if norm[i] > 0]
    var = min(max(sum(x * x for x in res) / max(len(res), 1), 0.01), 1.0)
    g = [(1.0 - tab[i][0], 1.0 - min(vals[i] / norm[i], 2.5)) for i in hol if norm[i] > 0]
    if not g:
        return s0
    a11 = sum(x * x for x, _ in g) / var + 1.0 / TAU ** 2
    a12 = sum(x for x, _ in g) / var
    a22 = len(g) / var + 1.0 / SHIFT ** 2
    r1, r2 = sum(x * y for x, y in g) / var + s0 / TAU ** 2, sum(y for _, y in g) / var
    return min(max((r1 * a22 - r2 * a12) / (a11 * a22 - a12 * a12), -0.3), 1.45)


def day_weights(cost, days, tab):
    """Normal spend per weekday: how much each day counts in the result's average (0 = no ads that weekday). None when thin."""
    n = len(cost)
    nor = [i for i in range(max(0, n - 49), n) if tab[i][0] > 0.985]
    if len(nor) < 14 or sum(cost[i] for i in nor) <= 0:
        return None
    m = sum(cost[i] for i in nor) / len(nor)
    out = {}
    for w in range(7):
        x = [cost[i] for i in nor if days[i] % 7 == w]
        out[w] = (sum(x) + (0.5 * m if any(v > 0 for v in x) else 0.0)) / (len(x) + 0.5) if x else m
    return out


def clean_context(p, p2, fp):
    """The ready-made fields that follow the daily spend (week over week, weekly spend index) without the holiday."""
    n = len(fp)
    md = p.get("episode_metadata") or {}
    env = md.get("environmental_context")
    if isinstance(env, dict) and isinstance(env.get("week_over_week_delta"), (int, float)):
        w1, w2 = sum(x[0] for x in fp[-7:]) / 7, sum(x[0] for x in fp[-14:-7]) / 7
        p2["episode_metadata"] = dict(md, environmental_context=dict(env, week_over_week_delta=(1 + env["week_over_week_delta"]) * w2 / w1 - 1))
    ab = p.get("action_bundle") or {}
    cc = ab.get("change_context") or {}
    ac = cc.get("account") or {}
    out = []
    for c in ac.get("campaigns") or []:
        w = c.get("weekly_cost_index")
        if c.get("touched") and isinstance(w, list) and 4 <= len(w) <= n // 7:
            fw = [sum(x[0] for x in fp[n - 7 * (len(w) - q):n - 7 * (len(w) - q) + 7]) / 7 for q in range(len(w))]
            g = [float(x or 0) / f for x, f in zip(w, fw)]
            m0, m1 = sum(float(x or 0) for x in w), sum(g)
            c = dict(c, weekly_cost_index=[x * m0 / m1 for x in g] if m1 > 0 else w)
        out.append(c)
    if out:
        p2["action_bundle"] = dict(ab, change_context=dict(cc, account=dict(ac, campaigns=out)))


def pause_led(ep, p):
    """True for a campaign pause: its result is measured on the whole account (same test as is_pause in predict.py)."""
    tk = ep.get("transition_key") or ((p.get("action_bundle") or {}).get("bundle_summary") or {}).get("transition_key")
    return str(tk or "").startswith("CAMPAIGN_PAUSE")


def calendar(ep, strength, horizons):
    """-> (episode with the holiday taken out of the series, {h: (spend ratio, conversions ratio)}); (ep, {}) when no holiday day is near."""
    p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
    pw = p.get("pre_window") or {}
    di = p.get("date_index") or pw.get("date_index") or []
    if not di or strength <= 0:
        return ep, {}
    pre = [date.fromisoformat(str(x)[:10]).toordinal() for x in di]
    md = p.get("episode_metadata") or {}
    we = date.fromisoformat(str(md.get("action_window_end") or (p.get("action_bundle") or {}).get("window_end"))[:10]).toordinal()
    st = p.get("account_state") or {}
    ccy = st.get("currency_code")
    ver = ((p.get("account_profile") or {}).get("vertical") or {}).get("top_level")
    n = len(pre)
    tab = factors(ccy, ver, pre, 1.0)
    cs = list((pw.get("campaigns") or {}).values())
    tot = {k: [sum(float(c[k][i] or 0) for c in cs if len(c.get(k) or []) == n) for i in range(n)] for k in ("cost_micros", "impressions")}
    s = own_size(tot["cost_micros"], [x > 0 for x in tot["impressions"]], pre, tab, START.get(str(ccy or "").upper(), strength))
    dw = day_weights(tot["cost_micros"], pre, tab)
    whole = pause_led(ep, p)  # a pause is measured on the whole account: every day counts, the paused campaign's own off days do not matter
    if whole:
        dw = None
    fp = factors(ccy, ver, pre, s)
    on = [x > 0 for x in tot["impressions"]]
    b = [x for x, q in zip(fp[-28:], on[-28:]) if q or whole] or fp[-28:]  # the official base counts only days with ads
    mc, mv = sum(x[0] for x in b) / len(b), sum(x[1] for x in b) / len(b)
    seen = [on[i] for i in range(n) if tab[i][0] < 0.7 and (not dw or dw[pre[i] % 7] > 0)]
    off = 0.0 if whole else seen.count(False) / (len(seen) + 1.0)
    R = {}
    for h in horizons:
        q = factors(ccy, ver, range(we + 1, we + 1 + int(h)), s)
        z = [dw[(we + 1 + i) % 7] for i in range(len(q))] if dw else []
        if sum(z) <= 0:
            z = [1.0] * len(q)
        if off > 0:
            t = factors(ccy, ver, range(we + 1, we + 1 + int(h)), 1.0)
            z = [w * (1.0 - off) if x[0] < 0.7 else w for w, x in zip(z, t)]
        rc, rv = sum(w * x[0] for w, x in zip(z, q)) / sum(z) / mc, sum(w * x[1] for w, x in zip(z, q)) / sum(z) / mv
        if abs(rc - 1) > 1e-9 or abs(rv - 1) > 1e-9:
            R[h] = (rc, rv)
    if all(x == (1.0, 1.0) for x in fp):
        return ep, R
    camps = {}
    for cid, c in (pw.get("campaigns") or {}).items():
        c2 = dict(c)
        for k, j in (("cost_micros", 0), ("clicks", 0), ("impressions", 0), ("conversions", 1), ("conversion_value_micros", 1)):
            a = c.get(k)
            if isinstance(a, list) and len(a) == len(fp):
                c2[k] = [None if x is None else float(x) / fp[i][j] for i, x in enumerate(a)]
        camps[cid] = c2
    p2 = dict(p)
    p2["pre_window"] = dict(pw, campaigns=camps)
    clean_context(p, p2, fp)
    if p is ep:
        return p2, R
    return dict(ep, payload=p2), R


def put_back(t, r, basis, widen):
    """t: {metric: [p10, p50, p90]} without holiday -> with it."""
    rc, rv = r
    f = {"cost_delta_pct": rc, "conversions_delta_pct": rv, "efficiency_delta_pct": rv if basis == "conversion_value" else rc / rv}
    out = {}
    for m, v in t.items():
        w = widen * abs(1 - f[m])
        lo, mid, hi = [(1 + x) * f[m] - 1 for x in v]
        mid = max(mid, -1.0)
        out[m] = [max(lo - w, -1.0), mid, max(min(hi + w, 4.0), mid)]
    return out
