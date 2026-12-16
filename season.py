"""Holiday calendar: how much of normal daily spend / conversions an account keeps around Christmas and New Year.

Sizes come from the 12-month index the episodes carry (2,233 campaigns, 1,162 accounts, winter 2025/26, by currency, against
each group's own trend); the day shape follows the public-holiday drops seen in the daily series. Applied below full strength.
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


def calendar(ep, strength, horizons):
    """-> (episode with the holiday taken out of the series, {h: (spend ratio, conversions ratio)}); (ep, {}) when no holiday day is near."""
    p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
    di = p.get("date_index") or (p.get("pre_window") or {}).get("date_index") or []
    if not di or strength <= 0:
        return ep, {}
    pre = [date.fromisoformat(str(x)[:10]).toordinal() for x in di]
    md = p.get("episode_metadata") or {}
    we = date.fromisoformat(str(md.get("action_window_end") or (p.get("action_bundle") or {}).get("window_end"))[:10]).toordinal()
    st = p.get("account_state") or {}
    ccy = st.get("currency_code")
    ver = ((p.get("account_profile") or {}).get("vertical") or {}).get("top_level")
    fp = factors(ccy, ver, pre, strength)
    R = {}
    b = fp[-28:]
    mc, mv = sum(x[0] for x in b) / len(b), sum(x[1] for x in b) / len(b)
    for h in horizons:
        q = factors(ccy, ver, range(we + 1, we + 1 + int(h)), strength)
        rc, rv = sum(x[0] for x in q) / len(q) / mc, sum(x[1] for x in q) / len(q) / mv
        if abs(rc - 1) > 1e-9 or abs(rv - 1) > 1e-9:
            R[h] = (rc, rv)
    if all(x == (1.0, 1.0) for x in fp):
        return ep, R
    pw = p.get("pre_window") or {}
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
        out[m] = [max(lo - w, -1.0), max(mid, -1.0), min(hi + w, 4.0)]
    return out
