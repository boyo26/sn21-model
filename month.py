"""Where a change lies in the calendar month: many campaigns run dry before the month ends and start again on the 1st.

Eight inputs per time span for the month trees (artifacts_f/month): the usual daily spend curve of a month over the result days against
the 28 days before, day of the month, days left, share of result / base days near the month border, how the last month ended in this
campaign, and how much of last month's total is still left per remaining day. The curve (April-June histories) is fixed in month/meta.json.
"""
import calendar as _cal
from datetime import date

import numpy as np

NAMES = ("dm_fac", "dm_day", "dm_end", "dm_send", "dm_sbeg", "dm_bend", "dm_own", "dm_allow")
H = (7, 14, 28)


def group(o):
    """-> (curve group of a day, day of the month, days left in the month, length of the month)"""
    d = date.fromordinal(o)
    n = _cal.monthrange(d.year, d.month)[1]
    e = n - d.day
    if e <= 2:
        g = e
    elif e <= 6:
        g = 3
    elif d.day == 1:
        g = 4
    elif d.day <= 4:
        g = 5
    elif d.day <= 7:
        g = 6
    elif d.day <= 14:
        g = 7
    elif d.day <= 21:
        g = 8
    else:
        g = 9
    return g, d.day, e, n


def month_inputs(cost, we, curve):
    """cost: last 60 daily costs of the changed campaign (its last entry stands for the last day of the change window, as in training),
    we: that day as an ordinal, curve: 10 daily levels -> 3 x 8 array for 7, 14 and 28 days."""
    x = np.asarray(cost, dtype=np.float64)
    pre = [group(we - 27 + i) for i in range(28)]
    post = [group(we + 1 + i) for i in range(28)]
    base = sum(curve[g[0]] for g in pre) / 28
    _, day, end, length = pre[-1]
    bend = sum(g[2] <= 2 for g in pre) / 28
    own = allow = np.nan
    last = 59 - day  # place of the last day of the month before in the series
    pl = group(we - day)[3]  # length of that month
    if last >= 21:
        b = x[last - 20:last - 6].mean()
        if b > 0.5:
            own = min(x[last - 2:last + 1].mean() / b, 3)
    if last - pl + 1 >= 0:
        lev = x[-14:].mean()
        if lev > 0.5:
            allow = min(max((x[last - pl + 1:last + 1].sum() * length / pl - x[last + 1:].sum()) / max(end, 1) / lev, -3), 6)
    out = np.empty((3, 8))
    for k, h in enumerate(H):
        q = post[:h]
        out[k] = (sum(curve[g[0]] for g in q) / h / base - 1, day, end, sum(g[2] <= 2 for g in q) / h, sum(g[1] <= 7 for g in q) / h, bend, own, allow)
    return out
