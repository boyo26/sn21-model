"""Vectorised copy of SN21 score_entry_v2 (hope/scoring/settle_day_flow.py).

pred: dict metric -> (p10, p50, p90) arrays; act: dict metric -> array (NaN = not measured).
Returns dict of component arrays + score.
"""
import numpy as np

M = ("cost_delta_pct", "conversions_delta_pct", "efficiency_delta_pct")
Q = ((0.1, 0), (0.5, 1), (0.9, 2))


def pinball(a, p, q):
    d = a - p
    return np.maximum(q * d, (q - 1) * d)


def score_v2(pred, act):
    n = len(act[M[0]])
    loss_sum = np.zeros(n)
    loss_cnt = np.zeros(n)
    scale_sum = np.zeros(n)
    scale_cnt = np.zeros(n)
    cov_sum = np.zeros(n)
    cov_cnt = np.zeros(n)
    for m in M:
        a = np.asarray(act[m], dtype=float)
        ok = ~np.isnan(a)
        p10, p50, p90 = (np.asarray(x, dtype=float) for x in pred[m])
        a0 = np.where(ok, a, 0.0)
        for q, i in Q:
            pq = (p10, p50, p90)[i]
            loss_sum += np.where(ok, pinball(a0, pq, q), 0.0)
            loss_cnt += ok
        scale_sum += np.where(ok, np.abs(a0), 0.0)
        scale_cnt += ok
        covered = ((p10 <= a0) & (a0 <= p90)).astype(float)
        width_pen = np.minimum(1.0, np.maximum(0.0, p90 - p10) / 1.0)
        cov_sum += np.where(ok, np.maximum(0.0, covered - 0.5 * width_pen), 0.0)
        cov_cnt += ok
    scale = np.maximum(scale_sum / np.maximum(scale_cnt, 1), 0.01)
    quantile = np.where(loss_cnt > 0, np.maximum(0.0, 1 - (loss_sum / np.maximum(loss_cnt, 1)) / scale), 0.0)
    coverage = np.where(cov_cnt > 0, cov_sum / np.maximum(cov_cnt, 1), 0.0)
    ga = np.asarray(act["efficiency_delta_pct"], dtype=float)
    gp = np.asarray(pred["efficiency_delta_pct"][1], dtype=float)
    has_goal = ~np.isnan(ga)
    ga0 = np.where(has_goal, ga, 0.0)

    def sgn(x):
        return np.where(np.abs(x) < 0.005, 0, np.where(x > 0, 1, -1))

    sp, st = sgn(gp), sgn(ga0)
    direction = np.where(sp != st, 0.0, np.where(sp == 0, 0.5, 1.0))
    goal = np.maximum(0.0, 1 - np.abs(gp - ga0) / 0.40)
    s_goal = (0.5 * quantile + 0.1 * coverage + 0.15 * direction + 0.15 * goal) / 0.9
    s_nogoal = (0.5 * quantile + 0.1 * coverage) / 0.6
    score = np.clip(np.where(has_goal, s_goal, s_nogoal), 0, 1)
    return {"quantile": quantile, "coverage": coverage, "direction": np.where(has_goal, direction, np.nan),
            "goal": np.where(has_goal, goal, np.nan), "score": score}
