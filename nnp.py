"""Numpy forward pass of the neural nets and of the combining net (no torch in the image). Deterministic, single thread."""
import json
import os

import numpy as np

H = (7, 14, 28)


def seq_feats(S, wd):
    """S: n x 60 x 5 (cost, conversions, value, clicks, impressions). Scale-free shape features + levels."""
    S = np.asarray(S, np.float64)
    n = len(S)
    act = (S[:, :, 4] > 0).astype(float)
    m28 = S[:, -28:].mean(1)
    m60 = S.mean(1)
    eps = np.array([0.05, 0.02, 0.05, 0.05, 0.5])
    R = np.log1p(np.minimum(S / (m28[:, None] + eps), 20.0)) - np.log(2.0)
    out = [R[:, -14:].reshape(n, -1), act[:, -14:]]
    wk = S[:, -56:].reshape(n, 8, 7, 5).mean(2)
    out.append((np.log1p(np.minimum(wk / (m28[:, None] + eps), 20.0)) - np.log(2.0)).reshape(n, -1))
    out.append(act[:, -56:].reshape(n, 8, 7).mean(2))
    out.append(np.log1p(m28) / 3.0)
    out.append(np.log((m28 + eps) / (m60 + eps)))
    for w in (7, 28, 60):
        s = S[:, -w:].sum(1)
        out.append(np.stack([np.log((s[:, 1] + 0.1) / (s[:, 3] + 1.0)), np.log((s[:, 0] + 0.1) / (s[:, 3] + 1.0)),
                             np.log((s[:, 3] + 0.1) / (s[:, 4] + 1.0))], 1))
    for h in (7, 14, 28):
        c = np.cumsum(np.concatenate([np.zeros((n, 1, 5)), S], 1), 1)
        mv = (c[:, h:] - c[:, :-h]) / h
        out.append(np.log((mv.std(1) + eps) / (m60 + eps)))
    out.append(np.eye(7)[np.asarray(wd, int) % 7])
    return np.concatenate(out, 1).astype(np.float32)


def _gelu(x):
    from math import sqrt
    return 0.5 * x * (1.0 + _erf(x / sqrt(2.0)))


def _erf(x):
    # Cody-style rational approximation (W. J. Cody 1969), |error| < 1e-7, vectorised
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * a)
    r = t * np.exp(-a * a - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (
        0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    return np.where(x >= 0, 1.0 - r, r - 1.0)


def _softplus(x):
    return np.logaddexp(0.0, x)


def _ln(x, w, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b


class Nets:
    def __init__(self, d):
        self.p = json.load(open(os.path.join(d, "prep.json")))
        z = np.load(os.path.join(d, "prep.npz"))
        self.kn = z["kn"]
        self.smu, self.ssd = z["smu"], z["ssd"]
        self.cols = self.p["cols"]
        self.maps = {int(i): {float(a): int(k) for a, k in m} for i, m in self.p["maps"]}
        self.nets = []
        for i in range(self.p["n_nets"]):
            w = np.load(os.path.join(d, f"net{i:02d}.npz"))
            self.nets.append({k: w[k].astype(np.float64) for k in w.files})
        self.st = np.load(os.path.join(d, "stack.npz"))
        self.wide = "extra" in self.st.files  # fitted with one more tree family (artifacts_f/month)
        self.ridx = [self.cols.index(c) for c in self.p["raw"]]

    @staticmethod
    def _rank(v, kn):
        u = np.linspace(-1, 1, len(kn))
        lo = np.searchsorted(kn, v, "left")
        hi = np.searchsorted(kn, v, "right")
        a = np.interp(v, kn, u)
        tie = hi - lo > 1
        return np.where(tie, (u[np.clip(lo, 0, len(kn) - 1)] + u[np.clip(hi - 1, 0, len(kn) - 1)]) / 2, a)

    def transform(self, X, S, wd):
        X = X.astype(np.float64)
        num = []
        for k, i in enumerate(self.p["num"]):
            v = X[:, i]
            num.append(np.where(np.isnan(v), 0.0, self._rank(np.nan_to_num(v), self.kn[k])) * 1.5)
        for i in self.p["mask"]:
            num.append(np.isnan(X[:, i]).astype(float))
        sq = np.clip((seq_feats(S, wd) - self.smu) / self.ssd, -5, 5)
        cat = np.stack([np.array([1 if x != x else self.maps[i].get(float(x), 0) for x in X[:, i]]) for i in self.p["cat"]], 1)
        return np.concatenate([np.stack(num, 1), sq], 1), cat.astype(np.int64)

    @staticmethod
    def _net(w, x, c):
        z = 2 * np.pi * w["plr.c"] * x[..., None]
        z = np.concatenate([np.cos(z), np.sin(z)], -1)
        pl = np.maximum(np.einsum("bnk,nkd->bnd", z, w["plr.w"], optimize=False) + w["plr.b"], 0.0).reshape(len(x), -1)
        e = [w[f"emb.{i}.weight"][c[:, i]] for i in range(c.shape[1])]
        z = _gelu(np.concatenate([x, pl] + e, 1) @ w["inp.weight"].T + w["inp.bias"])
        b = 0
        while f"blocks.{b}.1.weight" in w:
            y = _ln(z, w[f"blocks.{b}.0.weight"], w[f"blocks.{b}.0.bias"])
            y = _gelu(y @ w[f"blocks.{b}.1.weight"].T + w[f"blocks.{b}.1.bias"])
            z = z + y @ w[f"blocks.{b}.4.weight"].T + w[f"blocks.{b}.4.bias"]
            b += 1
        o = (_ln(z, w["norm.weight"], w["norm.bias"]) @ w["head.weight"].T + w["head.bias"]).reshape(-1, 3, 3, 3)
        mid = o[..., 0] * 0.5
        return np.maximum(np.stack([mid - _softplus(o[..., 1] - 0.8), mid, mid + _softplus(o[..., 2] - 0.8)], -1), -1.0)

    def nets_out(self, X, S, wd):
        x, c = self.transform(X, S, wd)
        return np.stack([self._net(w, x, c) for w in self.nets])

    def combine(self, tP, NV, goal, sign, P, raw, small, pause, extra=None):
        """trees (n x 3 horizons x 3 metrics x q10/50/90) + nets -> final n x 3 x 3 x 3
        extra: answers of the month trees, same shape as tP; where they are missing the plain trees stand in."""
        n = len(tP)
        tN = NV.mean(2)  # NV: n x 3 x variants x 3 x 3
        nm, ns = P.mean(0), P.std(0)
        init = np.sort(0.25 * tP + 0.25 * tN + 0.5 * nm, -1)
        X = np.concatenate([tP.reshape(n, 3, 9), tN.reshape(n, 3, 9), goal[..., None], sign, nm.reshape(n, 3, 9), ns.reshape(n, 3, 9), NV.reshape(n, 3, -1)], -1)
        if self.wide:
            xt = tP if extra is None else np.where(np.isfinite(extra).all(axis=(1, 2, 3), keepdims=True), extra, tP)
            X = np.concatenate([X, xt.reshape(n, 3, 9)], -1)
        X = np.sign(X) * np.log1p(np.abs(X) * 3)
        r = np.nan_to_num(raw.astype(np.float64), nan=0.0)
        r = np.sign(r) * np.log1p(np.abs(r))
        hz = np.repeat(np.eye(3)[None], n, 0)
        X = np.concatenate([X, np.repeat(r[:, None], 3, 1), hz, small[..., None], np.repeat(pause.astype(float)[:, None, None], 3, 1)], -1)
        X = np.clip((X - self.st["mu"]) / self.st["sd"], -5, 5)
        out = 0.0
        K = int(self.st["n"])
        lo, mid, hi = init[..., 0], init[..., 1], init[..., 2]
        for s in range(K):
            g = lambda k: self.st[f"s{s}.{k}"].astype(np.float64)  # noqa: B023,E731
            z = _gelu(X @ g("l1.weight").T + g("l1.bias"))
            z = _gelu(z @ g("l2.weight").T + g("l2.bias"))
            o = (z @ g("h.weight").T + g("h.bias")).reshape(n, 3, 3, 6)
            m = mid * np.exp(o[..., 0]) + 0.3 * o[..., 1]
            wl = (mid - lo) * np.exp(o[..., 2]) + 0.1 * np.maximum(o[..., 3], 0)
            wh = (hi - mid) * np.exp(o[..., 4]) + 0.1 * np.maximum(o[..., 5], 0)
            out = out + np.maximum(np.stack([m - wl, m, m + wh], -1), -1.0)
        return np.sort(out / K, -1)
