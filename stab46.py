"""Shared stability machinery on X46 (no execution on import).
Mirrors Meguri's stablelib (L1 prox-GD, B=50 half-subsamples) and the
step3g nested protocol pieces, parameterized on the X46 matrix."""
import numpy as np
import h85lab as L


def lip_const(Xs_, sw_):
    S_ = sw_.sum()
    A = (Xs_ * (sw_ / S_)[:, None]).T @ Xs_
    v = np.ones(Xs_.shape[1])
    for _ in range(60):
        v = A @ v
        nrm = np.linalg.norm(v)
        if nrm == 0:
            return 1.0
        v = v / nrm
    return float(v @ (A @ v))


def fit_l1(Xs_, y_, sw_, lam, iters=400):
    S_ = sw_.sum()
    Lc = 0.25 * lip_const(Xs_, sw_) + 1e-9
    step = 1.0 / Lc
    w = np.zeros(Xs_.shape[1])
    b = 0.0
    for _ in range(iters):
        z = np.clip(Xs_ @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y_) * sw_ / S_
        gw = Xs_.T @ err
        gb = float(err.sum())
        w = np.sign(w - step * gw) * np.maximum(np.abs(w - step * gw) - step * lam, 0.0)
        b = b - step * gb
    return w, b


def make_funcs(cases):
    def stable_kept46(train_cases, lam, seed, pi_thr=0.8, b_sub=50):
        X = np.vstack([cases[c]["X46"] for c in train_cases])
        y = np.concatenate([cases[c]["y"] for c in train_cases])
        mu = X.mean(0)
        sd = np.where(X.std(0) > 1e-12, X.std(0), 1.0)
        Xs = (X - mu) / sd
        sw = np.where(y > 0.5, 5.0, 1.0)
        n = X.shape[0]
        rng = np.random.default_rng(seed)
        freq = np.zeros(X.shape[1])
        for _ in range(b_sub):
            idx = rng.choice(n, size=n // 2, replace=False)
            w, _ = fit_l1(Xs[idx], y[idx], sw[idx], lam)
            freq += (np.abs(w) > 1e-9)
        freq /= b_sub
        return [j for j in range(X.shape[1]) if freq[j] >= pi_thr], freq

    def scores46(cid, train_cases, kept, iters):
        case = cases[cid]
        Xt = np.vstack([cases[c]["X46"][:, kept] for c in train_cases])
        yt = np.concatenate([cases[c]["y"] for c in train_cases])
        w, b, mu, sd = L.fit_logistic(Xt, yt, iters=iters)
        z = (case["X46"][:, kept] - mu) / sd @ w + b
        return (0.4 * L.pct_rank(case["hz"]) + 0.5 * L.pct_rank(z)
                + 0.1 * L.pct_rank(case["v23"]))

    def score_of(cid, s):
        picks = L.picks_from_scores(cases[cid]["ids"], s, cases[cid]["pf"])
        return L.dcg_score(picks, cases[cid]["bo"])

    return stable_kept46, scores46, score_of
