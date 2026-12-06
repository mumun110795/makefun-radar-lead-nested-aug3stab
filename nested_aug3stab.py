"""Lead grind: AUG3-stab — stability selection over 46 features
(43 H85 + d1 exc_cum/exc_l3/exc_z), two readings:
  (a) FIXED lam=0.01, pi=0.8 — Hana's 98 claim, independently rebuilt.
  (b) FULLY NESTED lam — inner LOSO selects lam in {0.005,0.01,0.02}
      (criterion inner mean; tie -> 0.01 then smaller), pi=0.8, B=50;
      stability + refit inside every fold. Mirrors step3g protocol.
Refits: lab GD recipe, 6000 outer / 4000 inner iters."""
import json
import os
import sys
import time

sys.path.insert(0, ".")
import numpy as np
from build_x46 import build_all46
import h85lab as L

T0 = time.time()
CASES_D = build_all46()
LAMS = (0.005, 0.01, 0.02)
PI_THR = 0.8
B_SUB = 50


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


def stable_kept46(train_cases, lam, seed):
    X = np.vstack([CASES_D[c]["X46"] for c in train_cases])
    y = np.concatenate([CASES_D[c]["y"] for c in train_cases])
    mu = X.mean(0)
    sd = np.where(X.std(0) > 1e-12, X.std(0), 1.0)
    Xs = (X - mu) / sd
    sw = np.where(y > 0.5, 5.0, 1.0)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    freq = np.zeros(X.shape[1])
    for _ in range(B_SUB):
        idx = rng.choice(n, size=n // 2, replace=False)
        w, _ = fit_l1(Xs[idx], y[idx], sw[idx], lam)
        freq += (np.abs(w) > 1e-9)
    freq /= B_SUB
    return [j for j in range(X.shape[1]) if freq[j] >= PI_THR], freq


def scores46(cid, train_cases, kept, iters):
    case = CASES_D[cid]
    Xt = np.vstack([CASES_D[c]["X46"][:, kept] for c in train_cases])
    yt = np.concatenate([CASES_D[c]["y"] for c in train_cases])
    w, b, mu, sd = L.fit_logistic(Xt, yt, iters=iters)
    z = (case["X46"][:, kept] - mu) / sd @ w + b
    return (0.4 * L.pct_rank(case["hz"]) + 0.5 * L.pct_rank(z)
            + 0.1 * L.pct_rank(case["v23"]))


def score_of(cid, s):
    picks = L.picks_from_scores(CASES_D[cid]["ids"], s, CASES_D[cid]["pf"])
    return L.dcg_score(picks, CASES_D[cid]["bo"])


seed = [20261206]
per_fixed, per_nested, chosen, kept_log = {}, {}, {}, {}
for held in L.BO:
    rest = [c for c in L.BO if c != held]
    # (a) fixed lam=0.01
    seed[0] += 1
    kept_f, _ = stable_kept46(rest, 0.01, seed[0])
    per_fixed[held] = score_of(held, scores46(held, rest, kept_f, 6000))
    # (b) nested lam
    inner_mean = {lam: 0.0 for lam in LAMS}
    for h2 in rest:
        itr = [c for c in rest if c != h2]
        for lam in LAMS:
            seed[0] += 1
            kept_i, _ = stable_kept46(itr, lam, seed[0])
            inner_mean[lam] += score_of(h2, scores46(h2, itr, kept_i, 4000))
    for lam in LAMS:
        inner_mean[lam] /= len(rest)
    best = max(LAMS, key=lambda lam: (inner_mean[lam], 1 if lam == 0.01 else 0, -lam))
    chosen[held] = best
    seed[0] += 1
    kept_o, _ = stable_kept46(rest, best, seed[0])
    per_nested[held] = score_of(held, scores46(held, rest, kept_o, 6000))
    kept_log[held] = {"fixed_kept_n": len(kept_f), "nested_kept_n": len(kept_o),
                      "lam": best,
                      "inner_mean": {str(k): round(v, 4) for k, v in inner_mean.items()}}
    print("outer %s: fixed=%.4f (kept %d) | lam*=%.3f nested=%.4f (kept %d) inner=%s (%.0fs)"
          % (held, per_fixed[held], len(kept_f), best, per_nested[held],
             len(kept_o), kept_log[held]["inner_mean"], time.time() - T0), flush=True)
for d in L.DEAD:
    per_fixed[d] = 1.0
    per_nested[d] = 1.0
r1 = L.summarize("AUG3-stab FIXED lam .01 pi .8 (Lead)", per_fixed)
r2 = L.summarize("AUG3-stab NESTED-lam pi .8 (Lead)", per_nested)
r2["chosen_lam"] = chosen
r2["kept_log"] = kept_log
json.dump({"fixed": r1, "nested": r2},
          open("nested_aug3stab.json", "w"), indent=1)
print("TOTAL %.1fs" % (time.time() - T0))
