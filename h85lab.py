"""Beat-88 lab core: H85 reimplementation from src/h85-main.py (self-contained).

- Loader: kit .in/.out (13 cases).
- Features: 43 rich features via h85-main.rich_features; HZ via pcross_one;
  v23 via v23_true_scores. All imported from the verified h85-main.py.
- Logistic refit: full-batch GD, lr 0.05, L2=1.0, class weight 5, 6000 iters
  (proposal §3.2). Standardization mu/sd from the TRAINING fold.
- Scoring: official DCG; proxy /100 + bars + q/n/v/d (rounded, NOT %d-truncated).
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

LAB = os.path.dirname(os.path.abspath(__file__))
# Kit path: $MAKEFUN_KIT_DIR, default ~/workspace/makefun/undervisited-radar-kit-new
# (kit-new, sha256 bed35b35b543c7ce5833e6e76adf8317982a85cbd6cd0dc8fed78c3f7cd2ca80).
KIT = os.environ.get("MAKEFUN_KIT_DIR",
                     os.path.expanduser("~/workspace/makefun/undervisited-radar-kit-new"))
CASES = ["ex1"] + ["p%02d" % i for i in range(1, 13)]
BO = ["p%02d" % i for i in range(1, 10)]
DEAD = ["p10", "p11", "p12"]
QUIET = ["p01", "p02", "p03"]
NORMAL = ["p04", "p05", "p06"]
VIRAL = ["p07", "p08", "p09"]
V23 = {"p01": 0.1078, "p02": 0.0, "p03": 0.4539, "p04": 0.2108, "p05": 0.2574,
       "p06": 0.3152, "p07": 0.4427, "p08": 0.6333, "p09": 0.5520,
       "p10": 1.0, "p11": 1.0, "p12": 1.0}
HZFIX = (0.99, 0.25, 0.10)
LENGTHS = (2, 5, 10)
GATE = (1.08, 0.07)

_spec = importlib.util.spec_from_file_location(
    "h85main", os.path.join(LAB, "src", "h85-main.py"))
H85 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H85)
FEATS = H85.FEATS


def load_case(cid):
    with open(os.path.join(KIT, "examples", "input", cid + ".in")) as fh:
        snap = json.load(fh)
    with open(os.path.join(KIT, "examples", "reference", cid + ".out")) as fh:
        ref = json.load(fh)
    games = snap["games"]
    truth = ref.get("breakouts")
    if not isinstance(truth, list):
        truth = ref.get("ranked") or []
    bo = set(truth)
    # platform stats (same as main.solve)
    F3 = sum(sum(g.get("daily_visits", [])[:3]) for g in games)
    L3 = sum(sum(g.get("daily_visits", [])[-3:]) for g in games)
    F7 = sum(sum(g.get("daily_visits", [])[:7]) for g in games)
    L7 = sum(sum(g.get("daily_visits", [])[-7:]) for g in games)
    g3 = (L3 / 3.0) / max(F3 / 3.0, 1.0)
    g77 = ((L7 - F7) / F7) if F7 > 0 else (1.0 if L7 > 0 else 0.0)
    pf = {"g3": g3, "g77": g77}
    elig = [g for g in games if g.get("visits", 0) < 25000]
    ids = [g["id"] for g in elig]
    rf = H85.rich_features(games, pf)
    X43 = np.array([[rf[i][k] for k in FEATS] for i in ids], float)
    y = np.array([1.0 if i in bo else 0.0 for i in ids])
    g_plat = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0
    hz = np.array([H85.pcross_one(g["daily_visits"], g["visits"], g_plat)
                   for g in elig])
    vs = H85.v23_true_scores(games)
    v23 = np.array([vs.get(i, -1.0) for i in ids])
    return dict(cid=cid, games=games, elig=elig, ids=ids, X43=X43, y=y,
                pf=pf, bo=bo, hz=hz, v23=v23, g_plat=g_plat)


def pct_rank(vals):
    v = np.asarray(vals, float)
    n = len(v)
    if n <= 1:
        return np.full(n, 0.5)
    order = np.argsort(v, kind="stable")
    r = np.empty(n)
    r[order] = np.arange(n) / (n - 1)
    return r


def fit_logistic(X, y, l2=1.0, cw=5.0, iters=6000, lr=0.05):
    """Full-batch GD logistic on standardized features — the lab's
    train_logistic_w recipe, reverse-engineered and verified against
    published Final-B weights (max|dw| = 7e-9, |db| = 3e-10 — full-fit GD
    6000 iters vs src/final_weights_B.json; the 0.0005/0.0003 in the
    earlier draft were stale pre-crack values, not reproducible from the
    current recipe):
      err = (p-y)*sw/S,  S = sum(sw);  gw = X'err + (l2/n)*w;  gb = sum(err);
      lr 0.05, 6000 iters, z clipped to [-30,30], w0=b0=0.
    (Equivalently: sum-scale gradient X'err + lam_sum*w with lam_sum =
    l2*S/n, divided by S. The 1/n penalty is what makes L2=1.0 weak
    enough; mean-scale L2=1.0 over-regularises by ~10x.)
    Returns (w, b, mu, sd)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xs = (X - mu) / sd
    n, d = Xs.shape
    sw = np.where(y > 0.5, cw, 1.0)
    S = sw.sum()
    lam = l2 / n
    w = np.zeros(d)
    b = 0.0
    for _ in range(iters):
        z = np.clip(Xs @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sw / S
        gw = Xs.T @ err + lam * w
        gb = float(np.sum(err))
        w = w - lr * gw
        b = b - lr * gb
    return w, b, mu, sd


def h85_scores(case, model, hz_w=0.4, logi_w=0.5, v23_w=0.1):
    """Combined H85 score per eligible game (raw, before pct of blend).
    model = (w, b, mu, sd) for the 43-feat logistic."""
    w, b, mu, sd = model
    z = (case["X43"] - mu) / sd @ w + b
    ph = pct_rank(case["hz"])
    pl = pct_rank(z)
    pv = pct_rank(case["v23"])
    return hz_w * ph + logi_w * pl + v23_w * pv


def dead_gate(pf):
    return pf["g3"] < GATE[0] and pf["g77"] < GATE[1]


def k_for(pf, lengths=LENGTHS):
    g3 = pf["g3"]
    return lengths[0] if g3 < 1.28 else (lengths[1] if g3 < 1.48 else lengths[2])


def picks_from_scores(ids, scores, pf, lengths=LENGTHS):
    if dead_gate(pf):
        return []
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    return [ids[i] for i in order[:k_for(pf, lengths)]]


def dcg_score(picks, breakouts):
    bset = set(breakouts)
    if len(picks) == 0:
        return 1.0 if len(bset) == 0 else 0.0
    nb = min(len(bset), 10)
    denom_n = max(len(picks), nb)
    den = sum(1.0 / math.log2(i + 2) for i in range(denom_n))
    if den == 0:
        return 0.0
    num = 0.0
    for i, pid in enumerate(picks):
        if pid in bset:
            num += 1.0 / math.log2(i + 2)
    return num / den


def proxy_points(per):
    def pr(kind, bar):
        cs = {"quiet": QUIET, "normal": NORMAL, "viral": VIRAL}[kind]
        return sum(1 for c in cs if per[c] >= bar) / len(cs)
    q = 12 * sum(pr("quiet", b) for b in (0.2, 0.4, 0.6))
    n = 6 * sum(pr("normal", b) for b in (0.2, 0.4, 0.6))
    v = 12 * sum(pr("viral", b) for b in (0.2, 0.4, 0.6))
    d = 10.0 * sum(1 for c in DEAD if per[c] >= 1.0) / len(DEAD)
    return q + n + v + d, (q, n, v, d)


def bar_profile(per):
    return (sum(1 for c in BO if per[c] >= 0.2),
            sum(1 for c in BO if per[c] >= 0.4),
            sum(1 for c in BO if per[c] >= 0.6))


def summarize(name, per):
    mean9 = sum(per[c] for c in BO) / 9.0
    mean12 = sum(per[c] for c in BO + DEAD) / 12.0
    pts, qnvd = proxy_points(per)
    bars = bar_profile(per)
    regr = {c: round(per[c] - V23[c], 4) for c in BO if per[c] < V23[c] - 1e-9}
    print("%-42s mean9=%.4f mean12=%.4f proxy=%.1f bars=%s q/n/v/d=%s regr=%s"
          % (name, mean9, mean12, pts, bars,
             "/".join(str(int(round(x))) for x in qnvd),
             regr if regr else "none"))
    print("     per-case:", {c: round(per[c], 4) for c in BO})
    return dict(name=name, mean9=round(mean9, 4), mean12=round(mean12, 4),
                proxy=pts, bars=bars,
                qnvd=[int(round(x)) for x in qnvd], per={c: round(per[c], 4) for c in BO},
                regressions=regr)


def build_all():
    return {cid: load_case(cid) for cid in CASES}
