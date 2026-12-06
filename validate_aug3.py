"""Validation: plain AUG3 LOSO (46 feats, no stability) must reproduce
Yuri's verified numbers: proxy 94, mean12 0.7783, bars (9,9,6),
per-case 0.6131/1.0/0.7654/0.5087/0.5531/0.5307/0.7479/0.9337/0.6867."""
import sys
sys.path.insert(0, ".")
import numpy as np
from build_x46 import build_all46
import h85lab as L

CASES_D = build_all46()


def score_of(cid, s):
    picks = L.picks_from_scores(CASES_D[cid]["ids"], s, CASES_D[cid]["pf"])
    return L.dcg_score(picks, CASES_D[cid]["bo"])


per = {}
for held in L.BO:
    tr = [c for c in L.BO if c != held]
    Xt = np.vstack([CASES_D[c]["X46"] for c in tr])
    yt = np.concatenate([CASES_D[c]["y"] for c in tr])
    w, b, mu, sd = L.fit_logistic(Xt, yt, iters=6000)
    case = CASES_D[held]
    z = (case["X46"] - mu) / sd @ w + b
    s = (0.4 * L.pct_rank(case["hz"]) + 0.5 * L.pct_rank(z)
         + 0.1 * L.pct_rank(case["v23"]))
    per[held] = score_of(held, s)
for d in L.DEAD:
    per[d] = 1.0
L.summarize("AUG3 plain LOSO (Lead validation)", per)
