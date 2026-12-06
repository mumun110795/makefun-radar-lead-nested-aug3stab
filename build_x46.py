"""Shared: build X46 = X43 + d1 exc (exc_cum, exc_l3, exc_z) per case.
d1 = drift from the case's own snapshot (established >=25000, median),
excdefs logic from Meguri's beat88 repo (ref6 definitions). Guards only
affect ex1 (7-day series, never scored); on p01-p12 all series are
14 days, so results are identical to the verbatim functions."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import h85lab as L


def drift_series_g(games):
    est = [g for g in games
           if g["visits"] >= 25000 and len(g.get("daily_visits") or []) >= 14]
    drift, sd = [], []
    for t in range(1, 14):
        rs = [g["daily_visits"][t] / g["daily_visits"][t - 1]
              for g in est if g["daily_visits"][t - 1] > 0]
        drift.append(float(np.median(rs)) if rs else 1.0)
        sd.append(float(np.std(rs)) if len(rs) > 1 else 0.5)
    return np.array(drift), np.array(sd)


def excess_feats_g(g, drift, sd):
    import math
    dv = g["daily_visits"]
    e_all, e_l3 = [], []
    for t in range(1, min(14, len(dv))):
        if dv[t - 1] <= 0:
            continue
        e = dv[t] / dv[t - 1] - drift[t - 1]
        e_all.append(e)
        if t >= 11:
            e_l3.append(e)
    n3 = len(e_l3)
    sd_l3 = float(np.mean(sd[10:13])) if len(sd) >= 13 else 0.5
    exc_l3 = float(np.sum(e_l3))
    exc_z = exc_l3 / max(sd_l3 * math.sqrt(max(n3, 1)), 1e-9)
    return (float(np.sum(e_all)), exc_l3, exc_z)


def build_all46():
    cases = L.build_all()
    for cid, case in cases.items():
        drift, sd = drift_series_g(case["games"])
        exc = np.array([excess_feats_g(g, drift, sd) for g in case["elig"]],
                       float)
        case["X46"] = np.hstack([case["X43"], exc])
    return cases
