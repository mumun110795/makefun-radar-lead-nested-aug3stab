"""Excess-growth definitions, verbatim logic from ref6.py
(drift_series / excess_feats / d2_drift_ref / exc_smap). No side effects."""
import math

import numpy as np

EXC_NAMES = ["exc_cum", "exc_l3", "exc_z", "exc_cum_mean", "exc_l3_mean"]


def drift_series(games):
    est = [g for g in games if g["visits"] >= 25000]
    drift, sd = [], []
    for t in range(1, 14):
        rs = [g["daily_visits"][t] / g["daily_visits"][t - 1]
              for g in est if g["daily_visits"][t - 1] > 0]
        drift.append(float(np.median(rs)) if rs else 1.0)
        sd.append(float(np.std(rs)) if len(rs) > 1 else 0.5)
    return np.array(drift), np.array(sd)


def excess_feats(g, drift, sd):
    dv = g["daily_visits"]
    e_all, e_l3 = [], []
    for t in range(1, 14):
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
    return (float(np.sum(e_all)), exc_l3, exc_z,
            float(np.mean(e_all)) if e_all else 0.0,
            float(np.mean(e_l3)) if e_l3 else 0.0)
