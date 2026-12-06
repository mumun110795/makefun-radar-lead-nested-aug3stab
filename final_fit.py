"""Lead prep: final-fit artifacts for the AUG3 build lane.
Fit on all 9 breakout cases (dead excluded, Final-B pattern):
  (a) AUG3-stab: stability selection lam=0.01 pi=0.8 B=50 -> kept set,
      refit logistic on kept. Seed sensitivity check (3 seeds).
  (b) AUG3 plain: refit logistic on all 46 features.
Reports in-sample (fit) proxy on all 12 cases + kept sets + weights."""
import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np
from build_x46 import build_all46
import h85lab as L
from stab46 import make_funcs

CASES_D = build_all46()
stable_kept46, scores46, score_of = make_funcs(CASES_D)

T0 = time.time()
out = {}
yt = np.concatenate([CASES_D[c]["y"] for c in L.BO])

for tag, seed0 in (("seedA", 20261206), ("seedB", 20261207), ("seedC", 20261208)):
    kept, freq = stable_kept46(L.BO, 0.01, seed0)
    per = {}
    for cid in L.BO + L.DEAD:
        per[cid] = 1.0 if cid in L.DEAD else score_of(
            cid, scores46(cid, L.BO, kept, 6000))
    r = L.summarize(f"AUG3-stab FINAL-FIT {tag}", per)
    out[tag] = {"kept": kept, "kept_n": len(kept), "summary": r}
    print(tag, "kept", len(kept), kept, "(%.0fs)" % (time.time() - T0), flush=True)

# AUG3 plain full fit
Xt = np.vstack([CASES_D[c]["X46"] for c in L.BO])
w, b, mu, sd = L.fit_logistic(Xt, yt, iters=6000)
per = {}
for cid in L.BO + L.DEAD:
    if cid in L.DEAD:
        per[cid] = 1.0
        continue
    case = CASES_D[cid]
    z = (case["X46"] - mu) / sd @ w + b
    s = (0.4 * L.pct_rank(case["hz"]) + 0.5 * L.pct_rank(z)
         + 0.1 * L.pct_rank(case["v23"]))
    per[cid] = L.dcg_score(L.picks_from_scores(case["ids"], s, case["pf"]),
                           case["bo"])
r = L.summarize("AUG3 plain FINAL-FIT", per)
out["aug3_plain"] = {"summary": r,
                     "weights": [round(float(x), 6) for x in w],
                     "bias": float(b),
                     "mu": [round(float(x), 6) for x in mu],
                     "sd": [round(float(x), 6) for x in sd]}

# weights for the primary seedA stab fit
kept = out["seedA"]["kept"]
Xt = np.vstack([CASES_D[c]["X46"][:, kept] for c in L.BO])
w, b, mu, sd = L.fit_logistic(Xt, yt, iters=6000)
out["seedA"]["weights"] = [round(float(x), 6) for x in w]
out["seedA"]["bias"] = float(b)
out["seedA"]["mu"] = [round(float(x), 6) for x in mu]
out["seedA"]["sd"] = [round(float(x), 6) for x in sd]
json.dump(out, open("final_fit.json", "w"), indent=1)
print("TOTAL %.1fs" % (time.time() - T0))
