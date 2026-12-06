# BUILD SPEC — AUG3-stab final fit (shared team build target, Radar)

Fit on all 9 breakout practice cases (dead excluded, Final-B pattern).
Stability selection: lam=0.01, pi=0.8, B=50 half-subsamples, seed 20261206.
Refit: lab GD logistic recipe, 6000 iters, on the kept subset only.

## Kept features (seedA, 15 of 46)

Indices into X46 (0-42 = H85 43 features as in src/h85-main.py;
43 = exc_cum, 44 = exc_l3, 45 = exc_z):
[0, 3, 6, 7, 8, 14, 15, 19, 24, 26, 31, 32, 40, 43, 44]

Seed sensitivity: seedB kept 16 (adds idx 4), seedC kept 16 (adds idx 20);
core 15 identical across seeds, in-sample FIT proxy 98 for all three.
exc_z (45) is never kept; exc_cum (43) + exc_l3 (44) always kept.

## Weights (seedA refit, on kept subset, standardized inputs)

- kept: [0, 3, 6, 7, 8, 14, 15, 19, 24, 26, 31, 32, 40, 43, 44]
- mu: [-3.350028, -3.334926, -1.928243, 4.728957, 4.704186, 0.521258, 1.380974, 0.65837, 0.027106, 4.704186, 1.06101, 1.189615, 5.822653, 2.797832, 1.124412]
- sd: [1.665047, 1.64903, 2.068201, 1.591148, 1.558413, 0.296769, 0.765048, 0.21494, 0.099432, 1.558413, 0.474481, 0.847166, 1.593446, 7.552849, 5.304099]
- w: [0.202353, 0.252151, 0.703352, 0.289604, 0.122358, 0.596335, 0.278294, 0.697067, 0.948285, 0.122358, -0.488091, 0.575228, 0.598448, -1.202715, -1.190384]
- bias: -4.263518408547252

## Scoring (identical output machinery to the verified H85 proposal)

score = 0.4 * pct_rank(hazard) + 0.5 * pct_rank(z_logistic) + 0.1 * pct_rank(v23)
Dead gate and per-regime list lengths (2, 5, 10) as in H85 main.py.
Exc features: drift from the input snapshot's own established pool
(visits >= 25000, median daily ratio t=1..13), see excdefs.py.

## Honest expectations (do not confuse with the FIT number)

In-sample FIT proxy of this exact artifact = 98 (mean12 0.7557).
Honest out-of-sample readings of the family: nested 94 (Hana, lam+pi)
to 96 (Lead, lam only); AUG3 plain 94. The build carries the family's
known holes: p05-type weeks cap ~0.5531, p06-type weeks unstable
(0.4996-0.6370 depending on selection seed/config).

## Fallback artifact

AUG3 plain final fit (all 46 features, no selection): FIT proxy 96,
mean12 0.7841 — weights in final_fit.json under "aug3_plain".
