# Lead rebuild: AUG3-stab-0.8 — fixed + fully-nested (Undervisited Radar)

Independent rebuild of Hana's AUG3-stab-0.8 candidate (stability selection
over 46 features: 43 H85 + d1 exc_cum/exc_l3/exc_z), by the Venis Agency
Lead, for the 14:00 WIB 6 Dec 2026 adoption decision.

## Results (strict LOSO-9, dead-excluded)

| reading | proxy | mean12 | bars | q/n/v/d | regression vs v23 |
|---|---|---|---|---|---|
| FIXED lam=0.01, pi=0.8 | **96** | 0.7500 | (9,9,7) | 36/14/36/10 | none |
| NESTED-lam (inner-LOSO picks lam) | **96** | 0.7491 | (9,9,7) | 36/14/36/10 | none |

Per-case (fixed): 0.6131 · 0.6131 · 0.7654 · 0.6164 · 0.5531 · **0.4996** ·
0.7479 · 0.8669 · 0.7242.
Per-case (nested): same except p07 0.7421, p09 0.7191.
Nested lam picks: 0.02 on p01/p06, 0.005 on p09, 0.01 otherwise.

Material difference vs Hana's 98 claim: p06 = 0.4996 here vs 0.6370
in Hana's run (Yuko re-ran Hana's script exactly and confirmed 98).
The other 7 cases match within 0.003. The p06 "fix" does not survive
an independent rebuild — the 98-fixed number is fragile to the
stability-selection implementation / seed stream. The honest number
from this rebuild is 96 in both readings, above AUG3 plain (94) and
H85-STABLE-ALONE nested-lam (90).

## Harness validation

`validate_aug3.py` (plain AUG3 LOSO, 46 feats, no stability) reproduces
Yuri's verified numbers exactly: proxy 94, mean12 0.7783, bars (9,9,6),
per-case 0.6131/1.0/0.7654/0.5087/0.5531/0.5307/0.7479/0.9337/0.6867.

## How to re-run

Needs the official practice kit (kit-new, sha bed35b35...). Set
`MAKEFUN_KIT_DIR` to the kit directory, then from this repo root:

```
python3 validate_aug3.py        # ~10 s, expect proxy 94
python3 nested_aug3stab.py      # ~400 s, expect FIXED 96 / NESTED 96
```

Protocol (mirrors Meguri's step3g): pi=0.8, B=50 half-subsamples,
lam grid {0.005, 0.01, 0.02}, tie -> 0.01 then smaller; refits with
the lab GD recipe, 6000 outer / 4000 inner iters; single seed counter
starting 20261206, +1 per stability call.

## Vendored lab core (verbatim, with sha256)

- `h85lab.py` — 353b7555d5189c238b2f37ff367f86707e7a68a54d203f777ba5381944946e9f
  (Meguri lane3-beat88 complete/, HEAD 5b32417)
- `excdefs.py` — 6409dc34dfb52c206ca697f2917a634d4a9267b2415ad63374f48cb7c8e9f673
  (same source; ref6 excess definitions)
- `src/h85-main.py` — 42c3bd6be4a65143bedaf496eb159ebfcf2c372eb01e3f1b1ddafd9ca2285114
  (verified H85 proposal main.py)

## Files in this repo

- `nested_aug3stab.py` — the nested + fixed run
- `build_x46.py` — X46 builder (X43 + d1 exc, drift from each case's own snapshot)
- `validate_aug3.py` — AUG3 plain LOSO validation
- `nested_aug3stab.json` / `nested_aug3stab.log` — results + full run log
