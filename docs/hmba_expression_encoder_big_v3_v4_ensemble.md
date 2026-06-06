# HMBA Expression Encoder Ensemble

- decision: `ensemble_representation_candidate`
- nominal candidates: `3` / `3`
- control passed pairs: `3` / `3`

## Nominal Transfer

| pair | decision | AUC | delta shuffle | delta total |
|---|---|---:|---:|---:|
| Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | candidate | 0.906 | +0.430 | +0.241 |
| Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | candidate | 0.917 | +0.534 | +0.219 |
| Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | candidate | 0.849 | +0.238 | +0.167 |

## Controls

| pair | decision | donor candidates | donor folds | target shuffle candidates |
|---|---|---:|---:|---:|
| Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | representation_controls_passed | 10 | 10 | 0 |
| Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | representation_controls_passed | 8 | 8 | 0 |
| Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | representation_controls_passed | 7 | 7 | 0 |
