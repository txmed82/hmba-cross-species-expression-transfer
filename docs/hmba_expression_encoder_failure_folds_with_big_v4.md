# HMBA Expression Encoder Failure Folds

- pair: `Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full`
- control runs: `5`
- target-shuffle-clean runs: `5` / `5`

## Runs

| run | checkpoint | donor candidates | donor folds | target shuffle candidates |
|---:|---|---:|---:|---:|
| 0 | `models/hmba_expression_encoder_big_v1.pt` | 4 | 7 | 0 |
| 1 | `models/hmba_expression_encoder_big_v2_donor_balanced_species_reg_w003.pt` | 4 | 7 | 0 |
| 2 | `models/hmba_expression_encoder_big_v2_donor_balanced_species_reg_w001.pt` | 3 | 7 | 0 |
| 3 | `models/hmba_expression_encoder_big_v3_donor_roi_contrastive.pt` | 6 | 7 | 0 |
| 4 | `models/hmba_expression_encoder_big_v4_donor_roi_contrastive_within_roi_species.pt` | 7 | 7 | 0 |

## Donors

| donor | candidates | rejects | mean AUC | mean delta total |
|---|---:|---:|---:|---:|
| Q19.26.010 | 5 | 0 | 0.811 | 0.159 |
| Q21.26.002 | 5 | 0 | 0.825 | 0.173 |
| Q21.26.010 | 3 | 2 | 0.799 | 0.147 |
| QM21.26.001 | 2 | 3 | 0.809 | 0.157 |
| QM21.26.003 | 1 | 4 | 0.811 | 0.159 |
| QM23.50.002 | 3 | 2 | 0.824 | 0.172 |
| QM23.50.003 | 5 | 0 | 0.815 | 0.164 |
