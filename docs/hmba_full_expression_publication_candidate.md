# HMBA Full-Expression Publication Candidate

Target claim: Human-macaque basal-ganglia ROI identity transfers across species from source-selected full HMBA expression features after marker-gene exclusion.

## Decision

- decision: `hmba_full_expression_publication_candidate_package`
- passed control pairs: `3`
- seed-robust pairs: `3` across `10` seeds
- next action: Draft the HMBA result section and assemble manuscript figures around these package tables.

## Passed Pairs

| pair | ROI pair | validation AUC | shuffle AUC | total AUC | donor folds | donor mean AUC | target-shuffle max AUC | top selected genes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | CaH_vs_STH | 0.878 | 0.440 | 0.647 | 10 | 0.863 | 0.498 | KCNIP4, ST18, GPC5, FGF14, RBFOX1, ROBO2, SNTG1, CSMD1, DGKB, LRRTM4 |
| Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | CaT_vs_STH | 0.885 | 0.353 | 0.627 | 8 | 0.864 | 0.506 | KCNIP4, FGF14, RBFOX1, OPCML, ST18, LRRTM4, CSMD1, SNTG1, PLCB1, RIMS2 |
| Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | CaT_vs_STH | 0.834 | 0.456 | 0.663 | 7 | 0.831 | 0.514 | RBFOX1, PDE10A, NRXN3, GPC5, CNTNAP2, RYR2, FGF14, ROBO2, KCNIP4, NRG1 |

## Seed Counts

| seed | candidates |
|---:|---:|
| 0 | 8 |
| 1 | 9 |
| 2 | 6 |
| 3 | 9 |
| 4 | 9 |
| 5 | 10 |
| 6 | 7 |
| 7 | 8 |
| 8 | 8 |
| 9 | 8 |
