# HMBA Expression Encoder big_v4_donor_roi_contrastive_within_roi_species

- decision: `embedding_transfer_candidate`
- training loss: `37.5654` -> `7.6550`
- embedding dim: `256`
- selected genes: `2048`
- training rows: `24000`
- device: `mps`
- balance mode: `donor_roi`
- ROI contrastive weight: `0.05`
- species regularization mode: `within_roi`
- species regularization weight: `0.01`
- candidate directions: `3` / `3`

| pair | decision | embedding AUC | shuffle AUC | total-control AUC | delta shuffle | delta total |
|---|---|---:|---:|---:|---:|---:|
| Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | candidate | 0.905 | 0.542 | 0.679 | +0.363 | +0.226 |
| Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | candidate | 0.915 | 0.426 | 0.713 | +0.489 | +0.202 |
| Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | candidate | 0.844 | 0.610 | 0.660 | +0.234 | +0.184 |
