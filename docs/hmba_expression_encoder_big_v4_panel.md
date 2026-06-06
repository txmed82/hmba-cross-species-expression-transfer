# HMBA Expression Encoder Big Panel

- decision: `representation_second_paper_candidate`
- paper ready: `True`
- seed decision: `seed_robust_representation_candidate`
- controls decision: `representation_control_candidate`
- next action: Draft the representation-model follow-up preprint.

## Full-Expression Comparison

| pair | embedding AUC | full-expression AUC | delta | embedding decision |
|---|---:|---:|---:|---|
| Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | 0.905 | 0.878 | +0.027 | candidate |
| Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | 0.915 | 0.885 | +0.030 | candidate |
| Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | 0.844 | 0.834 | +0.010 | candidate |

## Ablations

| run | genes | embedding | hidden | candidates |
|---|---:|---:|---:|---:|
| None | 512 | 64 | 256 | 1/3 |
| ablation_mid_1024g_128d | 1024 | 128 | 512 | 2/3 |
| big_v1 | 2048 | 256 | 1024 | 3/3 |
| big_v3_donor_roi_contrastive | 2048 | 256 | 1024 | 3/3 |
| big_v4_donor_roi_contrastive_within_roi_species | 2048 | 256 | 1024 | 3/3 |
