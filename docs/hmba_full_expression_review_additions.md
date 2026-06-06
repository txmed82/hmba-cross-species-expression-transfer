# HMBA Full-Expression Review Additions

- decision: `review_additions_complete`
- pairs: `3`

## Primary Baselines

| pair | genes | source-frozen AUC | target-only AUC | source-target delta | PCA+kNN AUC | total AUC | delta total CI |
|---|---:|---:|---:|---:|---:|---:|---|
| Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | 512 | 0.878 | 0.901 | -0.023 | 0.896 | 0.647 | 0.214..0.247 |
| Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | 512 | 0.885 | 0.896 | -0.011 | 0.887 | 0.627 | 0.241..0.277 |
| Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | 512 | 0.834 | 0.861 | -0.027 | 0.853 | 0.663 | 0.157..0.189 |

## Feature Count Robustness

| genes | candidates | pairs | mean AUC | mean delta total |
|---:|---:|---:|---:|---:|
| 128 | 3 | 3 | 0.863 | 0.179 |
| 256 | 3 | 3 | 0.875 | 0.209 |
| 512 | 3 | 3 | 0.866 | 0.220 |
| 1024 | 3 | 3 | 0.858 | 0.249 |

## Composition Proxy

| pair | target centroid AUC | pseudobulk centroid AUC | source minus centroid |
|---|---:|---:|---:|
| Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | 0.648 | 0.920 | +0.230 |
| Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | 0.629 | 0.967 | +0.257 |
| Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | 0.663 | 0.976 | +0.171 |
