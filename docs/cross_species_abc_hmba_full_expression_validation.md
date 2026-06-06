# ABC HMBA Full Expression Validation

- target claim: ABC HMBA full aligned-expression human/macaque basal ganglia ROI transfer
- feature family: source_selected_high_variance_full_expression_excluding_marker_panel
- decision: full_expression_candidate
- ROI pairs scanned: 8
- transfer pairs evaluated: 16
- candidates: 8
- next action: Run seed sensitivity and donor/ROI negative controls for full-expression HMBA candidates.

| rank | ROI pair | pair | genes | true AUC | shuffle AUC | total AUC | delta shuffle | delta total | target0 | target1 | decision |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | CaT_vs_STH | Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | 512 | 0.834 | 0.456 | 0.663 | 0.378 | 0.172 | 0.830 | 0.825 | candidate |
| 2 | CaH_vs_STH | Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | 512 | 0.878 | 0.440 | 0.647 | 0.438 | 0.231 | 0.920 | 0.773 | candidate |
| 3 | CaH_vs_STH | Macaque_CaH_vs_STH_full->Human_CaH_vs_STH_full | 512 | 0.776 | 0.489 | 0.652 | 0.287 | 0.124 | 0.799 | 0.755 | candidate |
| 4 | CaT_vs_STH | Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | 512 | 0.885 | 0.353 | 0.627 | 0.532 | 0.258 | 0.750 | 0.916 | candidate |
| 5 | GPe_vs_PuC | Human_GPe_vs_PuC_full->Macaque_GPe_vs_PuC_full | 512 | 0.765 | 0.591 | 0.589 | 0.174 | 0.176 | 0.654 | 0.734 | candidate |
| 6 | GPe_vs_NAC | Macaque_GPe_vs_NAC_full->Human_GPe_vs_NAC_full | 512 | 0.612 | 0.487 | 0.536 | 0.125 | 0.076 | 0.644 | 0.675 | candidate |
| 7 | CaB_vs_GPe | Human_CaB_vs_GPe_full->Macaque_CaB_vs_GPe_full | 512 | 0.621 | 0.471 | 0.568 | 0.150 | 0.054 | 0.612 | 0.584 | candidate |
| 8 | CaH_vs_GPi | Macaque_CaH_vs_GPi_full->Human_CaH_vs_GPi_full | 512 | 0.767 | 0.515 | 0.712 | 0.252 | 0.055 | 0.780 | 0.557 | candidate |
| 9 | CaB_vs_SN | Human_CaB_vs_SN_full->Macaque_CaB_vs_SN_full | 512 | 0.518 | 0.502 | 0.520 | 0.016 | -0.002 | 0.684 | 0.658 | reject |
| 10 | CaH_vs_SN | Human_CaH_vs_SN_full->Macaque_CaH_vs_SN_full | 512 | 0.522 | 0.504 | 0.578 | 0.018 | -0.056 | 0.895 | 0.590 | reject |
| 11 | GPe_vs_NAC | Human_GPe_vs_NAC_full->Macaque_GPe_vs_NAC_full | 512 | 0.617 | 0.447 | 0.555 | 0.169 | 0.062 | 0.518 | 0.698 | reject |
| 12 | GPe_vs_PuC | Macaque_GPe_vs_PuC_full->Human_GPe_vs_PuC_full | 512 | 0.748 | 0.470 | 0.647 | 0.277 | 0.101 | 0.804 | 0.513 | reject |
| 13 | CaH_vs_GPi | Human_CaH_vs_GPi_full->Macaque_CaH_vs_GPi_full | 512 | 0.716 | 0.520 | 0.717 | 0.196 | -0.001 | 0.489 | 0.791 | reject |
| 14 | CaH_vs_SN | Macaque_CaH_vs_SN_full->Human_CaH_vs_SN_full | 512 | 0.768 | 0.504 | 0.617 | 0.264 | 0.151 | 0.897 | 0.457 | reject |
| 15 | CaB_vs_SN | Macaque_CaB_vs_SN_full->Human_CaB_vs_SN_full | 512 | 0.795 | 0.491 | 0.630 | 0.304 | 0.165 | 0.907 | 0.407 | reject |
| 16 | CaB_vs_GPe | Macaque_CaB_vs_GPe_full->Human_CaB_vs_GPe_full | 512 | 0.670 | 0.501 | 0.611 | 0.168 | 0.059 | 0.839 | 0.390 | reject |
