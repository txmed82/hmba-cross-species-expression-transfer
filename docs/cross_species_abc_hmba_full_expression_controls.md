# ABC HMBA Full Expression Controls

- target claim: ABC HMBA full-expression cross-species candidates survive donor-heldout and ROI-negative controls
- feature family: source_selected_high_variance_full_expression_excluding_marker_panel
- decision: publication_control_candidate
- robust pairs tested: 3
- pairs passed controls: 3
- next action: Write the HMBA full-expression cross-species result package and add manuscript-grade figures.

| pair | decision | donor folds | donor candidates | donor fraction | target shuffle candidates | max target shuffle AUC |
|---|---|---:|---:|---:|---:|---:|
| Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full | donor_and_roi_control_passed | 10 | 10 | 1.000 | 0 | 0.498 |
| Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full | donor_and_roi_control_passed | 8 | 7 | 0.875 | 0 | 0.506 |
| Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full | donor_and_roi_control_passed | 7 | 7 | 1.000 | 0 | 0.514 |
