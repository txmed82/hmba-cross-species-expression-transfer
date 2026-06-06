# ABC HMBA Aligned Marker Transfer

- target claim: ABC HMBA aligned human/macaque basal ganglia ROI transfer from marker expression
- feature family: seven_marker_expression_plus_marker_total_control
- decision: candidate
- ROI pairs scanned: 91
- transfer pairs evaluated: 182
- candidates: 50
- next action: Run seed sensitivity and full aligned expression validation for HMBA marker candidates.

| rank | ROI pair | pair | true AUC | shuffle AUC | total AUC | delta shuffle | delta total | target0 | target1 | decision |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | NAC_vs_STH | Macaque_NAC_vs_STH->Human_NAC_vs_STH | 0.749 | 0.425 | 0.529 | 0.324 | 0.220 | 0.798 | 0.788 | candidate |
| 2 | PuPV_vs_STH | Macaque_PuPV_vs_STH->Human_PuPV_vs_STH | 0.717 | 0.441 | 0.492 | 0.276 | 0.226 | 0.753 | 0.796 | candidate |
| 3 | GPi_vs_NAC | Human_GPi_vs_NAC->Macaque_GPi_vs_NAC | 0.796 | 0.681 | 0.704 | 0.115 | 0.092 | 0.723 | 0.795 | candidate |
| 4 | GPi_vs_NAC | Macaque_GPi_vs_NAC->Human_GPi_vs_NAC | 0.718 | 0.601 | 0.550 | 0.117 | 0.168 | 0.800 | 0.698 | candidate |
| 5 | NAC_vs_STH | Human_NAC_vs_STH->Macaque_NAC_vs_STH | 0.714 | 0.503 | 0.613 | 0.211 | 0.101 | 0.814 | 0.690 | candidate |
| 6 | CaT_vs_STH | Macaque_CaT_vs_STH->Human_CaT_vs_STH | 0.711 | 0.441 | 0.521 | 0.269 | 0.190 | 0.682 | 0.796 | candidate |
| 7 | PuPV_vs_SN | Macaque_PuPV_vs_SN->Human_PuPV_vs_SN | 0.674 | 0.479 | 0.522 | 0.196 | 0.153 | 0.753 | 0.670 | candidate |
| 8 | CaB_vs_SN | Macaque_CaB_vs_SN->Human_CaB_vs_SN | 0.715 | 0.639 | 0.501 | 0.076 | 0.214 | 0.670 | 0.740 | candidate |
| 9 | CaH_vs_STH | Human_CaH_vs_STH->Macaque_CaH_vs_STH | 0.759 | 0.352 | 0.430 | 0.407 | 0.329 | 0.666 | 0.835 | candidate |
| 10 | CaB_vs_STH | Human_CaB_vs_STH->Macaque_CaB_vs_STH | 0.593 | 0.452 | 0.484 | 0.141 | 0.108 | 0.663 | 0.693 | candidate |
| 11 | PuC_vs_SN | Macaque_PuC_vs_SN->Human_PuC_vs_SN | 0.731 | 0.473 | 0.477 | 0.258 | 0.254 | 0.731 | 0.663 | candidate |
| 12 | GPi_vs_PuPV | Macaque_GPi_vs_PuPV->Human_GPi_vs_PuPV | 0.711 | 0.479 | 0.543 | 0.231 | 0.167 | 0.800 | 0.653 | candidate |
| 13 | CaH_vs_GPi | Human_CaH_vs_GPi->Macaque_CaH_vs_GPi | 0.730 | 0.634 | 0.456 | 0.095 | 0.274 | 0.651 | 0.886 | candidate |
| 14 | CaT_vs_SN | Macaque_CaT_vs_SN->Human_CaT_vs_SN | 0.625 | 0.543 | 0.492 | 0.082 | 0.134 | 0.716 | 0.646 | candidate |
| 15 | PuR_vs_STH | Human_PuR_vs_STH->Macaque_PuR_vs_STH | 0.769 | 0.493 | 0.467 | 0.276 | 0.301 | 0.643 | 0.889 | candidate |
| 16 | NAC_vs_VeP | Human_NAC_vs_VeP->Macaque_NAC_vs_VeP | 0.563 | 0.497 | 0.495 | 0.066 | 0.068 | 0.771 | 0.637 | candidate |
| 17 | NAC_vs_SN | Macaque_NAC_vs_SN->Human_NAC_vs_SN | 0.638 | 0.444 | 0.506 | 0.194 | 0.131 | 0.815 | 0.634 | candidate |
| 18 | GPi_vs_PuR | Human_GPi_vs_PuR->Macaque_GPi_vs_PuR | 0.828 | 0.678 | 0.392 | 0.150 | 0.435 | 0.926 | 0.629 | candidate |
| 19 | PuR_vs_VeP | Human_PuR_vs_VeP->Macaque_PuR_vs_VeP | 0.557 | 0.496 | 0.480 | 0.060 | 0.076 | 0.622 | 0.829 | candidate |
| 20 | CaB_vs_GPi | Human_CaB_vs_GPi->Macaque_CaB_vs_GPi | 0.717 | 0.586 | 0.523 | 0.131 | 0.193 | 0.621 | 0.764 | candidate |
| 21 | GPi_vs_PuR | Macaque_GPi_vs_PuR->Human_GPi_vs_PuR | 0.723 | 0.647 | 0.495 | 0.076 | 0.227 | 0.808 | 0.620 | candidate |
| 22 | GPe_vs_PuC | Human_GPe_vs_PuC->Macaque_GPe_vs_PuC | 0.636 | 0.587 | 0.441 | 0.050 | 0.196 | 0.642 | 0.614 | candidate |
| 23 | PuC_vs_STH | Human_PuC_vs_STH->Macaque_PuC_vs_STH | 0.702 | 0.657 | 0.443 | 0.045 | 0.259 | 0.614 | 0.891 | candidate |
| 24 | PuR_vs_SN | Macaque_PuR_vs_SN->Human_PuR_vs_SN | 0.625 | 0.470 | 0.462 | 0.155 | 0.163 | 0.609 | 0.755 | candidate |
| 25 | CaH_vs_SN | Macaque_CaH_vs_SN->Human_CaH_vs_SN | 0.688 | 0.464 | 0.488 | 0.224 | 0.200 | 0.606 | 0.755 | candidate |
| 26 | GPi_vs_PuC | Human_GPi_vs_PuC->Macaque_GPi_vs_PuC | 0.810 | 0.454 | 0.417 | 0.356 | 0.393 | 0.926 | 0.598 | candidate |
| 27 | CaB_vs_GPe | Macaque_CaB_vs_GPe->Human_CaB_vs_GPe | 0.615 | 0.559 | 0.528 | 0.056 | 0.087 | 0.607 | 0.598 | candidate |
| 28 | GPe_vs_STH | Macaque_GPe_vs_STH->Human_GPe_vs_STH | 0.587 | 0.467 | 0.497 | 0.120 | 0.090 | 0.621 | 0.596 | candidate |
| 29 | CaH_vs_STH | Macaque_CaH_vs_STH->Human_CaH_vs_STH | 0.699 | 0.486 | 0.521 | 0.213 | 0.178 | 0.592 | 0.883 | candidate |
| 30 | CaT_vs_GPi | Macaque_CaT_vs_GPi->Human_CaT_vs_GPi | 0.679 | 0.512 | 0.507 | 0.167 | 0.171 | 0.592 | 0.801 | candidate |
