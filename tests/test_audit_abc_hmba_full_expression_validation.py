import numpy as np
import pandas as pd
from scipy import sparse

from scripts.audit_abc_hmba_full_expression_validation import (
    choose_source_variable_genes,
    compact_full_expression_row,
    merge_obs_with_hmba_labels,
    marker_seed_roi_pairs,
    summarize_rows,
)


def test_merge_obs_with_hmba_labels_adds_row_index_species_and_roi() -> None:
    obs = pd.DataFrame({"cell_label": ["c1"], "donor_label": ["H1"], "library_label": ["L1"]})
    library = pd.DataFrame(
        {"library_label": ["L1"], "donor_label": ["H1"], "region_of_interest_label": ["NAC"]}
    )
    donor = pd.DataFrame(
        {
            "donor_label": ["H1"],
            "species_genus": ["Human"],
            "species_scientific_name": ["Homo sapiens"],
        }
    )

    merged = merge_obs_with_hmba_labels(obs, library, donor)

    assert merged.loc[0, "row_idx"] == 0
    assert merged.loc[0, "species_genus"] == "Human"
    assert merged.loc[0, "region_of_interest_label"] == "NAC"


def test_choose_source_variable_genes_uses_source_matrix_and_excludes_marker_symbols() -> None:
    source = sparse.csr_matrix(
        np.asarray(
            [
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 2.0, 0.0, 4.0],
                [1.0, 3.0, 0.0, 8.0],
            ]
        )
    )
    gene_symbols = np.asarray(["KEEP_LOW", "KEEP_HIGH", "DRD1", "AQP4"], dtype=object)

    selected = choose_source_variable_genes(source, gene_symbols, n_genes=2, excluded_symbols={"DRD1", "AQP4"})

    assert selected.tolist() == [1, 0]


def test_summarize_rows_reports_full_expression_candidate() -> None:
    rows = [
        compact_full_expression_row(
            {
                "source": "Human_NAC_vs_STH_full",
                "target": "Macaque_NAC_vs_STH_full",
                "decision": "candidate",
                "true_centered_auc": 0.7,
                "shuffle_centered_auc": 0.5,
                "total_centered_auc": 0.52,
                "delta_vs_shuffle": 0.2,
                "delta_vs_total": 0.18,
                "true_vs_shuffle": {
                    "target0_improved_fraction": 0.7,
                    "target1_improved_fraction": 0.8,
                },
                "n_train_samples": 100,
                "n_eval_samples": 100,
            },
            roi0="NAC",
            roi1="STH",
            n_genes=256,
        )
    ]

    summary = summarize_rows(rows, n_roi_pairs=1)

    assert summary["decision"] == "full_expression_candidate"
    assert summary["n_candidates"] == 1
    assert summary["candidate_roi_pairs"] == ["NAC_vs_STH"]


def test_marker_seed_roi_pairs_reads_robust_candidate_roi_pairs() -> None:
    report = {"summary": {"robust_candidate_roi_pairs": ["NAC_vs_STH", "CaB_vs_GPe"]}}

    assert marker_seed_roi_pairs(report) == [("NAC", "STH"), ("CaB", "GPe")]
