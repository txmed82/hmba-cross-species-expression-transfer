import numpy as np

from scripts.audit_abc_hmba_full_expression_controls import (
    control_decision,
    filter_selection_by_recording,
    markdown_report,
    parse_full_expression_pair,
    shuffle_labels_within_recording,
)
from scripts.audit_abc_hmba_full_expression_validation import ExpressionSelection


def test_parse_full_expression_pair_extracts_species_and_rois() -> None:
    parsed = parse_full_expression_pair("Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full")

    assert parsed == ("Human", "CaH", "STH", "Macaque", "CaH", "STH")


def test_filter_selection_by_recording_excludes_one_source_donor() -> None:
    selection = ExpressionSelection(
        name="Human_CaH_vs_STH_full",
        species="Homo sapiens",
        row_indices=np.asarray([10, 11, 12, 13]),
        y=np.asarray([0, 1, 0, 1]),
        recording_ids=["d1", "d1", "d2", "d2"],
    )

    filtered = filter_selection_by_recording(selection, excluded_recording="d1")

    assert filtered.row_indices.tolist() == [12, 13]
    assert filtered.y.tolist() == [0, 1]
    assert filtered.recording_ids == ["d2", "d2"]


def test_shuffle_labels_within_recording_preserves_per_donor_class_counts() -> None:
    y = np.asarray([0, 1, 1, 0, 0, 1])
    recording_ids = ["a", "a", "a", "b", "b", "b"]

    shuffled = shuffle_labels_within_recording(y, recording_ids, seed=1)

    for donor in {"a", "b"}:
        mask = np.asarray([value == donor for value in recording_ids])
        assert sorted(shuffled[mask].tolist()) == sorted(y[mask].tolist())


def test_control_decision_requires_donor_folds_and_negative_control() -> None:
    summary = control_decision(
        donor_fold_rows=[
            {"decision": "candidate"},
            {"decision": "candidate"},
        ],
        target_shuffle_rows=[
            {"decision": "reject"},
            {"decision": "reject"},
        ],
    )

    assert summary["decision"] == "donor_and_roi_control_passed"


def test_markdown_report_closes_control_table_rows() -> None:
    report = {
        "target_claim": "claim",
        "feature_family": "features",
        "summary": {
            "decision": "publication_control_candidate",
            "n_pairs": 1,
            "n_passed_pairs": 1,
            "next_action": "Write figures.",
        },
        "pair_results": [
            {
                "pair": "Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full",
                "summary": {
                    "decision": "donor_and_roi_control_passed",
                    "n_donor_folds": 10,
                    "n_donor_fold_candidates": 10,
                    "donor_fold_candidate_fraction": 1.0,
                    "n_target_shuffle_candidates": 0,
                    "max_target_shuffle_true_auc": 0.4982,
                },
            }
        ],
    }

    rendered = markdown_report(report)

    row = next(line for line in rendered.splitlines() if line.startswith("| Human_CaH"))
    assert row.endswith(" |")
    assert row.count("|") == 8
