import numpy as np

from scripts.audit_abc_hmba_full_expression_validation import ExpressionSelection
from scripts.audit_hmba_expression_encoder_controls import (
    filter_embeddings_by_recording,
    representation_control_decision,
    shuffle_selection_labels_within_recording,
)


def test_filter_embeddings_by_recording_filters_selection_and_embedding_rows() -> None:
    selection = ExpressionSelection(
        name="Human_CaT_vs_STH_repr",
        species="Homo sapiens",
        row_indices=np.asarray([10, 11, 12, 13]),
        y=np.asarray([0, 1, 0, 1]),
        recording_ids=["d1", "d1", "d2", "d2"],
    )
    embeddings = np.arange(8, dtype=np.float32).reshape(4, 2)

    filtered_selection, filtered_embeddings = filter_embeddings_by_recording(
        selection,
        embeddings,
        excluded_recording="d1",
    )

    assert filtered_selection.row_indices.tolist() == [12, 13]
    assert filtered_selection.y.tolist() == [0, 1]
    assert filtered_selection.recording_ids == ["d2", "d2"]
    np.testing.assert_array_equal(filtered_embeddings, embeddings[2:])


def test_shuffle_selection_labels_within_recording_preserves_counts() -> None:
    selection = ExpressionSelection(
        name="Macaque_CaT_vs_STH_repr",
        species="Macaca mulatta",
        row_indices=np.asarray([0, 1, 2, 3, 4, 5]),
        y=np.asarray([0, 1, 1, 0, 0, 1]),
        recording_ids=["a", "a", "a", "b", "b", "b"],
    )

    shuffled = shuffle_selection_labels_within_recording(selection, seed=7)

    for donor in {"a", "b"}:
        mask = np.asarray([value == donor for value in selection.recording_ids])
        assert sorted(shuffled.y[mask].tolist()) == sorted(selection.y[mask].tolist())


def test_representation_control_decision_requires_donor_fraction_and_negative_shuffle() -> None:
    summary = representation_control_decision(
        donor_fold_rows=[{"decision": "candidate"}, {"decision": "candidate"}, {"decision": "reject"}],
        target_shuffle_rows=[{"decision": "reject", "true_centered_auc": 0.51}],
    )

    assert summary["decision"] == "representation_controls_passed"
    assert summary["donor_fold_candidate_fraction"] == 2 / 3

    failed = representation_control_decision(
        donor_fold_rows=[{"decision": "candidate"}],
        target_shuffle_rows=[{"decision": "candidate", "true_centered_auc": 0.7}],
    )

    assert failed["decision"] == "representation_controls_failed"
