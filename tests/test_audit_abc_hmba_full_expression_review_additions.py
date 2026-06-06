import numpy as np

from scripts.audit_abc_hmba_full_expression_review_additions import (
    bootstrap_auc_ci,
    feature_count_summary,
    pca_knn_scores,
    target_only_donor_heldout_scores,
)


def test_bootstrap_auc_ci_contains_observed_auc() -> None:
    scores = np.asarray([0.1, 0.8, 0.2, 0.9])
    labels = np.asarray([0, 1, 0, 1])
    recording_ids = ["r0", "r0", "r1", "r1"]

    ci = bootstrap_auc_ci(scores, labels, recording_ids, n_bootstrap=50, seed=0)

    assert ci["auc"] == 1.0
    assert ci["ci_low"] <= ci["auc"] <= ci["ci_high"]


def test_target_only_donor_heldout_scores_scores_each_heldout_donor() -> None:
    x = np.asarray(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [1.0, 1.0],
            [1.1, 1.0],
            [0.0, 0.1],
            [1.0, 1.1],
        ],
        dtype=np.float64,
    )
    y = np.asarray([0, 0, 1, 1, 0, 1])
    recording_ids = ["d0", "d1", "d0", "d1", "d2", "d2"]

    scores = target_only_donor_heldout_scores(x, y, recording_ids, l2=0.1, min_train_per_class=1)

    assert scores.shape == (6,)
    assert np.all(np.isfinite(scores))
    assert scores[y > 0].mean() > scores[y == 0].mean()


def test_pca_knn_scores_separates_shifted_classes() -> None:
    source_x = np.asarray([[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [1.1, 1.0]], dtype=np.float64)
    source_y = np.asarray([0, 0, 1, 1])
    target_x = np.asarray([[0.0, 0.1], [1.2, 1.0]], dtype=np.float64)

    scores = pca_knn_scores(source_x, source_y, target_x, n_components=2, k=1)

    assert scores[1] > scores[0]


def test_feature_count_summary_counts_candidates() -> None:
    rows = [
        {"n_genes": 128, "decision": "candidate", "true_centered_auc": 0.8},
        {"n_genes": 128, "decision": "reject", "true_centered_auc": 0.6},
        {"n_genes": 256, "decision": "candidate", "true_centered_auc": 0.9},
    ]

    summary = feature_count_summary(rows)

    assert summary[128]["n_candidates"] == 1
    assert summary[128]["n_pairs"] == 2
    assert summary[256]["mean_auc"] == 0.9
