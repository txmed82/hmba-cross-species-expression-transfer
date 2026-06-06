from scripts.package_hmba_expression_encoder_panel import (
    compare_to_full_expression,
    summarize_ablation_reports,
    summarize_seed_reports,
)


def test_summarize_seed_reports_requires_all_pairs_in_all_seeds() -> None:
    reports = [
        {
            "summary": {"candidate_pairs": ["a", "b"]},
            "training": {"run_label": "seed_0"},
            "rows": [{"pair": "a", "decision": "candidate"}, {"pair": "b", "decision": "candidate"}],
        },
        {
            "summary": {"candidate_pairs": ["a"]},
            "training": {"run_label": "seed_1"},
            "rows": [{"pair": "a", "decision": "candidate"}, {"pair": "b", "decision": "reject"}],
        },
    ]

    summary = summarize_seed_reports(reports)

    assert summary["n_seeds"] == 2
    assert summary["robust_candidate_pairs"] == ["a"]
    assert summary["decision"] == "seed_robust_representation_candidate"


def test_summarize_ablation_reports_tracks_best_and_full_pass() -> None:
    reports = [
        {"training": {"run_label": "small"}, "summary": {"n_candidates": 1, "n_pairs": 3}},
        {"training": {"run_label": "big"}, "summary": {"n_candidates": 3, "n_pairs": 3}},
    ]

    summary = summarize_ablation_reports(reports)

    assert summary["best_run_label"] == "big"
    assert summary["all_pairs_candidate_run_labels"] == ["big"]


def test_compare_to_full_expression_pairs_embedding_rows_with_baseline() -> None:
    representation = {
        "rows": [
            {"pair": "a", "true_centered_auc": 0.9, "decision": "candidate"},
            {"pair": "b", "true_centered_auc": 0.7, "decision": "reject"},
        ]
    }
    baseline = {
        "pair_table": [
            {"pair": "a", "validation_true_auc": 0.85},
            {"pair": "b", "validation_true_auc": 0.8},
        ]
    }

    rows = compare_to_full_expression(representation, baseline)

    assert rows[0]["delta_embedding_minus_full_expression"] == 0.05
    assert rows[1]["delta_embedding_minus_full_expression"] == -0.1
