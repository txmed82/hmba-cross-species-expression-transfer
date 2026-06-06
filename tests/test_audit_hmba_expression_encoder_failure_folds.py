from scripts.audit_hmba_expression_encoder_failure_folds import markdown_report, summarize_failed_folds


def test_failed_fold_summary_marks_unstable_donors_across_runs() -> None:
    reports = [
        {
            "checkpoint": "model_a.pt",
            "pair_results": [
                {
                    "pair": "Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full",
                    "summary": {"n_target_shuffle_candidates": 0},
                    "donor_fold_rows": [
                        {"fold": "d0", "decision": "candidate", "true_centered_auc": 0.80, "delta_vs_total": 0.16},
                        {"fold": "d1", "decision": "reject", "true_centered_auc": 0.76, "delta_vs_total": 0.10},
                    ],
                }
            ],
        },
        {
            "checkpoint": "model_b.pt",
            "pair_results": [
                {
                    "pair": "Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full",
                    "summary": {"n_target_shuffle_candidates": 1},
                    "donor_fold_rows": [
                        {"fold": "d0", "decision": "reject", "true_centered_auc": 0.78, "delta_vs_total": 0.12},
                        {"fold": "d1", "decision": "reject", "true_centered_auc": 0.77, "delta_vs_total": 0.11},
                    ],
                }
            ],
        },
    ]

    summary = summarize_failed_folds(reports, pair="Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full")

    assert summary["n_runs"] == 2
    assert summary["target_shuffle_clean_runs"] == 1
    assert summary["donors"]["d1"]["reject_count"] == 2
    assert summary["donors"]["d0"]["candidate_count"] == 1
    assert summary["donors"]["d0"]["reject_count"] == 1
    assert round(summary["donors"]["d1"]["mean_delta_vs_total"], 3) == 0.105


def test_markdown_report_lists_failed_donors() -> None:
    report = {
        "summary": {
            "pair": "Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full",
            "n_runs": 1,
            "target_shuffle_clean_runs": 1,
            "donors": {
                "d1": {
                    "candidate_count": 0,
                    "reject_count": 1,
                    "mean_true_centered_auc": 0.76,
                    "mean_delta_vs_total": 0.10,
                }
            },
        }
    }

    rendered = markdown_report(report)

    assert "Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full" in rendered
    assert "| d1 | 0 | 1 | 0.760 | 0.100 |" in rendered
