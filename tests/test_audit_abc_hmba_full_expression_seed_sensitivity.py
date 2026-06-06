from scripts.audit_abc_hmba_full_expression_seed_sensitivity import (
    full_expression_candidate_roi_pairs,
    summarize_seed_reports,
)


def test_full_expression_candidate_roi_pairs_reads_candidate_rois() -> None:
    report = {"summary": {"candidate_roi_pairs": ["CaH_vs_STH", "CaT_vs_STH"]}}

    assert full_expression_candidate_roi_pairs(report) == [("CaH", "STH"), ("CaT", "STH")]


def test_summarize_seed_reports_requires_all_seed_candidates() -> None:
    reports = [
        {
            "seed": 0,
            "summary": {"n_candidates": 2},
            "best_rows": [
                {"pair": "Human_A_vs_B_full->Macaque_A_vs_B_full", "roi_pair": "A_vs_B", "decision": "candidate"},
                {"pair": "Macaque_A_vs_B_full->Human_A_vs_B_full", "roi_pair": "A_vs_B", "decision": "candidate"},
            ],
        },
        {
            "seed": 1,
            "summary": {"n_candidates": 1},
            "best_rows": [
                {"pair": "Human_A_vs_B_full->Macaque_A_vs_B_full", "roi_pair": "A_vs_B", "decision": "candidate"},
                {"pair": "Macaque_A_vs_B_full->Human_A_vs_B_full", "roi_pair": "A_vs_B", "decision": "reject"},
            ],
        },
    ]

    summary = summarize_seed_reports(reports)

    assert summary["decision"] == "seed_robust_full_expression_candidate"
    assert summary["robust_candidate_pairs"] == ["Human_A_vs_B_full->Macaque_A_vs_B_full"]
    assert summary["robust_candidate_roi_pairs"] == ["A_vs_B"]
