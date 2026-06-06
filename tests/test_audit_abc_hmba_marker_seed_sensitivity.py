from scripts.audit_abc_hmba_marker_seed_sensitivity import summarize_seed_reports


def test_summarize_seed_reports_keeps_only_all_seed_candidates() -> None:
    reports = [
        {
            "seed": 0,
            "summary": {"n_candidates": 2},
            "best_rows": [
                {"pair": "Human_A_vs_B->Macaque_A_vs_B", "roi_pair": "A_vs_B", "decision": "candidate"},
                {"pair": "Macaque_A_vs_B->Human_A_vs_B", "roi_pair": "A_vs_B", "decision": "candidate"},
            ],
        },
        {
            "seed": 1,
            "summary": {"n_candidates": 1},
            "best_rows": [
                {"pair": "Human_A_vs_B->Macaque_A_vs_B", "roi_pair": "A_vs_B", "decision": "candidate"},
                {"pair": "Macaque_A_vs_B->Human_A_vs_B", "roi_pair": "A_vs_B", "decision": "reject"},
            ],
        },
    ]

    summary = summarize_seed_reports(reports)

    assert summary["decision"] == "seed_robust_hmba_marker_candidate"
    assert summary["robust_candidate_pairs"] == ["Human_A_vs_B->Macaque_A_vs_B"]
    assert summary["robust_candidate_roi_pairs"] == ["A_vs_B"]
