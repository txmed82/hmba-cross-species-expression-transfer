from scripts.package_hmba_expression_encoder_model_selection import rank_candidates, selection_decision


def test_rank_candidates_prefers_macaque_to_human_donor_fraction() -> None:
    candidates = [
        {
            "label": "old",
            "train": {"summary": {"n_candidates": 3, "n_pairs": 3}},
            "controls": {
                "summary": {"n_passed_pairs": 3, "n_pairs": 3},
                "pair_results": [
                    {
                        "pair": "Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full",
                        "summary": {"donor_fold_candidate_fraction": 0.857, "n_target_shuffle_candidates": 0},
                    }
                ],
            },
        },
        {
            "label": "new",
            "train": {"summary": {"n_candidates": 3, "n_pairs": 3}},
            "controls": {
                "summary": {"n_passed_pairs": 3, "n_pairs": 3},
                "pair_results": [
                    {
                        "pair": "Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full",
                        "summary": {"donor_fold_candidate_fraction": 1.0, "n_target_shuffle_candidates": 0},
                    }
                ],
            },
        },
    ]

    ranked = rank_candidates(candidates)

    assert ranked[0]["label"] == "new"
    assert ranked[0]["score"]["macaque_to_human_donor_fraction"] == 1.0


def test_selection_decision_requires_nominal_and_control_candidates() -> None:
    selected = {
        "score": {
            "nominal_fraction": 1.0,
            "control_fraction": 1.0,
            "macaque_to_human_donor_fraction": 1.0,
            "target_shuffle_candidates": 0,
        }
    }

    assert selection_decision(selected) == "paper_ready_model_selected"

    selected["score"]["target_shuffle_candidates"] = 1
    assert selection_decision(selected) == "no_paper_ready_model"
