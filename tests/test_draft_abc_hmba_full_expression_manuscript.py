import argparse
import json
from pathlib import Path

from scripts.draft_abc_hmba_full_expression_manuscript import build_draft, markdown_report, write_outputs


def test_build_draft_turns_package_into_manuscript_sections(tmp_path: Path) -> None:
    package_path = tmp_path / "package.json"
    package_path.write_text(
        json.dumps(
            {
                "target_claim": "Human-macaque transfer.",
                "summary": {
                    "decision": "hmba_full_expression_publication_candidate_package",
                    "n_passed_pairs": 2,
                    "n_robust_pairs": 2,
                    "n_seeds": 10,
                },
                "methods_snapshot": {
                    "feature_family": "source_selected_high_variance_full_expression_excluding_marker_panel",
                    "excluded_marker_genes": ["DRD1", "DRD2"],
                    "negative_controls": ["source donor held out", "target ROI labels shuffled within donor"],
                },
                "pair_table": [
                    {
                        "pair": "Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full",
                        "roi_pair": "CaH_vs_STH",
                        "validation_true_auc": 0.878,
                        "validation_shuffle_auc": 0.440,
                        "validation_total_auc": 0.647,
                        "donor_folds": 10,
                        "donor_fold_candidate_fraction": 1.0,
                        "donor_fold_mean_true_auc": 0.863,
                        "target_shuffle_candidate_count": 0,
                        "target_shuffle_max_true_auc": 0.498,
                        "top_selected_genes": ["KCNIP4", "ST18"],
                    },
                    {
                        "pair": "Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full",
                        "roi_pair": "CaT_vs_STH",
                        "validation_true_auc": 0.885,
                        "validation_shuffle_auc": 0.353,
                        "validation_total_auc": 0.627,
                        "donor_folds": 8,
                        "donor_fold_candidate_fraction": 0.875,
                        "donor_fold_mean_true_auc": 0.864,
                        "target_shuffle_candidate_count": 0,
                        "target_shuffle_max_true_auc": 0.506,
                        "top_selected_genes": ["KCNIP4", "FGF14"],
                    },
                ],
                "seed_table": [{"seed": 0, "n_candidates": 8}, {"seed": 1, "n_candidates": 9}],
            }
        )
        + "\n"
    )

    draft = build_draft(argparse.Namespace(package=package_path))

    assert draft["summary"]["decision"] == "hmba_full_expression_manuscript_result_draft"
    assert draft["summary"]["n_result_pairs"] == 2
    assert "Human-macaque" in draft["title"]
    assert "not a trained neural foundation model" in draft["limitations"][0]
    assert any("target ROI labels shuffled" in line for line in draft["methods_notes"])
    assert any("CaH_vs_STH" in caption for caption in draft["figure_captions"])


def test_write_outputs_creates_markdown_and_json(tmp_path: Path) -> None:
    draft = {
        "title": "Human-macaque HMBA transfer",
        "summary": {"decision": "hmba_full_expression_manuscript_result_draft", "n_result_pairs": 1},
        "lead_result": "Lead result text.",
        "result_paragraphs": ["Result paragraph."],
        "methods_notes": ["Method note."],
        "figure_captions": ["Figure caption."],
        "limitations": ["Limitation."],
        "source_package": "package.json",
    }
    output_json = tmp_path / "draft.json"
    output_md = tmp_path / "draft.md"

    write_outputs(draft, output_json, output_md)

    assert output_json.exists()
    assert output_md.exists()
    rendered = markdown_report(draft)
    assert "Lead result text." in rendered
    assert "Figure caption." in rendered
