import argparse
import json
from pathlib import Path

from scripts.package_abc_hmba_full_expression_publication_candidate import (
    build_package,
    markdown_report,
    write_outputs,
)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n")


def test_build_package_summarizes_passed_controls_and_validation_rows(tmp_path: Path) -> None:
    validation = tmp_path / "validation.json"
    seed = tmp_path / "seed.json"
    controls = tmp_path / "controls.json"
    pair = "Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full"
    write_json(
        validation,
        {
            "summary": {"decision": "full_expression_candidate"},
            "best_rows": [
                {
                    "pair": pair,
                    "roi_pair": "CaH_vs_STH",
                    "decision": "candidate",
                    "true_centered_auc": 0.88,
                    "shuffle_centered_auc": 0.44,
                    "total_centered_auc": 0.65,
                    "delta_vs_shuffle": 0.44,
                    "delta_vs_total": 0.23,
                    "balanced_target_improvement": 0.77,
                    "n_genes": 512,
                    "selected_gene_symbols": ["KCNIP4", "ST18", "GPC5"],
                }
            ],
        },
    )
    write_json(
        seed,
        {
            "summary": {
                "decision": "seed_robust_full_expression_candidate",
                "n_seeds": 10,
                "robust_candidate_pairs": [pair],
                "per_seed_candidates": [{"seed": 0, "n_candidates": 8}, {"seed": 1, "n_candidates": 9}],
            }
        },
    )
    write_json(
        controls,
        {
            "summary": {"decision": "publication_control_candidate", "passed_pairs": [pair]},
            "pair_results": [
                {
                    "pair": pair,
                    "summary": {
                        "decision": "donor_and_roi_control_passed",
                        "n_donor_folds": 2,
                        "n_donor_fold_candidates": 2,
                        "donor_fold_candidate_fraction": 1.0,
                        "n_target_shuffle_candidates": 0,
                        "max_target_shuffle_true_auc": 0.50,
                    },
                    "donor_fold_rows": [
                        {"true_centered_auc": 0.86},
                        {"true_centered_auc": 0.90},
                    ],
                    "target_shuffle_rows": [{"true_centered_auc": 0.50}],
                }
            ],
        },
    )

    package = build_package(argparse.Namespace(validation=validation, seed_sensitivity=seed, controls=controls))

    assert package["summary"]["decision"] == "hmba_full_expression_publication_candidate_package"
    assert package["summary"]["n_passed_pairs"] == 1
    row = package["pair_table"][0]
    assert row["pair"] == pair
    assert row["validation_true_auc"] == 0.88
    assert row["donor_fold_mean_true_auc"] == 0.88
    assert row["target_shuffle_candidate_count"] == 0
    assert row["top_selected_genes"] == ["KCNIP4", "ST18", "GPC5"]


def test_write_outputs_creates_markdown_csv_and_svg(tmp_path: Path) -> None:
    package = {
        "target_claim": "Human-macaque full-expression transfer.",
        "summary": {
            "decision": "hmba_full_expression_publication_candidate_package",
            "n_passed_pairs": 1,
            "n_robust_pairs": 1,
            "n_seeds": 2,
            "robust_pairs": ["Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full"],
            "next_action": "Draft results.",
        },
        "pair_table": [
            {
                "pair": "Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full",
                "roi_pair": "CaH_vs_STH",
                "validation_true_auc": 0.88,
                "validation_shuffle_auc": 0.44,
                "validation_total_auc": 0.65,
                "delta_vs_shuffle": 0.44,
                "delta_vs_total": 0.23,
                "balanced_target_improvement": 0.77,
                "donor_folds": 2,
                "donor_fold_candidate_fraction": 1.0,
                "donor_fold_mean_true_auc": 0.88,
                "donor_fold_min_true_auc": 0.86,
                "donor_fold_max_true_auc": 0.90,
                "target_shuffle_candidate_count": 0,
                "target_shuffle_max_true_auc": 0.50,
                "top_selected_genes": ["KCNIP4", "ST18"],
            }
        ],
        "seed_table": [{"seed": 0, "n_candidates": 8}, {"seed": 1, "n_candidates": 9}],
    }
    output_json = tmp_path / "package.json"
    output_md = tmp_path / "package.md"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"

    write_outputs(package, output_json, output_md, tables_dir, figures_dir)

    assert output_json.exists()
    assert output_md.exists()
    assert (tables_dir / "hmba_full_expression_passed_pairs.csv").exists()
    assert (tables_dir / "hmba_full_expression_seed_counts.csv").exists()
    assert (figures_dir / "hmba_full_expression_seed_counts.svg").exists()
    assert (figures_dir / "hmba_full_expression_control_auc.svg").exists()
    assert "CaH_vs_STH" in markdown_report(package)
