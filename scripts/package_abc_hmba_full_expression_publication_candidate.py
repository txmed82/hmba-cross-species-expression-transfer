"""Build a publication-candidate evidence package for ABC HMBA full-expression transfer."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VALIDATION_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_validation.json"
DEFAULT_SEED_SENSITIVITY_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_seed_sensitivity.json"
DEFAULT_CONTROLS_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_controls.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_full_expression_publication_candidate.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_full_expression_publication_candidate.md"
DEFAULT_TABLES_DIR = REPO_ROOT / "docs/tables"
DEFAULT_FIGURES_DIR = REPO_ROOT / "docs/figures"


PAIR_TABLE_FIELDS = [
    "pair",
    "roi_pair",
    "validation_true_auc",
    "validation_shuffle_auc",
    "validation_total_auc",
    "delta_vs_shuffle",
    "delta_vs_total",
    "balanced_target_improvement",
    "donor_folds",
    "donor_fold_candidate_fraction",
    "donor_fold_mean_true_auc",
    "donor_fold_min_true_auc",
    "donor_fold_max_true_auc",
    "target_shuffle_candidate_count",
    "target_shuffle_max_true_auc",
    "top_selected_genes",
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def finite_mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else float("nan")


def metric(row: dict, key: str) -> float:
    value = row.get(key, float("nan"))
    return float(value) if value is not None else float("nan")


def validation_rows_by_pair(validation: dict) -> dict[str, dict]:
    return {row["pair"]: row for row in validation.get("best_rows", []) if row.get("pair")}


def control_results_by_pair(controls: dict) -> dict[str, dict]:
    return {row["pair"]: row for row in controls.get("pair_results", []) if row.get("pair")}


def build_pair_table(validation: dict, controls: dict) -> list[dict]:
    validation_by_pair = validation_rows_by_pair(validation)
    control_by_pair = control_results_by_pair(controls)
    passed_pairs = controls.get("summary", {}).get("passed_pairs", [])
    rows = []
    for pair in passed_pairs:
        validation_row = validation_by_pair.get(pair, {})
        control_row = control_by_pair.get(pair, {})
        control_summary = control_row.get("summary", {})
        donor_aucs = [metric(row, "true_centered_auc") for row in control_row.get("donor_fold_rows", [])]
        finite_donor_aucs = [value for value in donor_aucs if math.isfinite(value)]
        rows.append(
            {
                "pair": pair,
                "roi_pair": validation_row.get("roi_pair") or pair.split("->", 1)[0],
                "validation_true_auc": metric(validation_row, "true_centered_auc"),
                "validation_shuffle_auc": metric(validation_row, "shuffle_centered_auc"),
                "validation_total_auc": metric(validation_row, "total_centered_auc"),
                "delta_vs_shuffle": metric(validation_row, "delta_vs_shuffle"),
                "delta_vs_total": metric(validation_row, "delta_vs_total"),
                "balanced_target_improvement": metric(validation_row, "balanced_target_improvement"),
                "donor_folds": int(control_summary.get("n_donor_folds", 0) or 0),
                "donor_fold_candidate_fraction": metric(control_summary, "donor_fold_candidate_fraction"),
                "donor_fold_mean_true_auc": finite_mean(donor_aucs),
                "donor_fold_min_true_auc": min(finite_donor_aucs) if finite_donor_aucs else float("nan"),
                "donor_fold_max_true_auc": max(finite_donor_aucs) if finite_donor_aucs else float("nan"),
                "target_shuffle_candidate_count": int(control_summary.get("n_target_shuffle_candidates", 0) or 0),
                "target_shuffle_max_true_auc": metric(control_summary, "max_target_shuffle_true_auc"),
                "top_selected_genes": list(validation_row.get("selected_gene_symbols", []))[:10],
            }
        )
    return rows


def build_package(args: argparse.Namespace) -> dict:
    validation = read_json(args.validation)
    seed_sensitivity = read_json(args.seed_sensitivity)
    controls = read_json(args.controls)
    pair_table = build_pair_table(validation, controls)
    seed_summary = seed_sensitivity.get("summary", {})
    control_summary = controls.get("summary", {})
    robust_pairs = seed_summary.get("robust_candidate_pairs", [])
    return {
        "target_claim": (
            "Human-macaque basal-ganglia ROI identity transfers across species from source-selected "
            "full HMBA expression features after marker-gene exclusion."
        ),
        "source_artifacts": {
            "validation": str(args.validation),
            "seed_sensitivity": str(args.seed_sensitivity),
            "controls": str(args.controls),
        },
        "methods_snapshot": {
            "feature_family": controls.get("feature_family"),
            "excluded_marker_genes": controls.get("controls", {}).get("excluded_marker_genes", []),
            "seed_robustness": "candidate pair must recur across every tested seed",
            "negative_controls": [
                "source donor held out",
                "target ROI labels shuffled within donor",
                "selected-gene total expression control",
            ],
        },
        "summary": {
            "decision": (
                "hmba_full_expression_publication_candidate_package"
                if control_summary.get("decision") == "publication_control_candidate"
                and set(control_summary.get("passed_pairs", [])).issubset(set(robust_pairs))
                else "hmba_full_expression_package_incomplete"
            ),
            "n_passed_pairs": len(pair_table),
            "n_robust_pairs": len(robust_pairs),
            "n_seeds": seed_summary.get("n_seeds"),
            "robust_pairs": robust_pairs,
            "passed_pairs": control_summary.get("passed_pairs", []),
            "next_action": "Draft the HMBA result section and assemble manuscript figures around these package tables.",
        },
        "pair_table": pair_table,
        "seed_table": seed_summary.get("per_seed_candidates", []),
    }


def fmt(value: object, digits: int = 3) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}" if math.isfinite(value) else "nan"
    return str(value)


def markdown_report(package: dict) -> str:
    summary = package["summary"]
    lines = [
        "# HMBA Full-Expression Publication Candidate",
        "",
        f"Target claim: {package['target_claim']}",
        "",
        "## Decision",
        "",
        f"- decision: `{summary['decision']}`",
        f"- passed control pairs: `{summary['n_passed_pairs']}`",
        f"- seed-robust pairs: `{summary['n_robust_pairs']}` across `{summary['n_seeds']}` seeds",
        f"- next action: {summary['next_action']}",
        "",
        "## Passed Pairs",
        "",
        "| pair | ROI pair | validation AUC | shuffle AUC | total AUC | donor folds | donor mean AUC | target-shuffle max AUC | top selected genes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in package["pair_table"]:
        lines.append(
            f"| {row['pair']} | {row['roi_pair']} | {fmt(row['validation_true_auc'])} | "
            f"{fmt(row['validation_shuffle_auc'])} | {fmt(row['validation_total_auc'])} | "
            f"{row['donor_folds']} | {fmt(row['donor_fold_mean_true_auc'])} | "
            f"{fmt(row['target_shuffle_max_true_auc'])} | {', '.join(row['top_selected_genes'])} |"
        )
    lines.extend(
        [
            "",
            "## Seed Counts",
            "",
            "| seed | candidates |",
            "|---:|---:|",
        ]
    )
    for row in package["seed_table"]:
        lines.append(f"| {row['seed']} | {row['n_candidates']} |")
    return "\n".join(lines) + "\n"


def csv_value(value: object) -> object:
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else "nan"
    return value


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field, "")) for field in fields})


def svg_bar_chart(seed_table: list[dict]) -> str:
    width, height = 720, 360
    margin_left, margin_bottom, margin_top = 64, 54, 36
    plot_w = width - margin_left - 24
    plot_h = height - margin_top - margin_bottom
    max_count = max((int(row["n_candidates"]) for row in seed_table), default=1)
    bar_w = plot_w / max(len(seed_table), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="24" font-family="Arial" font-size="18" font-weight="700">Seed robustness: candidate count per seed</text>',
        f'<line x1="{margin_left}" y1="{height-margin_bottom}" x2="{width-24}" y2="{height-margin_bottom}" stroke="#1f2937"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}" stroke="#1f2937"/>',
    ]
    for idx, row in enumerate(seed_table):
        count = int(row["n_candidates"])
        x = margin_left + idx * bar_w + 8
        bar_h = (count / max_count) * (plot_h - 12)
        y = height - margin_bottom - bar_h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(bar_w-16, 8):.1f}" height="{bar_h:.1f}" fill="#2563eb"/>')
        parts.append(f'<text x="{x + max(bar_w-16, 8)/2:.1f}" y="{y-6:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{count}</text>')
        parts.append(f'<text x="{x + max(bar_w-16, 8)/2:.1f}" y="{height-30}" text-anchor="middle" font-family="Arial" font-size="12">{row["seed"]}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def svg_control_auc(pair_table: list[dict]) -> str:
    width, height = 840, 420
    margin_left, margin_bottom, margin_top = 86, 96, 42
    plot_w = width - margin_left - 32
    plot_h = height - margin_top - margin_bottom
    labels = ["validation_true_auc", "validation_shuffle_auc", "validation_total_auc", "target_shuffle_max_true_auc"]
    colors = ["#047857", "#9ca3af", "#f59e0b", "#dc2626"]
    group_w = plot_w / max(len(pair_table), 1)
    bar_w = min(28, group_w / 6)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="26" font-family="Arial" font-size="18" font-weight="700">Full-expression transfer AUC vs controls</text>',
        f'<line x1="{margin_left}" y1="{height-margin_bottom}" x2="{width-32}" y2="{height-margin_bottom}" stroke="#1f2937"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}" stroke="#1f2937"/>',
    ]
    for tick in [0.0, 0.5, 1.0]:
        y = height - margin_bottom - tick * plot_h
        parts.append(f'<line x1="{margin_left-5}" y1="{y:.1f}" x2="{width-32}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{margin_left-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick:.1f}</text>')
    for idx, row in enumerate(pair_table):
        group_x = margin_left + idx * group_w + group_w / 2
        for offset, (label, color) in enumerate(zip(labels, colors)):
            value = max(0.0, min(1.0, float(row[label])))
            x = group_x + (offset - 1.5) * (bar_w + 4)
            bar_h = value * plot_h
            y = height - margin_bottom - bar_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
        parts.append(
            f'<text x="{group_x:.1f}" y="{height-62}" text-anchor="middle" font-family="Arial" font-size="11">'
            f'{row["roi_pair"]}</text>'
        )
    legend_x = margin_left
    for idx, (label, color) in enumerate(zip(["true", "source shuffle", "total expr", "target shuffle"], colors)):
        x = legend_x + idx * 150
        parts.append(f'<rect x="{x}" y="{height-28}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{x+18}" y="{height-18}" font-family="Arial" font-size="12">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_outputs(package: dict, output_json: Path, output_md: Path, tables_dir: Path, figures_dir: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    output_md.write_text(markdown_report(package))
    write_csv(tables_dir / "hmba_full_expression_passed_pairs.csv", package["pair_table"], PAIR_TABLE_FIELDS)
    write_csv(tables_dir / "hmba_full_expression_seed_counts.csv", package["seed_table"], ["seed", "n_candidates"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    (figures_dir / "hmba_full_expression_seed_counts.svg").write_text(svg_bar_chart(package["seed_table"]))
    (figures_dir / "hmba_full_expression_control_auc.svg").write_text(svg_control_auc(package["pair_table"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION_JSON)
    parser.add_argument("--seed-sensitivity", type=Path, default=DEFAULT_SEED_SENSITIVITY_JSON)
    parser.add_argument("--controls", type=Path, default=DEFAULT_CONTROLS_JSON)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    package = build_package(args)
    write_outputs(package, args.output_json, args.output_md, args.tables_dir, args.figures_dir)
    print(json.dumps(package["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
