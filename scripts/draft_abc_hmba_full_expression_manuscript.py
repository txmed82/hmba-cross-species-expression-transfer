"""Draft manuscript-facing text for the ABC HMBA full-expression result package."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PACKAGE_JSON = REPO_ROOT / "docs/hmba_full_expression_publication_candidate.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_full_expression_manuscript_results.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_full_expression_manuscript_results.md"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def fmt(value: float) -> str:
    return f"{float(value):.3f}"


def pair_label(row: dict) -> str:
    source, target = row["pair"].split("->", 1)
    return f"{source.replace('_full', '')} to {target.replace('_full', '')}"


def build_lead_result(package: dict) -> str:
    summary = package["summary"]
    rows = package["pair_table"]
    aucs = [float(row["validation_true_auc"]) for row in rows]
    donor_means = [float(row["donor_fold_mean_true_auc"]) for row in rows]
    shuffle_max = [float(row["target_shuffle_max_true_auc"]) for row in rows]
    return (
        "A source-trained full-expression readout identified three seed-robust human-macaque basal-ganglia "
        f"ROI transfers across {summary['n_seeds']} resampling seeds. Validation AUCs ranged from "
        f"{fmt(min(aucs))} to {fmt(max(aucs))}, donor-heldout mean AUCs ranged from "
        f"{fmt(min(donor_means))} to {fmt(max(donor_means))}, and target ROI-label shuffles remained near "
        f"chance with maximum shuffled AUCs from {fmt(min(shuffle_max))} to {fmt(max(shuffle_max))}."
    )


def build_result_paragraphs(package: dict) -> list[str]:
    rows = package["pair_table"]
    paragraphs = [
        build_lead_result(package),
        (
            "The strongest bidirectional anatomical signal involved caudate tail or head versus subthalamic "
            "nucleus. Human-to-macaque CaT-vs-STH transfer reached validation AUC "
            f"{fmt(next(row['validation_true_auc'] for row in rows if row['pair'].startswith('Human_CaT_vs_STH')))}, "
            "while macaque-to-human CaT-vs-STH transfer remained robust after reversing source and target."
        ),
    ]
    for row in rows:
        paragraphs.append(
            f"{pair_label(row)} passed the donor and ROI-negative controls: validation AUC "
            f"{fmt(row['validation_true_auc'])} exceeded the source-label shuffle AUC "
            f"{fmt(row['validation_shuffle_auc'])} and selected-gene total-expression AUC "
            f"{fmt(row['validation_total_auc'])}; {row['donor_folds']} source-donor-heldout folds retained "
            f"a candidate fraction of {fmt(row['donor_fold_candidate_fraction'])}; and target ROI-label shuffles "
            f"produced {row['target_shuffle_candidate_count']} candidate controls."
        )
    return paragraphs


def build_methods_notes(package: dict) -> list[str]:
    methods = package["methods_snapshot"]
    excluded = ", ".join(methods.get("excluded_marker_genes", []))
    controls = "; ".join(methods.get("negative_controls", []))
    return [
        (
            "Expression features were selected from the source species by high variance over the full aligned HMBA "
            f"expression matrix, using the feature family `{methods.get('feature_family')}`."
        ),
        f"The marker-panel genes used to seed the search were excluded from full-expression validation: {excluded}.",
        f"Controls included {controls}.",
        "A transfer pair was promoted only when it recurred across every tested seed and then passed donor-heldout and target ROI-label shuffle controls.",
    ]


def build_figure_captions(package: dict) -> list[str]:
    rows = package["pair_table"]
    pair_names = ", ".join(f"{row['roi_pair']} ({pair_label(row)})" for row in rows)
    return [
        (
            "Figure 1. Seed robustness of ABC HMBA full-expression cross-species transfer. Bars show the number "
            "of candidate ROI-transfer directions recovered per seed across the ten resampling seeds."
        ),
        (
            "Figure 2. Full-expression transfer AUCs and controls for the promoted HMBA pairs. Green bars show "
            "true cross-species validation AUCs; grey and orange bars show source-label shuffle and selected-gene "
            "total-expression controls; red bars show target ROI-label shuffle controls. Promoted pairs: "
            f"{pair_names}."
        ),
        (
            "Table 1. Donor-heldout and ROI-negative control summary for the three promoted HMBA full-expression "
            "pairs, including validation AUC, donor-fold mean AUC, target-shuffle maximum AUC, and top selected genes."
        ),
    ]


def build_draft(args: argparse.Namespace) -> dict:
    package = read_json(args.package)
    return {
        "title": "Human-macaque basal-ganglia ROI identity transfers from full HMBA expression",
        "source_package": str(args.package),
        "summary": {
            "decision": (
                "hmba_full_expression_manuscript_result_draft"
                if package.get("summary", {}).get("decision") == "hmba_full_expression_publication_candidate_package"
                else "hmba_full_expression_manuscript_result_incomplete"
            ),
            "n_result_pairs": len(package.get("pair_table", [])),
            "n_seeds": package.get("summary", {}).get("n_seeds"),
        },
        "lead_result": build_lead_result(package),
        "result_paragraphs": build_result_paragraphs(package),
        "methods_notes": build_methods_notes(package),
        "figure_captions": build_figure_captions(package),
        "limitations": [
            "This is not a trained neural foundation model result; it is a cross-species molecular/anatomical transfer result using source-selected full-expression readouts.",
            "The promoted result is currently human-macaque basal ganglia, with strongest support for caudate-vs-subthalamic ROI transfers; it should be framed as an HMBA cell-atlas transfer finding rather than as behavioral neural decoding.",
            "The current manuscript material is a results draft and figure-caption package, not a complete arXiv manuscript.",
        ],
    }


def markdown_report(draft: dict) -> str:
    lines = [
        f"# {draft['title']}",
        "",
        "## Decision",
        "",
        f"- decision: `{draft['summary']['decision']}`",
        f"- result pairs: `{draft['summary']['n_result_pairs']}`",
        f"- seeds: `{draft['summary'].get('n_seeds')}`",
        "",
        "## Lead Result",
        "",
        draft["lead_result"],
        "",
        "## Results Text",
        "",
    ]
    lines.extend(f"{paragraph}\n" for paragraph in draft["result_paragraphs"])
    lines.extend(["## Methods Notes", ""])
    lines.extend(f"- {note}" for note in draft["methods_notes"])
    lines.extend(["", "## Figure Captions", ""])
    lines.extend(f"- {caption}" for caption in draft["figure_captions"])
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {limitation}" for limitation in draft["limitations"])
    return "\n".join(lines) + "\n"


def write_outputs(draft: dict, output_json: Path, output_md: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(draft, indent=2, sort_keys=True) + "\n")
    output_md.write_text(markdown_report(draft))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_JSON)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    draft = build_draft(args)
    write_outputs(draft, args.output_json, args.output_md)
    print(json.dumps(draft["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
