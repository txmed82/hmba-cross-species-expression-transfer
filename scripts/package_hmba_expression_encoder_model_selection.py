"""Rank HMBA expression encoder checkpoints by nominal transfer and control evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


MACAQUE_TO_HUMAN_PAIR = "Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full"
DEFAULT_OUTPUT_JSON = Path("docs/hmba_expression_encoder_model_selection.json")
DEFAULT_OUTPUT_MD = Path("docs/hmba_expression_encoder_model_selection.md")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def macaque_to_human_summary(controls: dict) -> dict:
    for row in controls.get("pair_results", []):
        if row.get("pair") == MACAQUE_TO_HUMAN_PAIR:
            return row.get("summary", {})
    return {}


def score_candidate(candidate: dict) -> dict:
    train_summary = candidate["train"].get("summary", {})
    control_summary = candidate["controls"].get("summary", {})
    macaque_summary = macaque_to_human_summary(candidate["controls"])
    nominal_pairs = max(int(train_summary.get("n_pairs", 0)), 1)
    control_pairs = max(int(control_summary.get("n_pairs", 0)), 1)
    return {
        "nominal_fraction": int(train_summary.get("n_candidates", 0)) / nominal_pairs,
        "control_fraction": int(control_summary.get("n_passed_pairs", 0)) / control_pairs,
        "macaque_to_human_donor_fraction": float(macaque_summary.get("donor_fold_candidate_fraction", 0.0)),
        "target_shuffle_candidates": int(
            sum(row.get("summary", {}).get("n_target_shuffle_candidates", 0) for row in candidate["controls"].get("pair_results", []))
        ),
    }


def rank_candidates(candidates: list[dict]) -> list[dict]:
    scored = []
    for candidate in candidates:
        row = dict(candidate)
        row["score"] = score_candidate(candidate)
        scored.append(row)
    return sorted(
        scored,
        key=lambda row: (
            row["score"]["control_fraction"],
            row["score"]["macaque_to_human_donor_fraction"],
            row["score"]["nominal_fraction"],
            -row["score"]["target_shuffle_candidates"],
        ),
        reverse=True,
    )


def selection_decision(selected: dict | None) -> str:
    if not selected:
        return "no_paper_ready_model"
    score = selected["score"]
    ready = (
        score["nominal_fraction"] == 1.0
        and score["control_fraction"] == 1.0
        and score["macaque_to_human_donor_fraction"] == 1.0
        and score["target_shuffle_candidates"] == 0
    )
    return "paper_ready_model_selected" if ready else "no_paper_ready_model"


def build_report(candidates: list[dict]) -> dict:
    ranked = rank_candidates(candidates)
    selected = ranked[0] if ranked else None
    return {
        "target_claim": "Select the strongest HMBA expression encoder checkpoint by nominal and control evidence.",
        "summary": {
            "decision": selection_decision(selected),
            "selected_label": selected["label"] if selected else None,
            "n_candidates": len(ranked),
        },
        "ranked": [
            {
                "label": row["label"],
                "train_report": row.get("train_report"),
                "control_report": row.get("control_report"),
                "score": row["score"],
            }
            for row in ranked
        ],
    }


def markdown_report(report: dict) -> str:
    lines = [
        "# HMBA Expression Encoder Model Selection",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- selected: `{report['summary']['selected_label']}`",
        "",
        "| rank | label | nominal | controls | macaque-to-human donor fraction | target shuffle candidates |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(report["ranked"], start=1):
        score = row["score"]
        lines.append(
            f"| {idx} | `{row['label']}` | {score['nominal_fraction']:.3f} | "
            f"{score['control_fraction']:.3f} | {score['macaque_to_human_donor_fraction']:.3f} | "
            f"{score['target_shuffle_candidates']} |"
        )
    return "\n".join(lines) + "\n"


def parse_candidate(value: str) -> tuple[str, Path, Path]:
    parts = value.split("=", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("candidate must be LABEL=TRAIN_JSON,CONTROLS_JSON")
    label = parts[0]
    paths = parts[1].split(",", 1)
    if len(paths) != 2:
        raise argparse.ArgumentTypeError("candidate must be LABEL=TRAIN_JSON,CONTROLS_JSON")
    return label, Path(paths[0]), Path(paths[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=parse_candidate, action="append", required=True)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidates = []
    for label, train_report, control_report in args.candidate:
        candidates.append(
            {
                "label": label,
                "train_report": str(train_report),
                "control_report": str(control_report),
                "train": read_json(train_report),
                "controls": read_json(control_report),
            }
        )
    report = build_report(candidates)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.output_md.write_text(markdown_report(report))
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
