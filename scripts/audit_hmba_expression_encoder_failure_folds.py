"""Summarize donor-fold failure modes across HMBA expression encoder controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_PAIR = "Macaque_CaT_vs_STH_full->Human_CaT_vs_STH_full"
DEFAULT_OUTPUT_JSON = Path("docs/hmba_expression_encoder_failure_folds.json")
DEFAULT_OUTPUT_MD = Path("docs/hmba_expression_encoder_failure_folds.md")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def pair_result(report: dict, pair: str) -> dict | None:
    for row in report.get("pair_results", []):
        if row.get("pair") == pair:
            return row
    return None


def mean_or_nan(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def summarize_failed_folds(reports: list[dict], *, pair: str = DEFAULT_PAIR) -> dict:
    donor_rows: dict[str, list[dict]] = {}
    target_shuffle_clean_runs = 0
    run_rows = []
    for run_index, report in enumerate(reports):
        result = pair_result(report, pair)
        if result is None:
            continue
        summary = result.get("summary", {})
        if int(summary.get("n_target_shuffle_candidates", 0)) == 0:
            target_shuffle_clean_runs += 1
        donor_fold_rows = result.get("donor_fold_rows", [])
        run_rows.append(
            {
                "run_index": run_index,
                "checkpoint": report.get("checkpoint", report.get("run_label", f"run_{run_index}")),
                "n_donor_folds": len(donor_fold_rows),
                "n_donor_fold_candidates": sum(1 for row in donor_fold_rows if row.get("decision") == "candidate"),
                "n_target_shuffle_candidates": int(summary.get("n_target_shuffle_candidates", 0)),
            }
        )
        for row in donor_fold_rows:
            donor_rows.setdefault(str(row.get("fold")), []).append(row)

    donors = {}
    for donor, rows in sorted(donor_rows.items()):
        candidate_count = sum(1 for row in rows if row.get("decision") == "candidate")
        reject_count = sum(1 for row in rows if row.get("decision") != "candidate")
        donors[donor] = {
            "candidate_count": candidate_count,
            "reject_count": reject_count,
            "mean_true_centered_auc": mean_or_nan([float(row["true_centered_auc"]) for row in rows if "true_centered_auc" in row]),
            "mean_delta_vs_shuffle": mean_or_nan([float(row["delta_vs_shuffle"]) for row in rows if "delta_vs_shuffle" in row]),
            "mean_delta_vs_total": mean_or_nan([float(row["delta_vs_total"]) for row in rows if "delta_vs_total" in row]),
        }

    return {
        "pair": pair,
        "n_runs": len(run_rows),
        "target_shuffle_clean_runs": target_shuffle_clean_runs,
        "run_rows": run_rows,
        "donors": donors,
    }


def build_report(control_reports: list[Path], *, pair: str) -> dict:
    reports = [read_json(path) for path in control_reports]
    summary = summarize_failed_folds(reports, pair=pair)
    return {
        "target_claim": "Identify donor-heldout failure modes for HMBA frozen expression embeddings.",
        "control_reports": [str(path) for path in control_reports],
        "summary": summary,
    }


def markdown_report(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# HMBA Expression Encoder Failure Folds",
        "",
        f"- pair: `{summary['pair']}`",
        f"- control runs: `{summary['n_runs']}`",
        f"- target-shuffle-clean runs: `{summary['target_shuffle_clean_runs']}` / `{summary['n_runs']}`",
        "",
        "## Runs",
        "",
        "| run | checkpoint | donor candidates | donor folds | target shuffle candidates |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in summary.get("run_rows", []):
        lines.append(
            f"| {row['run_index']} | `{row['checkpoint']}` | {row['n_donor_fold_candidates']} | "
            f"{row['n_donor_folds']} | {row['n_target_shuffle_candidates']} |"
        )
    lines.extend(
        [
            "",
            "## Donors",
            "",
            "| donor | candidates | rejects | mean AUC | mean delta total |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for donor, row in summary["donors"].items():
        lines.append(
            f"| {donor} | {row['candidate_count']} | {row['reject_count']} | "
            f"{row['mean_true_centered_auc']:.3f} | {row['mean_delta_vs_total']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-report", type=Path, action="append", required=True)
    parser.add_argument("--pair", default=DEFAULT_PAIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args.control_report, pair=args.pair)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.output_md.write_text(markdown_report(report))
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
