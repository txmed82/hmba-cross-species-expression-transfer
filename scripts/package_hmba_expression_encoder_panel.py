"""Package HMBA expression-encoder seed, control, ablation, and baseline comparison results."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_JSON = REPO_ROOT / "docs/hmba_full_expression_publication_candidate.json"
DEFAULT_CONTROLS_JSON = REPO_ROOT / "docs/hmba_expression_encoder_big_v1_controls.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_expression_encoder_big_panel.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_expression_encoder_big_panel.md"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def summarize_seed_reports(reports: list[dict]) -> dict:
    pair_counts: Counter[str] = Counter()
    all_rows_by_pair: dict[str, list[dict]] = defaultdict(list)
    for report in reports:
        for row in report.get("rows", []):
            all_rows_by_pair[row["pair"]].append(row)
            if row.get("decision") == "candidate":
                pair_counts[row["pair"]] += 1
    n_seeds = len(reports)
    robust_pairs = sorted(pair for pair, count in pair_counts.items() if count == n_seeds)
    mean_auc_by_pair = {}
    for pair, rows in sorted(all_rows_by_pair.items()):
        aucs = [float(row["true_centered_auc"]) for row in rows if "true_centered_auc" in row]
        if aucs:
            mean_auc_by_pair[pair] = sum(aucs) / len(aucs)
    return {
        "decision": "seed_robust_representation_candidate" if robust_pairs else "no_seed_robust_representation_candidate",
        "n_seeds": n_seeds,
        "robust_candidate_pairs": robust_pairs,
        "candidate_counts_by_pair": dict(sorted(pair_counts.items())),
        "mean_auc_by_pair": mean_auc_by_pair,
    }


def summarize_ablation_reports(reports: list[dict]) -> dict:
    rows = []
    for report in reports:
        summary = report.get("summary", {})
        training = report.get("training", {})
        rows.append(
            {
                "run_label": training.get("run_label"),
                "n_genes": training.get("n_genes"),
                "embedding_dim": training.get("embedding_dim"),
                "hidden_dim": training.get("hidden_dim"),
                "n_candidates": summary.get("n_candidates", 0),
                "n_pairs": summary.get("n_pairs", 0),
            }
        )
    best = max(rows, key=lambda row: (row["n_candidates"], row["n_genes"] or 0, row["embedding_dim"] or 0), default={})
    return {
        "best_run_label": best.get("run_label"),
        "all_pairs_candidate_run_labels": [
            row["run_label"] for row in rows if row["n_pairs"] and row["n_candidates"] == row["n_pairs"]
        ],
        "rows": rows,
    }


def compare_to_full_expression(representation: dict, baseline: dict) -> list[dict]:
    baseline_by_pair = {row["pair"]: row for row in baseline.get("pair_table", [])}
    rows = []
    for row in representation.get("rows", []):
        baseline_row = baseline_by_pair.get(row["pair"], {})
        embedding_auc = round(float(row["true_centered_auc"]), 6)
        baseline_auc = round(float(baseline_row.get("validation_true_auc", float("nan"))), 6)
        rows.append(
            {
                "pair": row["pair"],
                "embedding_decision": row.get("decision"),
                "embedding_auc": embedding_auc,
                "full_expression_auc": baseline_auc,
                "delta_embedding_minus_full_expression": round(embedding_auc - baseline_auc, 6),
            }
        )
    return rows


def build_report(args: argparse.Namespace) -> dict:
    seed_reports = [read_json(path) for path in args.seed_report]
    ablation_reports = [read_json(path) for path in args.ablation_report]
    big_report = read_json(args.big_report)
    baseline = read_json(args.baseline)
    controls = read_json(args.controls) if args.controls and args.controls.exists() else {}
    seed_summary = summarize_seed_reports(seed_reports)
    ablation_summary = summarize_ablation_reports(ablation_reports)
    comparison = compare_to_full_expression(big_report, baseline)
    controls_decision = controls.get("summary", {}).get("decision")
    paper_ready = (
        seed_summary["decision"] == "seed_robust_representation_candidate"
        and controls_decision == "representation_control_candidate"
        and big_report.get("summary", {}).get("n_candidates") == big_report.get("summary", {}).get("n_pairs")
    )
    return {
        "target_claim": "A learned HMBA expression representation preserves the full-expression human-macaque transfer benchmark.",
        "summary": {
            "decision": "representation_second_paper_candidate" if paper_ready else "representation_followup_incomplete",
            "paper_ready": paper_ready,
            "next_action": (
                "Draft the representation-model follow-up preprint."
                if paper_ready
                else "Resolve seed/control gaps before treating this as a separate representation-model paper."
            ),
        },
        "seed_summary": seed_summary,
        "controls_summary": controls.get("summary", {}),
        "ablation_summary": ablation_summary,
        "full_expression_comparison": comparison,
        "big_report": big_report.get("summary", {}),
    }


def markdown_report(report: dict) -> str:
    lines = [
        "# HMBA Expression Encoder Big Panel",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- paper ready: `{report['summary']['paper_ready']}`",
        f"- seed decision: `{report['seed_summary']['decision']}`",
        f"- controls decision: `{report['controls_summary'].get('decision')}`",
        f"- next action: {report['summary']['next_action']}",
        "",
        "## Full-Expression Comparison",
        "",
        "| pair | embedding AUC | full-expression AUC | delta | embedding decision |",
        "|---|---:|---:|---:|---|",
    ]
    for row in report["full_expression_comparison"]:
        lines.append(
            f"| {row['pair']} | {row['embedding_auc']:.3f} | {row['full_expression_auc']:.3f} | "
            f"{row['delta_embedding_minus_full_expression']:+.3f} | {row['embedding_decision']} |"
        )
    lines.extend(["", "## Ablations", "", "| run | genes | embedding | hidden | candidates |", "|---|---:|---:|---:|---:|"])
    for row in report["ablation_summary"]["rows"]:
        lines.append(
            f"| {row['run_label']} | {row['n_genes']} | {row['embedding_dim']} | {row['hidden_dim']} | "
            f"{row['n_candidates']}/{row['n_pairs']} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-report", type=Path, action="append", required=True)
    parser.add_argument("--ablation-report", type=Path, action="append", required=True)
    parser.add_argument("--big-report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_JSON)
    parser.add_argument("--controls", type=Path, default=DEFAULT_CONTROLS_JSON)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.output_md.write_text(markdown_report(report))
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
