"""Seed sensitivity for ABC HMBA full-expression transfer candidates."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_abc_hmba_aligned_marker_transfer import MARKER_GENES  # noqa: E402
from scripts.audit_abc_hmba_full_expression_validation import (  # noqa: E402
    DEFAULT_H5AD,
    DEFAULT_METADATA_DIR,
    build_report as build_full_expression_report,
    markdown_report as full_expression_markdown,
)


DEFAULT_INPUT_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_validation.json"
DEFAULT_MARKER_SEED_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_marker_seed_sensitivity.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_seed_sensitivity.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_seed_sensitivity.md"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_seed_sensitivity"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def full_expression_candidate_roi_pairs(report: dict) -> list[tuple[str, str]]:
    pairs = []
    for value in report.get("summary", {}).get("candidate_roi_pairs", []):
        parts = str(value).split("_vs_", 1)
        if len(parts) == 2:
            pairs.append((parts[0], parts[1]))
    return pairs


def summarize_seed_reports(reports: list[dict]) -> dict:
    seed_count = len(reports)
    candidate_seeds: dict[str, set[int]] = defaultdict(set)
    roi_by_pair: dict[str, str] = {}
    for report in reports:
        seed = int(report["seed"])
        for row in report.get("best_rows", []):
            pair = str(row.get("pair", ""))
            if row.get("decision") != "candidate" or not pair:
                continue
            candidate_seeds[pair].add(seed)
            roi_by_pair[pair] = str(row.get("roi_pair", ""))
    robust_pairs = sorted(pair for pair, seeds in candidate_seeds.items() if len(seeds) == seed_count)
    robust_rois = sorted({roi_by_pair[pair] for pair in robust_pairs if roi_by_pair.get(pair)})
    return {
        "decision": (
            "seed_robust_full_expression_candidate"
            if robust_pairs
            else "no_seed_robust_full_expression_candidate"
        ),
        "n_seeds": seed_count,
        "n_seed_reports": seed_count,
        "robust_candidate_pairs": robust_pairs,
        "robust_candidate_roi_pairs": robust_rois,
        "per_seed_candidates": [
            {
                "seed": int(report["seed"]),
                "n_candidates": int(report.get("summary", {}).get("n_candidates", 0)),
            }
            for report in reports
        ],
    }


def build_report(args: argparse.Namespace) -> dict:
    base_report = read_json(args.input_json)
    roi_pairs = full_expression_candidate_roi_pairs(base_report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_reports = []
    for seed in args.seed:
        ns = argparse.Namespace(
            h5ad=args.h5ad,
            metadata_dir=args.metadata_dir,
            marker_seed_sensitivity=args.marker_seed_sensitivity,
            roi_pair=[f"{roi0}:{roi1}" for roi0, roi1 in roi_pairs],
            max_roi_pairs=len(roi_pairs),
            max_rows_per_species=args.max_rows_per_species,
            min_cells_per_class=args.min_cells_per_class,
            n_genes=args.n_genes,
            exclude_gene_symbol=args.exclude_gene_symbol,
            top_genes_to_record=args.top_genes_to_record,
            min_delta=args.min_delta,
            min_target_improvement=args.min_target_improvement,
            l2=args.l2,
            seed=seed,
            top_n=args.top_n,
        )
        report = build_full_expression_report(ns)
        report["seed"] = seed
        (args.output_dir / f"seed_{seed}.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output_dir / f"seed_{seed}.md").write_text(full_expression_markdown(report))
        seed_reports.append(report)
    return {
        "target_claim": base_report.get("target_claim"),
        "feature_family": base_report.get("feature_family"),
        "summary": summarize_seed_reports(seed_reports),
        "seed_reports": [
            {
                "seed": report["seed"],
                "summary": report["summary"],
                "path": str((args.output_dir / f"seed_{report['seed']}.json").relative_to(REPO_ROOT)),
            }
            for report in seed_reports
        ],
    }


def markdown_seed_report(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# ABC HMBA Full Expression Seed Sensitivity",
        "",
        f"- target claim: {report['target_claim']}",
        f"- feature family: {report['feature_family']}",
        f"- decision: {summary['decision']}",
        f"- seeds: {summary['n_seeds']}",
        f"- robust candidate pairs: {len(summary['robust_candidate_pairs'])}",
        f"- robust ROI pairs: {', '.join(summary['robust_candidate_roi_pairs']) or 'none'}",
        "",
        "| seed | candidates |",
        "|---:|---:|",
    ]
    for row in summary["per_seed_candidates"]:
        lines.append(f"| {row['seed']} | {row['n_candidates']} |")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--marker-seed-sensitivity", type=Path, default=DEFAULT_MARKER_SEED_JSON)
    parser.add_argument("--seed", type=int, action="append", default=None)
    parser.add_argument("--max-rows-per-species", type=int, default=4000)
    parser.add_argument("--min-cells-per-class", type=int, default=500)
    parser.add_argument("--n-genes", type=int, default=512)
    parser.add_argument("--exclude-gene-symbol", action="append", default=list(MARKER_GENES))
    parser.add_argument("--top-genes-to-record", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=0.03)
    parser.add_argument("--min-target-improvement", type=float, default=0.53)
    parser.add_argument("--l2", type=float, default=10.0)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.seed is None:
        args.seed = list(range(10))
    return args


def main() -> None:
    args = parse_args()
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    args.output_md.write_text(markdown_seed_report(report))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
