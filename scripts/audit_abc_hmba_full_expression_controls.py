"""Donor-heldout and ROI-negative controls for HMBA full-expression candidates."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import anndata as ad
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_abc_hmba_aligned_marker_transfer import MARKER_GENES  # noqa: E402
from scripts.audit_abc_hmba_full_expression_seed_sensitivity import DEFAULT_INPUT_JSON  # noqa: E402
from scripts.audit_abc_hmba_full_expression_validation import (  # noqa: E402
    DEFAULT_H5AD,
    DEFAULT_METADATA_DIR,
    ExpressionSelection,
    compact_full_expression_row,
    evaluate_full_expression_direction,
    expression_selection,
    hmba_obs_frame,
)


DEFAULT_SEED_SENSITIVITY_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_seed_sensitivity.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_controls.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_controls.md"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def parse_full_expression_pair(pair: str) -> tuple[str, str, str, str, str, str]:
    source, target = pair.split("->", 1)

    def parse_side(value: str) -> tuple[str, str, str]:
        if not value.endswith("_full"):
            raise ValueError(f"expected full-expression pair side, got {value!r}")
        trimmed = value[: -len("_full")]
        species, rest = trimmed.split("_", 1)
        roi0, roi1 = rest.split("_vs_", 1)
        return species, roi0, roi1

    source_species, source_roi0, source_roi1 = parse_side(source)
    target_species, target_roi0, target_roi1 = parse_side(target)
    return source_species, source_roi0, source_roi1, target_species, target_roi0, target_roi1


def filter_selection_by_recording(selection: ExpressionSelection, *, excluded_recording: str) -> ExpressionSelection:
    keep = np.asarray([value != excluded_recording for value in selection.recording_ids], dtype=bool)
    return ExpressionSelection(
        name=f"{selection.name}_minus_{excluded_recording}",
        species=selection.species,
        row_indices=selection.row_indices[keep],
        y=selection.y[keep],
        recording_ids=[value for value, use in zip(selection.recording_ids, keep) if use],
    )


def shuffle_labels_within_recording(y: np.ndarray, recording_ids: list[str], *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(y, dtype=np.int64).copy()
    for recording in sorted(set(recording_ids)):
        indices = np.asarray([idx for idx, value in enumerate(recording_ids) if value == recording], dtype=np.int64)
        values = shuffled[indices].copy()
        rng.shuffle(values)
        shuffled[indices] = values
    return shuffled


def valid_selection(selection: ExpressionSelection, *, min_cells_per_class: int) -> bool:
    labels, counts = np.unique(selection.y, return_counts=True)
    return len(labels) == 2 and bool(np.all(counts >= min_cells_per_class))


def compact_control_row(row: dict, *, roi0: str, roi1: str, n_genes: int, control: str, fold: str) -> dict:
    out = compact_full_expression_row(row, roi0=roi0, roi1=roi1, n_genes=n_genes)
    out["control"] = control
    out["fold"] = fold
    return out


def control_decision(donor_fold_rows: list[dict], target_shuffle_rows: list[dict]) -> dict:
    donor_candidates = [row for row in donor_fold_rows if row.get("decision") == "candidate"]
    shuffle_candidates = [row for row in target_shuffle_rows if row.get("decision") == "candidate"]
    donor_fraction = len(donor_candidates) / len(donor_fold_rows) if donor_fold_rows else 0.0
    max_shuffle_auc = max((float(row.get("true_centered_auc", float("nan"))) for row in target_shuffle_rows), default=float("nan"))
    passed = bool(donor_fold_rows) and donor_fraction >= 0.8 and not shuffle_candidates
    return {
        "decision": "donor_and_roi_control_passed" if passed else "donor_or_roi_control_failed",
        "n_donor_folds": len(donor_fold_rows),
        "n_donor_fold_candidates": len(donor_candidates),
        "donor_fold_candidate_fraction": donor_fraction,
        "n_target_shuffle_controls": len(target_shuffle_rows),
        "n_target_shuffle_candidates": len(shuffle_candidates),
        "max_target_shuffle_true_auc": max_shuffle_auc,
    }


def robust_pairs(report: dict) -> list[str]:
    return list(report.get("summary", {}).get("robust_candidate_pairs", []))


def evaluate_candidate_controls(
    adata: ad.AnnData,
    frame,
    gene_symbols: np.ndarray,
    *,
    pair: str,
    max_rows_per_species: int,
    min_cells_per_class: int,
    n_genes: int,
    excluded_symbols: set[str],
    seed: int,
    l2: float,
    min_delta: float,
    min_target_improvement: float,
) -> dict:
    source_species, source_roi0, source_roi1, target_species, target_roi0, target_roi1 = parse_full_expression_pair(pair)
    source = expression_selection(
        frame,
        species=source_species,
        roi0=source_roi0,
        roi1=source_roi1,
        max_rows=max_rows_per_species,
        min_cells_per_class=min_cells_per_class,
        seed=seed,
    )
    target = expression_selection(
        frame,
        species=target_species,
        roi0=target_roi0,
        roi1=target_roi1,
        max_rows=max_rows_per_species,
        min_cells_per_class=min_cells_per_class,
        seed=seed,
    )
    if source is None or target is None:
        return {"pair": pair, "summary": control_decision([], []), "donor_fold_rows": [], "target_shuffle_rows": []}

    donor_fold_rows = []
    for donor in sorted(set(source.recording_ids)):
        folded_source = filter_selection_by_recording(source, excluded_recording=donor)
        if not valid_selection(folded_source, min_cells_per_class=min_cells_per_class):
            continue
        row, gene_indices = evaluate_full_expression_direction(
            adata,
            folded_source,
            target,
            gene_symbols=gene_symbols,
            n_genes=n_genes,
            excluded_symbols=excluded_symbols,
            seed=seed,
            l2=l2,
            min_delta=min_delta,
            min_target_improvement=min_target_improvement,
        )
        donor_fold_rows.append(
            compact_control_row(
                row,
                roi0=source_roi0,
                roi1=source_roi1,
                n_genes=len(gene_indices),
                control="source_donor_heldout",
                fold=donor,
            )
        )

    target_shuffle_rows = []
    shuffled_target = ExpressionSelection(
        name=f"{target.name}_target_roi_shuffle",
        species=target.species,
        row_indices=target.row_indices,
        y=shuffle_labels_within_recording(target.y, target.recording_ids, seed=seed + 10_000),
        recording_ids=target.recording_ids,
    )
    row, gene_indices = evaluate_full_expression_direction(
        adata,
        source,
        shuffled_target,
        gene_symbols=gene_symbols,
        n_genes=n_genes,
        excluded_symbols=excluded_symbols,
        seed=seed,
        l2=l2,
        min_delta=min_delta,
        min_target_improvement=min_target_improvement,
    )
    target_shuffle_rows.append(
        compact_control_row(
            row,
            roi0=source_roi0,
            roi1=source_roi1,
            n_genes=len(gene_indices),
            control="target_roi_label_shuffle_within_donor",
            fold="seed",
        )
    )
    return {
        "pair": pair,
        "summary": control_decision(donor_fold_rows, target_shuffle_rows),
        "donor_fold_rows": donor_fold_rows,
        "target_shuffle_rows": target_shuffle_rows,
    }


def build_report(args: argparse.Namespace) -> dict:
    seed_report = read_json(args.seed_sensitivity)
    pairs = robust_pairs(seed_report)
    if args.pair:
        pairs = args.pair
    pairs = pairs[: args.max_pairs]
    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        frame = hmba_obs_frame(adata, args.metadata_dir)
        gene_symbols = adata.var["gene_symbol"].astype(str).to_numpy()
        results = [
            evaluate_candidate_controls(
                adata,
                frame,
                gene_symbols,
                pair=pair,
                max_rows_per_species=args.max_rows_per_species,
                min_cells_per_class=args.min_cells_per_class,
                n_genes=args.n_genes,
                excluded_symbols=set(args.exclude_gene_symbol),
                seed=args.seed,
                l2=args.l2,
                min_delta=args.min_delta,
                min_target_improvement=args.min_target_improvement,
            )
            for pair in pairs
        ]
    finally:
        adata.file.close()
    passed = [row for row in results if row["summary"]["decision"] == "donor_and_roi_control_passed"]
    return {
        "target_claim": "ABC HMBA full-expression cross-species candidates survive donor-heldout and ROI-negative controls",
        "feature_family": "source_selected_high_variance_full_expression_excluding_marker_panel",
        "controls": {
            "source_donor_heldout": True,
            "target_roi_label_shuffle_within_donor": True,
            "excluded_marker_genes": list(args.exclude_gene_symbol),
        },
        "summary": {
            "decision": "publication_control_candidate" if passed else "control_failed",
            "n_pairs": len(results),
            "n_passed_pairs": len(passed),
            "passed_pairs": [row["pair"] for row in passed],
            "next_action": (
                "Write the HMBA full-expression cross-species result package and add manuscript-grade figures."
                if passed
                else "Refine full-expression candidate controls; current donor/ROI controls did not pass."
            ),
        },
        "pair_results": results,
    }


def markdown_report(report: dict) -> str:
    lines = [
        "# ABC HMBA Full Expression Controls",
        "",
        f"- target claim: {report['target_claim']}",
        f"- feature family: {report['feature_family']}",
        f"- decision: {report['summary']['decision']}",
        f"- robust pairs tested: {report['summary']['n_pairs']}",
        f"- pairs passed controls: {report['summary']['n_passed_pairs']}",
        f"- next action: {report['summary']['next_action']}",
        "",
        "| pair | decision | donor folds | donor candidates | donor fraction | target shuffle candidates | max target shuffle AUC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["pair_results"]:
        summary = row["summary"]
        max_auc = summary["max_target_shuffle_true_auc"]
        max_auc_text = f"{max_auc:.3f}" if math.isfinite(float(max_auc)) else "nan"
        lines.append(
            f"| {row['pair']} | {summary['decision']} | {summary['n_donor_folds']} | "
            f"{summary['n_donor_fold_candidates']} | {summary['donor_fold_candidate_fraction']:.3f} | "
            f"{summary['n_target_shuffle_candidates']} | {max_auc_text} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-sensitivity", type=Path, default=DEFAULT_SEED_SENSITIVITY_JSON)
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--pair", action="append")
    parser.add_argument("--max-pairs", type=int, default=3)
    parser.add_argument("--max-rows-per-species", type=int, default=3000)
    parser.add_argument("--min-cells-per-class", type=int, default=400)
    parser.add_argument("--n-genes", type=int, default=512)
    parser.add_argument("--exclude-gene-symbol", action="append", default=list(MARKER_GENES))
    parser.add_argument("--min-delta", type=float, default=0.03)
    parser.add_argument("--min-target-improvement", type=float, default=0.53)
    parser.add_argument("--l2", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    args.output_md.write_text(markdown_report(report))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
