"""Validate ABC HMBA marker leads with full aligned expression."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_abc_hmba_aligned_marker_transfer import MARKER_GENES  # noqa: E402
from scripts.audit_cross_species_falcon_kinematic_gate import (  # noqa: E402
    SpeciesPayload,
    evaluate_pair,
)
from scripts.audit_cross_species_harmonized_anatomy_gate import balanced_rows  # noqa: E402


DEFAULT_H5AD = (
    REPO_ROOT
    / "data/abc_atlas_cache/releases/20260415/expression_matrices/HMBA-10xMultiome-BG-Aligned/20260331/HMBA-10xMultiome-BG-Aligned-log2.h5ad"
)
DEFAULT_METADATA_DIR = (
    REPO_ROOT / "data/abc_atlas_cache/releases/20260415/metadata/HMBA-10xMultiome-BG-Aligned/20260415"
)
DEFAULT_MARKER_SEED_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_marker_seed_sensitivity.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_validation.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/cross_species_abc_hmba_full_expression_validation.md"


@dataclass(frozen=True)
class ExpressionSelection:
    name: str
    species: str
    row_indices: np.ndarray
    y: np.ndarray
    recording_ids: list[str]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def marker_seed_roi_pairs(report: dict) -> list[tuple[str, str]]:
    values = report.get("summary", {}).get("robust_candidate_roi_pairs") or report.get("summary", {}).get(
        "candidate_roi_pairs", []
    )
    pairs = []
    for value in values:
        parts = str(value).split("_vs_", 1)
        if len(parts) == 2:
            pairs.append((parts[0], parts[1]))
    return pairs


def merge_obs_with_hmba_labels(obs: pd.DataFrame, library: pd.DataFrame, donor: pd.DataFrame) -> pd.DataFrame:
    out = obs.copy()
    if "row_idx" not in out:
        out["row_idx"] = np.arange(len(out), dtype=np.int64)
    return out.merge(library, on=["library_label", "donor_label"], how="left").merge(donor, on="donor_label", how="left")


def hmba_obs_frame(adata: ad.AnnData, metadata_dir: Path) -> pd.DataFrame:
    obs = adata.obs.reset_index()[["cell_label", "donor_label", "library_label"]]
    library = pd.read_csv(
        metadata_dir / "library.csv",
        usecols=["library_label", "donor_label", "region_of_interest_label"],
    )
    donor = pd.read_csv(
        metadata_dir / "donor.csv",
        usecols=["donor_label", "species_genus", "species_scientific_name"],
    )
    return merge_obs_with_hmba_labels(obs, library, donor)


def expression_selection(
    frame: pd.DataFrame,
    *,
    species: str,
    roi0: str,
    roi1: str,
    max_rows: int,
    min_cells_per_class: int,
    seed: int,
) -> ExpressionSelection | None:
    subset = frame[
        (frame["species_genus"] == species)
        & (frame["region_of_interest_label"].isin([roi0, roi1]))
    ].copy()
    if subset.empty:
        return None
    labels = (subset["region_of_interest_label"] == roi1).astype(np.int64).to_numpy()
    rows = [
        (str(donor), float(idx), int(label))
        for idx, (donor, label) in enumerate(zip(subset["donor_label"], labels))
    ]
    keep_rows = balanced_rows(rows, limit=max_rows, seed=seed)
    keep_idx = np.asarray([int(row[1]) for row in keep_rows], dtype=np.int64)
    y = labels[keep_idx]
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) != 2 or np.any(counts < min_cells_per_class):
        return None
    species_name = (
        str(subset["species_scientific_name"].dropna().iloc[0])
        if subset["species_scientific_name"].notna().any()
        else species
    )
    return ExpressionSelection(
        name=f"{species}_{roi0}_vs_{roi1}_full",
        species=species_name,
        row_indices=subset.iloc[keep_idx]["row_idx"].to_numpy(dtype=np.int64),
        y=y,
        recording_ids=subset.iloc[keep_idx]["donor_label"].astype(str).tolist(),
    )


def choose_source_variable_genes(
    source_x: sparse.spmatrix,
    gene_symbols: np.ndarray,
    *,
    n_genes: int,
    excluded_symbols: set[str],
) -> np.ndarray:
    matrix = source_x.tocsr().astype(np.float64)
    mean = np.asarray(matrix.mean(axis=0)).ravel()
    second = np.asarray(matrix.power(2).mean(axis=0)).ravel()
    variance = second - mean * mean
    excluded = np.asarray([str(symbol) in excluded_symbols for symbol in gene_symbols], dtype=bool)
    variance[excluded] = -np.inf
    if n_genes >= len(variance):
        selected = np.flatnonzero(np.isfinite(variance))
        return selected[np.argsort(variance[selected])[::-1]]
    return np.argsort(variance)[::-1][:n_genes]


def dense_feature_matrix(matrix: sparse.spmatrix, gene_indices: np.ndarray) -> np.ndarray:
    selected = matrix[:, gene_indices].astype(np.float64)
    totals = np.asarray(selected.sum(axis=1)).ravel()
    values = selected.toarray()
    return np.column_stack([totals, values])


def evaluate_full_expression_direction(
    adata: ad.AnnData,
    source: ExpressionSelection,
    target: ExpressionSelection,
    *,
    gene_symbols: np.ndarray,
    n_genes: int,
    excluded_symbols: set[str],
    seed: int,
    l2: float,
    min_delta: float,
    min_target_improvement: float,
) -> tuple[dict, np.ndarray]:
    source_x_all = adata.X[source.row_indices, :]
    target_x_all = adata.X[target.row_indices, :]
    if not sparse.issparse(source_x_all):
        source_x_all = sparse.csr_matrix(source_x_all)
    if not sparse.issparse(target_x_all):
        target_x_all = sparse.csr_matrix(target_x_all)
    gene_indices = choose_source_variable_genes(
        source_x_all,
        gene_symbols,
        n_genes=n_genes,
        excluded_symbols=excluded_symbols,
    )
    source_payload = SpeciesPayload(
        source.name,
        source.species,
        dense_feature_matrix(source_x_all, gene_indices),
        source.y,
        source.recording_ids,
    )
    target_payload = SpeciesPayload(
        target.name,
        target.species,
        dense_feature_matrix(target_x_all, gene_indices),
        target.y,
        target.recording_ids,
    )
    row = evaluate_pair(
        source_payload,
        target_payload,
        seed=seed,
        l2=l2,
        min_delta=min_delta,
        min_target_improvement=min_target_improvement,
    )
    return row, gene_indices


def compact_full_expression_row(row: dict, *, roi0: str, roi1: str, n_genes: int) -> dict:
    metrics = row["true_vs_shuffle"]
    return {
        "roi_pair": f"{roi0}_vs_{roi1}",
        "pair": f"{row['source']}->{row['target']}",
        "decision": row["decision"],
        "n_genes": int(n_genes),
        "true_centered_auc": row["true_centered_auc"],
        "shuffle_centered_auc": row["shuffle_centered_auc"],
        "total_centered_auc": row["total_centered_auc"],
        "delta_vs_shuffle": row["delta_vs_shuffle"],
        "delta_vs_total": row["delta_vs_total"],
        "target0_improved_fraction": metrics["target0_improved_fraction"],
        "target1_improved_fraction": metrics["target1_improved_fraction"],
        "balanced_target_improvement": min(
            metrics["target0_improved_fraction"],
            metrics["target1_improved_fraction"],
        ),
        "n_train_samples": row["n_train_samples"],
        "n_eval_samples": row["n_eval_samples"],
    }


def summarize_rows(rows: list[dict], *, n_roi_pairs: int) -> dict:
    candidates = [row for row in rows if row["decision"] == "candidate"]
    return {
        "decision": "full_expression_candidate" if candidates else "no_full_expression_candidate",
        "n_roi_pairs": n_roi_pairs,
        "n_pairs": len(rows),
        "n_candidates": len(candidates),
        "candidate_pairs": sorted({row["pair"] for row in candidates}),
        "candidate_roi_pairs": sorted({row["roi_pair"] for row in candidates}),
        "next_action": (
            "Run seed sensitivity and donor/ROI negative controls for full-expression HMBA candidates."
            if candidates
            else "Full aligned expression did not validate the HMBA marker candidates under current gates."
        ),
    }


def build_report(args: argparse.Namespace) -> dict:
    marker_report = read_json(args.marker_seed_sensitivity)
    roi_pairs = marker_seed_roi_pairs(marker_report)
    if args.roi_pair:
        requested = []
        for value in args.roi_pair:
            parts = value.split(":", 1)
            if len(parts) != 2:
                raise ValueError("ROI pair must be ROI0:ROI1")
            requested.append((parts[0], parts[1]))
        roi_pairs = requested
    roi_pairs = roi_pairs[: args.max_roi_pairs]
    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        frame = hmba_obs_frame(adata, args.metadata_dir)
        gene_symbols = adata.var["gene_symbol"].astype(str).to_numpy()
        rows = []
        for roi0, roi1 in roi_pairs:
            human = expression_selection(
                frame,
                species="Human",
                roi0=roi0,
                roi1=roi1,
                max_rows=args.max_rows_per_species,
                min_cells_per_class=args.min_cells_per_class,
                seed=args.seed,
            )
            macaque = expression_selection(
                frame,
                species="Macaque",
                roi0=roi0,
                roi1=roi1,
                max_rows=args.max_rows_per_species,
                min_cells_per_class=args.min_cells_per_class,
                seed=args.seed,
            )
            if human is None or macaque is None:
                continue
            for source, target in [(human, macaque), (macaque, human)]:
                row, gene_indices = evaluate_full_expression_direction(
                    adata,
                    source,
                    target,
                    gene_symbols=gene_symbols,
                    n_genes=args.n_genes,
                    excluded_symbols=set(args.exclude_gene_symbol),
                    seed=args.seed,
                    l2=args.l2,
                    min_delta=args.min_delta,
                    min_target_improvement=args.min_target_improvement,
                )
                compact = compact_full_expression_row(row, roi0=roi0, roi1=roi1, n_genes=len(gene_indices))
                compact["selected_gene_symbols"] = [str(gene_symbols[idx]) for idx in gene_indices[: args.top_genes_to_record]]
                rows.append(compact)
    finally:
        adata.file.close()
    rows.sort(
        key=lambda row: (
            row["decision"] == "candidate",
            row["balanced_target_improvement"],
            row["delta_vs_shuffle"],
            row["delta_vs_total"],
        ),
        reverse=True,
    )
    return {
        "target_claim": "ABC HMBA full aligned-expression human/macaque basal ganglia ROI transfer",
        "feature_family": "source_selected_high_variance_full_expression_excluding_marker_panel",
        "controls": {
            "source_only_gene_selection": True,
            "excluded_marker_genes": list(args.exclude_gene_symbol),
            "label_shuffle": True,
            "selected_gene_total_expression_control": True,
            "donor_centered_auc": True,
        },
        "summary": summarize_rows(rows, n_roi_pairs=len(roi_pairs)),
        "best_rows": rows[: args.top_n],
    }


def markdown_report(report: dict) -> str:
    lines = [
        "# ABC HMBA Full Expression Validation",
        "",
        f"- target claim: {report['target_claim']}",
        f"- feature family: {report['feature_family']}",
        f"- decision: {report['summary']['decision']}",
        f"- ROI pairs scanned: {report['summary']['n_roi_pairs']}",
        f"- transfer pairs evaluated: {report['summary']['n_pairs']}",
        f"- candidates: {report['summary']['n_candidates']}",
        f"- next action: {report['summary']['next_action']}",
        "",
        "| rank | ROI pair | pair | genes | true AUC | shuffle AUC | total AUC | delta shuffle | delta total | target0 | target1 | decision |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx, row in enumerate(report["best_rows"], start=1):
        values = [
            row["true_centered_auc"],
            row["shuffle_centered_auc"],
            row["total_centered_auc"],
            row["delta_vs_shuffle"],
            row["delta_vs_total"],
            row["target0_improved_fraction"],
            row["target1_improved_fraction"],
        ]
        formatted = [f"{float(value):.3f}" if math.isfinite(float(value)) else "nan" for value in values]
        lines.append(
            f"| {idx} | {row['roi_pair']} | {row['pair']} | {row['n_genes']} | "
            f"{formatted[0]} | {formatted[1]} | {formatted[2]} | {formatted[3]} | {formatted[4]} | "
            f"{formatted[5]} | {formatted[6]} | {row['decision']} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--marker-seed-sensitivity", type=Path, default=DEFAULT_MARKER_SEED_JSON)
    parser.add_argument("--roi-pair", action="append")
    parser.add_argument("--max-roi-pairs", type=int, default=8)
    parser.add_argument("--max-rows-per-species", type=int, default=4000)
    parser.add_argument("--min-cells-per-class", type=int, default=500)
    parser.add_argument("--n-genes", type=int, default=512)
    parser.add_argument("--exclude-gene-symbol", action="append", default=list(MARKER_GENES))
    parser.add_argument("--top-genes-to-record", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=0.03)
    parser.add_argument("--min-target-improvement", type=float, default=0.53)
    parser.add_argument("--l2", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-n", type=int, default=30)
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
