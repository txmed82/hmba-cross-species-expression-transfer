"""Reviewer-requested additions for the ABC HMBA full-expression transfer result."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_abc_hmba_aligned_marker_transfer import MARKER_GENES  # noqa: E402
from scripts.audit_abc_hmba_full_expression_controls import parse_full_expression_pair  # noqa: E402
from scripts.audit_abc_hmba_full_expression_validation import (  # noqa: E402
    DEFAULT_H5AD,
    DEFAULT_METADATA_DIR,
    ExpressionSelection,
    choose_source_variable_genes,
    dense_feature_matrix,
    expression_selection,
    hmba_obs_frame,
    read_json,
)
from scripts.audit_cross_species_falcon_kinematic_gate import SpeciesPayload, evaluate_pair  # noqa: E402
from scripts.audit_cross_species_harmonized_anatomy_gate import centered_auc  # noqa: E402
from scripts.audit_dandi_000688_model_free_smoke import auc, fit_ridge_scores  # noqa: E402


DEFAULT_PACKAGE_JSON = REPO_ROOT / "docs/hmba_full_expression_publication_candidate.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_full_expression_review_additions.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_full_expression_review_additions.md"


def finite_mean(values: list[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else float("nan")


def bootstrap_auc_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    recording_ids: list[str],
    *,
    n_bootstrap: int,
    seed: int,
    alpha: float = 0.05,
) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    recording_ids = list(recording_ids)
    observed = centered_auc(scores, labels, recording_ids)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(labels), size=len(labels))
        if len(np.unique(labels[idx])) < 2:
            continue
        values.append(centered_auc(scores[idx], labels[idx], [recording_ids[i] for i in idx]))
    if not values:
        return {"auc": observed, "ci_low": float("nan"), "ci_high": float("nan"), "n_bootstrap": 0}
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return {"auc": observed, "ci_low": float(low), "ci_high": float(high), "n_bootstrap": len(values)}


def target_only_donor_heldout_scores(
    target_x: np.ndarray,
    target_y: np.ndarray,
    recording_ids: list[str],
    *,
    l2: float,
    min_train_per_class: int,
) -> np.ndarray:
    target_y = np.asarray(target_y, dtype=np.int64)
    scores = np.full(len(target_y), np.nan, dtype=np.float64)
    recording_ids = list(recording_ids)
    for donor in sorted(set(recording_ids)):
        test = np.asarray([value == donor for value in recording_ids], dtype=bool)
        train = ~test
        labels, counts = np.unique(target_y[train], return_counts=True)
        if len(labels) < 2 or np.any(counts < min_train_per_class):
            continue
        scores[test] = fit_ridge_scores(target_x[train], target_y[train], target_x[test], l2=l2)
    return scores


def pca_projection(source_x: np.ndarray, target_x: np.ndarray, *, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    joint = np.vstack([source_x, target_x]).astype(np.float64)
    mean = joint.mean(axis=0, keepdims=True)
    std = joint.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    joint_z = (joint - mean) / std
    _u, _s, vt = np.linalg.svd(joint_z, full_matrices=False)
    components = vt[: min(n_components, vt.shape[0])]
    projected = joint_z @ components.T
    return projected[: len(source_x)], projected[len(source_x) :]


def pca_knn_scores(source_x: np.ndarray, source_y: np.ndarray, target_x: np.ndarray, *, n_components: int, k: int) -> np.ndarray:
    source_z, target_z = pca_projection(source_x, target_x, n_components=n_components)
    distances = np.sum((target_z[:, None, :] - source_z[None, :, :]) ** 2, axis=2)
    k_eff = min(k, len(source_y))
    neighbors = np.argpartition(distances, kth=k_eff - 1, axis=1)[:, :k_eff]
    return np.mean(np.asarray(source_y, dtype=np.float64)[neighbors] > 0, axis=1)


def feature_count_summary(rows: list[dict]) -> dict[int, dict]:
    out = {}
    for n_genes in sorted({int(row["n_genes"]) for row in rows}):
        subset = [row for row in rows if int(row["n_genes"]) == n_genes]
        out[n_genes] = {
            "n_pairs": len(subset),
            "n_candidates": sum(1 for row in subset if row.get("decision") == "candidate"),
            "mean_auc": finite_mean([row.get("true_centered_auc", float("nan")) for row in subset]),
            "mean_delta_vs_total": finite_mean([row.get("delta_vs_total", float("nan")) for row in subset]),
        }
    return out


def selected_expression_matrices(
    adata: ad.AnnData,
    source: ExpressionSelection,
    target: ExpressionSelection,
    gene_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    source_x_all = adata.X[source.row_indices, :]
    target_x_all = adata.X[target.row_indices, :]
    if not sparse.issparse(source_x_all):
        source_x_all = sparse.csr_matrix(source_x_all)
    if not sparse.issparse(target_x_all):
        target_x_all = sparse.csr_matrix(target_x_all)
    return dense_feature_matrix(source_x_all, gene_indices), dense_feature_matrix(target_x_all, gene_indices)


def source_frozen_scores(source_x: np.ndarray, source_y: np.ndarray, target_x: np.ndarray, *, l2: float) -> np.ndarray:
    return fit_ridge_scores(source_x, source_y, target_x, l2=l2)


def target_centroid_scores(target_x: np.ndarray, target_y: np.ndarray) -> np.ndarray:
    class0 = target_x[target_y == 0]
    class1 = target_x[target_y == 1]
    if len(class0) == 0 or len(class1) == 0:
        return np.full(len(target_y), np.nan, dtype=np.float64)
    c0 = class0.mean(axis=0)
    c1 = class1.mean(axis=0)
    direction = c1 - c0
    return target_x @ direction


def pseudo_bulk_rows(x: np.ndarray, y: np.ndarray, recording_ids: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows = []
    labels = []
    rids = []
    for rid in sorted(set(recording_ids)):
        for label in [0, 1]:
            keep = np.asarray([(value == rid) and int(row_y) == label for value, row_y in zip(recording_ids, y)], dtype=bool)
            if np.any(keep):
                rows.append(x[keep].mean(axis=0))
                labels.append(label)
                rids.append(rid)
    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64), rids


def evaluate_direction_review(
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
    n_bootstrap: int,
    pca_components: int,
    knn_k: int,
    min_train_per_class: int,
) -> dict:
    source_x_all = adata.X[source.row_indices, :]
    if not sparse.issparse(source_x_all):
        source_x_all = sparse.csr_matrix(source_x_all)
    gene_indices = choose_source_variable_genes(
        source_x_all,
        gene_symbols,
        n_genes=n_genes,
        excluded_symbols=excluded_symbols,
    )
    source_x, target_x = selected_expression_matrices(adata, source, target, gene_indices)
    source_payload = SpeciesPayload(source.name, source.species, source_x, source.y, source.recording_ids)
    target_payload = SpeciesPayload(target.name, target.species, target_x, target.y, target.recording_ids)
    row = evaluate_pair(
        source_payload,
        target_payload,
        seed=seed,
        l2=l2,
        min_delta=min_delta,
        min_target_improvement=min_target_improvement,
    )
    frozen_scores = source_frozen_scores(source_x, source.y, target_x, l2=l2)
    target_scores = target_only_donor_heldout_scores(
        target_x,
        target.y,
        target.recording_ids,
        l2=l2,
        min_train_per_class=min_train_per_class,
    )
    target_valid = np.isfinite(target_scores)
    target_only_auc = (
        centered_auc(target_scores[target_valid], target.y[target_valid], [rid for rid, valid in zip(target.recording_ids, target_valid) if valid])
        if np.any(target_valid)
        else float("nan")
    )
    knn_scores = pca_knn_scores(source_x, source.y, target_x, n_components=pca_components, k=knn_k)
    centroid_scores = target_centroid_scores(target_x, target.y)
    pb_x, pb_y, pb_rids = pseudo_bulk_rows(target_x, target.y, target.recording_ids)
    pb_centroid_auc = centered_auc(target_centroid_scores(pb_x, pb_y), pb_y, pb_rids) if len(pb_y) else float("nan")
    true_ci = bootstrap_auc_ci(frozen_scores, target.y, target.recording_ids, n_bootstrap=n_bootstrap, seed=seed)
    total_scores = fit_ridge_scores(source_x[:, :1], source.y, target_x[:, :1], l2=l2)
    delta_values = []
    rng = np.random.default_rng(seed + 123_456)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(target.y), size=len(target.y))
        if len(np.unique(target.y[idx])) < 2:
            continue
        rids = [target.recording_ids[i] for i in idx]
        delta_values.append(centered_auc(frozen_scores[idx], target.y[idx], rids) - centered_auc(total_scores[idx], target.y[idx], rids))
    delta_low, delta_high = (np.quantile(delta_values, [0.025, 0.975]) if delta_values else (float("nan"), float("nan")))
    return {
        "pair": f"{row['source']}->{row['target']}",
        "roi_pair": row["source"].split("_", 1)[1].removesuffix("_full"),
        "n_genes": int(len(gene_indices)),
        "decision": row["decision"],
        "source_frozen_auc": row["true_centered_auc"],
        "target_only_donor_heldout_auc": float(target_only_auc),
        "source_minus_target_only_auc": row["true_centered_auc"] - float(target_only_auc),
        "shuffle_auc": row["shuffle_centered_auc"],
        "total_expression_auc": row["total_centered_auc"],
        "delta_vs_shuffle": row["delta_vs_shuffle"],
        "delta_vs_total": row["delta_vs_total"],
        "source_frozen_auc_ci": true_ci,
        "delta_vs_total_ci": {
            "delta": row["delta_vs_total"],
            "ci_low": float(delta_low),
            "ci_high": float(delta_high),
            "n_bootstrap": len(delta_values),
        },
        "pca_knn_auc": centered_auc(knn_scores, target.y, target.recording_ids),
        "composition_proxy": {
            "target_centroid_auc": centered_auc(centroid_scores, target.y, target.recording_ids),
            "target_pseudobulk_centroid_auc": pb_centroid_auc,
            "source_frozen_minus_target_centroid_auc": row["true_centered_auc"] - centered_auc(centroid_scores, target.y, target.recording_ids),
        },
        "n_train_samples": row["n_train_samples"],
        "n_eval_samples": row["n_eval_samples"],
    }


def evaluate_feature_counts(
    adata: ad.AnnData,
    source: ExpressionSelection,
    target: ExpressionSelection,
    *,
    gene_symbols: np.ndarray,
    feature_counts: list[int],
    excluded_symbols: set[str],
    seed: int,
    l2: float,
    min_delta: float,
    min_target_improvement: float,
) -> list[dict]:
    rows = []
    for n_genes in feature_counts:
        row = evaluate_direction_review(
            adata,
            source,
            target,
            gene_symbols=gene_symbols,
            n_genes=n_genes,
            excluded_symbols=excluded_symbols,
            seed=seed,
            l2=l2,
            min_delta=min_delta,
            min_target_improvement=min_target_improvement,
            n_bootstrap=0,
            pca_components=min(30, n_genes),
            knn_k=15,
            min_train_per_class=1,
        )
        rows.append({key: row[key] for key in ["pair", "roi_pair", "n_genes", "decision", "source_frozen_auc", "delta_vs_total"]})
        rows[-1]["true_centered_auc"] = row["source_frozen_auc"]
    return rows


def markdown_report(report: dict) -> str:
    lines = [
        "# HMBA Full-Expression Review Additions",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- pairs: `{report['summary']['n_pairs']}`",
        "",
        "## Primary Baselines",
        "",
        "| pair | genes | source-frozen AUC | target-only AUC | source-target delta | PCA+kNN AUC | total AUC | delta total CI |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["primary_rows"]:
        ci = row["delta_vs_total_ci"]
        lines.append(
            f"| {row['pair']} | {row['n_genes']} | {row['source_frozen_auc']:.3f} | "
            f"{row['target_only_donor_heldout_auc']:.3f} | {row['source_minus_target_only_auc']:+.3f} | "
            f"{row['pca_knn_auc']:.3f} | {row['total_expression_auc']:.3f} | "
            f"{ci['ci_low']:.3f}..{ci['ci_high']:.3f} |"
        )
    lines.extend(["", "## Feature Count Robustness", "", "| genes | candidates | pairs | mean AUC | mean delta total |", "|---:|---:|---:|---:|---:|"])
    for n_genes, row in report["feature_count_summary"].items():
        lines.append(
            f"| {n_genes} | {row['n_candidates']} | {row['n_pairs']} | {row['mean_auc']:.3f} | {row['mean_delta_vs_total']:.3f} |"
        )
    lines.extend(["", "## Composition Proxy", "", "| pair | target centroid AUC | pseudobulk centroid AUC | source minus centroid |", "|---|---:|---:|---:|"])
    for row in report["primary_rows"]:
        proxy = row["composition_proxy"]
        lines.append(
            f"| {row['pair']} | {proxy['target_centroid_auc']:.3f} | "
            f"{proxy['target_pseudobulk_centroid_auc']:.3f} | {proxy['source_frozen_minus_target_centroid_auc']:+.3f} |"
        )
    return "\n".join(lines) + "\n"


def build_report(args: argparse.Namespace) -> dict:
    package = read_json(args.package)
    pairs = list(args.pair or package.get("summary", {}).get("passed_pairs", []))[: args.max_pairs]
    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        frame = hmba_obs_frame(adata, args.metadata_dir)
        gene_symbols = adata.var["gene_symbol"].astype(str).to_numpy()
        primary_rows = []
        feature_rows = []
        for pair in pairs:
            source_species, source_roi0, source_roi1, target_species, target_roi0, target_roi1 = parse_full_expression_pair(pair)
            source = expression_selection(
                frame,
                species=source_species,
                roi0=source_roi0,
                roi1=source_roi1,
                max_rows=args.max_rows_per_species,
                min_cells_per_class=args.min_cells_per_class,
                seed=args.seed,
            )
            target = expression_selection(
                frame,
                species=target_species,
                roi0=target_roi0,
                roi1=target_roi1,
                max_rows=args.max_rows_per_species,
                min_cells_per_class=args.min_cells_per_class,
                seed=args.seed,
            )
            if source is None or target is None:
                continue
            primary_rows.append(
                evaluate_direction_review(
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
                    n_bootstrap=args.n_bootstrap,
                    pca_components=args.pca_components,
                    knn_k=args.knn_k,
                    min_train_per_class=args.min_train_per_class,
                )
            )
            feature_rows.extend(
                evaluate_feature_counts(
                    adata,
                    source,
                    target,
                    gene_symbols=gene_symbols,
                    feature_counts=args.feature_count,
                    excluded_symbols=set(args.exclude_gene_symbol),
                    seed=args.seed,
                    l2=args.l2,
                    min_delta=args.min_delta,
                    min_target_improvement=args.min_target_improvement,
                )
            )
    finally:
        adata.file.close()
    summary = {
        "decision": "review_additions_complete" if primary_rows else "review_additions_incomplete",
        "n_pairs": len(primary_rows),
        "target_only_baseline": True,
        "pca_knn_integration_baseline": True,
        "bootstrap_ci": True,
        "feature_count_robustness": True,
        "composition_proxy": True,
    }
    return {
        "target_claim": "Reviewer-requested baselines and uncertainty for HMBA full-expression transfer.",
        "summary": summary,
        "primary_rows": primary_rows,
        "feature_count_rows": feature_rows,
        "feature_count_summary": {str(key): value for key, value in feature_count_summary(feature_rows).items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_JSON)
    parser.add_argument("--pair", action="append")
    parser.add_argument("--max-pairs", type=int, default=3)
    parser.add_argument("--max-rows-per-species", type=int, default=4000)
    parser.add_argument("--min-cells-per-class", type=int, default=500)
    parser.add_argument("--n-genes", type=int, default=512)
    parser.add_argument("--feature-count", type=int, action="append")
    parser.add_argument("--exclude-gene-symbol", action="append", default=list(MARKER_GENES))
    parser.add_argument("--min-delta", type=float, default=0.03)
    parser.add_argument("--min-target-improvement", type=float, default=0.53)
    parser.add_argument("--l2", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--pca-components", type=int, default=30)
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--min-train-per-class", type=int, default=50)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.feature_count is None:
        args.feature_count = [128, 256, 512, 1024]
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.output_md.write_text(markdown_report(report))
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
