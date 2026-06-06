"""Evaluate an ensemble of compatible HMBA expression encoder checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scipy import sparse


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_abc_hmba_full_expression_controls import parse_full_expression_pair  # noqa: E402
from scripts.audit_abc_hmba_full_expression_validation import DEFAULT_H5AD, DEFAULT_METADATA_DIR, expression_selection, hmba_obs_frame, read_json  # noqa: E402
from scripts.audit_hmba_expression_encoder_controls import evaluate_pair_controls  # noqa: E402
from scripts.train_hmba_expression_encoder import (  # noqa: E402
    DEFAULT_PACKAGE_JSON,
    ExpressionAutoencoder,
    encode_matrix,
    evaluate_embedding_direction,
    promoted_pairs,
    unique_selection_specs,
)


DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_expression_encoder_ensemble.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_expression_encoder_ensemble.md"


def average_embedding_arrays(embedding_sets: list[dict[tuple[str, str, str], np.ndarray]]) -> dict[tuple[str, str, str], np.ndarray]:
    if not embedding_sets:
        return {}
    keys = set(embedding_sets[0])
    for embedding_set in embedding_sets[1:]:
        if set(embedding_set) != keys:
            raise ValueError("all embedding sets must contain the same selection specs")
    averaged = {}
    for key in sorted(keys):
        arrays = [embedding_set[key] for embedding_set in embedding_sets]
        first_shape = arrays[0].shape
        if any(array.shape != first_shape for array in arrays):
            raise ValueError(f"incompatible embedding shape for {key}")
        averaged[key] = np.mean(np.stack(arrays, axis=0), axis=0).astype(np.float32)
    return averaged


def ensemble_control_decision(pair_results: list[dict]) -> str:
    passed = [row for row in pair_results if row.get("summary", {}).get("decision") == "representation_controls_passed"]
    return "representation_control_candidate" if pair_results and len(passed) == len(pair_results) else "representation_controls_incomplete"


def load_encoder(checkpoint_path: Path) -> tuple[ExpressionAutoencoder, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = ExpressionAutoencoder(
        input_dim=int(checkpoint["input_dim"]),
        embedding_dim=int(checkpoint["embedding_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=0.0,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def assert_compatible_checkpoints(checkpoints: list[dict]) -> np.ndarray:
    if not checkpoints:
        raise ValueError("at least one checkpoint is required")
    gene_indices = np.asarray(checkpoints[0]["gene_indices"], dtype=np.int64)
    for checkpoint in checkpoints[1:]:
        other_gene_indices = np.asarray(checkpoint["gene_indices"], dtype=np.int64)
        if not np.array_equal(gene_indices, other_gene_indices):
            raise ValueError("ensemble checkpoints must use identical gene indices")
        for key in ["input_dim", "embedding_dim", "hidden_dim"]:
            if int(checkpoint[key]) != int(checkpoints[0][key]):
                raise ValueError(f"ensemble checkpoints must use identical {key}")
    return gene_indices


def markdown_report(report: dict) -> str:
    lines = [
        "# HMBA Expression Encoder Ensemble",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- nominal candidates: `{report['summary']['n_nominal_candidates']}` / `{report['summary']['n_pairs']}`",
        f"- control passed pairs: `{report['summary']['n_control_passed_pairs']}` / `{report['summary']['n_pairs']}`",
        "",
        "## Nominal Transfer",
        "",
        "| pair | decision | AUC | delta shuffle | delta total |",
        "|---|---|---:|---:|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['pair']} | {row['decision']} | {row['true_centered_auc']:.3f} | "
            f"{row['delta_vs_shuffle']:+.3f} | {row['delta_vs_total']:+.3f} |"
        )
    lines.extend(
        [
            "",
            "## Controls",
            "",
            "| pair | decision | donor candidates | donor folds | target shuffle candidates |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in report["pair_results"]:
        summary = row["summary"]
        lines.append(
            f"| {row['pair']} | {summary['decision']} | {summary['n_donor_fold_candidates']} | "
            f"{summary['n_donor_folds']} | {summary['n_target_shuffle_candidates']} |"
        )
    return "\n".join(lines) + "\n"


def build_report(args: argparse.Namespace) -> dict:
    package = read_json(args.package)
    pairs = promoted_pairs(package)[: args.max_pairs]
    models = []
    checkpoints = []
    for checkpoint_path in args.checkpoint:
        model, checkpoint = load_encoder(checkpoint_path)
        models.append(model)
        checkpoints.append(checkpoint)
    gene_indices = assert_compatible_checkpoints(checkpoints)

    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        frame = hmba_obs_frame(adata, args.metadata_dir)
        selections_by_spec = {}
        single_model_embedding_sets = []
        for _model in models:
            single_model_embedding_sets.append({})
        for spec in unique_selection_specs(pairs):
            species, roi0, roi1 = spec
            selection = expression_selection(
                frame,
                species=species,
                roi0=roi0,
                roi1=roi1,
                max_rows=args.max_rows_per_selection,
                min_cells_per_class=args.min_cells_per_class,
                seed=args.seed,
            )
            if selection is None:
                continue
            matrix = adata.X[selection.row_indices, :][:, gene_indices]
            if not sparse.issparse(matrix):
                matrix = sparse.csr_matrix(matrix)
            selections_by_spec[spec] = selection
            for idx, model in enumerate(models):
                single_model_embedding_sets[idx][spec] = encode_matrix(model, matrix, batch_size=args.batch_size, device_name=args.device)
        embeddings_by_spec = average_embedding_arrays(single_model_embedding_sets)
    finally:
        adata.file.close()

    rows = []
    for pair in pairs:
        source_species, source_roi0, source_roi1, target_species, target_roi0, target_roi1 = parse_full_expression_pair(pair)
        source_spec = (source_species, source_roi0, source_roi1)
        target_spec = (target_species, target_roi0, target_roi1)
        if source_spec not in selections_by_spec or target_spec not in selections_by_spec:
            continue
        rows.append(
            evaluate_embedding_direction(
                selections_by_spec[source_spec],
                selections_by_spec[target_spec],
                embeddings_by_spec[source_spec],
                embeddings_by_spec[target_spec],
                seed=args.seed,
                l2=args.l2,
                min_delta=args.min_delta,
                min_target_improvement=args.min_target_improvement,
            )
        )

    pair_results = [
        evaluate_pair_controls(
            pair,
            selections_by_spec,
            embeddings_by_spec,
            seed=args.seed,
            l2=args.l2,
            min_delta=args.min_delta,
            min_target_improvement=args.min_target_improvement,
            min_cells_per_class=args.min_cells_per_class,
        )
        for pair in pairs
    ]
    nominal_candidates = [row for row in rows if row["decision"] == "candidate"]
    passed_controls = [row for row in pair_results if row["summary"]["decision"] == "representation_controls_passed"]
    decision = (
        "ensemble_representation_candidate"
        if len(nominal_candidates) == len(rows) and ensemble_control_decision(pair_results) == "representation_control_candidate"
        else "ensemble_representation_incomplete"
    )
    return {
        "target_claim": "An averaged ensemble of compatible HMBA expression encoders supports frozen-embedding transfer.",
        "checkpoints": [str(path) for path in args.checkpoint],
        "summary": {
            "decision": decision,
            "n_pairs": len(rows),
            "n_nominal_candidates": len(nominal_candidates),
            "n_control_passed_pairs": len(passed_controls),
            "candidate_pairs": [row["pair"] for row in nominal_candidates],
        },
        "rows": rows,
        "pair_results": pair_results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_JSON)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--max-pairs", type=int, default=3)
    parser.add_argument("--max-rows-per-selection", type=int, default=6000)
    parser.add_argument("--min-cells-per-class", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--l2", type=float, default=10.0)
    parser.add_argument("--min-delta", type=float, default=0.03)
    parser.add_argument("--min-target-improvement", type=float, default=0.53)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.output_md.write_text(markdown_report(report))
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
