"""Donor-heldout and ROI-shuffle controls for frozen HMBA expression embeddings."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scipy import sparse


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_abc_hmba_full_expression_controls import parse_full_expression_pair, shuffle_labels_within_recording, valid_selection  # noqa: E402
from scripts.audit_abc_hmba_full_expression_validation import DEFAULT_H5AD, DEFAULT_METADATA_DIR, ExpressionSelection, expression_selection, hmba_obs_frame, read_json  # noqa: E402
from scripts.train_hmba_expression_encoder import (  # noqa: E402
    DEFAULT_PACKAGE_JSON,
    ExpressionAutoencoder,
    encode_matrix,
    evaluate_embedding_direction,
    promoted_pairs,
)


DEFAULT_CHECKPOINT = REPO_ROOT / "models/hmba_expression_encoder_big_v1.pt"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_expression_encoder_big_v1_controls.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_expression_encoder_big_v1_controls.md"


def filter_embeddings_by_recording(
    selection: ExpressionSelection,
    embeddings: np.ndarray,
    *,
    excluded_recording: str,
) -> tuple[ExpressionSelection, np.ndarray]:
    keep = np.asarray([value != excluded_recording for value in selection.recording_ids], dtype=bool)
    filtered_selection = ExpressionSelection(
        name=f"{selection.name}_minus_{excluded_recording}",
        species=selection.species,
        row_indices=selection.row_indices[keep],
        y=selection.y[keep],
        recording_ids=[value for value, use in zip(selection.recording_ids, keep) if use],
    )
    return filtered_selection, embeddings[keep]


def shuffle_selection_labels_within_recording(selection: ExpressionSelection, *, seed: int) -> ExpressionSelection:
    return ExpressionSelection(
        name=f"{selection.name}_target_roi_shuffle",
        species=selection.species,
        row_indices=selection.row_indices,
        y=shuffle_labels_within_recording(selection.y, selection.recording_ids, seed=seed),
        recording_ids=selection.recording_ids,
    )


def representation_control_decision(donor_fold_rows: list[dict], target_shuffle_rows: list[dict]) -> dict:
    donor_candidates = [row for row in donor_fold_rows if row.get("decision") == "candidate"]
    shuffle_candidates = [row for row in target_shuffle_rows if row.get("decision") == "candidate"]
    donor_fraction = len(donor_candidates) / len(donor_fold_rows) if donor_fold_rows else 0.0
    max_shuffle_auc = max((float(row.get("true_centered_auc", float("nan"))) for row in target_shuffle_rows), default=float("nan"))
    passed = bool(donor_fold_rows) and donor_fraction >= 2 / 3 and not shuffle_candidates
    return {
        "decision": "representation_controls_passed" if passed else "representation_controls_failed",
        "n_donor_folds": len(donor_fold_rows),
        "n_donor_fold_candidates": len(donor_candidates),
        "donor_fold_candidate_fraction": donor_fraction,
        "n_target_shuffle_controls": len(target_shuffle_rows),
        "n_target_shuffle_candidates": len(shuffle_candidates),
        "max_target_shuffle_true_auc": max_shuffle_auc,
    }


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


def selection_specs(pairs: list[str]) -> list[tuple[str, str, str]]:
    specs = []
    for pair in pairs:
        source_species, source_roi0, source_roi1, target_species, target_roi0, target_roi1 = parse_full_expression_pair(pair)
        specs.append((source_species, source_roi0, source_roi1))
        specs.append((target_species, target_roi0, target_roi1))
    return sorted(set(specs))


def evaluate_pair_controls(
    pair: str,
    selections_by_spec: dict[tuple[str, str, str], ExpressionSelection],
    embeddings_by_spec: dict[tuple[str, str, str], np.ndarray],
    *,
    seed: int,
    l2: float,
    min_delta: float,
    min_target_improvement: float,
    min_cells_per_class: int,
) -> dict:
    source_species, source_roi0, source_roi1, target_species, target_roi0, target_roi1 = parse_full_expression_pair(pair)
    source_spec = (source_species, source_roi0, source_roi1)
    target_spec = (target_species, target_roi0, target_roi1)
    source = selections_by_spec[source_spec]
    target = selections_by_spec[target_spec]
    source_embeddings = embeddings_by_spec[source_spec]
    target_embeddings = embeddings_by_spec[target_spec]

    donor_fold_rows = []
    for donor in sorted(set(source.recording_ids)):
        folded_source, folded_source_embeddings = filter_embeddings_by_recording(
            source,
            source_embeddings,
            excluded_recording=donor,
        )
        if not valid_selection(folded_source, min_cells_per_class=min_cells_per_class):
            continue
        row = evaluate_embedding_direction(
            folded_source,
            target,
            folded_source_embeddings,
            target_embeddings,
            seed=seed,
            l2=l2,
            min_delta=min_delta,
            min_target_improvement=min_target_improvement,
        )
        row["control"] = "source_donor_heldout"
        row["fold"] = donor
        donor_fold_rows.append(row)

    shuffled_target = shuffle_selection_labels_within_recording(target, seed=seed + 10_000)
    target_shuffle_row = evaluate_embedding_direction(
        source,
        shuffled_target,
        source_embeddings,
        target_embeddings,
        seed=seed,
        l2=l2,
        min_delta=min_delta,
        min_target_improvement=min_target_improvement,
    )
    target_shuffle_row["control"] = "target_roi_label_shuffle_within_donor"
    target_shuffle_row["fold"] = "seed"
    target_shuffle_rows = [target_shuffle_row]
    return {
        "pair": pair,
        "summary": representation_control_decision(donor_fold_rows, target_shuffle_rows),
        "donor_fold_rows": donor_fold_rows,
        "target_shuffle_rows": target_shuffle_rows,
    }


def build_report(args: argparse.Namespace) -> dict:
    package = read_json(args.package)
    pairs = promoted_pairs(package)[: args.max_pairs]
    model, checkpoint = load_encoder(args.checkpoint)
    gene_indices = np.asarray(checkpoint["gene_indices"], dtype=np.int64)
    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        frame = hmba_obs_frame(adata, args.metadata_dir)
        selections_by_spec = {}
        embeddings_by_spec = {}
        for spec in selection_specs(pairs):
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
            embeddings_by_spec[spec] = encode_matrix(model, matrix, batch_size=args.batch_size, device_name=args.device)
    finally:
        adata.file.close()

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
    passed = [row for row in pair_results if row["summary"]["decision"] == "representation_controls_passed"]
    return {
        "target_claim": "Frozen HMBA expression embeddings survive donor-heldout and target ROI-shuffle controls.",
        "checkpoint": str(args.checkpoint),
        "summary": {
            "decision": "representation_control_candidate" if len(passed) == len(pair_results) and pair_results else "representation_controls_incomplete",
            "n_pairs": len(pair_results),
            "n_passed_pairs": len(passed),
            "passed_pairs": [row["pair"] for row in passed],
        },
        "pair_results": pair_results,
    }


def markdown_report(report: dict) -> str:
    lines = [
        "# HMBA Expression Encoder Controls",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- passed pairs: `{report['summary']['n_passed_pairs']}` / `{report['summary']['n_pairs']}`",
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
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_JSON)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--max-pairs", type=int, default=3)
    parser.add_argument("--max-rows-per-selection", type=int, default=6000)
    parser.add_argument("--min-cells-per-class", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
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
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
