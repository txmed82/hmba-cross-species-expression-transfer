"""Cross-primate HMBA aligned marker-expression anatomical transfer scan."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_cross_species_falcon_kinematic_gate import (  # noqa: E402
    SpeciesPayload,
    evaluate_pair,
)
from scripts.audit_cross_species_harmonized_anatomy_gate import balanced_rows  # noqa: E402


DEFAULT_HMBA_DIR = (
    REPO_ROOT / "data/abc_atlas_cache/releases/20260415/metadata/HMBA-10xMultiome-BG-Aligned/20260415"
)
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/cross_species_abc_hmba_aligned_marker_transfer.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/cross_species_abc_hmba_aligned_marker_transfer.md"
MARKER_GENES = ("AQP4", "PLP1", "SLC17A6", "PTPRC", "DRD1", "DRD2", "SLC32A1")


def merge_hmba_tables(
    expression: pd.DataFrame,
    metadata: pd.DataFrame,
    library: pd.DataFrame,
    donor: pd.DataFrame,
) -> pd.DataFrame:
    required = {"cell_label", *MARKER_GENES}
    missing = required - set(expression.columns)
    if missing:
        raise ValueError(f"expression table missing columns: {sorted(missing)}")
    merged = (
        expression.merge(metadata, on="cell_label", how="inner")
        .merge(library, on=["library_label", "donor_label"], how="left")
        .merge(donor, on="donor_label", how="left")
    )
    merged["marker_total"] = merged[list(MARKER_GENES)].sum(axis=1)
    return merged


def read_hmba_frame(base_dir: Path) -> pd.DataFrame:
    expression = pd.read_csv(base_dir / "example_gene_expression.csv")
    metadata = pd.read_csv(
        base_dir / "example_cell_metadata.csv",
        usecols=["cell_label", "donor_label", "library_label"],
    )
    library = pd.read_csv(
        base_dir / "library.csv",
        usecols=["library_label", "donor_label", "region_of_interest_label"],
    )
    donor = pd.read_csv(
        base_dir / "donor.csv",
        usecols=["donor_label", "species_genus", "species_scientific_name"],
    )
    return merge_hmba_tables(expression, metadata, library, donor)


def marker_payload(
    frame: pd.DataFrame,
    *,
    species: str,
    roi0: str,
    roi1: str,
    max_rows: int,
    seed: int,
) -> SpeciesPayload:
    subset = frame[
        (frame["species_genus"] == species)
        & (frame["region_of_interest_label"].isin([roi0, roi1]))
    ].copy()
    y = (subset["region_of_interest_label"] == roi1).astype(np.int64).to_numpy()
    x = subset[["marker_total", *MARKER_GENES]].astype(np.float64).to_numpy()
    recording_ids = subset["donor_label"].astype(str).tolist()
    rows = [(rid, float(idx), int(label)) for idx, (rid, label) in enumerate(zip(recording_ids, y))]
    keep_rows = balanced_rows(rows, limit=max_rows, seed=seed)
    keep_idx = [int(row[1]) for row in keep_rows]
    species_name = (
        str(subset["species_scientific_name"].dropna().iloc[0])
        if len(subset) and subset["species_scientific_name"].notna().any()
        else species
    )
    return SpeciesPayload(
        name=f"{species}_{roi0}_vs_{roi1}",
        species=species_name,
        x=x[keep_idx],
        y=y[keep_idx],
        recording_ids=[recording_ids[idx] for idx in keep_idx],
    )


def available_roi_pairs(
    frame: pd.DataFrame,
    *,
    species_pairs: list[tuple[str, str]],
    min_cells_per_class: int,
) -> list[tuple[str, str]]:
    needed_species = sorted({species for pair in species_pairs for species in pair})
    counts = pd.crosstab(frame["region_of_interest_label"], frame["species_genus"])
    common = [
        str(roi)
        for roi, row in counts.iterrows()
        if all(int(row.get(species, 0)) >= min_cells_per_class for species in needed_species)
    ]
    return [(left, right) for idx, left in enumerate(common) for right in common[idx + 1 :]]


def compact_pair(row: dict, *, roi0: str, roi1: str) -> dict:
    metrics = row["true_vs_shuffle"]
    return {
        "roi_pair": f"{roi0}_vs_{roi1}",
        "pair": f"{row['source']}->{row['target']}",
        "decision": row["decision"],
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


def viable_payload(payload: SpeciesPayload, *, min_cells_per_class: int) -> bool:
    labels, counts = np.unique(payload.y, return_counts=True)
    return len(labels) == 2 and bool(np.all(counts >= min_cells_per_class))


def build_report_from_frame(
    frame: pd.DataFrame,
    *,
    roi_pairs: list[tuple[str, str]] | None,
    species_pairs: list[tuple[str, str]],
    max_rows_per_species: int,
    min_cells_per_class: int,
    min_delta: float,
    min_target_improvement: float,
    l2: float,
    seed: int,
    top_n: int,
) -> dict:
    scan_pairs = roi_pairs or available_roi_pairs(
        frame,
        species_pairs=species_pairs,
        min_cells_per_class=min_cells_per_class,
    )
    datasets = []
    rows = []
    for roi0, roi1 in scan_pairs:
        for species0, species1 in species_pairs:
            payloads = {
                species0: marker_payload(
                    frame,
                    species=species0,
                    roi0=roi0,
                    roi1=roi1,
                    max_rows=max_rows_per_species,
                    seed=seed,
                ),
                species1: marker_payload(
                    frame,
                    species=species1,
                    roi0=roi0,
                    roi1=roi1,
                    max_rows=max_rows_per_species,
                    seed=seed,
                ),
            }
            for payload in payloads.values():
                datasets.append(
                    {
                        "name": payload.name,
                        "species": payload.species,
                        "n_cells": int(len(payload.y)),
                        "target1_fraction": float(np.mean(payload.y > 0)) if len(payload.y) else float("nan"),
                    }
                )
            if not all(viable_payload(payload, min_cells_per_class=min_cells_per_class) for payload in payloads.values()):
                continue
            for source, target in [(payloads[species0], payloads[species1]), (payloads[species1], payloads[species0])]:
                row = evaluate_pair(
                    source,
                    target,
                    seed=seed,
                    l2=l2,
                    min_delta=min_delta,
                    min_target_improvement=min_target_improvement,
                )
                rows.append(compact_pair(row, roi0=roi0, roi1=roi1))
    candidates = [row for row in rows if row["decision"] == "candidate"]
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
        "target_claim": "ABC HMBA aligned human/macaque basal ganglia ROI transfer from marker expression",
        "feature_family": "seven_marker_expression_plus_marker_total_control",
        "controls": {
            "label_shuffle": True,
            "total_expression_control": True,
            "donor_centered_auc": True,
        },
        "summary": {
            "decision": "candidate" if candidates else "no_cross_species_abc_hmba_marker_candidate",
            "n_roi_pairs": len(scan_pairs),
            "n_pairs": len(rows),
            "n_candidates": len(candidates),
            "candidate_pairs": sorted({row["pair"] for row in candidates}),
            "candidate_roi_pairs": sorted({row["roi_pair"] for row in candidates}),
            "next_action": (
                "Run seed sensitivity and full aligned expression validation for HMBA marker candidates."
                if candidates
                else "The HMBA marker-expression scan did not find a balanced cross-species candidate."
            ),
        },
        "datasets": datasets,
        "best_rows": rows[:top_n],
    }


def parse_roi_pairs(values: list[str] | None) -> list[tuple[str, str]] | None:
    if not values:
        return None
    pairs = []
    for value in values:
        parts = value.split(":", 1)
        if len(parts) != 2:
            raise ValueError("ROI pair must be ROI0:ROI1")
        pairs.append((parts[0], parts[1]))
    return pairs


def parse_species_pairs(values: list[str] | None) -> list[tuple[str, str]]:
    if not values:
        return [("Human", "Macaque")]
    pairs = []
    for value in values:
        parts = value.split(":", 1)
        if len(parts) != 2:
            raise ValueError("species pair must be species0:species1")
        pairs.append((parts[0], parts[1]))
    return pairs


def build_report(args: argparse.Namespace) -> dict:
    return build_report_from_frame(
        read_hmba_frame(args.hmba_dir),
        roi_pairs=parse_roi_pairs(args.roi_pair),
        species_pairs=parse_species_pairs(args.species_pair),
        max_rows_per_species=args.max_rows_per_species,
        min_cells_per_class=args.min_cells_per_class,
        min_delta=args.min_delta,
        min_target_improvement=args.min_target_improvement,
        l2=args.l2,
        seed=args.seed,
        top_n=args.top_n,
    )


def markdown_report(report: dict) -> str:
    lines = [
        "# ABC HMBA Aligned Marker Transfer",
        "",
        f"- target claim: {report['target_claim']}",
        f"- feature family: {report['feature_family']}",
        f"- decision: {report['summary']['decision']}",
        f"- ROI pairs scanned: {report['summary']['n_roi_pairs']}",
        f"- transfer pairs evaluated: {report['summary']['n_pairs']}",
        f"- candidates: {report['summary']['n_candidates']}",
        f"- next action: {report['summary']['next_action']}",
        "",
        "| rank | ROI pair | pair | true AUC | shuffle AUC | total AUC | delta shuffle | delta total | target0 | target1 | decision |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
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
        formatted = [f"{value:.3f}" if math.isfinite(float(value)) else "nan" for value in values]
        lines.append(
            f"| {idx} | {row['roi_pair']} | {row['pair']} | "
            f"{formatted[0]} | {formatted[1]} | {formatted[2]} | {formatted[3]} | {formatted[4]} | "
            f"{formatted[5]} | {formatted[6]} | {row['decision']} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hmba-dir", type=Path, default=DEFAULT_HMBA_DIR)
    parser.add_argument("--roi-pair", action="append", help="ROI0:ROI1; defaults to all shared ROI pairs")
    parser.add_argument("--species-pair", action="append", help="species0:species1; defaults to Human:Macaque")
    parser.add_argument("--max-rows-per-species", type=int, default=6000)
    parser.add_argument("--min-cells-per-class", type=int, default=500)
    parser.add_argument("--min-delta", type=float, default=0.03)
    parser.add_argument("--min-target-improvement", type=float, default=0.53)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-n", type=int, default=20)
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
