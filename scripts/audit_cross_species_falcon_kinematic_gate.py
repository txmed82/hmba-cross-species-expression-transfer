"""Cross-species FALCON motor kinematic transfer gate.

This is intentionally separate from the anatomy-family gates: DANDI 000941 and
DANDI 000954 are both mostly/single M1 motor datasets, so the valid question is
whether an order-invariant population feature transfers across species for a
matched lateral movement target while beating label-shuffle and total-spike
controls.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from torch_brain.dataset import Dataset


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_dandi_000688_model_free_smoke import auc, fit_ridge_scores, paired_improvement  # noqa: E402
from scripts.audit_cross_species_harmonized_anatomy_gate import balanced_rows, centered_auc  # noqa: E402


DEFAULT_HUMAN_RAW = REPO_ROOT / "data/dandi/000954/raw"
DEFAULT_MACAQUE_DIR = REPO_ROOT / "data/brainsets/dandi_000941"
DEFAULT_MACAQUE_MANIFEST = REPO_ROOT / "manifests/dandi_000941_held_in_calib_smoke.json"


@dataclass(frozen=True)
class SpeciesPayload:
    name: str
    species: str
    x: np.ndarray
    y: np.ndarray
    recording_ids: list[str]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def trialnum_segments(trialnum: np.ndarray) -> list[tuple[int, int, int]]:
    values = np.asarray(trialnum)
    if values.ndim != 1:
        raise ValueError("trialnum must be one-dimensional")
    if len(values) == 0:
        return []
    changes = np.flatnonzero(np.diff(values) != 0) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(values)]
    return [(int(start), int(end), int(values[start])) for start, end in zip(starts, ends)]


def population_summary_features(counts: np.ndarray) -> np.ndarray:
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("counts must be a rows x units matrix")
    if values.shape[1] == 0:
        return np.zeros((values.shape[0], 9), dtype=np.float64)
    totals = values.sum(axis=1)
    active_fraction = np.mean(values > 0.0, axis=1)
    mean = values.mean(axis=1)
    std = values.std(axis=1)
    maximum = values.max(axis=1)
    quantiles = np.quantile(values, [0.25, 0.5, 0.75, 0.9], axis=1).T
    return np.column_stack([totals, active_fraction, mean, std, maximum, quantiles])


def count_unit_spikes(spike_times_by_unit: list[np.ndarray], starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    out = np.zeros((len(starts), len(spike_times_by_unit)), dtype=np.float64)
    for unit_idx, spikes in enumerate(spike_times_by_unit):
        left = np.searchsorted(spikes, starts, side="left")
        right = np.searchsorted(spikes, ends, side="left")
        out[:, unit_idx] = right - left
    return out


def h5_unit_spike_lists(path: Path) -> list[np.ndarray]:
    with h5py.File(path, "r") as f:
        spike_times = np.asarray(f["units/spike_times"], dtype=np.float64)
        spike_index = np.asarray(f["units/spike_times_index"], dtype=np.int64)
    starts = np.r_[0, spike_index[:-1]]
    return [np.asarray(spike_times[start:end], dtype=np.float64) for start, end in zip(starts, spike_index)]


def human_h1_rows(
    raw_dir: Path,
    *,
    velocity_axis: int,
    velocity_quantile: float,
    stride: int,
    window_len: float,
    max_rows: int,
    seed: int,
) -> SpeciesPayload:
    xs = []
    ys = []
    recording_ids = []
    for path in sorted(raw_dir.glob("*.nwb")):
        with h5py.File(path, "r") as f:
            velocity = np.asarray(f["acquisition/OpenLoopKinematicsVelocity/data"][:, velocity_axis], dtype=np.float64)
            start = float(f["acquisition/OpenLoopKinematicsVelocity/starting_time"][()])
            dt = float(f["acquisition/OpenLoopKinematicsVelocity/starting_time"].attrs["rate"])
        finite = np.isfinite(velocity)
        threshold = float(np.quantile(np.abs(velocity[finite]), velocity_quantile)) if np.any(finite) else math.inf
        keep = finite & (np.abs(velocity) >= threshold)
        keep[::stride] &= True
        keep[np.arange(len(keep)) % stride != 0] = False
        sample_indices = np.flatnonzero(keep)
        if len(sample_indices) == 0:
            continue
        times = start + sample_indices.astype(np.float64) * dt
        labels = (velocity[sample_indices] > 0.0).astype(np.int64)
        spike_lists = h5_unit_spike_lists(path)
        counts = count_unit_spikes(spike_lists, times, times + window_len)
        xs.append(population_summary_features(counts))
        ys.append(labels)
        recording_ids.extend([path.stem] * len(labels))
    if not xs:
        return SpeciesPayload("human_h1_000954", "Homo sapiens", np.zeros((0, 9)), np.zeros(0, dtype=np.int64), [])
    x = np.vstack(xs)
    y = np.concatenate(ys)
    rows = [(rid, float(idx), int(label)) for idx, (rid, label) in enumerate(zip(recording_ids, y))]
    keep_rows = balanced_rows(rows, limit=max_rows, seed=seed)
    keep_idx = [int(row[1]) for row in keep_rows]
    return SpeciesPayload(
        "human_h1_000954",
        "Homo sapiens",
        x[keep_idx],
        y[keep_idx],
        [recording_ids[idx] for idx in keep_idx],
    )


def recording_id_from_manifest_row(row: dict) -> str:
    if row.get("recording_id"):
        return str(row["recording_id"])
    return Path(str(row["path"])).stem


def macaque_m1a_rows(
    data_dir: Path,
    manifest_path: Path,
    *,
    window_len: float,
    max_rows: int,
    seed: int,
) -> SpeciesPayload:
    manifest = read_json(manifest_path)
    recording_ids_in_manifest = [recording_id_from_manifest_row(row) for row in manifest.get("recordings", [])]
    ds = Dataset(dataset_dir=data_dir, keep_files_open=True)
    counts_parts = []
    y_parts = []
    rids = []
    for rid in recording_ids_in_manifest:
        rec = ds.get_recording(rid)
        starts = np.asarray(rec.trials.stim_on_times, dtype=np.float64)
        target_dir = np.asarray(rec.trials.target_dir, dtype=np.float64)
        result = np.asarray(rec.trials.result, dtype=np.int64) if hasattr(rec.trials, "result") else np.ones(len(starts), dtype=np.int64)
        valid = np.isfinite(starts) & np.isfinite(target_dir) & (np.abs(np.cos(target_dir)) > 1e-6) & (result > 0)
        starts = starts[valid]
        labels = (np.cos(target_dir[valid]) > 0.0).astype(np.int64)
        spike_times = np.asarray(rec.spikes.timestamps, dtype=np.float64)
        unit_index = np.asarray(rec.spikes.unit_index, dtype=np.int64)
        counts = np.zeros((len(starts), len(rec.units.id)), dtype=np.float64)
        for row_idx, start in enumerate(starts):
            left = np.searchsorted(spike_times, start, side="left")
            right = np.searchsorted(spike_times, start + window_len, side="left")
            if right > left:
                counts[row_idx] = np.bincount(unit_index[left:right], minlength=len(rec.units.id))
        counts_parts.append(population_summary_features(counts))
        y_parts.append(labels)
        rids.extend([rid] * len(labels))
    if not counts_parts:
        return SpeciesPayload("macaque_m1a_000941", "Macaca mulatta", np.zeros((0, 9)), np.zeros(0, dtype=np.int64), [])
    x = np.vstack(counts_parts)
    y = np.concatenate(y_parts)
    rows = [(rid, float(idx), int(label)) for idx, (rid, label) in enumerate(zip(rids, y))]
    keep_rows = balanced_rows(rows, limit=max_rows, seed=seed)
    keep_idx = [int(row[1]) for row in keep_rows]
    return SpeciesPayload(
        "macaque_m1a_000941",
        "Macaca mulatta",
        x[keep_idx],
        y[keep_idx],
        [rids[idx] for idx in keep_idx],
    )


def classify_transfer(row: dict, *, min_delta: float, min_target_improvement: float) -> str:
    metrics = row.get("true_vs_shuffle", {})
    if int(row.get("n_train_classes", 0)) < 2 or int(row.get("n_eval_classes", 0)) < 2:
        return "reject"
    values = [
        row.get("delta_vs_shuffle"),
        row.get("delta_vs_total"),
        metrics.get("target0_improved_fraction"),
        metrics.get("target1_improved_fraction"),
    ]
    if any(value is None or not math.isfinite(float(value)) for value in values):
        return "reject"
    if float(row["delta_vs_shuffle"]) < min_delta or float(row["delta_vs_total"]) < min_delta:
        return "reject"
    if float(metrics["target0_improved_fraction"]) < min_target_improvement:
        return "reject"
    if float(metrics["target1_improved_fraction"]) < min_target_improvement:
        return "reject"
    return "candidate"


def evaluate_pair(
    source: SpeciesPayload,
    target: SpeciesPayload,
    *,
    seed: int,
    l2: float,
    min_delta: float,
    min_target_improvement: float,
) -> dict:
    rng = np.random.default_rng(seed)
    shuffled_y = np.asarray(source.y, dtype=np.int64).copy()
    rng.shuffle(shuffled_y)
    true_scores = fit_ridge_scores(source.x, source.y, target.x, l2=l2)
    shuffle_scores = fit_ridge_scores(source.x, shuffled_y, target.x, l2=l2)
    total_scores = fit_ridge_scores(source.x[:, :1], source.y, target.x[:, :1], l2=l2)
    true_auc = centered_auc(true_scores, target.y, target.recording_ids)
    shuffle_auc = centered_auc(shuffle_scores, target.y, target.recording_ids)
    total_auc = centered_auc(total_scores, target.y, target.recording_ids)
    row = {
        "source": source.name,
        "source_species": source.species,
        "target": target.name,
        "target_species": target.species,
        "n_train_samples": int(len(source.y)),
        "n_eval_samples": int(len(target.y)),
        "n_train_classes": int(len(np.unique(source.y))),
        "n_eval_classes": int(len(np.unique(target.y))),
        "eval_target1_fraction": float(np.mean(target.y > 0)) if len(target.y) else float("nan"),
        "true_centered_auc": true_auc,
        "shuffle_centered_auc": shuffle_auc,
        "total_centered_auc": total_auc,
        "delta_vs_shuffle": true_auc - shuffle_auc,
        "delta_vs_total": true_auc - total_auc,
        "true_vs_shuffle": paired_improvement(true_scores, shuffle_scores, target.y),
    }
    row["decision"] = classify_transfer(row, min_delta=min_delta, min_target_improvement=min_target_improvement)
    return row


def build_report(args: argparse.Namespace) -> dict:
    human = human_h1_rows(
        args.human_raw_dir,
        velocity_axis=args.velocity_axis,
        velocity_quantile=args.velocity_quantile,
        stride=args.stride,
        window_len=args.window_len,
        max_rows=args.max_rows_per_species,
        seed=args.seed,
    )
    macaque = macaque_m1a_rows(
        args.macaque_data_dir,
        args.macaque_manifest,
        window_len=args.window_len,
        max_rows=args.max_rows_per_species,
        seed=args.seed,
    )
    pairs = [
        evaluate_pair(human, macaque, seed=args.seed, l2=args.l2, min_delta=args.min_delta, min_target_improvement=args.min_target_improvement),
        evaluate_pair(macaque, human, seed=args.seed, l2=args.l2, min_delta=args.min_delta, min_target_improvement=args.min_target_improvement),
    ]
    candidates = [row for row in pairs if row["decision"] == "candidate"]
    return {
        "target_claim": "FALCON human H1 to macaque M1-A lateral kinematic cross-species population transfer",
        "feature_family": "order_invariant_population_summary",
        "target_mode": f"human high-|v_axis_{args.velocity_axis}| sign versus macaque target right/left",
        "window_len": args.window_len,
        "velocity_axis": args.velocity_axis,
        "velocity_quantile": args.velocity_quantile,
        "stride": args.stride,
        "thresholds": {"min_delta": args.min_delta, "min_target_improvement": args.min_target_improvement},
        "datasets": [
            {
                "name": human.name,
                "species": human.species,
                "n_samples": int(len(human.y)),
                "n_recordings": len(set(human.recording_ids)),
                "target1_fraction": float(np.mean(human.y > 0)) if len(human.y) else float("nan"),
            },
            {
                "name": macaque.name,
                "species": macaque.species,
                "n_samples": int(len(macaque.y)),
                "n_recordings": len(set(macaque.recording_ids)),
                "target1_fraction": float(np.mean(macaque.y > 0)) if len(macaque.y) else float("nan"),
            },
        ],
        "summary": {
            "decision": "candidate" if candidates else "no_cross_species_falcon_kinematic_candidate",
            "n_candidates": len(candidates),
            "candidate_pairs": [f"{row['source']}->{row['target']}" for row in candidates],
            "next_action": (
                "Run seed sensitivity and held-out-session controls for the FALCON kinematic pair."
                if candidates
                else "Do not claim FALCON cross-species kinematic transfer from this compact population-summary gate."
            ),
        },
        "pairs": pairs,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Cross-Species FALCON Kinematic Gate",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- candidate pairs: `{', '.join(report['summary']['candidate_pairs']) or '<none>'}`",
        f"- feature family: `{report['feature_family']}`",
        f"- target mode: {report['target_mode']}",
        f"- next action: {report['summary']['next_action']}",
        "",
        "## Datasets",
        "",
        "| dataset | species | samples | recordings | target1 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in report["datasets"]:
        lines.append(f"| `{row['name']}` | {row['species']} | {row['n_samples']} | {row['n_recordings']} | {row['target1_fraction']:.3f} |")
    lines.extend([
        "",
        "## Transfer Pairs",
        "",
        "| source | target | train | eval | true AUC | shuffle AUC | total AUC | delta shuffle | delta total | target0 | target1 | decision |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in report["pairs"]:
        metrics = row["true_vs_shuffle"]
        lines.append(
            f"| `{row['source']}` | `{row['target']}` | {row['n_train_samples']} | {row['n_eval_samples']} | "
            f"{row['true_centered_auc']:.3f} | {row['shuffle_centered_auc']:.3f} | {row['total_centered_auc']:.3f} | "
            f"{row['delta_vs_shuffle']:+.3f} | {row['delta_vs_total']:+.3f} | "
            f"{metrics['target0_improved_fraction']:.3f} | {metrics['target1_improved_fraction']:.3f} | {row['decision']} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human-raw-dir", type=Path, default=DEFAULT_HUMAN_RAW)
    parser.add_argument("--macaque-data-dir", type=Path, default=DEFAULT_MACAQUE_DIR)
    parser.add_argument("--macaque-manifest", type=Path, default=DEFAULT_MACAQUE_MANIFEST)
    parser.add_argument("--window-len", type=float, default=0.5)
    parser.add_argument("--velocity-axis", type=int, default=0)
    parser.add_argument("--velocity-quantile", type=float, default=0.65)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--max-rows-per-species", type=int, default=1200)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-delta", type=float, default=0.01)
    parser.add_argument("--min-target-improvement", type=float, default=0.55)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/cross_species_falcon_kinematic_gate.json")
    parser.add_argument("--out-md", type=Path, default=REPO_ROOT / "docs/cross_species_falcon_kinematic_gate.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.out_md.write_text(render_markdown(report))
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_md}")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
