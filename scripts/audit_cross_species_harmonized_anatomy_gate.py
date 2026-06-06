"""Cross-species model-free gate with harmonized anatomical feature families."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch_brain.dataset import Dataset, DatasetIndex

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_dandi_000688_model_free_smoke import (
    auc,
    fit_ridge_scores,
    paired_improvement,
    region_labels,
)


DEFAULT_DATASETS = (
    "mouse_ibl:Mus musculus:data/brainsets/ibl_bwm:manifests/ibl_bwm_region_matched_support80_best6.json",
    "human_finger:Homo sapiens:data/brainsets/dandi_000252:manifests/dandi_000252_full_smoke.json",
    "macaque_reaching:Macaca mulatta:data/brainsets/dandi_000688:manifests/dandi_000688_pmd_rich_smoke.json",
    "macaque_parkinsonian:Macaca mulatta:data/brainsets/dandi_000947:manifests/dandi_000947_small_file_smoke.json",
)


def normalize_dataset_args(dataset_args: list[str] | None) -> list[str]:
    return list(dataset_args) if dataset_args else list(DEFAULT_DATASETS)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    species: str
    data_dir: Path
    manifest: Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def parse_dataset_spec(text: str) -> DatasetSpec:
    parts = text.split(":", 3)
    if len(parts) != 4:
        raise ValueError("dataset spec must be name:species:data_dir:manifest")
    name, species, data_dir, manifest = parts
    return DatasetSpec(name=name, species=species, data_dir=Path(data_dir), manifest=Path(manifest))


def recording_id_from_manifest_row(row: dict) -> str:
    if row.get("recording_id"):
        return str(row["recording_id"])
    if row.get("path"):
        return Path(str(row["path"])).stem
    session_id = row.get("session_id")
    probe_name = row.get("probe_name")
    if session_id and probe_name:
        return f"{session_id}_{probe_name}"
    raise ValueError(f"cannot infer recording id from manifest row: {row}")


def harmonize_region(species: str, region: object, *, scheme: str = "coarse") -> str:
    text = str(region).strip()
    upper = text.upper()
    lower = text.lower()
    if not text:
        return "other"
    if scheme == "visual_hierarchy":
        if upper in {"V2", "V4"} or upper.startswith("VISPM") or upper.startswith("VISPOR") or upper.startswith("VISPL"):
            return "visual_extrastriate"
        if upper in {"PIT", "CIT", "AIT"} or upper.startswith("VISA"):
            return "visual_association"
        if upper == "V1" or upper.startswith("VISP"):
            return "visual_primary"
    elif scheme != "coarse":
        raise ValueError(f"unknown region scheme {scheme!r}")
    if upper in {"MC", "M1", "M1-G"} or lower.startswith("mop") or "motor cortex" in lower:
        return "motor_cortex"
    if upper in {"PMD", "SMA"} or "premotor" in lower:
        return "premotor_cortex"
    if (
        "frontal" in lower
        or upper.startswith("FRP")
        or upper.startswith("ORB")
        or upper.startswith("MOS")
        or upper.startswith("ACA")
        or upper.startswith("PL")
        or upper.startswith("ILA")
        or upper in {"FEF", "DMFC", "MFC"}
        or "cingulate" in lower
        or "supplementary_motor" in lower
        or "pre_supplementary" in lower
    ):
        return "frontal_cortex"
    if "amygdala" in lower or "hippocampus" in lower or "entorhinal" in lower:
        return "medial_temporal_cortex"
    if upper == "PPC" or "parietal" in lower:
        return "parietal_cortex"
    if upper in {"CP", "ACB", "GPI", "GPE"} or "striat" in lower or "pallid" in lower:
        return "basal_ganglia"
    if upper in {"VL", "VLA", "VLP", "R-V"} or upper.startswith("RT") or "thal" in lower:
        return "thalamus"
    if upper.startswith("VIS") or "visual" in lower:
        return "visual_cortex"
    if upper in {"SC", "SCIG", "SCIW", "SCDG", "MB", "MRN", "PPN", "P", "NLL"}:
        return "midbrain"
    return "other"


def trial_rows(ds: Dataset, recording_ids: list[str], *, target_mode: str = "right_vs_left_success") -> list[tuple[str, float, int]]:
    rows = []
    for rid in recording_ids:
        rec = ds.get_recording(rid)
        starts = np.asarray(rec.trials.stim_on_times, dtype=np.float64)
        response = (
            np.asarray(rec.trials.response_times, dtype=np.float64)
            if hasattr(rec.trials, "response_times")
            else np.asarray(rec.trials.end, dtype=np.float64)
        )
        result = (
            np.asarray(rec.trials.result, dtype=np.int64)
            if hasattr(rec.trials, "result")
            else np.asarray(rec.trials.feedback_type, dtype=np.int64)
            if hasattr(rec.trials, "feedback_type")
            else np.ones(len(starts), dtype=np.int64)
        )
        target_dir = (
            np.asarray(rec.trials.target_dir, dtype=np.float64)
            if hasattr(rec.trials, "target_dir")
            else np.full(len(starts), np.nan, dtype=np.float64)
        )
        choice = (
            np.asarray(rec.trials.choice, dtype=np.float64)
            if hasattr(rec.trials, "choice")
            else np.full(len(starts), np.nan, dtype=np.float64)
        )
        reaction = response - starts
        if target_mode.startswith("post_error_response_extreme_"):
            parts = target_mode.split("_")
            if len(parts) < 6:
                raise ValueError(f"unknown target_mode {target_mode!r}")
            try:
                lo_quantile = float(parts[4])
                hi_quantile = float(parts[5])
            except ValueError as exc:
                raise ValueError(f"unknown target_mode {target_mode!r}") from exc
            previous_error = np.roll(result, 1) < 0
            previous_error[0] = False
            valid = previous_error & np.isfinite(reaction) & (reaction > 0.0)
            if not np.any(valid):
                continue
            lo, hi = np.percentile(reaction[valid], [lo_quantile, hi_quantile])
            for start, rt, keep in zip(starts, reaction, valid):
                if not keep or not np.isfinite(start):
                    continue
                if rt <= lo:
                    rows.append((rid, float(start), 1))
                elif rt >= hi:
                    rows.append((rid, float(start), 0))
            continue
        valid_success_reaction = np.isfinite(reaction) & (reaction > 0.0) & (result > 0)
        reaction_median = float(np.nanmedian(reaction[valid_success_reaction])) if np.any(valid_success_reaction) else float("nan")
        for start, rt, outcome, direction, ch in zip(starts, reaction, result, target_dir, choice):
            if not np.isfinite(start):
                continue
            if target_mode == "right_vs_left_success":
                if not np.isfinite(rt) or outcome <= 0:
                    continue
                if np.isfinite(direction):
                    x = float(np.cos(direction))
                    if abs(x) < 1e-6:
                        continue
                    label = 1 if x > 0.0 else 0
                elif np.isfinite(ch) and ch != 0:
                    label = 1 if ch > 0 else 0
                else:
                    continue
            elif target_mode == "up_vs_down_success":
                if not np.isfinite(rt) or outcome <= 0 or not np.isfinite(direction):
                    continue
                y = float(np.sin(direction))
                if abs(y) < 1e-6:
                    continue
                label = 1 if y > 0.0 else 0
            elif target_mode == "success_vs_error":
                if outcome == 0:
                    continue
                label = 1 if outcome > 0 else 0
            elif target_mode == "fast_vs_slow_success":
                if not np.isfinite(reaction_median) or not np.isfinite(rt) or rt <= 0.0 or outcome <= 0:
                    continue
                label = 1 if rt <= reaction_median else 0
            else:
                raise ValueError(f"unknown target_mode {target_mode!r}")
            rows.append((rid, float(start), label))
    return rows


def balanced_rows(rows: list[tuple[str, float, int]], *, limit: int, seed: int) -> list[tuple[str, float, int]]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    by_label = {
        0: [row for row in rows if row[2] == 0],
        1: [row for row in rows if row[2] == 1],
    }
    per_label = limit // 2
    rng = np.random.default_rng(seed)
    out = []
    for label in (0, 1):
        label_rows = by_label[label]
        if len(label_rows) > per_label:
            idx = rng.choice(len(label_rows), size=per_label, replace=False)
            out.extend(label_rows[int(i)] for i in idx)
        else:
            out.extend(label_rows)
    out.sort(key=lambda row: (row[0], row[1], row[2]))
    return out


def select_families(available: list[str], requested: list[str] | None) -> list[str]:
    if not requested:
        return sorted(available)
    available_set = set(available)
    missing = sorted(set(requested) - available_set)
    if missing:
        raise ValueError(f"unknown requested harmonized family: {', '.join(missing)}")
    return [family for family in sorted(available) if family in set(requested)]


def spike_family_columns(
    spike_times: np.ndarray,
    spike_families: np.ndarray,
    family_to_col: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(spike_times, dtype=np.float64)[: len(spike_families)]
    kept_times = []
    kept_columns = []
    for time, family in zip(times, spike_families):
        column = family_to_col.get(str(family))
        if column is None:
            continue
        kept_times.append(float(time))
        kept_columns.append(column)
    return np.asarray(kept_times, dtype=np.float64), np.asarray(kept_columns, dtype=np.int64)


def feature_matrix(
    ds: Dataset,
    rows: list[tuple[str, float, int]],
    *,
    species: str,
    families: list[str],
    control: str,
    seed: int,
    window_len: float,
    n_bins: int,
    region_scheme: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    family_to_col = {family: idx for idx, family in enumerate(families)}
    labels_by_recording = {
        rid: np.asarray(
            [
                harmonize_region(species, value, scheme=region_scheme)
                for value in region_labels(ds.get_recording(rid), control=control, recording_id=rid, seed=seed)
            ],
            dtype=object,
        )
        for rid in sorted({row[0] for row in rows})
    }
    x = np.zeros((len(rows), len(families) * n_bins), dtype=np.float32)
    y = np.zeros(len(rows), dtype=np.int64)
    recording_ids = []
    for idx, (rid, start, label) in enumerate(rows):
        sample = ds[DatasetIndex(recording_id=rid, start=start, end=start + window_len)]
        unit_indices = np.asarray(sample.spikes.unit_index, dtype=np.int64)
        if len(unit_indices):
            spike_families = labels_by_recording[rid][unit_indices]
            relative_times, family_indices = spike_family_columns(sample.spikes.timestamps, spike_families, family_to_col)
            if len(family_indices):
                x[idx] = binned_family_counts(
                    relative_spike_times=relative_times,
                    family_indices=family_indices,
                    n_families=len(families),
                    n_bins=n_bins,
                    window_len=window_len,
                )
        y[idx] = label
        recording_ids.append(rid)
    return x, y, recording_ids


def binned_family_counts(
    *,
    relative_spike_times: np.ndarray,
    family_indices: np.ndarray,
    n_families: int,
    n_bins: int,
    window_len: float,
) -> np.ndarray:
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    out = np.zeros((n_bins, n_families), dtype=np.float64)
    times = np.asarray(relative_spike_times, dtype=np.float64)
    families = np.asarray(family_indices, dtype=np.int64)
    valid = np.isfinite(times) & (times >= 0.0) & (times < window_len) & (families >= 0) & (families < n_families)
    if np.any(valid):
        bin_indices = np.floor(times[valid] / window_len * n_bins).astype(np.int64)
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        np.add.at(out, (bin_indices, families[valid]), 1.0)
    return out.reshape(n_bins * n_families)


def transform_features(x: np.ndarray, mode: str) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    if mode == "counts":
        return values
    if mode in {"sqrt_counts", "log1p_counts"}:
        if np.any(values < 0.0):
            raise ValueError(f"{mode} requires non-negative counts")
        if mode == "sqrt_counts":
            return np.sqrt(values)
        return np.log1p(values)
    totals = values.sum(axis=1, keepdims=True)
    fractions = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0.0)
    if mode == "fractions":
        return fractions
    if mode == "centered_fractions":
        active = totals[:, 0] > 0.0
        centered = fractions.copy()
        if values.shape[1]:
            centered[active] -= 1.0 / values.shape[1]
        return centered
    raise ValueError(f"unknown feature mode {mode!r}")


def centered_auc(scores: np.ndarray, labels: np.ndarray, recording_ids: list[str]) -> float:
    centered = np.asarray(scores, dtype=np.float64).copy()
    for rid in sorted(set(recording_ids)):
        mask = np.asarray([value == rid for value in recording_ids], dtype=bool)
        centered[mask] -= centered[mask].mean()
    return auc(centered, labels)


def classify_transfer(row: dict, *, min_delta: float, min_target_improvement: float) -> str:
    metrics = row.get("true_vs_shuffle", {})
    if int(row.get("n_train_classes", 2)) < 2:
        return "reject"
    if int(row.get("n_eval_classes", 2)) < 2:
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


def load_dataset_rows(spec: DatasetSpec, *, max_trials: int, seed: int, target_mode: str, region_scheme: str) -> dict:
    manifest = read_json(spec.manifest)
    recording_ids = [recording_id_from_manifest_row(row) for row in manifest.get("recordings", [])]
    ds = Dataset(dataset_dir=spec.data_dir, keep_files_open=True)
    rows = balanced_rows(trial_rows(ds, recording_ids, target_mode=target_mode), limit=max_trials, seed=seed)
    families = sorted({
        harmonize_region(spec.species, value, scheme=region_scheme)
        for rid in recording_ids
        for value in ds.get_recording(rid).units.region_acronym.tolist()
    })
    return {
        "spec": spec,
        "manifest_dataset": manifest.get("dataset"),
        "dataset": ds,
        "recording_ids": recording_ids,
        "rows": rows,
        "families": families,
    }


def evaluate_pair(
    source: dict,
    target: dict,
    *,
    families: list[str],
    feature_mode: str,
    seed: int,
    window_len: float,
    n_bins: int,
    region_scheme: str,
    l2: float,
    min_delta: float,
    min_target_improvement: float,
) -> dict:
    source_spec = source["spec"]
    target_spec = target["spec"]
    train_true_x, train_y, _ = feature_matrix(
        source["dataset"], source["rows"], species=source_spec.species, families=families, control="none", seed=seed, window_len=window_len, n_bins=n_bins, region_scheme=region_scheme
    )
    eval_true_x, eval_y, eval_rids = feature_matrix(
        target["dataset"], target["rows"], species=target_spec.species, families=families, control="none", seed=seed, window_len=window_len, n_bins=n_bins, region_scheme=region_scheme
    )
    train_shuffle_x, _train_y2, _ = feature_matrix(
        source["dataset"], source["rows"], species=source_spec.species, families=families, control="within_recording_shuffle", seed=seed, window_len=window_len, n_bins=n_bins, region_scheme=region_scheme
    )
    eval_shuffle_x, _eval_y2, _ = feature_matrix(
        target["dataset"], target["rows"], species=target_spec.species, families=families, control="within_recording_shuffle", seed=seed, window_len=window_len, n_bins=n_bins, region_scheme=region_scheme
    )
    train_true_features = transform_features(train_true_x, feature_mode)
    eval_true_features = transform_features(eval_true_x, feature_mode)
    train_shuffle_features = transform_features(train_shuffle_x, feature_mode)
    eval_shuffle_features = transform_features(eval_shuffle_x, feature_mode)
    true_scores = fit_ridge_scores(train_true_features, train_y, eval_true_features, l2=l2)
    shuffle_scores = fit_ridge_scores(train_shuffle_features, train_y, eval_shuffle_features, l2=l2)
    total_scores = fit_ridge_scores(train_true_x.sum(axis=1, keepdims=True), train_y, eval_true_x.sum(axis=1, keepdims=True), l2=l2)
    true_auc = centered_auc(true_scores, eval_y, eval_rids)
    shuffle_auc = centered_auc(shuffle_scores, eval_y, eval_rids)
    total_auc = centered_auc(total_scores, eval_y, eval_rids)
    row = {
        "source": source_spec.name,
        "source_species": source_spec.species,
        "target": target_spec.name,
        "feature_mode": feature_mode,
        "window_len": window_len,
        "n_bins": n_bins,
        "target_species": target_spec.species,
        "n_train_trials": len(source["rows"]),
        "n_eval_trials": len(target["rows"]),
        "n_train_classes": int(len(np.unique(train_y))),
        "n_eval_classes": int(len(np.unique(eval_y))),
        "eval_target1_fraction": float(np.mean(eval_y > 0)) if len(eval_y) else float("nan"),
        "true_centered_auc": true_auc,
        "shuffle_centered_auc": shuffle_auc,
        "total_centered_auc": total_auc,
        "delta_vs_shuffle": true_auc - shuffle_auc,
        "delta_vs_total": true_auc - total_auc,
        "true_vs_shuffle": paired_improvement(true_scores, shuffle_scores, eval_y),
        "true_vs_total": paired_improvement(true_scores, total_scores, eval_y),
    }
    row["decision"] = classify_transfer(row, min_delta=min_delta, min_target_improvement=min_target_improvement)
    return row


def build_report(args: argparse.Namespace) -> dict:
    loaded = [
        load_dataset_rows(
            parse_dataset_spec(text),
            max_trials=args.max_trials_per_dataset,
            seed=args.seed,
            target_mode=args.target_mode,
            region_scheme=args.region_scheme,
        )
        for text in normalize_dataset_args(args.dataset)
    ]
    families = select_families(sorted({family for dataset in loaded for family in dataset["families"]}), args.family)
    pairs = []
    for source in loaded:
        for target in loaded:
            if source["spec"].name == target["spec"].name:
                continue
            if source["spec"].species == target["spec"].species:
                continue
            if not source["rows"] or not target["rows"]:
                continue
            pairs.append(
                evaluate_pair(
                    source,
                    target,
                    families=families,
                    feature_mode=args.feature_mode,
                    seed=args.seed,
                    window_len=args.window_len,
                    n_bins=args.n_bins,
                    region_scheme=args.region_scheme,
                    l2=args.l2,
                    min_delta=args.min_delta,
                    min_target_improvement=args.min_target_improvement,
                )
            )
    candidates = [row for row in pairs if row["decision"] == "candidate"]
    return {
        "target_claim": "harmonized anatomical spike-count transfer across species for right-vs-left behavior",
        "target_mode": args.target_mode,
        "region_scheme": args.region_scheme,
        "feature_mode": args.feature_mode,
        "window_len": args.window_len,
        "n_bins": args.n_bins,
        "families": families,
        "datasets": [
            {
                "name": row["spec"].name,
                "species": row["spec"].species,
                "manifest_dataset": row["manifest_dataset"],
                "n_recordings": len(row["recording_ids"]),
                "n_trials": len(row["rows"]),
                "families": row["families"],
            }
            for row in loaded
        ],
        "thresholds": {"min_delta": args.min_delta, "min_target_improvement": args.min_target_improvement},
        "summary": {
            "decision": "candidate" if candidates else "no_cross_species_harmonized_anatomy_candidate",
            "n_candidates": len(candidates),
            "candidate_pairs": [f"{row['source']}->{row['target']}" for row in candidates],
            "next_action": (
                "Run seed sensitivity and stricter train/test target controls for candidate pair(s)."
                if candidates
                else "Do not claim cross-species transfer from the current harmonized anatomy feature; pivot dataset or feature family."
            ),
        },
        "pairs": pairs,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Cross-Species Harmonized Anatomy Gate",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- candidate pairs: `{', '.join(report['summary']['candidate_pairs']) or '<none>'}`",
        f"- feature mode: `{report['feature_mode']}`",
        f"- region scheme: `{report['region_scheme']}`",
        f"- bins: `{report['n_bins']}`",
        f"- families: `{', '.join(report['families'])}`",
        f"- next action: {report['summary']['next_action']}",
        "",
        "## Datasets",
        "",
        "| dataset | species | recordings | trials | families |",
        "|---|---|---:|---:|---|",
    ]
    for row in report["datasets"]:
        lines.append(f"| `{row['name']}` | {row['species']} | {row['n_recordings']} | {row['n_trials']} | {', '.join(row['families'])} |")
    lines.extend([
        "",
        "## Transfer Pairs",
        "",
        "| source | target | train | eval | target1 | true AUC | shuffle AUC | total AUC | delta shuffle | delta total | target0 | target1 | decision |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in report["pairs"]:
        target = row["true_vs_shuffle"]
        lines.append(
            f"| `{row['source']}` | `{row['target']}` | {row['n_train_trials']} | {row['n_eval_trials']} | "
            f"{row['eval_target1_fraction']:.3f} | {row['true_centered_auc']:.3f} | {row['shuffle_centered_auc']:.3f} | "
            f"{row['total_centered_auc']:.3f} | {row['delta_vs_shuffle']:+.3f} | {row['delta_vs_total']:+.3f} | "
            f"{target['target0_improved_fraction']:.3f} | {target['target1_improved_fraction']:.3f} | {row['decision']} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--max-trials-per-dataset", type=int, default=1200)
    parser.add_argument(
        "--target-mode",
        default="right_vs_left_success",
        choices=[
            "right_vs_left_success",
            "up_vs_down_success",
            "success_vs_error",
            "fast_vs_slow_success",
            "post_error_response_extreme_25_75_le_1",
            "post_error_response_extreme_33_67_le_1",
        ],
    )
    parser.add_argument("--window-len", type=float, default=0.5)
    parser.add_argument("--n-bins", type=int, default=1)
    parser.add_argument("--region-scheme", default="coarse", choices=["coarse", "visual_hierarchy"])
    parser.add_argument(
        "--feature-mode",
        default="counts",
        choices=["counts", "sqrt_counts", "log1p_counts", "fractions", "centered_fractions"],
    )
    parser.add_argument("--family", action="append", default=None, help="Restrict to a harmonized feature family; repeatable.")
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-delta", type=float, default=0.01)
    parser.add_argument("--min-target-improvement", type=float, default=0.55)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/cross_species_harmonized_anatomy_gate.json")
    parser.add_argument("--out-md", type=Path, default=REPO_ROOT / "docs/cross_species_harmonized_anatomy_gate.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.out_md.write_text(render_markdown(report))
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_md}")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
