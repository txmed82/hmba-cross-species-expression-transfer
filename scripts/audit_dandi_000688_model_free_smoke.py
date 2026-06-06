"""Model-free true-vs-shuffle smoke gate for converted DANDI 000688 assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from torch_brain.dataset import Dataset, DatasetIndex


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data/brainsets/dandi_000688"
DEFAULT_MANIFEST = REPO_ROOT / "manifests/dandi_000688_converted_smoke.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pos = scores[labels > 0]
    neg = scores[labels <= 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def stable_seed(text: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def selected_recording_ids(manifest: dict) -> list[str]:
    return [str(Path(row["path"]).stem) for row in manifest.get("recordings", [])]


def subject_by_recording(ds: Dataset, recording_ids: list[str]) -> dict[str, str]:
    return {rid: str(ds.get_recording(rid).subject.id) for rid in recording_ids}


def region_labels(rec, *, control: str, recording_id: str, seed: int) -> np.ndarray:
    labels = np.asarray(rec.units.region_acronym.astype(str), dtype=object)
    if control == "none":
        return labels
    if control != "within_recording_shuffle":
        raise ValueError(f"unknown control {control!r}")
    shuffled = labels.copy()
    np.random.default_rng(stable_seed(recording_id, seed)).shuffle(shuffled)
    return shuffled


def region_vocab(ds: Dataset, recording_ids: list[str]) -> list[str]:
    labels = set()
    for rid in recording_ids:
        rec = ds.get_recording(rid)
        labels.update(str(value) for value in rec.units.region_acronym.tolist())
    return sorted(labels)


def trial_rows(
    ds: Dataset,
    recording_ids: list[str],
    *,
    target_mode: str,
    exclude_vertical: bool = True,
) -> list[tuple[str, float, int]]:
    rows = []
    for rid in recording_ids:
        rec = ds.get_recording(rid)
        starts = np.asarray(rec.trials.stim_on_times, dtype=np.float64)
        dirs = (
            np.asarray(rec.trials.target_dir, dtype=np.float64)
            if hasattr(rec.trials, "target_dir")
            else np.full(len(starts), np.nan, dtype=np.float64)
        )
        result = (
            np.asarray(rec.trials.result, dtype=np.int64)
            if hasattr(rec.trials, "result")
            else np.ones(len(starts), dtype=np.int64)
        )
        response_times = (
            np.asarray(rec.trials.response_times, dtype=np.float64)
            if hasattr(rec.trials, "response_times")
            else np.asarray(rec.trials.end, dtype=np.float64)
        )
        movement_type = (
            np.asarray(rec.trials.movement_type, dtype=np.int64)
            if hasattr(rec.trials, "movement_type")
            else np.full(len(starts), -1, dtype=np.int64)
        )
        reaction = response_times - starts
        valid_reaction = np.isfinite(reaction) & (reaction > 0.0) & (result > 0)
        reaction_median = float(np.nanmedian(reaction[valid_reaction])) if np.any(valid_reaction) else float("nan")
        for trial_idx, (start, target_dir, outcome, rt) in enumerate(zip(starts, dirs, result, reaction)):
            needs_target_dir = target_mode in {"right_vs_left_success", "up_vs_down_success"}
            if not np.isfinite(start) or (needs_target_dir and not np.isfinite(target_dir)) or outcome <= 0:
                if target_mode not in {"success_vs_error", "flexion_vs_extension"}:
                    continue
            if target_mode == "right_vs_left_success":
                x = float(np.cos(target_dir))
                if exclude_vertical and abs(x) < 1e-6:
                    continue
                label = 1 if x > 0.0 else 0
            elif target_mode == "up_vs_down_success":
                y = float(np.sin(target_dir))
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
            elif target_mode == "flexion_vs_extension":
                if movement_type[trial_idx] < 0:
                    continue
                label = int(movement_type[trial_idx])
            else:
                raise ValueError(f"unknown target_mode {target_mode!r}")
            rows.append((rid, float(start), label))
    return rows


def feature_matrix(
    ds: Dataset,
    rows: list[tuple[str, float, int]],
    *,
    regions: list[str],
    control: str,
    seed: int,
    window_len: float,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    region_to_col = {region: idx for idx, region in enumerate(regions)}
    labels_by_recording = {
        rid: region_labels(ds.get_recording(rid), control=control, recording_id=rid, seed=seed)
        for rid in sorted({rid for rid, _start, _label in rows})
    }
    x = np.zeros((len(rows), len(regions)), dtype=np.float32)
    y = np.zeros(len(rows), dtype=np.int64)
    recording_ids = []
    for idx, (rid, start, label) in enumerate(rows):
        sample = ds[DatasetIndex(recording_id=rid, start=start, end=start + window_len)]
        unit_indices = np.asarray(sample.spikes.unit_index, dtype=np.int64)
        if len(unit_indices):
            spike_regions = labels_by_recording[rid][unit_indices]
            for region, count in zip(*np.unique(spike_regions, return_counts=True)):
                x[idx, region_to_col[str(region)]] = float(count)
        y[idx] = label
        recording_ids.append(rid)
    return x, y, recording_ids


def zscore_train_eval(train_x: np.ndarray, eval_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, (eval_x - mean) / std


def fit_ridge_scores(train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, *, l2: float) -> np.ndarray:
    y = np.where(train_y > 0, 1.0, -1.0).astype(np.float64)
    train_z, eval_z = zscore_train_eval(train_x.astype(np.float64), eval_x.astype(np.float64))
    train_design = np.concatenate([train_z, np.ones((len(train_z), 1), dtype=np.float64)], axis=1)
    eval_design = np.concatenate([eval_z, np.ones((len(eval_z), 1), dtype=np.float64)], axis=1)
    penalty = np.eye(train_design.shape[1], dtype=np.float64) * l2
    penalty[-1, -1] = 0.0
    weights = np.linalg.solve(train_design.T @ train_design + penalty, train_design.T @ y)
    return eval_design @ weights


def centered_auc(scores: np.ndarray, labels: np.ndarray, recording_ids: list[str]) -> float:
    centered = np.asarray(scores, dtype=np.float64).copy()
    for rid in sorted(set(recording_ids)):
        mask = np.asarray([value == rid for value in recording_ids], dtype=bool)
        centered[mask] -= centered[mask].mean()
    return auc(centered, labels)


def paired_improvement(candidate: np.ndarray, baseline: np.ndarray, labels: np.ndarray) -> dict:
    candidate_true = np.where(labels > 0, candidate, -candidate)
    baseline_true = np.where(labels > 0, baseline, -baseline)
    delta = candidate_true - baseline_true
    target0 = labels <= 0
    target1 = labels > 0
    return {
        "improved_fraction": float(np.mean(delta > 0.0)),
        "target0_improved_fraction": float(np.mean(delta[target0] > 0.0)) if np.any(target0) else float("nan"),
        "target1_improved_fraction": float(np.mean(delta[target1] > 0.0)) if np.any(target1) else float("nan"),
        "mean_true_class_delta": float(np.mean(delta)),
    }


def evaluate_holdout(
    ds: Dataset,
    all_rows: list[tuple[str, float, int]],
    *,
    holdout_subject: str,
    subject_by_rid: dict[str, str],
    regions: list[str],
    seed: int,
    window_len: float,
    l2: float,
) -> dict:
    train_rows = [row for row in all_rows if subject_by_rid[row[0]] != holdout_subject]
    eval_rows = [row for row in all_rows if subject_by_rid[row[0]] == holdout_subject]
    train_true_x, train_y, _train_rids = feature_matrix(
        ds, train_rows, regions=regions, control="none", seed=seed, window_len=window_len
    )
    eval_true_x, eval_y, eval_rids = feature_matrix(
        ds, eval_rows, regions=regions, control="none", seed=seed, window_len=window_len
    )
    train_shuffle_x, _train_y2, _ = feature_matrix(
        ds, train_rows, regions=regions, control="within_recording_shuffle", seed=seed, window_len=window_len
    )
    eval_shuffle_x, _eval_y2, _ = feature_matrix(
        ds, eval_rows, regions=regions, control="within_recording_shuffle", seed=seed, window_len=window_len
    )
    true_scores = fit_ridge_scores(train_true_x, train_y, eval_true_x, l2=l2)
    shuffle_scores = fit_ridge_scores(train_shuffle_x, train_y, eval_shuffle_x, l2=l2)
    total_scores = fit_ridge_scores(train_true_x.sum(axis=1, keepdims=True), train_y, eval_true_x.sum(axis=1, keepdims=True), l2=l2)
    true_centered = centered_auc(true_scores, eval_y, eval_rids)
    shuffle_centered = centered_auc(shuffle_scores, eval_y, eval_rids)
    total_centered = centered_auc(total_scores, eval_y, eval_rids)
    return {
        "holdout_subject": holdout_subject,
        "n_train_trials": len(train_rows),
        "n_eval_trials": len(eval_rows),
        "eval_target1_fraction": float(np.mean(eval_y > 0)) if len(eval_y) else float("nan"),
        "true_centered_auc": true_centered,
        "shuffle_centered_auc": shuffle_centered,
        "total_centered_auc": total_centered,
        "delta_vs_shuffle": true_centered - shuffle_centered,
        "delta_vs_total": true_centered - total_centered,
        "true_vs_shuffle": paired_improvement(true_scores, shuffle_scores, eval_y),
        "true_vs_total": paired_improvement(true_scores, total_scores, eval_y),
    }


def build_report(args: argparse.Namespace) -> dict:
    manifest = read_json(args.manifest)
    dataset_name = str(manifest.get("dataset") or args.data_dir.name)
    ds = Dataset(dataset_dir=args.data_dir, keep_files_open=True)
    recording_ids = selected_recording_ids(manifest)
    subjects = subject_by_recording(ds, recording_ids)
    regions = region_vocab(ds, recording_ids)
    rows = trial_rows(ds, recording_ids, target_mode=args.target_mode)
    holdouts = sorted(set(subjects.values()))
    results = [
        evaluate_holdout(
            ds,
            rows,
            holdout_subject=subject,
            subject_by_rid=subjects,
            regions=regions,
            seed=args.seed,
            window_len=args.window_len,
            l2=args.l2,
        )
        for subject in holdouts
    ]
    candidates = [
        row for row in results
        if row["delta_vs_shuffle"] > 0.0
        and row["delta_vs_total"] > 0.0
        and row["true_vs_shuffle"]["target0_improved_fraction"] >= args.min_target_improvement
        and row["true_vs_shuffle"]["target1_improved_fraction"] >= args.min_target_improvement
    ]
    return {
        "dataset": dataset_name,
        "target": args.target_mode,
        "regions": regions,
        "n_recordings": len(recording_ids),
        "n_subjects": len(holdouts),
        "n_trials": len(rows),
        "thresholds": {"min_target_improvement": args.min_target_improvement},
        "summary": {
            "decision": "candidate" if candidates else "no_model_free_macaque_anatomy_smoke_candidate",
            "n_candidates": len(candidates),
            "candidate_holdouts": [row["holdout_subject"] for row in candidates],
            "next_action": (
                "Scale DANDI 000688 conversion and rerun multi-seed gates."
                if candidates
                else "Do not scale this target yet; inspect target/region diversity or try a target that uses M1-vs-PMd contrast more directly."
            ),
        },
        "holdouts": results,
    }


def render_markdown(report: dict) -> str:
    lines = [
        f"# {report['dataset']} Model-Free Smoke Gate",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- target: `{report['target']}`",
        f"- recordings: `{report['n_recordings']}`",
        f"- subjects: `{report['n_subjects']}`",
        f"- trials: `{report['n_trials']}`",
        f"- regions: `{', '.join(report['regions'])}`",
        f"- next action: {report['summary']['next_action']}",
        "",
        "| holdout | trials | target1 | true AUC | shuffle AUC | total AUC | delta shuffle | delta total | target0 | target1 | decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["holdouts"]:
        target = row["true_vs_shuffle"]
        decision = (
            "candidate"
            if row["holdout_subject"] in report["summary"]["candidate_holdouts"]
            else "reject"
        )
        lines.append(
            f"| {row['holdout_subject']} | {row['n_eval_trials']} | {row['eval_target1_fraction']:.3f} | "
            f"{row['true_centered_auc']:.3f} | {row['shuffle_centered_auc']:.3f} | {row['total_centered_auc']:.3f} | "
            f"{row['delta_vs_shuffle']:+.3f} | {row['delta_vs_total']:+.3f} | "
            f"{target['target0_improved_fraction']:.3f} | {target['target1_improved_fraction']:.3f} | {decision} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--window-len", type=float, default=0.5)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--target-mode",
        choices=[
            "right_vs_left_success",
            "up_vs_down_success",
            "success_vs_error",
            "fast_vs_slow_success",
            "flexion_vs_extension",
        ],
        default="right_vs_left_success",
    )
    parser.add_argument("--min-target-improvement", type=float, default=0.55)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/dandi_000688_model_free_smoke.json")
    parser.add_argument("--out-md", type=Path, default=REPO_ROOT / "docs/dandi_000688_model_free_smoke.md")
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
