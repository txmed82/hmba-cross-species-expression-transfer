import numpy as np

from scripts.audit_dandi_000688_model_free_smoke import auc, build_report, paired_improvement


def test_auc_handles_balanced_binary_labels() -> None:
    assert auc(np.array([0.1, 0.9]), np.array([0, 1])) == 1.0


def test_paired_improvement_tracks_target_directions() -> None:
    result = paired_improvement(
        np.array([0.0, 1.0]),
        np.array([1.0, 0.0]),
        np.array([0, 1]),
    )

    assert result["target0_improved_fraction"] == 1.0
    assert result["target1_improved_fraction"] == 1.0


def test_build_report_uses_manifest_dataset_label(monkeypatch, tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"dataset": "custom_dataset", "recordings": []}\n')

    class EmptyDataset:
        def __init__(self, dataset_dir, keep_files_open):
            self.dataset_dir = dataset_dir
            self.keep_files_open = keep_files_open

    monkeypatch.setattr("scripts.audit_dandi_000688_model_free_smoke.Dataset", EmptyDataset)
    monkeypatch.setattr("scripts.audit_dandi_000688_model_free_smoke.selected_recording_ids", lambda _manifest: [])
    monkeypatch.setattr("scripts.audit_dandi_000688_model_free_smoke.subject_by_recording", lambda _ds, _ids: {})
    monkeypatch.setattr("scripts.audit_dandi_000688_model_free_smoke.region_vocab", lambda _ds, _ids: [])
    monkeypatch.setattr("scripts.audit_dandi_000688_model_free_smoke.trial_rows", lambda _ds, _ids, target_mode: [])

    args = type(
        "Args",
        (),
        {
            "manifest": manifest,
            "data_dir": tmp_path,
            "target_mode": "right_vs_left_success",
            "seed": 0,
            "window_len": 0.5,
            "l2": 1.0,
            "min_target_improvement": 0.55,
        },
    )()

    assert build_report(args)["dataset"] == "custom_dataset"
