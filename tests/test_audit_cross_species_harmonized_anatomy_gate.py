import math
from types import SimpleNamespace

import numpy as np

from scripts.audit_cross_species_harmonized_anatomy_gate import (
    binned_family_counts,
    classify_transfer,
    normalize_dataset_args,
    select_families,
    spike_family_columns,
    harmonize_region,
    trial_rows,
    transform_features,
)


def test_harmonize_region_maps_species_specific_labels_to_shared_families() -> None:
    assert harmonize_region("Mus musculus", "MOp5") == "motor_cortex"
    assert harmonize_region("Homo sapiens", "MC") == "motor_cortex"
    assert harmonize_region("Macaca mulatta", "PMd") == "premotor_cortex"
    assert harmonize_region("Macaca mulatta", "VLP") == "thalamus"
    assert harmonize_region("Macaca mulatta", "GPi") == "basal_ganglia"
    assert harmonize_region("Homo sapiens", "PPC") == "parietal_cortex"
    assert harmonize_region("unknown", "not-real") == "other"


def test_harmonize_region_can_use_visual_hierarchy_scheme() -> None:
    assert harmonize_region("Mus musculus", "VISp5", scheme="visual_hierarchy") == "visual_primary"
    assert harmonize_region("Mus musculus", "VISa5", scheme="visual_hierarchy") == "visual_association"
    assert harmonize_region("Mus musculus", "VISpm2/3", scheme="visual_hierarchy") == "visual_extrastriate"
    assert harmonize_region("Macaca", "V1", scheme="visual_hierarchy") == "visual_primary"
    assert harmonize_region("Macaca", "V2", scheme="visual_hierarchy") == "visual_extrastriate"
    assert harmonize_region("Macaca", "AIT", scheme="visual_hierarchy") == "visual_association"
    assert harmonize_region("Macaca", "M1", scheme="visual_hierarchy") == "motor_cortex"


def test_harmonize_region_maps_frontal_coordinate_bins_and_mouse_frontal_regions() -> None:
    assert harmonize_region("Macaca mulatta", "frontal_anterior_deep") == "frontal_cortex"
    assert harmonize_region("Macaca mulatta", "frontal_posterior_superficial") == "frontal_cortex"
    assert harmonize_region("Mus musculus", "FRP6a") == "frontal_cortex"
    assert harmonize_region("Mus musculus", "ORBm6a") == "frontal_cortex"
    assert harmonize_region("Mus musculus", "MOs5") == "frontal_cortex"
    assert harmonize_region("Homo sapiens", "dorsal_anterior_cingulate_cortex_left") == "frontal_cortex"
    assert harmonize_region("Homo sapiens", "pre_supplementary_motor_area_right") == "frontal_cortex"


def test_harmonize_region_maps_medial_temporal_labels() -> None:
    assert harmonize_region("Macaca mulatta", "entorhinal_cortex") == "medial_temporal_cortex"
    assert harmonize_region("Homo sapiens", "hippocampus_left") == "medial_temporal_cortex"
    assert harmonize_region("Homo sapiens", "amygdala_right") == "medial_temporal_cortex"


def test_classify_transfer_requires_bidirectional_anatomy_gain() -> None:
    row = {
        "delta_vs_shuffle": 0.05,
        "delta_vs_total": 0.02,
        "true_vs_shuffle": {
            "target0_improved_fraction": 0.60,
            "target1_improved_fraction": 0.58,
        },
    }

    assert classify_transfer(row, min_delta=0.01, min_target_improvement=0.55) == "candidate"

    row["true_vs_shuffle"]["target0_improved_fraction"] = 0.40
    assert classify_transfer(row, min_delta=0.01, min_target_improvement=0.55) == "reject"


def test_classify_transfer_rejects_nan_or_total_only_gain() -> None:
    assert classify_transfer(
        {
            "delta_vs_shuffle": math.nan,
            "delta_vs_total": 0.2,
            "true_vs_shuffle": {"target0_improved_fraction": 0.9, "target1_improved_fraction": 0.9},
        },
        min_delta=0.01,
        min_target_improvement=0.55,
    ) == "reject"


def test_classify_transfer_rejects_single_class_training_or_eval() -> None:
    row = {
        "delta_vs_shuffle": 0.2,
        "delta_vs_total": 0.2,
        "n_train_classes": 1,
        "n_eval_classes": 2,
        "true_vs_shuffle": {"target0_improved_fraction": 0.9, "target1_improved_fraction": 0.9},
    }

    assert classify_transfer(row, min_delta=0.01, min_target_improvement=0.55) == "reject"

    row["n_train_classes"] = 2
    row["n_eval_classes"] = 1

    assert classify_transfer(row, min_delta=0.01, min_target_improvement=0.55) == "reject"


def test_transform_features_can_use_fractional_family_counts() -> None:
    x = np.asarray([[2.0, 2.0], [0.0, 4.0], [0.0, 0.0]])

    out = transform_features(x, "fractions")

    np.testing.assert_allclose(out, [[0.5, 0.5], [0.0, 1.0], [0.0, 0.0]])


def test_transform_features_can_remove_trial_total_rate() -> None:
    x = np.asarray([[2.0, 4.0], [1.0, 1.0]])

    out = transform_features(x, "centered_fractions")

    np.testing.assert_allclose(out, [[-1 / 6, 1 / 6], [0.0, 0.0]])
    assert classify_transfer(
        {
            "delta_vs_shuffle": 0.2,
            "delta_vs_total": -0.01,
            "true_vs_shuffle": {"target0_improved_fraction": 0.9, "target1_improved_fraction": 0.9},
        },
        min_delta=0.01,
        min_target_improvement=0.55,
    ) == "reject"


def test_transform_features_can_use_variance_stabilized_counts() -> None:
    x = np.asarray([[0.0, 1.0, 4.0], [9.0, 16.0, 25.0]])

    np.testing.assert_allclose(transform_features(x, "sqrt_counts"), np.sqrt(x))
    np.testing.assert_allclose(transform_features(x, "log1p_counts"), np.log1p(x))


def test_transform_features_rejects_negative_count_transforms() -> None:
    x = np.asarray([[1.0, -1.0]])

    for mode in ("sqrt_counts", "log1p_counts"):
        try:
            transform_features(x, mode)
        except ValueError as exc:
            assert "non-negative" in str(exc)
        else:
            raise AssertionError(f"expected {mode} to reject negative counts")


def test_binned_family_counts_flattens_family_by_time_bins() -> None:
    out = binned_family_counts(
        relative_spike_times=np.asarray([0.05, 0.30, 0.49, 0.60]),
        family_indices=np.asarray([0, 1, 1, 0]),
        n_families=2,
        n_bins=2,
        window_len=0.5,
    )

    np.testing.assert_allclose(out, [1.0, 0.0, 0.0, 2.0])


def test_select_families_can_restrict_to_requested_harmonized_families() -> None:
    assert select_families(["motor_cortex", "thalamus", "visual_cortex"], ["motor_cortex"]) == ["motor_cortex"]


def test_select_families_rejects_unknown_requested_family() -> None:
    try:
        select_families(["motor_cortex"], ["premotor_cortex"])
    except ValueError as exc:
        assert "unknown requested harmonized family" in str(exc)
    else:
        raise AssertionError("expected unknown family to raise")


def test_spike_family_columns_keeps_timestamps_aligned_after_family_filter() -> None:
    times, columns = spike_family_columns(
        np.asarray([0.1, 0.2, 0.3]),
        np.asarray(["motor_cortex", "thalamus", "motor_cortex"], dtype=object),
        {"motor_cortex": 0},
    )

    np.testing.assert_allclose(times, [0.1, 0.3])
    np.testing.assert_allclose(columns, [0, 0])


def test_normalize_dataset_args_uses_custom_dataset_list_without_defaults() -> None:
    assert normalize_dataset_args(["custom:Species:data:manifest"]) == ["custom:Species:data:manifest"]


def test_trial_rows_can_label_success_vs_error_without_dropping_errors() -> None:
    class FakeDataset:
        def get_recording(self, _rid):
            return SimpleNamespace(
                trials=SimpleNamespace(
                    stim_on_times=np.asarray([1.0, 2.0, 3.0]),
                    end=np.asarray([1.5, 2.5, 3.5]),
                    result=np.asarray([1, -1, 0]),
                )
            )

    rows = trial_rows(FakeDataset(), ["rec"], target_mode="success_vs_error")

    assert rows == [("rec", 1.0, 1), ("rec", 2.0, 0)]


def test_trial_rows_can_label_fast_vs_slow_success_from_recording_median() -> None:
    class FakeDataset:
        def get_recording(self, _rid):
            return SimpleNamespace(
                trials=SimpleNamespace(
                    stim_on_times=np.asarray([1.0, 2.0, 3.0, 4.0]),
                    response_times=np.asarray([1.2, 2.8, 3.4, 5.0]),
                    result=np.asarray([1, 1, -1, 1]),
                )
            )

    rows = trial_rows(FakeDataset(), ["rec"], target_mode="fast_vs_slow_success")

    assert rows == [("rec", 1.0, 1), ("rec", 2.0, 1), ("rec", 4.0, 0)]


def test_trial_rows_can_label_post_error_response_extremes() -> None:
    class FakeDataset:
        def get_recording(self, _rid):
            return SimpleNamespace(
                trials=SimpleNamespace(
                    stim_on_times=np.asarray([0.0, 1.0, 2.0, 3.0, 4.0]),
                    response_times=np.asarray([0.1, 1.2, 2.5, 3.8, 5.4]),
                    feedback_type=np.asarray([-1, -1, -1, -1, -1]),
                )
            )

    rows = trial_rows(FakeDataset(), ["rec"], target_mode="post_error_response_extreme_25_75_le_1")

    assert rows == [("rec", 1.0, 1), ("rec", 4.0, 0)]
