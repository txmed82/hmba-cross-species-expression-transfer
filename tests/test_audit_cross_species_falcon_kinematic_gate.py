import numpy as np
import h5py

from scripts.audit_cross_species_falcon_kinematic_gate import (
    classify_transfer,
    human_h1_rows,
    population_summary_features,
    trialnum_segments,
)


def test_trialnum_segments_groups_contiguous_values() -> None:
    trialnum = np.asarray([1, 1, 2, 2, 2, 3])

    assert trialnum_segments(trialnum) == [(0, 2, 1), (2, 5, 2), (5, 6, 3)]


def test_population_summary_features_are_order_invariant() -> None:
    counts = np.asarray(
        [
            [0, 3, 1, 0],
            [2, 0, 2, 4],
        ],
        dtype=np.float64,
    )
    shuffled = counts[:, [3, 1, 0, 2]]

    np.testing.assert_allclose(population_summary_features(counts), population_summary_features(shuffled))
    assert population_summary_features(counts).shape == (2, 9)


def test_classify_transfer_rejects_unbalanced_target_improvement() -> None:
    row = {
        "delta_vs_shuffle": 0.2,
        "delta_vs_total": 0.2,
        "n_train_classes": 2,
        "n_eval_classes": 2,
        "true_vs_shuffle": {
            "target0_improved_fraction": 0.9,
            "target1_improved_fraction": 0.1,
        },
    }

    assert classify_transfer(row, min_delta=0.01, min_target_improvement=0.55) == "reject"


def test_classify_transfer_accepts_balanced_positive_row() -> None:
    row = {
        "delta_vs_shuffle": 0.2,
        "delta_vs_total": 0.2,
        "n_train_classes": 2,
        "n_eval_classes": 2,
        "true_vs_shuffle": {
            "target0_improved_fraction": 0.7,
            "target1_improved_fraction": 0.8,
        },
    }

    assert classify_transfer(row, min_delta=0.01, min_target_improvement=0.55) == "candidate"


def test_human_h1_rows_honors_velocity_axis(tmp_path) -> None:
    path = tmp_path / "mini.nwb"
    with h5py.File(path, "w") as f:
        acquisition = f.create_group("acquisition")
        velocity_group = acquisition.create_group("OpenLoopKinematicsVelocity")
        velocity_group.create_dataset("data", data=np.asarray([[10.0, -1.0], [10.0, 2.0], [10.0, -3.0], [10.0, 4.0]]))
        starting_time = velocity_group.create_dataset("starting_time", data=0.0)
        starting_time.attrs["rate"] = 0.1
        units = f.create_group("units")
        units.create_dataset("spike_times", data=np.asarray([0.0, 0.1, 0.2, 0.3]))
        units.create_dataset("spike_times_index", data=np.asarray([4], dtype=np.uint32))

    payload = human_h1_rows(
        tmp_path,
        velocity_axis=1,
        velocity_quantile=0.0,
        stride=1,
        window_len=0.1,
        max_rows=10,
        seed=0,
    )

    assert payload.y.tolist() == [0, 1, 0, 1]
