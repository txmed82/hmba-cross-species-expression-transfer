import numpy as np

from scripts.package_hmba_expression_encoder_ensemble import average_embedding_arrays, ensemble_control_decision


def test_average_embedding_arrays_preserves_row_order_and_shape() -> None:
    first = {
        ("human", "CaT", "STH"): np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        ("macaque", "CaT", "STH"): np.asarray([[5.0, 6.0]], dtype=np.float32),
    }
    second = {
        ("human", "CaT", "STH"): np.asarray([[3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
        ("macaque", "CaT", "STH"): np.asarray([[7.0, 8.0]], dtype=np.float32),
    }

    averaged = average_embedding_arrays([first, second])

    np.testing.assert_allclose(averaged[("human", "CaT", "STH")], np.asarray([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32))
    np.testing.assert_allclose(averaged[("macaque", "CaT", "STH")], np.asarray([[6.0, 7.0]], dtype=np.float32))


def test_ensemble_control_decision_requires_all_pairs_passed() -> None:
    pair_results = [
        {"summary": {"decision": "representation_controls_passed"}},
        {"summary": {"decision": "representation_controls_passed"}},
    ]

    assert ensemble_control_decision(pair_results) == "representation_control_candidate"

    pair_results[1]["summary"]["decision"] = "representation_controls_failed"
    assert ensemble_control_decision(pair_results) == "representation_controls_incomplete"
