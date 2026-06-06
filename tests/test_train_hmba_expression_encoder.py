import numpy as np
import torch
from scipy import sparse

from scripts.audit_abc_hmba_full_expression_validation import ExpressionSelection
from scripts.train_hmba_expression_encoder import (
    ExpressionAutoencoder,
    balanced_group_batch_indices,
    batch_group_ids,
    conditional_species_class_labels,
    encode_matrix,
    evaluate_embedding_direction,
    markdown_report,
    supervised_contrastive_loss,
    train_autoencoder,
)


def torch_tensor(values: np.ndarray, *, dtype: str = "float") -> torch.Tensor:
    torch_dtype = torch.long if dtype == "long" else torch.float32
    return torch.as_tensor(values, dtype=torch_dtype)


def test_expression_autoencoder_returns_embedding_and_reconstruction() -> None:
    model = ExpressionAutoencoder(input_dim=6, embedding_dim=3, hidden_dim=5, dropout=0.0)
    x = np.ones((4, 6), dtype=np.float32)

    embedding, reconstruction = model.forward_numpy(x)

    assert embedding.shape == (4, 3)
    assert reconstruction.shape == (4, 6)


def test_train_autoencoder_reduces_reconstruction_loss_on_low_rank_matrix() -> None:
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(64, 2)).astype(np.float32)
    weights = rng.normal(size=(2, 8)).astype(np.float32)
    x = np.maximum(latent @ weights, 0.0).astype(np.float32)
    matrix = sparse.csr_matrix(x)

    result = train_autoencoder(
        matrix,
        input_dim=8,
        embedding_dim=2,
        hidden_dim=12,
        batch_size=16,
        max_steps=60,
        learning_rate=1e-2,
        seed=1,
        device_name="cpu",
    )

    assert result["final_loss"] < result["initial_loss"]
    assert result["model"].training is False


def test_balanced_group_batch_indices_samples_evenly_across_donors() -> None:
    rng = np.random.default_rng(0)
    donor_ids = np.asarray(["d0"] * 10 + ["d1"] * 10 + ["d2"] * 10)

    indices = balanced_group_batch_indices(donor_ids, batch_size=12, rng=rng)

    sampled_donors, counts = np.unique(donor_ids[indices], return_counts=True)
    assert sampled_donors.tolist() == ["d0", "d1", "d2"]
    assert counts.tolist() == [4, 4, 4]


def test_batch_group_ids_can_balance_donor_roi_cells() -> None:
    donor_ids = np.asarray(["d0", "d0", "d1", "d1"])
    roi_labels = np.asarray([0, 1, 0, 1])

    groups = batch_group_ids(donor_ids=donor_ids, roi_labels=roi_labels, balance_mode="donor_roi")

    assert groups.tolist() == ["d0|roi=0", "d0|roi=1", "d1|roi=0", "d1|roi=1"]


def test_supervised_contrastive_loss_rewards_same_roi_neighbors() -> None:
    separated = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32)
    mixed = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    labels = np.asarray([0, 0, 1, 1])

    separated_loss = supervised_contrastive_loss(
        embedding=torch_tensor(separated),
        labels=torch_tensor(labels, dtype="long"),
        temperature=0.2,
    )
    mixed_loss = supervised_contrastive_loss(
        embedding=torch_tensor(mixed),
        labels=torch_tensor(labels, dtype="long"),
        temperature=0.2,
    )

    assert separated_loss.item() < mixed_loss.item()


def test_train_autoencoder_records_species_regularization_metrics() -> None:
    rng = np.random.default_rng(2)
    human = rng.normal(loc=0.0, scale=0.2, size=(32, 8)).astype(np.float32)
    macaque = rng.normal(loc=1.0, scale=0.2, size=(32, 8)).astype(np.float32)
    matrix = sparse.csr_matrix(np.vstack([human, macaque]).astype(np.float32))
    species_labels = np.asarray(["human"] * 32 + ["macaque"] * 32)
    donor_ids = np.asarray(["h0"] * 16 + ["h1"] * 16 + ["m0"] * 16 + ["m1"] * 16)

    result = train_autoencoder(
        matrix,
        input_dim=8,
        embedding_dim=2,
        hidden_dim=12,
        batch_size=16,
        max_steps=10,
        learning_rate=1e-2,
        seed=3,
        device_name="cpu",
        donor_ids=donor_ids,
        donor_balanced=True,
        species_labels=species_labels,
        species_regularization_weight=0.1,
    )

    assert result["species_regularization_weight"] == 0.1
    assert result["species_loss"] > 0.0
    assert result["species_classes"] == ["human", "macaque"]


def test_conditional_species_class_labels_combine_roi_strata() -> None:
    species_labels = np.asarray(["human", "macaque", "human", "macaque"])
    roi_labels = np.asarray([0, 0, 1, 1])

    labels = conditional_species_class_labels(species_labels=species_labels, roi_labels=roi_labels)

    assert labels.tolist() == ["roi=0|human", "roi=0|macaque", "roi=1|human", "roi=1|macaque"]


def test_train_autoencoder_records_within_roi_species_regularization_metrics() -> None:
    rng = np.random.default_rng(7)
    blocks = []
    species_labels = []
    roi_labels = []
    for roi in [0, 1]:
        for species, loc in [("human", roi), ("macaque", roi + 0.2)]:
            blocks.append(rng.normal(loc=loc, scale=0.1, size=(16, 8)).astype(np.float32))
            species_labels.extend([species] * 16)
            roi_labels.extend([roi] * 16)
    matrix = sparse.csr_matrix(np.vstack(blocks).astype(np.float32))

    result = train_autoencoder(
        matrix,
        input_dim=8,
        embedding_dim=2,
        hidden_dim=12,
        batch_size=16,
        max_steps=10,
        learning_rate=1e-2,
        seed=8,
        device_name="cpu",
        roi_labels=np.asarray(roi_labels),
        species_labels=np.asarray(species_labels),
        species_regularization_weight=0.05,
        species_regularization_mode="within_roi",
    )

    assert result["species_regularization_mode"] == "within_roi"
    assert result["species_loss"] > 0.0
    assert result["species_classes"] == ["roi=0|human", "roi=0|macaque", "roi=1|human", "roi=1|macaque"]


def test_train_autoencoder_records_roi_contrastive_metrics() -> None:
    rng = np.random.default_rng(4)
    class0 = rng.normal(loc=0.0, scale=0.2, size=(32, 8)).astype(np.float32)
    class1 = rng.normal(loc=1.0, scale=0.2, size=(32, 8)).astype(np.float32)
    matrix = sparse.csr_matrix(np.vstack([class0, class1]).astype(np.float32))
    roi_labels = np.asarray([0] * 32 + [1] * 32)
    donor_ids = np.asarray(["d0"] * 16 + ["d1"] * 16 + ["d0"] * 16 + ["d1"] * 16)

    result = train_autoencoder(
        matrix,
        input_dim=8,
        embedding_dim=2,
        hidden_dim=12,
        batch_size=16,
        max_steps=10,
        learning_rate=1e-2,
        seed=5,
        device_name="cpu",
        donor_ids=donor_ids,
        roi_labels=roi_labels,
        balance_mode="donor_roi",
        roi_contrastive_weight=0.1,
    )

    assert result["balance_mode"] == "donor_roi"
    assert result["roi_contrastive_weight"] == 0.1
    assert result["roi_contrastive_loss"] > 0.0


def test_encode_matrix_returns_deterministic_batches() -> None:
    matrix = sparse.csr_matrix(np.arange(24, dtype=np.float32).reshape(4, 6))
    model = ExpressionAutoencoder(input_dim=6, embedding_dim=2, hidden_dim=4, dropout=0.0)

    first = encode_matrix(model, matrix, batch_size=2, device_name="cpu")
    second = encode_matrix(model, matrix, batch_size=3, device_name="cpu")

    assert first.shape == (4, 2)
    np.testing.assert_allclose(first, second, rtol=1e-6, atol=1e-6)


def test_evaluate_embedding_direction_uses_frozen_embeddings() -> None:
    source = ExpressionSelection(
        name="Human_CaT_vs_STH_repr",
        species="Homo sapiens",
        row_indices=np.asarray([0, 1, 2, 3]),
        y=np.asarray([0, 0, 1, 1]),
        recording_ids=["s1", "s2", "s1", "s2"],
    )
    target = ExpressionSelection(
        name="Macaque_CaT_vs_STH_repr",
        species="Macaca mulatta",
        row_indices=np.asarray([0, 1, 2, 3]),
        y=np.asarray([0, 0, 1, 1]),
        recording_ids=["t1", "t2", "t1", "t2"],
    )
    source_embeddings = np.asarray([[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [1.1, 1.0]], dtype=np.float32)
    target_embeddings = np.asarray([[0.0, 0.1], [0.1, 0.2], [1.0, 1.1], [1.2, 1.0]], dtype=np.float32)

    row = evaluate_embedding_direction(
        source,
        target,
        source_embeddings,
        target_embeddings,
        seed=0,
        l2=1.0,
        min_delta=0.0,
        min_target_improvement=0.5,
    )

    assert row["pair"] == "Human_CaT_vs_STH_repr->Macaque_CaT_vs_STH_repr"
    assert row["true_centered_auc"] == 1.0
    assert row["decision"] == "candidate"


def test_markdown_report_uses_run_label() -> None:
    report = {
        "summary": {"decision": "embedding_transfer_candidate", "n_candidates": 1, "n_pairs": 1},
        "training": {
            "run_label": "big_v1",
            "initial_loss": 2.0,
            "final_loss": 1.0,
            "embedding_dim": 256,
            "n_genes": 2048,
        },
        "rows": [
            {
                "pair": "Human_CaT_vs_STH_full->Macaque_CaT_vs_STH_full",
                "decision": "candidate",
                "true_centered_auc": 0.88,
                "shuffle_centered_auc": 0.51,
                "total_centered_auc": 0.56,
                "delta_vs_shuffle": 0.37,
                "delta_vs_total": 0.32,
            }
        ],
    }

    rendered = markdown_report(report)

    assert rendered.startswith("# HMBA Expression Encoder big_v1")
