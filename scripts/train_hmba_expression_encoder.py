"""Train a learned HMBA full-expression encoder and audit frozen-embedding transfer."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch
import torch.nn as nn
from scipy import sparse


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_abc_hmba_aligned_marker_transfer import MARKER_GENES  # noqa: E402
from scripts.audit_abc_hmba_full_expression_controls import parse_full_expression_pair  # noqa: E402
from scripts.audit_abc_hmba_full_expression_validation import (  # noqa: E402
    DEFAULT_H5AD,
    DEFAULT_METADATA_DIR,
    ExpressionSelection,
    choose_source_variable_genes,
    expression_selection,
    hmba_obs_frame,
    read_json,
)
from scripts.audit_cross_species_falcon_kinematic_gate import SpeciesPayload, evaluate_pair  # noqa: E402


DEFAULT_PACKAGE_JSON = REPO_ROOT / "docs/hmba_full_expression_publication_candidate.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_expression_encoder_prototype.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_expression_encoder_prototype.md"
DEFAULT_MODEL_PATH = REPO_ROOT / "models/hmba_expression_encoder_prototype.pt"


class ExpressionAutoencoder(nn.Module):
    def __init__(self, *, input_dim: int, embedding_dim: int, hidden_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(x)
        reconstruction = self.decoder(embedding)
        return embedding, reconstruction

    def forward_numpy(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(x, dtype=torch.float32)
            embedding, reconstruction = self(tensor)
        if was_training:
            self.train()
        return embedding.cpu().numpy(), reconstruction.cpu().numpy()


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: float) -> torch.Tensor:
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.weight * grad_output, None


class SpeciesClassifier(nn.Module):
    def __init__(self, *, embedding_dim: int, n_species: int) -> None:
        super().__init__()
        self.linear = nn.Linear(embedding_dim, n_species)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.linear(embedding)


class WithinRoiSpeciesAdversary(nn.Module):
    def __init__(self, *, embedding_dim: int, roi_labels: np.ndarray, species_labels: np.ndarray) -> None:
        super().__init__()
        rois = np.asarray(roi_labels).astype(str)
        species = np.asarray(species_labels).astype(str)
        self.strata: list[dict] = []
        classifiers = []
        for roi in sorted(set(rois.tolist())):
            mask = rois == roi
            species_classes = sorted(set(species[mask].tolist()))
            if len(species_classes) < 2:
                continue
            classifiers.append(SpeciesClassifier(embedding_dim=embedding_dim, n_species=len(species_classes)))
            self.strata.append(
                {
                    "roi": roi,
                    "species_classes": species_classes,
                    "class_index": {label: idx for idx, label in enumerate(species_classes)},
                    "classifier_index": len(classifiers) - 1,
                }
            )
        self.classifiers = nn.ModuleList(classifiers)

    @property
    def class_labels(self) -> list[str]:
        return [f"roi={stratum['roi']}|{species}" for stratum in self.strata for species in stratum["species_classes"]]

    def loss(
        self,
        embedding: torch.Tensor,
        *,
        batch_roi_labels: np.ndarray,
        batch_species_labels: np.ndarray,
        reversal_weight: float,
    ) -> torch.Tensor | None:
        rois = np.asarray(batch_roi_labels).astype(str)
        species = np.asarray(batch_species_labels).astype(str)
        losses = []
        for stratum in self.strata:
            mask_np = rois == stratum["roi"]
            if not np.any(mask_np):
                continue
            positions = np.flatnonzero(mask_np)
            targets = torch.as_tensor(
                [stratum["class_index"][label] for label in species[mask_np]],
                dtype=torch.long,
                device=embedding.device,
            )
            stratum_embedding = embedding[torch.as_tensor(positions, dtype=torch.long, device=embedding.device)]
            reversed_embedding = GradientReversal.apply(stratum_embedding, reversal_weight)
            logits = self.classifiers[stratum["classifier_index"]](reversed_embedding)
            losses.append(nn.functional.cross_entropy(logits, targets))
        if not losses:
            return None
        return torch.stack(losses).mean()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def dense_rows(matrix: sparse.spmatrix, rows: np.ndarray | slice) -> np.ndarray:
    values = matrix[rows]
    if sparse.issparse(values):
        values = values.toarray()
    return np.asarray(values, dtype=np.float32)


def balanced_group_batch_indices(group_ids: np.ndarray, *, batch_size: int, rng: np.random.Generator) -> np.ndarray:
    groups = np.asarray(group_ids)
    if groups.shape[0] == 0:
        return np.asarray([], dtype=np.int64)
    unique_groups = np.unique(groups)
    per_group = batch_size // len(unique_groups)
    remainder = batch_size % len(unique_groups)
    sampled = []
    for position, group in enumerate(unique_groups):
        size = per_group + (1 if position < remainder else 0)
        if size == 0:
            continue
        candidates = np.flatnonzero(groups == group)
        sampled.append(rng.choice(candidates, size=size, replace=len(candidates) < size))
    if not sampled:
        return rng.integers(0, groups.shape[0], size=min(batch_size, groups.shape[0]))
    indices = np.concatenate(sampled).astype(np.int64)
    rng.shuffle(indices)
    return indices


def batch_group_ids(
    *,
    donor_ids: np.ndarray | None,
    roi_labels: np.ndarray | None,
    balance_mode: str,
) -> np.ndarray | None:
    if balance_mode == "none":
        return None
    if donor_ids is None:
        raise ValueError("donor_ids are required for balanced batches")
    donors = np.asarray(donor_ids).astype(str)
    if balance_mode == "donor":
        return donors
    if balance_mode == "donor_roi":
        if roi_labels is None:
            raise ValueError("roi_labels are required for donor_roi balanced batches")
        labels = np.asarray(roi_labels).astype(str)
        if len(labels) != len(donors):
            raise ValueError("roi_labels length must match donor_ids length")
        return np.asarray([f"{donor}|roi={label}" for donor, label in zip(donors, labels)], dtype=str)
    raise ValueError(f"unknown balance_mode: {balance_mode}")


def conditional_species_class_labels(*, species_labels: np.ndarray, roi_labels: np.ndarray) -> np.ndarray:
    species = np.asarray(species_labels).astype(str)
    rois = np.asarray(roi_labels).astype(str)
    if len(species) != len(rois):
        raise ValueError("species_labels length must match roi_labels length")
    return np.asarray([f"roi={roi}|{species_label}" for roi, species_label in zip(rois, species)], dtype=str)


def encode_class_labels(labels: np.ndarray) -> tuple[np.ndarray, list[str]]:
    values = np.asarray(labels).astype(str)
    classes = sorted(set(values.tolist()))
    class_index = {label: idx for idx, label in enumerate(classes)}
    encoded = np.asarray([class_index[value] for value in values], dtype=np.int64)
    return encoded, classes


def supervised_contrastive_loss(embedding: torch.Tensor, labels: torch.Tensor, *, temperature: float) -> torch.Tensor:
    if embedding.shape[0] <= 1:
        return embedding.sum() * 0.0
    normalized = nn.functional.normalize(embedding, dim=1)
    logits = normalized @ normalized.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    labels = labels.view(-1, 1)
    positive_mask = torch.eq(labels, labels.T)
    self_mask = torch.eye(embedding.shape[0], dtype=torch.bool, device=embedding.device)
    positive_mask = positive_mask & ~self_mask
    logits_mask = ~self_mask
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positives_per_row = positive_mask.sum(dim=1)
    valid = positives_per_row > 0
    if not torch.any(valid):
        return embedding.sum() * 0.0
    mean_log_prob = (positive_mask * log_prob).sum(dim=1)[valid] / positives_per_row[valid]
    return -mean_log_prob.mean()


def reconstruction_loss(model: ExpressionAutoencoder, matrix: sparse.spmatrix, *, batch_size: int, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for start in range(0, matrix.shape[0], batch_size):
            batch = torch.as_tensor(dense_rows(matrix, slice(start, min(start + batch_size, matrix.shape[0]))), device=device)
            _embedding, reconstruction = model(batch)
            losses.append(torch.mean((reconstruction - batch) ** 2).item())
    return float(np.mean(losses)) if losses else float("nan")


def train_autoencoder(
    matrix: sparse.spmatrix,
    *,
    input_dim: int,
    embedding_dim: int,
    hidden_dim: int,
    batch_size: int,
    max_steps: int,
    learning_rate: float,
    seed: int,
    device_name: str,
    dropout: float = 0.05,
    noise_std: float = 0.05,
    donor_ids: np.ndarray | None = None,
    donor_balanced: bool = False,
    roi_labels: np.ndarray | None = None,
    balance_mode: str = "none",
    roi_contrastive_weight: float = 0.0,
    contrastive_temperature: float = 0.2,
    species_labels: np.ndarray | None = None,
    species_regularization_weight: float = 0.0,
    species_regularization_mode: str = "global",
) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = resolve_device(device_name)
    csr = matrix.tocsr().astype(np.float32)
    if donor_balanced and donor_ids is None:
        raise ValueError("donor_ids are required when donor_balanced=True")
    if donor_ids is not None and len(donor_ids) != csr.shape[0]:
        raise ValueError("donor_ids length must match matrix rows")
    if roi_labels is not None and len(roi_labels) != csr.shape[0]:
        raise ValueError("roi_labels length must match matrix rows")
    if species_labels is not None and len(species_labels) != csr.shape[0]:
        raise ValueError("species_labels length must match matrix rows")
    effective_balance_mode = "donor" if donor_balanced and balance_mode == "none" else balance_mode
    group_ids = batch_group_ids(donor_ids=donor_ids, roi_labels=roi_labels, balance_mode=effective_balance_mode)
    encoded_roi = None
    roi_classes: list[str] = []
    if roi_labels is not None and roi_contrastive_weight > 0:
        encoded_roi, roi_classes = encode_class_labels(roi_labels)
    model = ExpressionAutoencoder(
        input_dim=input_dim,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)
    if species_regularization_mode not in {"none", "global", "within_roi"}:
        raise ValueError(f"unknown species_regularization_mode: {species_regularization_mode}")
    effective_species_mode = "none" if species_regularization_weight <= 0 else species_regularization_mode
    species_classifier = None
    within_roi_species_adversary = None
    encoded_species = None
    species_classes: list[str] = []
    if species_labels is not None and species_regularization_weight > 0 and species_regularization_mode == "global":
        encoded_species, species_classes = encode_class_labels(species_labels)
        species_classifier = SpeciesClassifier(embedding_dim=embedding_dim, n_species=len(species_classes)).to(device)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(species_classifier.parameters()), lr=learning_rate)
    elif species_labels is not None and species_regularization_weight > 0 and species_regularization_mode == "within_roi":
        if roi_labels is None:
            raise ValueError("roi_labels are required for within_roi species regularization")
        within_roi_species_adversary = WithinRoiSpeciesAdversary(
            embedding_dim=embedding_dim,
            roi_labels=roi_labels,
            species_labels=species_labels,
        ).to(device)
        species_classes = within_roi_species_adversary.class_labels
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(within_roi_species_adversary.parameters()), lr=learning_rate)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    initial_loss = reconstruction_loss(model, csr, batch_size=batch_size, device=device)
    model.train()
    last_species_loss = float("nan")
    last_roi_contrastive_loss = float("nan")
    for _step in range(max_steps):
        if group_ids is not None:
            indices = balanced_group_batch_indices(group_ids, batch_size=min(batch_size, csr.shape[0]), rng=rng)
        else:
            indices = rng.integers(0, csr.shape[0], size=min(batch_size, csr.shape[0]))
        clean = torch.as_tensor(dense_rows(csr, indices), device=device)
        noisy = clean
        if noise_std > 0:
            noisy = clean + torch.randn_like(clean) * noise_std
        embedding, reconstruction = model(noisy)
        loss = torch.mean((reconstruction - clean) ** 2)
        if encoded_roi is not None and roi_contrastive_weight > 0:
            roi_targets = torch.as_tensor(encoded_roi[indices], dtype=torch.long, device=device)
            roi_loss = supervised_contrastive_loss(embedding, roi_targets, temperature=contrastive_temperature)
            last_roi_contrastive_loss = float(roi_loss.detach().cpu().item())
            loss = loss + roi_loss * float(roi_contrastive_weight)
        if species_classifier is not None and encoded_species is not None:
            species_targets = torch.as_tensor(encoded_species[indices], dtype=torch.long, device=device)
            reversed_embedding = GradientReversal.apply(embedding, float(species_regularization_weight))
            species_logits = species_classifier(reversed_embedding)
            species_loss = nn.functional.cross_entropy(species_logits, species_targets)
            last_species_loss = float(species_loss.detach().cpu().item())
            loss = loss + species_loss
        if within_roi_species_adversary is not None and species_labels is not None and roi_labels is not None:
            species_loss = within_roi_species_adversary.loss(
                embedding,
                batch_roi_labels=roi_labels[indices],
                batch_species_labels=species_labels[indices],
                reversal_weight=float(species_regularization_weight),
            )
            if species_loss is not None:
                last_species_loss = float(species_loss.detach().cpu().item())
                loss = loss + species_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    final_loss = reconstruction_loss(model, csr, batch_size=batch_size, device=device)
    model.eval()
    if species_classifier is not None:
        species_classifier.eval()
    if within_roi_species_adversary is not None:
        within_roi_species_adversary.eval()
    return {
        "model": model.cpu(),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "steps": int(max_steps),
        "donor_balanced": bool(effective_balance_mode == "donor"),
        "balance_mode": effective_balance_mode,
        "roi_contrastive_weight": float(roi_contrastive_weight),
        "roi_contrastive_loss": last_roi_contrastive_loss,
        "roi_classes": roi_classes,
        "species_regularization_weight": float(species_regularization_weight),
        "species_regularization_mode": effective_species_mode,
        "species_loss": last_species_loss,
        "species_classes": species_classes,
    }


def encode_matrix(model: ExpressionAutoencoder, matrix: sparse.spmatrix, *, batch_size: int, device_name: str) -> np.ndarray:
    device = resolve_device(device_name)
    model = model.to(device)
    model.eval()
    csr = matrix.tocsr().astype(np.float32)
    chunks = []
    with torch.no_grad():
        for start in range(0, csr.shape[0], batch_size):
            batch = torch.as_tensor(dense_rows(csr, slice(start, min(start + batch_size, csr.shape[0]))), device=device)
            embedding, _reconstruction = model(batch)
            chunks.append(embedding.cpu().numpy())
    model.cpu()
    return np.vstack(chunks) if chunks else np.empty((0, 0), dtype=np.float32)


def evaluate_embedding_direction(
    source: ExpressionSelection,
    target: ExpressionSelection,
    source_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    *,
    seed: int,
    l2: float,
    min_delta: float,
    min_target_improvement: float,
) -> dict:
    source_payload = SpeciesPayload(source.name, source.species, source_embeddings, source.y, source.recording_ids)
    target_payload = SpeciesPayload(target.name, target.species, target_embeddings, target.y, target.recording_ids)
    row = evaluate_pair(
        source_payload,
        target_payload,
        seed=seed,
        l2=l2,
        min_delta=min_delta,
        min_target_improvement=min_target_improvement,
    )
    row["pair"] = f"{row['source']}->{row['target']}"
    row["embedding_dim"] = int(source_embeddings.shape[1])
    return row


def promoted_pairs(package: dict) -> list[str]:
    return list(package.get("summary", {}).get("passed_pairs") or package.get("summary", {}).get("robust_pairs", []))


def unique_selection_specs(pairs: list[str]) -> list[tuple[str, str, str]]:
    specs = []
    for pair in pairs:
        source_species, source_roi0, source_roi1, target_species, target_roi0, target_roi1 = parse_full_expression_pair(pair)
        specs.append((source_species, source_roi0, source_roi1))
        specs.append((target_species, target_roi0, target_roi1))
    return sorted(set(specs))


def select_global_variable_genes(
    adata: ad.AnnData,
    selections: list[ExpressionSelection],
    gene_symbols: np.ndarray,
    *,
    n_genes: int,
    excluded_symbols: set[str],
) -> np.ndarray:
    row_indices = np.concatenate([selection.row_indices for selection in selections])
    matrix = adata.X[row_indices, :]
    if not sparse.issparse(matrix):
        matrix = sparse.csr_matrix(matrix)
    return choose_source_variable_genes(
        matrix,
        gene_symbols,
        n_genes=n_genes,
        excluded_symbols=excluded_symbols,
    )


def markdown_report(report: dict) -> str:
    run_label = report["training"].get("run_label", "prototype")
    lines = [
        f"# HMBA Expression Encoder {run_label}",
        "",
        f"- decision: `{report['summary']['decision']}`",
        f"- training loss: `{report['training']['initial_loss']:.4f}` -> `{report['training']['final_loss']:.4f}`",
        f"- embedding dim: `{report['training']['embedding_dim']}`",
        f"- selected genes: `{report['training']['n_genes']}`",
        f"- training rows: `{report['training'].get('n_training_rows', '<unknown>')}`",
        f"- device: `{report['training'].get('device', '<unknown>')}`",
        f"- balance mode: `{report['training'].get('balance_mode', 'none')}`",
        f"- ROI contrastive weight: `{report['training'].get('roi_contrastive_weight', 0.0)}`",
        f"- species regularization mode: `{report['training'].get('species_regularization_mode', 'none')}`",
        f"- species regularization weight: `{report['training'].get('species_regularization_weight', 0.0)}`",
        f"- candidate directions: `{report['summary']['n_candidates']}` / `{report['summary']['n_pairs']}`",
        "",
        "| pair | decision | embedding AUC | shuffle AUC | total-control AUC | delta shuffle | delta total |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['pair']} | {row['decision']} | {row['true_centered_auc']:.3f} | "
            f"{row['shuffle_centered_auc']:.3f} | {row['total_centered_auc']:.3f} | "
            f"{row['delta_vs_shuffle']:+.3f} | {row['delta_vs_total']:+.3f} |"
        )
    return "\n".join(lines) + "\n"


def build_report(args: argparse.Namespace) -> dict:
    package = read_json(args.package)
    pairs = promoted_pairs(package)[: args.max_pairs]
    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        frame = hmba_obs_frame(adata, args.metadata_dir)
        gene_symbols = adata.var["gene_symbol"].astype(str).to_numpy()
        selections_by_spec = {}
        for species, roi0, roi1 in unique_selection_specs(pairs):
            selection = expression_selection(
                frame,
                species=species,
                roi0=roi0,
                roi1=roi1,
                max_rows=args.max_rows_per_selection,
                min_cells_per_class=args.min_cells_per_class,
                seed=args.seed,
            )
            if selection is not None:
                selections_by_spec[(species, roi0, roi1)] = selection
        selections = list(selections_by_spec.values())
        gene_indices = select_global_variable_genes(
            adata,
            selections,
            gene_symbols,
            n_genes=args.n_genes,
            excluded_symbols=set(args.exclude_gene_symbol),
        )
        train_rows = np.concatenate([selection.row_indices for selection in selections])
        train_donor_ids = np.asarray(
            [recording_id for selection in selections for recording_id in selection.recording_ids],
            dtype=str,
        )
        train_species_labels = np.asarray(
            [selection.species for selection in selections for _recording_id in selection.recording_ids],
            dtype=str,
        )
        train_roi_labels = np.concatenate([selection.y for selection in selections])
        train_matrix = adata.X[train_rows, :][:, gene_indices]
        if not sparse.issparse(train_matrix):
            train_matrix = sparse.csr_matrix(train_matrix)
        training = train_autoencoder(
            train_matrix,
            input_dim=len(gene_indices),
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            seed=args.seed,
            device_name=args.device,
            dropout=args.dropout,
            noise_std=args.noise_std,
            donor_ids=train_donor_ids,
            donor_balanced=args.donor_balanced,
            roi_labels=train_roi_labels,
            balance_mode=args.balance_mode,
            roi_contrastive_weight=args.roi_contrastive_weight,
            contrastive_temperature=args.contrastive_temperature,
            species_labels=train_species_labels,
            species_regularization_weight=args.species_regularization_weight,
            species_regularization_mode=args.species_regularization_mode,
        )
        model: ExpressionAutoencoder = training["model"]
        embeddings_by_spec = {}
        for spec, selection in selections_by_spec.items():
            matrix = adata.X[selection.row_indices, :][:, gene_indices]
            if not sparse.issparse(matrix):
                matrix = sparse.csr_matrix(matrix)
            embeddings_by_spec[spec] = encode_matrix(model, matrix, batch_size=args.batch_size, device_name=args.device)
    finally:
        adata.file.close()

    rows = []
    for pair in pairs:
        source_species, source_roi0, source_roi1, target_species, target_roi0, target_roi1 = parse_full_expression_pair(pair)
        source_spec = (source_species, source_roi0, source_roi1)
        target_spec = (target_species, target_roi0, target_roi1)
        if source_spec not in selections_by_spec or target_spec not in selections_by_spec:
            continue
        rows.append(
            evaluate_embedding_direction(
                selections_by_spec[source_spec],
                selections_by_spec[target_spec],
                embeddings_by_spec[source_spec],
                embeddings_by_spec[target_spec],
                seed=args.seed,
                l2=args.l2,
                min_delta=args.min_delta,
                min_target_improvement=args.min_target_improvement,
            )
        )

    candidates = [row for row in rows if row["decision"] == "candidate"]
    report = {
        "target_claim": "A learned HMBA full-expression encoder supports frozen-embedding cross-species ROI transfer.",
        "summary": {
            "decision": "embedding_transfer_candidate" if candidates else "no_embedding_transfer_candidate",
            "n_pairs": len(rows),
            "n_candidates": len(candidates),
            "candidate_pairs": [row["pair"] for row in candidates],
        },
        "training": {
            "run_label": args.run_label,
            "initial_loss": training["initial_loss"],
            "final_loss": training["final_loss"],
            "steps": training["steps"],
            "embedding_dim": args.embedding_dim,
            "hidden_dim": args.hidden_dim,
            "n_genes": int(len(gene_indices)),
            "n_training_rows": int(train_matrix.shape[0]),
            "max_rows_per_selection": int(args.max_rows_per_selection),
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.learning_rate),
            "device": str(resolve_device(args.device)),
            "donor_balanced": bool(args.donor_balanced),
            "balance_mode": training["balance_mode"],
            "n_training_donors": int(len(set(train_donor_ids.tolist()))),
            "roi_contrastive_weight": training["roi_contrastive_weight"],
            "roi_contrastive_loss": training["roi_contrastive_loss"],
            "roi_classes": training["roi_classes"],
            "contrastive_temperature": float(args.contrastive_temperature),
            "species_regularization_weight": float(args.species_regularization_weight),
            "species_regularization_mode": training["species_regularization_mode"],
            "species_loss": training["species_loss"],
            "species_classes": training["species_classes"],
            "selected_gene_symbols": [str(gene_symbols[idx]) for idx in gene_indices[: args.top_genes_to_record]],
            "model_path": str(args.model_path),
        },
        "rows": rows,
    }
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": int(len(gene_indices)),
            "embedding_dim": args.embedding_dim,
            "hidden_dim": args.hidden_dim,
            "run_label": args.run_label,
            "gene_indices": gene_indices.tolist(),
            "selected_gene_symbols": [str(gene_symbols[idx]) for idx in gene_indices],
            "donor_balanced": bool(args.donor_balanced),
            "balance_mode": training["balance_mode"],
            "roi_contrastive_weight": training["roi_contrastive_weight"],
            "contrastive_temperature": float(args.contrastive_temperature),
            "species_regularization_weight": float(args.species_regularization_weight),
            "species_regularization_mode": training["species_regularization_mode"],
            "species_classes": training["species_classes"],
            "report_summary": report["summary"],
        },
        args.model_path,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_JSON)
    parser.add_argument("--max-pairs", type=int, default=3)
    parser.add_argument("--run-label", default="prototype")
    parser.add_argument("--max-rows-per-selection", type=int, default=2000)
    parser.add_argument("--min-cells-per-class", type=int, default=200)
    parser.add_argument("--n-genes", type=int, default=512)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--donor-balanced", action="store_true")
    parser.add_argument("--balance-mode", choices=["none", "donor", "donor_roi"], default="none")
    parser.add_argument("--roi-contrastive-weight", type=float, default=0.0)
    parser.add_argument("--contrastive-temperature", type=float, default=0.2)
    parser.add_argument("--species-regularization-weight", type=float, default=0.0)
    parser.add_argument("--species-regularization-mode", choices=["none", "global", "within_roi"], default="global")
    parser.add_argument("--l2", type=float, default=10.0)
    parser.add_argument("--min-delta", type=float, default=0.03)
    parser.add_argument("--min-target-improvement", type=float, default=0.53)
    parser.add_argument("--exclude-gene-symbol", action="append", default=list(MARKER_GENES))
    parser.add_argument("--top-genes-to-record", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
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
