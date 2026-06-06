# HMBA Cross-Species Expression Transfer

Reproducibility code and compact result artifacts for human-macaque basal
ganglia ROI transfer using Allen/ABC HMBA aligned single-cell expression data.

This repository contains:

- full-expression transfer validation, seed sensitivity, donor-heldout controls,
  ROI-label shuffle controls, reviewer-requested baselines, bootstrap intervals,
  feature-count robustness, and composition-proxy analyses;
- representation-model training and controls for the donor-robust HMBA
  expression encoder;
- focused unit tests for the analysis utilities.

Raw HMBA expression matrices are not committed. The scripts expect the ABC atlas
cache layout used by `abc-atlas-access`, with the main H5AD at:

```text
data/abc_atlas_cache/releases/20260415/expression_matrices/HMBA-10xMultiome-BG-Aligned/20260331/HMBA-10xMultiome-BG-Aligned-log2.h5ad
```

and metadata at:

```text
data/abc_atlas_cache/releases/20260415/metadata/HMBA-10xMultiome-BG-Aligned/20260415/
```

## Setup

```bash
uv sync --dev
```

## Main Full-Expression Analyses

```bash
uv run python scripts/audit_abc_hmba_full_expression_validation.py
uv run python scripts/audit_abc_hmba_full_expression_seed_sensitivity.py
uv run python scripts/audit_abc_hmba_full_expression_controls.py
uv run python scripts/audit_abc_hmba_full_expression_review_additions.py
uv run python scripts/package_abc_hmba_full_expression_publication_candidate.py
```

## Representation Model

The selected representation model recipe is `big_v4`: donor x ROI balanced
batches, ROI-contrastive auxiliary loss, and weak within-ROI species
regularization.

```bash
uv run python scripts/train_hmba_expression_encoder.py \
  --run-label big_v4_donor_roi_contrastive_within_roi_species \
  --max-pairs 3 \
  --max-rows-per-selection 6000 \
  --min-cells-per-class 500 \
  --n-genes 2048 \
  --embedding-dim 256 \
  --hidden-dim 1024 \
  --batch-size 256 \
  --max-steps 800 \
  --learning-rate 8e-4 \
  --dropout 0.05 \
  --noise-std 0.05 \
  --balance-mode donor_roi \
  --roi-contrastive-weight 0.05 \
  --contrastive-temperature 0.2 \
  --species-regularization-weight 0.01 \
  --species-regularization-mode within_roi
```

Then run:

```bash
uv run python scripts/audit_hmba_expression_encoder_controls.py
uv run python scripts/package_hmba_expression_encoder_panel.py
uv run python scripts/package_hmba_expression_encoder_model_selection.py
```

## Key Compact Reports

- `docs/hmba_full_expression_publication_candidate.md`
- `docs/hmba_full_expression_review_additions.md`
- `docs/hmba_expression_encoder_big_v4_panel.md`
- `docs/hmba_expression_encoder_model_selection.md`

## Tests

```bash
uv run pytest -q
```

## Data and Model Artifacts

Large raw data, local ABC cache files, and PyTorch checkpoints are intentionally
not committed. The companion Zenodo record should contain:

- compact derived JSON/MD result bundle from `docs/`;
- selected model checkpoint `hmba_expression_encoder_big_v4_donor_roi_contrastive_within_roi_species.pt`;
- a manifest describing upstream HMBA raw data provenance and local paths.

