# Changelog

## [Unreleased] - v2

### Phase 1: Data audit and leakage-free splits (2026-12-22)
- `oralcls.data`: file index, photo matching (SIFT and DINOv2), grouped folds, shortcut checks, figures
  and the training and evaluation transforms.
- 5 folds repeated 5 times, grouped by person and shoot, in `splits/splits.csv`. No separate test set.
- 383 reviewed photo pairs, 4 label decisions and photo tags, all committed in `splits/`.
- `DATA_CARD.md` and `reports/data_audit.md`.
- New `data` extra, used by CI, which now also runs on `phase-*` branches.

### Phase 0: Foundations (2026-12-15)
- New PyTorch package `oralcls` (`src/` layout, `pyproject.toml` with `train`/`app`/`dev` extras).
- Single source of truth for labels (`oralcls.constants`) with the **correct** MOD class meanings.
- YAML configs with `_base_` inheritance and `key=value` CLI overrides.
- `oralcls.env_check`: GPU and dataset sanity check for Kaggle sessions.
- `accelerate` config for Kaggle 2× T4 (DDP, fp16).
- Tooling: ruff, pytest, pre-commit (blocks files > 1 MB), GitHub Actions CI.
- v1 Keras/Streamlit code moved to `legacy/`; dataset, zip, mp4, PDFs and models no longer tracked.

## v1 (2026-02)
- Keras CNN from scratch and EfficientNetB4 (no pretrained weights), Streamlit app, Docker image.
- Reported 96.5% test accuracy, which was inflated by train/test leakage (see README).
