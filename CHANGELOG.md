# Changelog

## [Unreleased] - v2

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
