# Changelog

## [Unreleased] - v2

### Phase 3: Stronger models (2026-12-23)
- `reports/models.md`: DINOv2 small, fine-tuned, is picked for the app. It scores 70% on new people, against
  62% before, and catches 66% of the cancer photos at 10% false alarms, against 52%.
- `configs/train/models.yaml`: DINOv2 small, ConvNeXt-Tiny and EfficientNet-B0 are trained further on
  the mouth photos, and DINOv2 base is scored with a simple classifier.
- `oralcls.models.pretrained`: pretrained networks with a new last layer. The first layers learn more
  slowly than the last ones.
- `oralcls.compare`: compares every model with the current one on the same photos and picks one, by a
  rule that was fixed before the training.
- Every run can set its own network and training options.
- The Kaggle notebook says so if a result is missing from the zip file.

### Phase 2: Honest baseline (2026-12-23)
- `reports/baseline.md`: the same CNN scores 99% on the old split and 48% on new people. DINOv2
  features with a simple classifier reach 62%.
- `oralcls.train`: a small CNN from scratch with the layout of the v1 CNN, trained on the leaky v1
  split, on the new folds with the v1 recipe, and on the new folds with real photos only.
  Each GPU trains its own model, and a short trial runs first.
- `oralcls.probe`: DINOv2 features with a simple classifier, on a CPU.
- `oralcls.metrics` and `oralcls.report`: scores with a 95% range from resampling people, and checks
  that saved predictions belong to the current folds.
- Training refuses to start if a person is on both sides, or if a photo is not the expected file.
- Removed the unused `wandb` and `tqdm` dependencies.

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
