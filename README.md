# 🦷 Oral Disease Classifier (v2, in progress)

An end-to-end product that screens **intraoral photos** for 7 oral conditions, with leakage-free
training, calibrated confidence, Grad-CAM explanations, an "uncertain / not a mouth photo" safety
layer, and a public demo (Hugging Face Spaces + Docker Hub).

> ⚠️ **Not a medical device.** This project is for screening, education and research only. It does
> not diagnose. Anyone with a mouth sore or patch that does not heal within a few weeks should see
> a dentist or doctor.

## Classes

Label meanings follow the paper that introduced the Mouth and Oral Diseases (MOD) dataset
([Rashid et al., 2024](https://doi.org/10.1007/s11042-023-16776-x)).

| Code | Condition |
|------|-----------|
| `CaS` | Canker sores (aphthous ulcers) |
| `CoS` | Cold sores (herpes labialis) |
| `Gum` | Gingivostomatitis |
| `MC`  | Mouth cancer |
| `OC`  | Oral cancer |
| `OLP` | Oral lichen planus |
| `OT`  | Oral thrush (oral candidiasis) |

The v1 README listed these as calculus, caries, gingivitis and "other". That was wrong and is
fixed here.

## Why v2? The v1 test accuracy was inflated

The v1 Keras models reported **96.5%** test accuracy (EfficientNetB4) and **90.0%** (CNN). The
dataset, however, holds only 434 distinct photos, **augmented to 5,143 files before being split**.
Every one of the 1,028 test images shows a photo that is also in Training. On that split, simply
copying the label of the most similar 16x16 thumbnail scores 69%. On the new folds it scores 25%.

v2 rebuilds everything on **cross-validation folds grouped by person and photo**, and honest numbers
will be reported here. Details: [data card](DATA_CARD.md) and [data audit](reports/data_audit.md).

## Roadmap

| Phase | Status |
|---|---|
| 0. Foundations and repo cleanup | ✅ done |
| 1. Data audit and leakage-free splits | ✅ done |
| 2. Honest baseline (PyTorch) | ⏳ next |
| 3. Model development (pretrained sweep, CV, distillation) | ⬜ |
| 4. Evaluation and calibration | ⬜ |
| 5. Explainability (Grad-CAM) | ⬜ |
| 6. Safety layer (quality, input gate, OOD, selective prediction) | ⬜ |
| 7. Optimization and ONNX export | ⬜ |
| 8. FastAPI + Gradio app | ⬜ |
| 9. Docker, tests, CI/CD | ⬜ |
| 10. Deployment (HF Spaces + Docker Hub) | ⬜ |
| 11. Monitoring and improvement loop | ⬜ |
| 12. Documentation and launch | ⬜ |

## Repository layout

```
configs/            data.yaml, train/*.yaml, accelerate/kaggle_2xt4.yaml
src/oralcls/        the Python package (constants, config, env_check, data/, models/, utils/)
app/                FastAPI + Gradio app (Phase 8)
tests/              pytest suite (runs in CI without torch)
notebooks/          Kaggle launcher notebooks only; all logic lives in src/
scripts/            one-off scripts (Phase 0 migration, ...)
splits/             folds, pair review and label decisions, small and committed
reports/            data audit and figures (later: evaluation, explainability)
docker/             Dockerfile (Phase 9)
legacy/             v1 Keras notebooks, Streamlit app and Dockerfile, kept for comparison
```

## Quick start

**Local (CPU, dev tools):**
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -e ".[dev,data]"
pre-commit install
pytest && ruff check .
```

**Kaggle (2× T4):** open `notebooks/kaggle_launcher.ipynb`, attach the `teeth-dataset` dataset,
turn on *GPU T4 x2* and *Internet*, then Run All. It clones this repo, installs `.[train]` and runs:
```bash
python -m oralcls.env_check --data-root /kaggle/input/datasets/mahmoudosamahassan/teeth-dataset/Teeth_Dataset
```

**Config overrides** (any experiment):
```bash
accelerate launch --config_file configs/accelerate/kaggle_2xt4.yaml -m oralcls.train \
    --config configs/train/baseline.yaml train.epochs=5 model.pretrained=true
```
(`oralcls.train` arrives in Phase 2.)

## Data

The data is **not stored in git**. It lives as a Kaggle dataset (`teeth-dataset`) and locally in
`local_assets/` (git-ignored). Source: the MOD dataset (Rashid et al., 2024). Read the
[data card](DATA_CARD.md) before using it: the photo rights are unclear, so no dataset photo is shown
in this repo.

## Repo history cleanup (optional, do once)

v1 committed the dataset and model files, so the git history is large. To shrink it:
```bash
pip install git-filter-repo
git clone --mirror https://github.com/MahmoudOsama20/Teeth_Classification_Using_EfficientNetB4.git backup.git   # backup first
git clone https://github.com/MahmoudOsama20/Teeth_Classification_Using_EfficientNetB4.git clean && cd clean
git filter-repo --invert-paths --path Teeth_Dataset --path "Teeth DataSet.zip" --path upload.mp4 \
    --path-glob "*.keras" --path-glob "*.pdf"
git remote add origin https://github.com/MahmoudOsama20/Teeth_Classification_Using_EfficientNetB4.git
git push --force --all && git push --force --tags
```
⚠️ This rewrites history. Any other clone must be re-cloned afterwards.

## Legacy (v1)

The original Keras/Streamlit project is in `legacy/` (`legacy/README_v1.md`). Its Docker image
`mahmoudosama20/teeth-classifier:latest` uses the old labels and the leaked split.
