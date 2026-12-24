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

v2 rebuilds everything on **cross-validation folds grouped by person and photo**. The same CNN on both,
and the models that came after it:

| Model | Scored on | Macro-F1 |
|---|---|---:|
| Small CNN from scratch, v1 recipe | old split, same photos in training | 99% |
| Small CNN from scratch, v1 recipe | people it never saw | 48% (43 to 52) |
| Small CNN from scratch, new recipe | people it never saw | 49% (45 to 52) |
| DINOv2 features, simple classifier | people it never saw | 62% (58 to 66) |
| **DINOv2 small, fine-tuned (picked for the app)** | people it never saw | **70% (67 to 74)** |

Guessing gives about 14%. None of these is good enough to screen for cancer yet: the picked one misses
about a third of the cancer photos at one false alarm in ten. Details: [models](reports/models.md),
[baseline](reports/baseline.md), [data card](DATA_CARD.md) and [data audit](reports/data_audit.md).

## Tested on photos from elsewhere

The picked model learned from all of our photos and was then asked once about two collections from other
teams. The rules were fixed before any of these photos was opened.

- **Cancer (BMIOCD, Bangladesh):** a cancer photo gets a higher cancer score than another photo in 91% of the
  cases (range 83 to 97), against 89% on our own photos. The app needed at least 75% to go on. It was an easy
  test: the collection shows only 45 mouths, and most of those without cancer have no visible sore.
- **Harmless ulcers (OralTriD):** 49% of them set off the cancer alarm. This is the biggest weakness.
- **Lichen planus (OralTriD):** recognised in 78% of the photos.

Blurry, sideways and heavily compressed photos hurt, dark ones hardly. Details:
[test of the picked model](reports/evaluation.md).

## Roadmap

| Phase | Status |
|---|---|
| 0. Foundations and repo cleanup | ✅ done |
| 1. Data audit and leakage-free splits | ✅ done |
| 2. Honest baseline (PyTorch) | ✅ done |
| 3. Model development (pretrained networks, one picked for the app) | ✅ done |
| 4. Evaluation and calibration | ✅ done |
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
configs/            data.yaml, app.yaml, outside.yaml, train/*.yaml, accelerate/kaggle_2xt4.yaml
src/oralcls/        the Python package (data/, models/, train, compare, app_model, evaluation, ...)
app/                FastAPI + Gradio app (Phase 8)
tests/              pytest suite (runs in CI without torch)
notebooks/          Kaggle launcher notebooks only; all logic lives in src/
scripts/            one-off scripts (Phase 0 migration, ...)
splits/             folds, pair review and label decisions, small and committed
reports/            data audit, baseline, models, evaluation, predictions of every model and figures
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

**Baseline, step by step:**
```bash
pip install -e ".[train]"
python -m oralcls.probe --data-root local_assets/Teeth_Dataset   # DINOv2 features, 2 minutes on a CPU
python -m oralcls.train --data-root local_assets/Teeth_Dataset   # small CNNs, about 3 hours on 2× T4
python -m oralcls.report                                         # tables from reports/predictions/
```

**Stronger models (Phase 3), the same way:**
```bash
# DINOv2 base, 10 minutes on a CPU
python -m oralcls.probe --config configs/train/models.yaml --data-root local_assets/Teeth_Dataset
# three fine-tuned networks, 40 minutes on 2× T4
python -m oralcls.train --config configs/train/models.yaml --data-root local_assets/Teeth_Dataset
# compares them and picks one
python -m oralcls.compare
```

**Test of the picked model (Phase 4):**
```bash
# how far its confidence can be trusted, and the limit of the cancer alarm
python -m oralcls.confidence
# the model for the app, trained on all photos, 2 minutes on a T4
python -m oralcls.app_model --data-root local_assets/Teeth_Dataset
# 25 models that are also asked about blurry, dark, tilted ... photos, 20 minutes on 2× T4
python -m oralcls.train --config configs/train/evaluation.yaml --data-root local_assets/Teeth_Dataset
# photos from two other sources, 5 minutes each on a CPU, see configs/outside.yaml for the downloads
python -m oralcls.outside oraltrid --zip OralTriD.zip --model outputs/evaluation/app --data-root local_assets/Teeth_Dataset
python -m oralcls.outside bmiocd --zip "Dataset 1.zip" --model outputs/evaluation/app --data-root local_assets/Teeth_Dataset
# all tables
python -m oralcls.evaluation
```
Any setting of the config can be changed on the command line, for example `train.images=1000`. Add
`--trial` to `oralcls.train` for a quick check and a time estimate.

**Kaggle (2× T4):** import `notebooks/kaggle_launcher.ipynb` (training) or
`notebooks/kaggle_evaluation.ipynb` (test of the picked model) and follow the steps at the top. Both
clone this repo and run a short trial first.

## Data

The data is **not stored in git**. It lives as a Kaggle dataset (`teeth-dataset`) and locally in
`local_assets/` (git-ignored). Source: the MOD dataset (Rashid et al., 2024). Read the
[data card](DATA_CARD.md) before using it: the photo rights are unclear, so no dataset photo is shown
in this repo. The data card also credits the two outside collections that the model is tested on.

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
