# 🦷 Oral Disease Classifier (v2, in progress)

An end-to-end product that screens **intraoral photos** for 7 oral conditions, with leakage-free
training, checked confidence, heatmaps of what the model used, and an honest "I'm not sure". The app runs
on your own computer, a public one on Hugging Face Spaces is the next step. The [model card](MODEL_CARD.md) sums up what it can and can't do.

> ⚠️ **Not a medical device.** This project is for screening, education and research only. It does
> not diagnose. Anyone with a mouth sore or patch that does not heal within a few weeks should see
> a dentist or doctor.

## The app

![Three steps in the app: add a photo, tap on the sore, read the answer](reports/figures/app.png)

```bash
pip install -e ".[app]"
python -m oralcls.app            # then open http://127.0.0.1:7860
python -m oralcls.app --wifi     # also for a phone in the same Wi-Fi
```

In English and Arabic. Photos are deleted after 15 minutes at the latest and never sent on. Six rules that were fixed before it was
built all hold, for example that the page gives the same answers as the tested code ([Phase 8](reports/app.md)). It needs the
trained model, which is [not public](MODEL_CARD.md#rights). The commands that make it are [below](#quick-start). The photos in the picture are by
[Abdullah Alamri, Metju12, Syed Wali Peeran and Klaus D. Peter](app/README.md).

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
| DINOv2 small, fine-tuned (picked in Phase 3) | people it never saw | 70% (67 to 74) |
| **The same, also with harmless ulcers from elsewhere (in the app)** | people it never saw | **69% (66 to 73)** |

Guessing gives about 14%. None of these is good enough to screen for cancer yet: the last two miss
about a third of the cancer photos at one false alarm in ten. Details: [models](reports/models.md),
[baseline](reports/baseline.md), [data card](DATA_CARD.md) and [data audit](reports/data_audit.md).

## Tested on photos from elsewhere

The first test ([Phase 4](reports/evaluation.md)) showed that harmless ulcers from another collection, OralTriD, set
off the cancer alarm half of the time. So a new model also learned from these ulcers. Four rules that were fixed
before the training decided that it replaces the first one ([Phase 5](reports/ulcers.md)):

| Photos | What | First model | New model |
|---|---|---:|---:|
| Harmless ulcers from China (Autooral) | False cancer alarms | 20% (13 to 26) | **8% (4 to 11)** |
| Cancer from China, 9 people (Autooral) | Caught by the alarm | 7 of 9 | 7 of 9 |
| Cancer from Bangladesh, 22 mouths (BMIOCD) | Caught by the alarm | 15 of 22 | **10 of 22** |
| Our own, people it never saw | Cancer caught at 10% false alarms | 66% (57 to 76) | 64% (56 to 74) |

- **Neither model had learned from the photos from China and Bangladesh.** Each model answered them once.
- **The price is more missed cancer in the photos from Bangladesh.** These mouths are mostly called lichen planus
  now, a disease that a dentist has to see too. So the app sends people to a dentist for that answer as well.
- **Blurry, sideways and heavily compressed photos hurt,** dark ones hardly (tested with the first model).

## What the model looks at

The app shows a heatmap with its answers. [Phase 6](reports/heatmaps.md) tested whether it can be trusted, and
whether the model looks at the sore at all. Parts of the photos were left out, to see what happens to the answer:

![How sure the model is without the hottest fifth of a photo, for three heatmaps](reports/figures/heatmaps.png)

- **The heatmap shows what the answer depends on.** Without its hottest fifth the model is 34% sure instead of 60%.
  Without the hottest fifth of somebody else's heatmap, it is still 57% sure. The app uses Grad-CAM.
- **The sore counts.** Without it a third of the answer moves to other diseases. Without the same place in a photo that
  has no sore there, 3% does.
- **The heatmap is no arrow to the sore.** Its hottest piece is on the sore in 15% of the photos, by chance it would be
  11%. The app says so.
- **Without a sore, the model mostly says "lichen planus".** So the next phase tried to notice such photos.

## When it should name no disease

[Phase 7](reports/safety.md) built four checks that come before the name of a disease. Five rules that were fixed before the
test decided which of them the app uses:

| Check | What the test showed | In the app |
|---|---|---|
| Is the photo sharp? | Sends back all very blurry photos, and hardly any others | ✅ |
| Is the model sure? | 80% of the answers that are left are right on our own photos | ✅ |
| Does it show a mouth? | Refuses 98 to 100% of all other photos, but also people with cancer: about 4 of 39 | ❌ |
| Is there a sore to see? | Notices 55% of the healthy people, but misses 18% of the ulcers from China | ❌ |

![What people get for six kinds of photos: before, now, and with all four checks](reports/figures/safety.png)

So the app still can't tell that a mouth is healthy, and its cancer alarm goes off for 22% of the healthy people from India.
It asks people to tap on their sore first.

## Roadmap

| Phase | Status |
|---|---|
| 0. Foundations and repo cleanup | ✅ done |
| 1. Data audit and leakage-free splits | ✅ done |
| 2. Honest baseline (PyTorch) | ✅ done |
| 3. Model development (pretrained networks, one picked for the app) | ✅ done |
| 4. Evaluation and calibration | ✅ done |
| 5. Fewer false cancer alarms | ✅ done |
| 6. Heatmaps: what the model used in a photo | ✅ done |
| 7. Safety layer: when the app names no disease | ✅ done |
| 8. The app | ✅ done |
| 9. Publishing and documentation | ⬜ |

Left out for now: a faster model format, Docker, automatic publishing and monitoring.

## Repository layout

```
configs/            data.yaml, app.yaml, outside.yaml, heatmap.yaml, safety.yaml, train/*.yaml, accelerate/kaggle_2xt4.yaml
src/oralcls/        the Python package (data/, models/, train, compare, app_model, evaluation, decision, heatmap, safety, ...)
app/                example photos of the app with their credits, its code is in src/oralcls/app.py
tests/              pytest suite (runs in CI without torch)
notebooks/          Kaggle launcher notebooks only; all logic lives in src/
scripts/            one-off scripts (Phase 0 migration, ...)
splits/             folds, pair review and label decisions, small and committed
reports/            data audit, baseline, models, evaluation, ulcers, heatmaps, safety, app, predictions of every model and figures
docker/             empty for now, Docker is left out of the plan at the moment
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
python -m oralcls.confidence --model earlier
# the first model for the app, trained on all photos, 2 minutes on a T4
python -m oralcls.app_model --config configs/train/evaluation.yaml --data-root local_assets/Teeth_Dataset
# 25 models that are also asked about blurry, dark, tilted ... photos, 20 minutes on 2× T4
python -m oralcls.train --config configs/train/evaluation.yaml --data-root local_assets/Teeth_Dataset
# photos from two other sources, 5 minutes each on a CPU, see configs/outside.yaml for the downloads
python -m oralcls.outside oraltrid --zip OralTriD.zip --model outputs/evaluation/app --data-root local_assets/Teeth_Dataset
python -m oralcls.outside bmiocd --zip "Dataset 1.zip" --model outputs/evaluation/app --data-root local_assets/Teeth_Dataset
# all tables
python -m oralcls.evaluation
```

**Fewer false cancer alarms (Phase 5):**
```bash
# small copies of the photos of OralTriD, see configs/outside.yaml for the download
python -m oralcls.data.extra --zip OralTriD.zip extra.folder=local_assets/oraltrid
# the same recipe, also with harmless ulcers and lichen planus from there, 16 minutes on 2× T4
python -m oralcls.train --config configs/train/ulcers.yaml --data-root local_assets/Teeth_Dataset extra.folder=local_assets/oraltrid
# the model that the app uses now
python -m oralcls.app_model --data-root local_assets/Teeth_Dataset extra.folder=local_assets/oraltrid
# asked about photos from other places, without those that it learned from. The same with autooral
python -m oralcls.outside bmiocd --zip "Dataset 1.zip" --model outputs/ulcers/app --data-root local_assets/Teeth_Dataset --learned local_assets/oraltrid/training --out reports/predictions/ulcers/outside
# whether it replaces the first one, by four rules that were fixed before the training
python -m oralcls.decision
# its confidence and the limit of its cancer alarm
python -m oralcls.confidence
```

**Heatmaps (Phase 6), all on a CPU:**
```bash
# what the app's model used in a photo: writes the photo and its heatmap to outputs/heatmaps/
python -m oralcls.heatmap my_photo.jpg
# where the sores are in the photos of OralTriD, 15 MB read off the web in small parts
python -m oralcls.outlines
# what the models say without parts of a photo. Seven tests, an hour and a half together. fifths is the first,
# the others are shuffled, places, points, autooral, oraltrid and bmiocd
python -m oralcls.heatmap_answers fifths --bmiocd "Dataset 1.zip"
# the three rules that were fixed before the tests, and all tables
python -m oralcls.heatmap_rules
```

**Checks in front of an answer (Phase 7), all on a CPU:**
```bash
# what the app says about a photo, with advice and a heatmap
python -m oralcls.safety my_photo.jpg
# photos of healthy and sick mouths, things, animals and skin: 600 MB off the web, 240 MB stay
python -m oralcls.safety_photos
# learns the checks and sets their limits, 6 minutes
python -m oralcls.safety_training --data-root local_assets/Teeth_Dataset
# asks about the photos of the test, up to 9 minutes each. The others are autooral, bmiocd, caltech and isic
python -m oralcls.safety_answers smart_om --data-root local_assets/Teeth_Dataset
# the five rules that were fixed before the test, and all tables
python -m oralcls.safety_rules
```

**The app (Phase 8):**
```bash
python -m oralcls.app
# checks the rules for the app with 100 photos, 5 minutes. With --wait also that photos are deleted
python scripts/check_app.py --data-root local_assets/Teeth_Dataset
```
Any setting of the config can be changed on the command line, for example `train.images=1000`. Add
`--trial` to `oralcls.train` for a quick check and a time estimate.

**Kaggle (2× T4):** import `notebooks/kaggle_launcher.ipynb` (training),
`notebooks/kaggle_evaluation.ipynb` (test of the picked model) or `notebooks/kaggle_ulcers.ipynb` (fewer
false alarms) and follow the steps at the top. They clone this repo and run a short trial first.

## Data

The data is **not stored in git**. It lives as a Kaggle dataset (`teeth-dataset`) and locally in
`local_assets/` (git-ignored). Source: the MOD dataset (Rashid et al., 2024). Read the
[data card](DATA_CARD.md) before using it: the photo rights are unclear, so no dataset photo is shown
in this repo. The data card also credits the outside collections.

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
