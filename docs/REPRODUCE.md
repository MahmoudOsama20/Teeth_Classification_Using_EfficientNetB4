# All commands, in the order of the work

Every number in the [reports](../reports/README.md) can be made again. The tables come from the answers in
`reports/predictions/`, so the commands that only read them work right away. Those that train or ask a model need the photos.

- **Our own photos** are not in this repository, because their rights are unclear ([data card](../DATA_CARD.md)). Here they
  are in `local_assets/Teeth_Dataset`.
- **The collections from elsewhere** are public. `configs/outside.yaml` says where they are.
- **Any setting** of a config can be changed on the command line, for example `train.images=1000`. `--trial` makes
  `oralcls.train` stop after a quick check and say how long the whole run would take.

## Install

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -e ".[dev,data]"                        # enough for the tests, the audit and the figures
pip install -e ".[train]"                           # also for training
pip install -e ".[app]"                             # also for the app
pytest && ruff check .
```

## On Kaggle

Training takes a graphics card. Import one of these notebooks on Kaggle, choose "GPU T4 x2" and follow the steps at its top.
They get this repository and run a short trial first.

- `notebooks/kaggle_launcher.ipynb`: the baseline and the models of Phase 3
- `notebooks/kaggle_evaluation.ipynb`: the first model for the app and its test
- `notebooks/kaggle_ulcers.ipynb`: the model that the app uses now

## Data audit and folds (Phase 1)

```bash
# what is in every file
python -m oralcls.data.index --data-root local_assets/Teeth_Dataset
# which files show the same photo
python -m oralcls.data.dedup --data-root local_assets/Teeth_Dataset
# the folds in splits/splits.csv
python -m oralcls.data.splits
# the shortcuts that a model could take
python -m oralcls.data.audit --data-root local_assets/Teeth_Dataset
# the class chart, and photos before and after the changes of the training
python -m oralcls.data.figures --data-root local_assets/Teeth_Dataset
```

## Baseline (Phase 2)

```bash
# DINOv2 features, 2 minutes on a CPU
python -m oralcls.probe --data-root local_assets/Teeth_Dataset
# small CNNs, about 3 hours on two T4 cards
python -m oralcls.train --data-root local_assets/Teeth_Dataset
# the tables
python -m oralcls.report
```

## Stronger models (Phase 3)

```bash
# DINOv2 base, 10 minutes on a CPU
python -m oralcls.probe --config configs/train/models.yaml --data-root local_assets/Teeth_Dataset
# three fine-tuned networks, 40 minutes on two T4 cards
python -m oralcls.train --config configs/train/models.yaml --data-root local_assets/Teeth_Dataset
# compares them and picks one
python -m oralcls.compare
```

## Test of the picked model (Phase 4)

```bash
# how far its confidence can be trusted, and the limit of the cancer alarm
python -m oralcls.confidence --model earlier
# the first model for the app, trained on all photos, 2 minutes on a T4 card
python -m oralcls.app_model --config configs/train/evaluation.yaml --data-root local_assets/Teeth_Dataset
# 25 models that are also asked about blurry, dark, tilted ... photos, 20 minutes on two T4 cards
python -m oralcls.train --config configs/train/evaluation.yaml --data-root local_assets/Teeth_Dataset
# photos from two other collections, 5 minutes each on a CPU
python -m oralcls.outside oraltrid --zip OralTriD.zip --model outputs/evaluation/app --data-root local_assets/Teeth_Dataset
python -m oralcls.outside bmiocd --zip "Dataset 1.zip" --model outputs/evaluation/app --data-root local_assets/Teeth_Dataset
# the tables
python -m oralcls.evaluation
```

## Fewer false cancer alarms (Phase 5)

```bash
# small copies of the photos of OralTriD
python -m oralcls.data.extra --zip OralTriD.zip extra.folder=local_assets/oraltrid
# the same recipe, also with harmless ulcers and lichen planus from there, 16 minutes on two T4 cards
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

## Heatmaps (Phase 6)

All on a CPU.

```bash
# what the app's model used in a photo: writes the photo and its heatmap to outputs/heatmaps/
python -m oralcls.heatmap my_photo.jpg
# where the sores are in the photos of OralTriD, 15 MB read off the web in small parts
python -m oralcls.outlines
# what the models say without parts of a photo. Seven tests, an hour and a half together. fifths is the first,
# the others are shuffled, places, points, autooral, oraltrid and bmiocd
python -m oralcls.heatmap_answers fifths --bmiocd "Dataset 1.zip"
# the three rules that were fixed before the tests, and the tables
python -m oralcls.heatmap_rules
```

## Checks in front of an answer (Phase 7)

All on a CPU.

```bash
# what the app says about a photo, with advice and a heatmap
python -m oralcls.safety my_photo.jpg
# photos of healthy and sick mouths, things, animals and skin: 600 MB off the web, 240 MB stay
python -m oralcls.safety_photos
# learns the checks and sets their limits, 6 minutes
python -m oralcls.safety_training --data-root local_assets/Teeth_Dataset
# asks about the photos of the test, up to 9 minutes each. The others are autooral, bmiocd, caltech and isic
python -m oralcls.safety_answers smart_om --data-root local_assets/Teeth_Dataset
# the five rules that were fixed before the test, and the tables
python -m oralcls.safety_rules
```

## The app (Phase 8)

It needs the model in `outputs/ulcers/app/` (Phase 5) and the checks in `outputs/safety/checks.npz` (Phase 7).

```bash
python -m oralcls.app            # then open http://127.0.0.1:7860
python -m oralcls.app --wifi     # also for a phone in the same Wi-Fi
# checks its rules with 100 photos, 5 minutes. With --wait also that photos are deleted
python scripts/check_app.py --data-root local_assets/Teeth_Dataset
```

## The page on the internet (Phase 9)

It takes an account at Hugging Face that is older than 30 days, with an e-mail address that was confirmed.

```bash
hf auth login                              # once, it opens the browser
python scripts/publish_space.py            # only you can open the page
python scripts/check_space.py              # compares it with the app on this computer, 20 minutes, 15 of them waiting
python scripts/publish_space.py --public   # now everybody can open it
```
