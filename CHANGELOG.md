# Changelog

## [2.0.0] - 2026-12-26

### Phase 9: On the internet
- `scripts/publish_space.py`: puts the app at Hugging Face. The model is in a private folder there that only the page can
  open, and the processor does all the work, so nobody waits for a graphics card.
- `scripts/check_space.py` and `reports/online.md`: six rules that were fixed before the page was there.
- `python -m oralcls.app --online`: says that photos go to a computer at Hugging Face, and that this is a research demo.
- A new first page for people who don't know the project. All commands are in `docs/REPRODUCE.md` now.
- `reports/figures/augmentation.jpg`: what the training does to the four free example photos.
- The project is called `mouth-photo-check`. Its history has no photos of the dataset any more, and no video, PDF or zip.
- The old notebooks don't show photos of the dataset any more. Their charts and code are unchanged.
- The MIT licence as a file. Gone: the script of Phase 0, which was used once, and the empty folder for Docker.

### Phase 8: The app (2026-12-26)
- `python -m oralcls.app`: a page where people add a photo, tap on the sore and get an answer, in English and Arabic, on a
  computer and on a phone.
- `reports/app.md`: the six rules that were fixed before the app was built all hold. The page gives the same answers as the
  tested code, a warning is always at the top, and photos are deleted after 15 minutes at the latest.
- The check for a mouth, which failed in Phase 7, is back as a remark below the answer. It never changes it.
- Four example photos with free licences from Wikimedia Commons. None is among the photos that the model learned from.
- `scripts/check_app.py`: checks the rules the way a browser talks to the app.
- A pretrained network that is on the disk is loaded without asking Hugging Face whether there is a newer one.

### Phase 7: Checks in front of an answer (2026-12-25)
- `reports/safety.md`: four checks were built, and two passed the five rules that were fixed before the test. The app
  asks "is the photo sharp?" and "is the model sure?". The check for a mouth would have kept about 4 of 39 people with
  cancer from a dentist, and the check for a sore misses 18% of the ulcers from China. Both stay out.
- The cancer alarm goes off for 22% of the healthy people from India. The app has to ask people to point at their sore
  first.
- `MODEL_CARD.md`: what the model is for, how good it is and what it can't do.
- `python -m oralcls.safety my_photo.jpg`: the full answer of the app for a photo, with advice and a heatmap.
- `oralcls.safety_photos` and `splits/safety.csv`: 2,325 photos of healthy mouths, sick mouths, things, animals and skin
  from four public collections, read off the web in small parts.
- `oralcls.safety_training` and `oralcls.transplant`: the check for a sore learns from healthy mouths that got the sore
  of another photo, so that it can't just tell two collections apart.
- `oralcls.safety_answers` and `oralcls.safety_rules`: ask about the photos of the test, and apply the rules.

### Phase 6: Heatmaps (2026-12-25)
- `reports/heatmaps.md`: the app shows a Grad-CAM heatmap, and the model of Phase 5 stays. Without the hottest
  fifth of its heatmap the model is 34% sure of its answer instead of 60%. The sore counts: without it a third of
  the answer moves to other diseases. But the heatmap doesn't point at the sore, and a photo without its sore is
  mostly called lichen planus.
- `oralcls.heatmap`: draws what the model used in any photo. The rest of the photo gets gray and dark, so that no
  colour covers the sore.
- `oralcls.heatmap_answers`: asks the models about photos without some of their parts. The parts are really left out,
  not painted over.
- `oralcls.heatmap_rules`: three rules, fixed before the tests, decide which heatmap and which model the app uses.
- `oralcls.outlines`: reads where the sores are. For OralTriD it takes 15 MB off the web in small parts instead of
  the whole 2.9 GB.
- `scripts/cheek_retractor.py`: a side look at a yellow plastic tool that is one of the clues for "lichen planus".
- The roadmap is shorter: four phases were left instead of eight. A faster model format, Docker, automatic publishing
  and monitoring are left out for now.

### Phase 5: Fewer false cancer alarms (2026-12-24)
- `reports/ulcers.md`: all four rules hold, so the app uses a new model. In photos from China that no model learned
  from, 8% of the harmless ulcers set off the cancer alarm instead of 20%. The price: in the photos from
  Bangladesh the alarm catches 10 of 22 mouths with cancer instead of 15. These are called lichen planus now, so
  the app has to send people with that answer to a dentist too.
- `configs/app.yaml`: the new model and its alarm limit (0.3761). The numbers of the one before it are kept as
  `earlier`, and `python -m oralcls.confidence --model earlier` checks them.
- `configs/train/ulcers.yaml`: the picked recipe also learns from 227 harmless ulcers and 293 lichen planus
  photos of OralTriD. The ulcers only teach "this is not cancer", because not all of them are canker sores.
- `splits/oraltrid.csv`: folds for these photos. Photos that match, or that seem to be from the same visit,
  stay together.
- `oralcls.data.extra`: saves the new photos like our own, with the same compression. Otherwise a model could
  learn that a photo without its traces is never cancer.
- `oralcls.decision`: four rules, fixed before the training, decide whether the new model replaces the current
  one. Two of them use photos from places that no model learned from.
- `oralcls.outside`: reads collections that keep their labels in Excel tables, for the test on Autooral.
- `notebooks/kaggle_ulcers.ipynb`: does the GPU part in one run and stops after an hour and a half.

### Phase 4: Test of the picked model (2026-12-24)
- `reports/evaluation.md`: on photos from another country, a cancer photo gets a higher cancer score than
  another photo in 91% of the cases, so the app goes on. Benign ulcers are the biggest weakness: 49% of them
  set off the cancer alarm.
- `oralcls.app_model`: trains the model for the app, which is the picked recipe on all photos, and saves it
  with everything needed to repeat it.
- `oralcls.outside`: asks this model about photos from two other collections. Photos that are also in our
  own collection are found first and don't count. Copies inside a collection are found too: the 800 files of
  BMIOCD show 45 mouths.
- `oralcls.data.changes`: the held-out photos made blurry, dark, too bright, yellow, tilted or heavily
  compressed, each in a mild and a strong version.
- `oralcls.confidence`: checks how far the confidence can be trusted, and sets the limit of the cancer
  alarm on our own photos. A correction of the confidence didn't help, so there is none.
- `oralcls.evaluation`: the tables of the test, and the rule for the app, fixed before any outside photo
  was opened: with an AUC below 0.75 for cancer on BMIOCD, the app waits.
- `notebooks/kaggle_evaluation.ipynb`: does the GPU part in one run and stops after an hour and a half.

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
