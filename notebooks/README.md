# notebooks/

Thin launchers only. All logic lives in `src/oralcls`, so notebooks just clone, install and call it.

- `kaggle_launcher.ipynb`: trains the models of Phase 3, or the baseline of Phase 2, on Kaggle T4 x2,
  after a short trial. The steps are at the top of the notebook.
- `kaggle_evaluation.ipynb`: trains the model for the app and tests it (Phase 4). It takes about 45
  minutes and stops by itself after an hour and a half.
- `kaggle_ulcers.ipynb`: trains the same recipe with harmless ulcers and lichen planus photos of another
  collection, and with it the model that the app uses now (Phase 5). The time is about the same, with the same
  limit.
