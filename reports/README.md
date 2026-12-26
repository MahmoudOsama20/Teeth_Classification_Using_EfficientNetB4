# reports/

- `data_audit.md` (Phase 1): what the data contains, how photos were grouped, and the shortcuts found.
- `baseline.md` (Phase 2): the first honest scores, and how much of the old score was the leak.
- `models.md` (Phase 3): the stronger models, and which one was picked for the app.
- `evaluation.md` (Phase 4): the test of the picked model on photos from elsewhere and on bad photos, how far
  its confidence can be trusted, and whether the app goes on.
- `ulcers.md` (Phase 5): whether a model that also learned from harmless ulcers replaces the picked one, by four
  rules that were fixed before the training.
- `heatmaps.md` (Phase 6): which parts of a photo the model uses, whether a heatmap shows them truthfully, and
  whether the sore counts. Three rules that were fixed before the tests decide what the app uses.
- `safety.md` (Phase 7): the checks in front of an answer, such as "I can't see a sore in this photo". Five rules
  that were fixed before the test decide which of them the app uses. Two of the four failed.
- `app.md` (Phase 8): whether the page does what the tested code does, by six rules that were fixed before it was built.
- `online.md` (Phase 9): whether the page on the internet does it too, and what happens to the photos there. Six rules
  that were fixed before it was there.
- `predictions/`: what every model said about every photo, as class probabilities. The tables come
  from these files: `python -m oralcls.report` for the baseline, `python -m oralcls.compare` for the
  models of Phase 3. `predictions/changed/` holds the answers for photos that were made worse, with those of the
  same models for the photos as they are in `unchanged.csv`. `predictions/outside/` holds the answers for photos
  from other collections. Both are for `python -m oralcls.evaluation`. `predictions/ulcers/` holds the answers of
  the model of Phase 5 in the same layout, for `python -m oralcls.decision`. `predictions/heatmaps/` holds what the
  models said about photos without some of their parts, for `python -m oralcls.heatmap_rules`.
  `predictions/safety/` holds the scores of the checks, for `python -m oralcls.safety_rules`: `learned.csv` those of
  the photos that they could learn from, the other files those of the test.
- `figures/`: charts, and pictures with the [four free example photos](../app/README.md). Figures that show photos of the
  dataset stay local, in `local_assets/`.

Other CSV files here are git-ignored.
