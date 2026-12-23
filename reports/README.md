# reports/

- `data_audit.md` (Phase 1): what the data contains, how photos were grouped, and the shortcuts found.
- `baseline.md` (Phase 2): the first honest scores, and how much of the old score was the leak.
- `models.md` (Phase 3): the stronger models, and which one was picked for the app.
- `predictions/`: what every model said about every photo, as class probabilities. The tables come
  from these files: `python -m oralcls.report` for the baseline, `python -m oralcls.compare` for the
  models of Phase 3. `predictions/changed/` holds the answers for photos that were made worse, and
  `predictions/outside/` those for photos from other collections: `python -m oralcls.evaluation`.
- `figures/`: charts without dataset photos. Figures that show photos stay local, in `local_assets/`.
- Later: evaluation (Phase 4) and explainability (Phase 5).

Other CSV files here are git-ignored.
