# splits/

The folds every experiment uses, and the decisions behind them. All files are small and committed.
`python -m oralcls.data.splits` rebuilds `splits.csv` from the other files and the file index.

| File | One row per | Contents |
|---|---|---|
| `splits.csv` | image file | `label`, `photo_id`, `group_id`, `use_for_scoring`, `drop_reason` and the fold in each repeat (`fold_r0` to `fold_r4`, -1 if dropped) |
| `pair_review.csv` | pair of IDs that could match | both match scores, the decision (`same_photo`, `same_shoot`, `different`) and its status (`open`: probably the same person but not certain, kept together to be safe) |
| `label_overrides.csv` | relabelled or dropped ID | the new label and the reason |
| `photo_tags.csv` | photo with a tag | body location (MC and OC), visible marks, doubtful labels |
| `oraltrid.csv` | photo of OralTriD | `kind`, `group_id`, `visit_known` and the fold in each repeat |
| `safety.csv` | photo for the checks of the app | `collection`, `kind`, `person` (or the kind of thing), `use` and the `file` in the collection |

- `photo_id`: files that show the same photo. `group_id`: photos of the same person from the same shoot.
- Train on the folds that are not `k` and score fold `k`, using only rows with `use_for_scoring`.
  For nested cross-validation, tune on the other folds of the same repeat.
- A group never crosses a fold. `tests/test_splits.py` checks this from the pair review as well.
- `oraltrid.csv` holds the photos of another collection that Phase 5 also learns from. Its groups are visits:
  photos stay together if they match, if they were taken on the same day, or if the numbers in their original
  names are close. For 46 of the 808 photos only the matching could tell (`visit_known` is False).
  `python -m oralcls.data.visits` rebuilds the file from the photos.
- `safety.csv` holds the photos of four other collections for the checks in front of an answer. `use` is `learn`,
  `try` (to see how a check does, nothing learns from it) or `test`. The names of the people are the numbers that the
  collections gave them. `python -m oralcls.safety_photos` gets the photos, and with `--plan` it makes the list again.
