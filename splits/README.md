# splits/

`splits.csv` (Phase 1): one row per image with `path, class, source_id, group_id, fold, is_test`.
Groups never cross folds or the test set. This file is small and committed, so every experiment uses the same split.
