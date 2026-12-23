# Honest baseline (Phase 2)

The first scores of this project that say something about new people. The tables come from the
predictions in [`predictions/`](predictions/): `python -m oralcls.report`.

## Main findings

1. **About half of the old score was the leak.** The same small CNN with the same recipe scores 99% when
   the test photos are also in the training, and 48% on people it has never seen.
2. **DINOv2 is the model to beat, at 62%.** It is 13 points better than the best small CNN (range 9 to
   17, same photos), although only a simple classifier on top of it was trained.
3. **No model here is good enough to screen for cancer.** At one false alarm in ten, the best one catches
   52% of the cancer photos, so it misses about half.
4. **The new recipe is not better than the v1 recipe.** 49% and 48% are the same within the ranges.
   Live augmentation of the real photos does as well as the pre-made copies, with a third of the training.

## Scores

| Run | Macro-F1 | Balanced accuracy | Accuracy | Macro-F1, one cancer class | Cancer caught at 10% false alarms |
|---|---:|---:|---:|---:|---:|
| Small CNN, v1 recipe, old folders (leaks) | 99% (99 to 100) | 99% (99 to 100) | 99% (99 to 100) | 100% (99 to 100) | 100% (100 to 100) |
| Small CNN, v1 recipe, new folds | 48% (43 to 52) | 49% (44 to 53) | 49% (44 to 53) | 54% (49 to 59) | 43% (30 to 57) |
| Small CNN, new recipe, new folds | 49% (45 to 52) | 49% (46 to 53) | 49% (45 to 53) | 54% (50 to 57) | 48% (38 to 57) |
| DINOv2 with a simple classifier, new folds | 62% (58 to 66) | 62% (59 to 66) | 62% (58 to 66) | 68% (64 to 72) | 52% (41 to 64) |
| Small CNN, random labels | 15% (11 to 18) | 15% (11 to 18) | 15% (12 to 19) | 17% (13 to 20) | 9% (2 to 15) |
| DINOv2, random labels | 13% (11 to 15) | 14% (12 to 16) | 14% (12 to 16) | 12% (10 to 13) | 13% (9 to 17) |

The ranges are 95% ranges from drawing people again, 2,000 times. Macro-F1 is the mean over the seven
classes. Guessing gives about 14%, and 16x16 thumbnails reached 27% balanced accuracy in the
[data audit](data_audit.md). "One cancer class" counts mouth cancer and oral cancer as one.

## What was trained

- **Small CNN:** the four-block layout of the v1 CNN with the same 456,967 weights, from scratch in PyTorch.
- **v1 recipe:** the pre-made augmented copies, the live augmentation of v1 and as many images as v1 saw
  (617,400). The optimizer and learning rate are new, so this is not an exact repeat. That may be why
  it scores 99% on the old split, where v1 reported 90.0%.
- **New recipe:** real photos only, live augmentation, every class drawn equally often, 200,000 images.
- **DINOv2:** frozen ViT-S/14 features with logistic regression. Its one setting was chosen inside the
  training folds.
- **Random labels:** an alarm. If something leaked, these runs would score well above 14%. They don't.

The settings of each model were fixed before that model was scored on the new folds, and nothing was
stopped early or picked by its score. The new-recipe CNN and DINOv2 were scored on all 5 repeats of the 5 folds, the v1
recipe on one repeat, and the old split with 3 seeds. The 38 CNNs took 173 minutes on two T4 GPUs.

## Where DINOv2 goes wrong

Percent of the photos of each class (row) that got each answer (column).

| Real class | CaS | CoS | Gum | MC | OC | OLP | OT |
|---|---:|---:|---:|---:|---:|---:|---:|
| CaS | **72%** | 3% | 6% | 6% | 4% | 4% | 3% |
| CoS | 6% | **91%** | 0% | 2% | 0% | 0% | 0% |
| Gum | 5% | 3% | **62%** | 14% | 1% | 8% | 7% |
| MC | 5% | 7% | 17% | **43%** | 14% | 7% | 7% |
| OC | 1% | 0% | 5% | 16% | **47%** | 20% | 11% |
| OLP | 1% | 0% | 8% | 5% | 19% | **60%** | 7% |
| OT | 8% | 0% | 6% | 14% | 2% | 7% | **62%** |

- Cold sores are easy (91%). They are on the lips, so the place alone helps.
- Mouth cancer is the weakest class (43%). It is mostly taken for gingivostomatitis or oral cancer.
- 19% of oral lichen planus photos are called oral cancer, and 20% of oral cancer photos are called oral
  lichen planus.

## Limits

- 432 photos of 402 people and shoots. A difference of a few points means little.
- The two test sets differ: the old Testing folder holds 1,028 files, mostly augmented copies. On its 110
  real photos alone the CNN also scores 99%, so that doesn't explain the gap.
- The cancer threshold was read off the scored photos. It describes the models and is not a tested setting.
- Some labels look doubtful, and mouth and oral cancer differ mostly in location (see the data audit).
- All photos come from one collection. Photos from a phone may score lower.
