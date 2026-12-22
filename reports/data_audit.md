# Data audit (Phase 1)

What was checked before training anything, and what it means for the models. No dataset photos are
shown here, because their rights are unclear. Counts and class meanings are in the
[data card](../DATA_CARD.md).

## Main findings

1. **The original split leaks completely.** All 1,028 files in Testing and all 1,028 in Validation show
   a photo that is also in Training. The v1 accuracies (96.5% and 90.0%) say nothing about new photos.
2. **There are 434 distinct photos, not 5,143.** The rest are augmented copies and photos that were
   saved again, sometimes cropped, stretched or recoloured.
3. **Copying the most similar training photo already looks like a good model on the old split.**
   Comparing 16x16 thumbnails scores 69% on the original Testing folder, and 25% on the new folds.
4. **Mouth cancer and oral cancer differ mostly in where the lesion is.** The rule "tongue or floor of
   the mouth means oral cancer" is right for 109 of 115 photos (95%).

![Image files and distinct photos per class](figures/class_distribution.png)

## Files

- 522 originals named `<prefix>_<number>.jpg` and 4,621 augmented copies named
  `<prefix>_<number>_0_<n>.jpg`. Copies always match the original with the same number.
- 25 originals are exact duplicates: 13 are named ` - Copy` or `(1)`, and 12 have another number.
- `b_135`, `b_140`, `b_149` and `b_154` have copies but no original. The first, second and fourth show
  photos that exist under another number; `b_149` is used only in training.
- Two files (`g_1207`, `g_1208`) are stored in CMYK colour. They are read correctly.

## Finding photos that belong together

An ID is not a photo, and a photo is not a person, so every pair of the 513 IDs was compared in two
ways:

- **Local features (SIFT with a geometric check).** Finds the same photo after cropping, stretching,
  mirroring or recolouring. A 64-bit perceptual hash misses many of these.
- **DINOv2 patch matching.** Finds other photos of the same mouth, where few exact details line up.

Neither score separates matches from look-alikes without errors, so 369 candidate pairs were looked at
by eye, plus 14 pairs with low scores that stood out while going through all photos class by class.
Every decision is in [`splits/pair_review.csv`](../splits/pair_review.csv):

| Decision | Pairs | Meaning |
|---|---:|---|
| `same_photo` | 104 | same photo, possibly edited: one photo in the counts |
| `same_shoot` | 39 | same person and shoot, different photo: always in the same fold |
| `different` | 240 | look-alikes: may be in different folds |

19 of the `same_shoot` pairs are marked `open`: probably the same person, not certain. They are kept
together, because grouping two strangers costs little and separating one person leaks.

## Folds

5 folds, repeated 5 times with different seeds, grouped by person and shoot and balanced by class.
Every photo is scored once per repeat, by a model that never saw that person.

- In every repeat, class counts differ between folds by at most 2 photos. Oral cancer has 9 per fold.
- Repeats are independent: two photos that share a fold in one repeat share it in another 20% of the
  time, as expected by chance.
- There is no separate test set: it would hold about 9 oral cancer photos. Tuning happens inside the
  training folds (nested cross-validation), and a dataset from another source is still wanted for a
  final check.
- Augmented copies follow their original. By default only real photos are used, with augmentation
  during training.

## Shortcuts

Scores that need no real understanding of the lesion. Balanced accuracy over the new folds, unless
stated otherwise:

| Input | Score | Chance |
|---|---:|---:|
| 16x16 colour thumbnail, 7 classes | 27.0% | 14.3% |
| 16x16 brightness only, 7 classes | 24.3% | 14.3% |
| Same, with shuffled labels | 16.3% | 14.3% |
| 16x16 colour thumbnail, MC or OC | 52.9% | 50% |
| Body location, MC or OC | 93.6% | 50% |

- Colour and framing alone reach 27%. A model that is not clearly better has learned little.
- Thumbnails cannot separate mouth cancer from oral cancer, but the body location can. Results for
  the two classes should also be reported merged as "cancer", and with location in mind.

| Location | Mouth cancer | Oral cancer |
|---|---:|---:|
| Lip | 22 | 1 |
| Gum | 22 | 0 |
| Cheek | 15 | 0 |
| Palate or throat | 5 | 0 |
| Tongue | 2 | 39 |
| Floor of the mouth | 1 | 3 |
| Unclear | 3 | 2 |

Marks that a model could use instead of the lesion: a copyright caption (`mc_1201`), borders or
frames (`mc_1233`, `oc_1236`, `g_1210`, `p_1229`, `g_1226`), a date stamp (`oc_1236`), arrows
(`g_1245`), letters (`mc_1253`, `mc_1282`), a small logo (`p_1221`) and skin painted in around the
lips (`b_89`, `b_120`, `b_147`). They are rare and spread over the classes, so they are listed, not
removed. Location, marks and doubts per photo are in [`splits/photo_tags.csv`](../splits/photo_tags.csv).

## Labels that need a dentist

These photos look out of place in their class. This is not a clinical opinion, and no label was
changed.

| Photo | Label | What is visible |
|---|---|---|
| `a_126`, `a_148` | CaS | tongue without a clear sore |
| `g_1200` | Gum | sores on the skin around the mouth |
| `g_1202` | Gum | stained teeth in a mirror |
| `g_1217` | Gum | teeth and gums that look healthy |
| `mc_1230`, `mc_1241`, `mc_1243` | MC | gums, palate or throat without a visible growth |
| `mc_1258`, `mc_1272` | MC | small smooth bump in the cheek |
| `mc_1281` | MC | white patches on the gum |
| `oc_1230`, `oc_1238` | OC | no clear lesion visible |
| `ot_1204` | OT | brown patches on the gums, no white patches |
| `ot_1218` | OT | smooth red area on the tongue |
| `ot_1247`, `ot_1251`, `ot_1261` | OT | palate or tongue without visible white patches |
| `p_1269` | OLP | tongue without visible white lines |

## How to repeat it

```bash
pip install -e ".[dev,data]"
python -m oralcls.data.index   --data-root local_assets/Teeth_Dataset   # reports/index.csv
python -m oralcls.data.dedup   --data-root local_assets/Teeth_Dataset   # candidate pairs, needs torch and timm
python -m oralcls.data.splits                                          # splits/splits.csv
python -m oralcls.data.audit   --data-root local_assets/Teeth_Dataset   # the shortcut scores
python -m oralcls.data.figures --data-root local_assets/Teeth_Dataset   # charts; photo figures stay local
```

The tests check that no person, photo or identical file crosses a fold, that the committed folds can
be rebuilt from the same inputs, and, where the dataset is available, that the split file matches it.
