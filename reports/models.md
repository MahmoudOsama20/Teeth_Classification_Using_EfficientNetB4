# Stronger models (Phase 3)

Five models against the best one of the [baseline](baseline.md), on the same photos and folds. The
tables come from the predictions in [`predictions/`](predictions/): `python -m oralcls.compare`.

## Main findings

1. **The rule picks: DINOv2 small, fine-tuned.** It scores 70%, which is 8.6 points more than the current
   model (range 5.0 to 12.3, same photos). It is the same network, so it is just as fast.
2. **The score holds up without the luck of picking.** The best of several models looks a little better
   than it is. With a model picked for every fold without the photos of that fold, the score is
   **70% (66 to 74)**.
3. **It catches more cancer, but still not enough.** At one false alarm in ten it catches 66% of the cancer
   photos, against 52% before. It still misses about a third.
4. **The average of two models scores highest, 72%, but it isn't clearly better.** It is 1.6 points ahead of
   the winner (range -0.5 to 3.6) and has five times the weights.

## Scores

| Run | Macro-F1 | Balanced accuracy | Accuracy | Macro-F1, one cancer class | Cancer caught at 10% false alarms |
|---|---:|---:|---:|---:|---:|
| DINOv2 small, frozen (current) | 62% (58 to 66) | 62% (59 to 66) | 62% (58 to 66) | 68% (64 to 72) | 52% (41 to 64) |
| DINOv2 small, fine-tuned | 70% (67 to 74) | 71% (68 to 75) | 71% (67 to 74) | 74% (71 to 78) | 66% (57 to 76) |
| ConvNeXt-Tiny, fine-tuned | 69% (66 to 73) | 71% (67 to 74) | 69% (65 to 73) | 74% (70 to 78) | 63% (53 to 74) |
| EfficientNet-B0, fine-tuned | 65% (61 to 69) | 67% (63 to 70) | 66% (62 to 69) | 69% (65 to 72) | 56% (45 to 68) |
| DINOv2 base, frozen | 66% (62 to 70) | 66% (62 to 70) | 66% (62 to 70) | 70% (66 to 74) | 62% (51 to 72) |
| Average of DINOv2 small, fine-tuned, and DINOv2 base, frozen | 72% (68 to 76) | 73% (69 to 77) | 72% (68 to 76) | 76% (72 to 79) | 71% (62 to 81) |
| DINOv2 small, fine-tuned, random labels | 13% (9 to 16) | 13% (9 to 16) | 14% (11 to 17) | 15% (11 to 18) | 10% (4 to 18) |
| DINOv2 base, frozen, random labels | 12% (10 to 14) | 13% (11 to 15) | 13% (11 to 15) | 13% (11 to 15) | 8% (6 to 13) |

The ranges are 95% ranges from drawing people again, 2,000 times. Macro-F1 is the mean over the seven
classes, and guessing gives about 14%. "One cancer class" counts mouth cancer and oral cancer as one.

## How the model was picked

The rule was fixed before any of these models was scored:

1. The current model stays, unless another one beats it: on the same photos, the whole 95% range of the
   difference in macro-F1 has to be above zero.
2. If several do, the highest macro-F1 wins. If others are within 2 points of it, the smallest of them wins.

| Model | Million weights | Macro-F1 against the current model | Beats it |
|---|---:|---:|---|
| DINOv2 small, fine-tuned | 22 | +8.6 points (+5.0 to +12.3) | yes |
| ConvNeXt-Tiny, fine-tuned | 28 | +7.6 points (+4.4 to +11.1) | yes |
| EfficientNet-B0, fine-tuned | 4 | +3.3 points (-0.3 to +6.9) | no |
| DINOv2 base, frozen | 86 | +4.0 points (+1.1 to +6.8) | yes |
| Average of DINOv2 small, fine-tuned, and DINOv2 base, frozen | 107 | +10.2 points (+7.2 to +13.3) | yes |

The average is the highest. DINOv2 small is within 2 points of it and is the smallest model that is, so it
wins. Without the scored fold, the rule picks DINOv2 small for 19 of the 25 folds and the average for 6.

## What was trained

- **Fine-tuned models:** networks that were pretrained on 1 to 142 million other images. All their layers
  learn further on the real photos with live augmentation. Every model sees 9,600 images, about 23
  rounds, with every class drawn equally often. The first layers learn more slowly than the last ones.
- **DINOv2 base:** frozen ViT-B/14 features with logistic regression, as in the baseline. It learns from the
  photos as they are and their mirror images. Its one setting was chosen inside the training folds.
- **Average:** the mean of the probabilities of the two models.
- **Random labels:** an alarm. If something leaked, these runs would score well above 14%. They don't.

Every model has one recipe, fixed before it was scored: `configs/train/models.yaml`. Nothing was stopped
early or tuned on the scores. All models were scored on all 5 repeats of the 5 folds, except the fine-tuned
one with random labels (one repeat). The 80 trainings took 40 minutes on two T4 GPUs, and DINOv2
base took 10 minutes on a CPU.

The trained weights were not kept, because these models were only trained to be scored. The one for the
app will be trained on all photos with the same recipe.

## Where the picked model goes wrong

Percent of the photos of each class (row) that got each answer (column).

| Real class | CaS | CoS | Gum | MC | OC | OLP | OT |
|---|---:|---:|---:|---:|---:|---:|---:|
| CaS | **83%** | 2% | 4% | 1% | 5% | 1% | 4% |
| CoS | 1% | **94%** | 2% | 3% | 0% | 0% | 0% |
| Gum | 9% | 2% | **63%** | 12% | 4% | 3% | 6% |
| MC | 5% | 8% | 10% | **54%** | 8% | 12% | 5% |
| OC | 2% | 0% | 0% | 13% | **66%** | 10% | 9% |
| OLP | 1% | 0% | 3% | 6% | 12% | **68%** | 10% |
| OT | 2% | 1% | 4% | 6% | 5% | 10% | **72%** |

- Oral cancer gained the most, from 47% to 66%.
- Mouth cancer is still the weakest class, at 54% (43% before). Its photos are mostly mistaken for oral
  lichen planus and gingivostomatitis.
- Gingivostomatitis hardly changed (62% to 63%). It is mostly mistaken for mouth cancer.

## Limits

- 432 photos of 402 people and shoots. DINOv2 small and ConvNeXt-Tiny are 1.0 point apart (range -1.9 to
  4.1), so this doesn't show which of the two is better.
- The table compares recipes as much as networks. Each one could do better with other settings.
- These photos have now been used to compare models twice. The test on outside photos in Phase 4 will say
  more than another point here.
- The cancer threshold was read off the scored photos. It describes the models and is not a tested setting.
- Some labels look doubtful, and mouth and oral cancer differ mostly in location (see the
  [data audit](data_audit.md)).
- All photos come from one collection. Photos from a phone may score lower.
