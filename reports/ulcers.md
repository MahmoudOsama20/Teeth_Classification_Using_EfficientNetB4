# Fewer false cancer alarms (Phase 5)

The model that was picked in [Phase 3](models.md) raises the cancer alarm for half of the benign ulcers of another
collection ([Phase 4](evaluation.md)). Here the same recipe also learned from such ulcers. Four rules, fixed before
the training, decide whether the new model replaces it. The tables come from the answers in
[`predictions/`](predictions/): `python -m oralcls.decision`. The "current model" is the one of Phase 3, which the app
had until this test.

## Main findings

1. **All four rules hold, so the app now uses the new model.**
2. **Fewer harmless ulcers set off the cancer alarm, also in photos that no model learned from.** In Autooral, a
   collection from China that was opened only for this test, the alarm goes off for 8% of these photos instead of
   20%. It still catches 7 of the 9 people with cancer.
3. **On our own photos hardly anything changed:** 69% macro-F1 instead of 70%, and 64% of the cancer photos caught
   instead of 66%.
4. **In the photos from Bangladesh it misses more cancer.** The alarm catches 10 of 22 mouths with cancer instead of
   15. The rule for these photos only asked how well cancer is ranked, so it holds. A rule about the share of cancer
   caught in photos from elsewhere was missing.
5. **The result on OralTriD looks better than it is.** The alarm for its ulcers fell from 49% to 3%. But it also fell
   from 38% to 3% for its leukoplakia, which no model learned from. The new model calls most photos of this
   collection lichen planus, also 70% of the ulcers.

## What this means for the app

- **The alarm goes off above 0.3761** for the new model (`configs/app.yaml`).
- **"Lichen planus" has to send people to a dentist too.** Most cancer photos from Bangladesh that the new model
  misses get this answer. Experts count lichen planus and leukoplakia among the diseases with a raised risk of cancer
  ([consensus report](https://pubmed.ncbi.nlm.nih.gov/33128420/)). With this advice, about as many cancer photos lead
  to a dentist as with the current model: 86% against 88% in BMIOCD, and 94% with both in Autooral.
- **"No alarm" must never sound like "no cancer".**
- The heatmaps of the next phase should show whether the model looks at the sore or at the rest of the photo.
- Cancer photos from more clinics would probably help most. None of the photos that were added here shows cancer, so
  the model could learn that photos like these never do.

## The rules, set before the training

| Rule | What | Current model | New model | Change | Needed | Holds |
|---:|---|---:|---:|---:|---|---|
| 1 | OralTriD: ulcers with an alarm | 49% (40 to 58) | 3% (1 to 5) | -46.3 points (-54.5 to -38.1) | clearly fewer | yes |
| 2 | Our own photos: Macro-F1 | 70% (67 to 74) | 69% (66 to 73) | -1.0 points (-3.1 to +1.1) | at most 2 points lower | yes |
| 2 | Our own photos: Cancer caught at 10% false alarms | 66% (57 to 76) | 64% (56 to 74) | -1.2 points (-7.1 to +4.7) | at most 5 points lower | yes |
| 3 | BMIOCD: cancer ranked above other photos | 91% (83 to 97) | 82% (70 to 92) | -9.6 points (-17.4 to -3.3) | at least 75% | yes |
| 4 | Autooral: harmless ulcers with an alarm | 20% (13 to 26) | 8% (4 to 11) | -11.9 points (-17.0 to -7.8) | fewer | yes |
| 4 | Autooral: cancer ranked above them | 86% (74 to 97) | 88% (75 to 99) | +2.4 points (-4.1 to +9.1) | at least as often | yes |

**By the rules, the new model replaces the current one.**

- **What changed.** The new model also learned from 227 benign ulcers and 293 lichen planus photos of
  [OralTriD](https://zenodo.org/records/15702341). The ulcers only teach "this is not cancer", because nothing says
  which of them are canker sores. The training is a seventh longer to make room for them. The network, the rest of
  the recipe and the folds of our own photos stayed the same (`configs/train/ulcers.yaml`).
- **The alarm.** Each model has its own limit, set in the same way: 10% of our own photos without cancer are above it.
  That is 0.4941 for the current model and 0.3761 for the new one.
- **The order.** The rules and the code were published before the training. Rules 1 and 2 were checked first, then
  rule 3. Only then were the photos of Autooral downloaded, and both models answered each of them once. Its tables
  with the labels had been read before, to write the code.
- **No model judges a photo that it knows.** Rules 1 and 2 come from cross-validation, where photos of the same person
  or visit stay together. For the other two, the matching found no photo that is also in our collection or in
  OralTriD.

## Ulcers that no model learned from: Autooral

[Autooral](https://github.com/wurenkai/HF-UNet-and-Autooral-dataset) has 420 photos of ulcers of 80 people, labelled
by three dentists and cropped close to the sore. How often the cancer alarm goes off:

| Photos of | Number | Current model | New model | Change |
|---|---:|---:|---:|---:|
| Cancer | 16 | 75% (53 to 100) | 69% (37 to 100) | -6.2 points (-17.6 to +0.0) |
| Injuries | 11 | 55% (20 to 83) | 9% (0 to 30) | -45.5 points (-81.8 to +0.0) |
| Herpes-like canker sores | 149 | 3% (0 to 5) | 1% (0 to 3) | -2.0 points (-4.3 to +0.0) |
| Mild canker sores | 214 | 25% (18 to 34) | 9% (5 to 14) | -15.9 points (-24.5 to -10.6) |
| Severe canker sores | 30 | 50% (33 to 66) | 30% (13 to 43) | -20.0 points (-37.5 to -4.3) |

- **The alarm goes off less often for every kind of harmless ulcer.** Severe canker sores still set it off in 30% of
  the photos.
- **Telling cancer from these ulcers hardly got better:** 88% against 86%, which can be chance. What changed is how
  often the alarm goes off.
- **There is little cancer in it:** 16 photos of 9 people. The ranges show how little that is.

What the models answered, in percent of the photos of each kind.

Current model:

| Photos of | Number | CaS | CoS | Gum | MC | OC | OLP | OT | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer | 16 | 0% | 0% | 0% | 50% | 19% | 25% | 6% | 75% |
| Injuries | 11 | 9% | 0% | 0% | 45% | 18% | 27% | 0% | 55% |
| Herpes-like canker sores | 149 | 56% | 0% | 1% | 1% | 3% | 29% | 11% | 3% |
| Mild canker sores | 214 | 24% | 0% | 3% | 22% | 11% | 36% | 3% | 25% |
| Severe canker sores | 30 | 10% | 0% | 20% | 40% | 13% | 17% | 0% | 50% |

New model:

| Photos of | Number | CaS | CoS | Gum | MC | OC | OLP | OT | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer | 16 | 0% | 0% | 0% | 38% | 19% | 38% | 6% | 69% |
| Injuries | 11 | 9% | 0% | 0% | 18% | 0% | 73% | 0% | 9% |
| Herpes-like canker sores | 149 | 55% | 1% | 0% | 1% | 0% | 32% | 11% | 1% |
| Mild canker sores | 214 | 37% | 2% | 6% | 7% | 2% | 44% | 2% | 9% |
| Severe canker sores | 30 | 37% | 0% | 10% | 20% | 0% | 33% | 0% | 30% |

Mild and severe canker sores are called canker sores more often than before. Many still get the answer lichen planus.

## Cancer in photos from elsewhere, one vote per person

This table was made after the answers were seen. It is not part of the rules, but it shows what they left out.

| People | What | Current model | New model | Change |
|---|---|---:|---:|---:|
| BMIOCD, 22 with cancer and 22 without | Cancer ranked above the others | 92% (83 to 99) | 81% (68 to 93) | -11.0 points (-20.5 to -3.2) |
| BMIOCD, 22 with cancer and 22 without | Cancer caught | 68% (48 to 87) | 45% (24 to 67) | -22.7 points (-41.2 to -5.5) |
| BMIOCD, 22 with cancer and 22 without | False alarms | 5% (0 to 15) | 5% (0 to 15) | +0.0 points (+0.0 to +0.0) |
| Autooral, 9 with cancer and 70 without | Cancer ranked above the others | 84% (71 to 95) | 90% (76 to 100) | +6.0 points (-1.0 to +13.9) |
| Autooral, 9 with cancer and 70 without | Cancer caught | 78% (45 to 100) | 78% (45 to 100) | +0.0 points (+0.0 to +0.0) |
| Autooral, 9 with cancer and 70 without | False alarms | 26% (16 to 37) | 13% (6 to 21) | -12.9 points (-23.6 to -2.8) |
| Both, 31 with cancer and 92 without | Cancer ranked above the others | 86% (77 to 92) | 83% (73 to 91) | -2.9 points (-8.1 to +1.9) |
| Both, 31 with cancer and 92 without | Cancer caught | 71% (53 to 86) | 55% (36 to 71) | -16.1 points (-30.0 to -4.0) |
| Both, 31 with cancer and 92 without | False alarms | 21% (12 to 29) | 11% (5 to 17) | -9.8 points (-17.9 to -2.1) |

- **In BMIOCD, the photos from Bangladesh, the alarm misses 5 more of the 22 mouths with cancer,** with as many false
  alarms. The whole range of this change is below zero.
- **In Autooral it is the other way round:** as many people with cancer are caught, with half of the false alarms.
- **Taken together, the new model raises the alarm less often,** for harmless sores and for cancer. It doesn't tell
  them apart better: 83% against 86%, a difference that can be chance.

What the models answered for BMIOCD, in percent of the files of each kind.

Current model:

| Photos of | Number | CaS | CoS | Gum | MC | OC | OLP | OT | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer | 330 | 0% | 0% | 7% | 65% | 14% | 13% | 2% | 75% |
| No cancer | 470 | 14% | 0% | 10% | 14% | 7% | 44% | 9% | 12% |

New model:

| Photos of | Number | CaS | CoS | Gum | MC | OC | OLP | OT | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer | 330 | 0% | 0% | 10% | 36% | 8% | 45% | 0% | 44% |
| No cancer | 470 | 10% | 0% | 18% | 7% | 1% | 51% | 13% | 6% |

All 5 mouths that lost their alarm are called lichen planus now, and so are 10 of the 12 that are missed. This is why
the app has to send people with this answer to a dentist as well. How many photos would get that advice, because of
the alarm or because the first answer is lichen planus:

BMIOCD:

| Photos of | Number | Current model | New model | Change |
|---|---:|---:|---:|---:|
| Cancer | 330 | 88% (77 to 98) | 86% (72 to 96) | -2.4 points (-11.2 to +6.3) |
| No cancer | 470 | 55% (36 to 73) | 57% (39 to 74) | +2.6 points (-6.3 to +11.5) |

Autooral:

| Photos of | Number | Current model | New model | Change |
|---|---:|---:|---:|---:|
| Cancer | 16 | 94% (82 to 100) | 94% (82 to 100) | +0.0 points (+0.0 to +0.0) |
| Injuries | 11 | 82% (55 to 100) | 82% (60 to 100) | +0.0 points (-23.1 to +30.0) |
| Herpes-like canker sores | 149 | 32% (17 to 46) | 33% (17 to 48) | +1.3 points (-6.5 to +13.1) |
| Mild canker sores | 214 | 62% (51 to 76) | 53% (40 to 72) | -8.4 points (-15.5 to -0.7) |
| Severe canker sores | 30 | 67% (51 to 86) | 60% (39 to 75) | -6.7 points (-33.3 to +12.5) |

## OralTriD, where the new photos come from

Here the models of the cross-validation judge photos of people that they didn't learn from. What they answered, in
percent of the photos of each kind.

Current model:

| Photos of | Number | CaS | CoS | Gum | MC | OC | OLP | OT | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benign ulcers | 227 | 14% | 2% | 7% | 24% | 32% | 16% | 5% | 49% |
| Leukoplakia | 288 | 0% | 0% | 0% | 16% | 25% | 50% | 9% | 38% |
| Lichen planus | 293 | 0% | 2% | 2% | 14% | 4% | 78% | 0% | 16% |

New model:

| Photos of | Number | CaS | CoS | Gum | MC | OC | OLP | OT | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benign ulcers | 227 | 19% | 1% | 4% | 1% | 1% | 70% | 3% | 3% |
| Leukoplakia | 288 | 0% | 0% | 0% | 0% | 1% | 94% | 4% | 3% |
| Lichen planus | 293 | 0% | 2% | 1% | 0% | 0% | 97% | 0% | 0% |

- **The new model partly learned what this collection looks like.** It never learned from leukoplakia, but calls 94% of
  these photos lichen planus, and the alarm nearly never goes off. The white patches that both diseases have may be
  another reason. A dentist should see leukoplakia in any case.
- **So the 3% for the ulcers don't say what to expect elsewhere.** The 8% in Autooral say more.
- **Most ulcers get a wrong name.** 70% are called lichen planus. That was allowed in the training, where every answer
  without cancer counted as right.
- For 40 of the 227 ulcers it isn't known which photos are from the same visit. Without them the result is the same:
  48% before and 3% now.
- The ranges are wider than in the report of Phase 4, because photos of the same visit now count as one group.

## Our own photos

| Run | Macro-F1 | Balanced accuracy | Accuracy | Macro-F1, one cancer class | Cancer caught at 10% false alarms |
|---|---:|---:|---:|---:|---:|
| Current model | 70% (67 to 74) | 71% (68 to 75) | 71% (67 to 74) | 74% (71 to 78) | 66% (57 to 76) |
| New model | 69% (66 to 73) | 70% (67 to 74) | 70% (66 to 74) | 74% (71 to 77) | 64% (56 to 74) |

Every class with the new model. The columns are explained in the [report of Phase 4](evaluation.md):

| Class | Photos | Found | Right when it says so | F1 | Ranked above other photos | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|
| CaS | 60 | 86% (78 to 92) | 79% (69 to 87) | 82% (75 to 88) | 97% (94 to 99) | 4% (1 to 8) |
| CoS | 53 | 94% (88 to 99) | 87% (77 to 94) | 90% (84 to 95) | 99% (99 to 100) | 4% (0 to 9) |
| Gum | 58 | 66% (56 to 76) | 70% (59 to 80) | 68% (59 to 76) | 94% (91 to 96) | 13% (7 to 21) |
| MC | 70 | 46% (36 to 57) | 59% (47 to 71) | 52% (42 to 61) | 86% (82 to 90) | 59% (48 to 69) |
| OC | 45 | 56% (42 to 69) | 59% (46 to 72) | 58% (45 to 68) | 92% (88 to 95) | 73% (60 to 85) |
| OLP | 92 | 71% (63 to 78) | 71% (61 to 79) | 71% (64 to 76) | 92% (88 to 94) | 15% (9 to 21) |
| OT | 54 | 72% (61 to 82) | 60% (50 to 71) | 66% (56 to 74) | 93% (89 to 96) | 11% (5 to 19) |

Mouth cancer and oral cancer are the first answer for fewer of their photos than before (46% and 56%, instead of 54%
and 66%). With its lower limit, the alarm still goes off for about as many: 59% and 73%, instead of 57% and 78%.

The confidence was checked in the same way as in Phase 4, with the same result: a correction doesn't help on held-out
folds, so the app shows it as it is (`python -m oralcls.confidence`).

## Limits

- There is still little cancer in the photos from elsewhere: 22 mouths in BMIOCD and 9 people in Autooral.
- Both collections have now been used. The next model needs new photos for an independent test.
- All outside photos come from clinics. Photos that people take at home are still untested.
- The article about Autooral names two different hospitals, see the [data card](../DATA_CARD.md). Neither is one of
  the two that OralTriD comes from.
- No dentist has checked our labels (see the [data audit](data_audit.md)). The labels of the outside photos were taken
  as published.
