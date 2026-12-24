# Test of the picked model (Phase 4)

> Since Phase 5 the app uses a new model that also learned from harmless ulcers, see [ulcers.md](ulcers.md). This
> report is about the model before it.

DINOv2 small, fine-tuned, was picked in [Phase 3](models.md). Here it is tested on photos from two other
collections and on our own photos made worse, and its confidence is checked. The tables come from the
answers in [`predictions/`](predictions/): `python -m oralcls.evaluation` and
`python -m oralcls.confidence --model earlier`.

## Main findings

1. **By the rule, the app goes on.** On photos from Bangladesh (BMIOCD), a cancer photo gets a higher cancer
   score than another photo in 91% of the cases (range 83 to 97). Below 75%, the app would have waited.
2. **That test is weaker than planned.** BMIOCD is described as 800 photos, but they show only 45 mouths, copied
   many times, and most of the mouths without cancer have no visible sore. So the model can tell cancer from an
   ordinary mouth. This doesn't show that it can tell cancer from other sores.
3. **Harmless ulcers set off the cancer alarm.** It goes off for 49% of the benign ulcers in another collection
   (OralTriD), against 5% of our own canker sores. This is the biggest weakness.
4. **Lichen planus is recognised elsewhere too:** in 78% of the photos of OralTriD, and in 68% of our own.
5. **The confidence can be trusted on our own photos, but not on all others.** On the benign ulcers the model is
   56% sure on average and right in 14%.
6. **Very blurry photos, photos lying on their side and heavily compressed ones cost 11 to 17 points** of the
   70% macro-F1. Photos that are dark, too bright or yellow cost less than 4.

## What this means for the app

- It can be built. Its alarm has to say that a dentist should look at the spot, never that it is cancer.
- It should turn photos upright, and ask for a new one if a photo is very blurry.
- The model needs photos of harmless ulcers from more places, and then a new test of cancer against other
  sores. Photos that it learns from can't be used to test it.

## The rules, set before the test

The code and these rules were published before any outside photo was opened.

- **One model, one try.** The model for the app learned from all 520 real files with the recipe of Phase 3. It
  answered every outside photo once. Nothing was changed afterwards to improve a score. The first attempt on
  BMIOCD stopped while reading the zip file, before the model had seen a photo, and only the reading was fixed.
- **When the app waits.** On our own photos, a cancer photo gets a higher cancer score than another photo in 89%
  of the cases. Guessing gives 50%. If this is below 75% on BMIOCD, the app waits.
- **The cancer alarm.** It goes off if mouth cancer and oral cancer together get more than 0.4941. The limit
  comes from our own photos, where 10% of the photos without cancer are above it.
- **No photo counts on both sides.** Outside photos that we already have don't count. The matching found none,
  neither among the 800 files of BMIOCD nor among the 808 of OralTriD.
- **The confidence is corrected only if that helps** on photos that were not used to set the correction.

## Cancer in photos from elsewhere: BMIOCD

[BMIOCD](https://data.mendeley.com/datasets/x4rkbb9zbk) is described as 800 original photos from four institutions
in Bangladesh, 330 of them of confirmed cancer.

| Photos | Cancer ranked above other photos | Cancer caught | False alarms |
|---|---:|---:|---:|
| Our own | 89% (86 to 92) | 66% (57 to 73) | 10% (7 to 13) |
| BMIOCD | 91% (83 to 97) | 75% (59 to 90) | 12% (3 to 25) |
| BMIOCD, one vote per mouth | 92% (83 to 99) | 68% (48 to 87) | 5% (0 to 15) |

**By the rule, the app goes on.** Even the low end of the range is above 75%. The ranges come from drawing whole
mouths with all their files, so the copies don't make them narrower.

The matching and a look by eye, after the test, showed what the files really are:

- **45 mouths.** There are about 50 photos. Each is there 13 to 19 times: turned, mirrored or stretched. The last
  row of the table gives every mouth one vote. It was added after the copies were found.
- **The four institutions tell us nothing.** Copies of every mouth are in all four folders.
- **One mouth has both labels,** cancer on 13 files and no cancer on 19. It has no vote in the last row.
- **The two kinds are easy to tell apart.** At least four of the cancer photos were taken during an operation or
  show removed tissue, and most of the others show no sore that a non-specialist can see. Without those four,
  the 91% become 90% (79 to 97), so the result doesn't rest on them.

What the model answered, in percent of the files of each kind:

| Photos of | Number | CaS | CoS | Gum | MC | OC | OLP | OT | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer | 330 | 0% | 0% | 7% | 65% | 14% | 13% | 2% | 75% |
| No cancer | 470 | 14% | 0% | 10% | 14% | 7% | 44% | 9% | 12% |

The model has to name one of seven diseases, also for a healthy mouth. Here it mostly says lichen planus.

## Photos of other diseases: OralTriD

808 clinic photos from [another team](https://zenodo.org/records/15702341), with diagnoses by dental specialists.
Benign ulcers are not always canker sores, so CaS is only the closest answer. Leukoplakia is a white patch that
can turn into cancer. It is not one of our classes, so this shows what the model says about a disease it doesn't
know.

| Outside photos of | Right answer | Mean confidence | Right | Right on our own photos |
|---|---|---:|---:|---:|
| Lichen planus | OLP | 71% | 78% (73 to 83) | 68% (60 to 76) |
| Benign ulcers | CaS | 56% | 14% (9 to 20) | 83% (73 to 90) |

What the model answered, in percent of the photos of each kind:

| Photos of | Number | CaS | CoS | Gum | MC | OC | OLP | OT | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benign ulcers | 227 | 14% | 2% | 7% | 24% | 32% | 16% | 5% | 49% |
| Leukoplakia | 288 | 0% | 0% | 0% | 16% | 25% | 50% | 9% | 38% |
| Lichen planus | 293 | 0% | 2% | 2% | 14% | 4% | 78% | 0% | 16% |

- **Lichen planus is recognised** at least as well as on our own photos.
- **Benign ulcers are mostly taken for cancer.** 56% get mouth or oral cancer as the first answer. The model has
  seen only 60 photos of canker sores, so it may not know what other ulcers look like. That is a guess, not
  something this test shows.
- **Leukoplakia is mostly called lichen planus,** another disease with white patches. The alarm goes off for 38%.
  A dentist should see such a patch in any case.

## Photos made worse

The 432 photos of the cross-validation, each judged by a model that never saw the person, first as they are and
then made worse (`oralcls.data.changes`). A mild change is one that many people would still send. For tilted
photos, mild means 30 degrees and strong means that the photo lies on its side.

| Photos | Macro-F1, mild | Lost | Macro-F1, strong | Lost |
|---|---:|---:|---:|---:|
| As they are | 70% (67 to 74) | | | |
| Blurry | 70% (67 to 74) | 0.1 points (-0.9 to 1.2) | 53% (49 to 57) | 17.4 points (14.0 to 21.1) |
| Too dark | 71% (67 to 74) | -0.4 points (-1.2 to 0.3) | 70% (66 to 73) | 0.9 points (-0.2 to 2.1) |
| Too bright | 70% (66 to 73) | 0.9 points (-0.4 to 2.1) | 67% (63 to 71) | 3.5 points (1.3 to 5.9) |
| Yellow light | 71% (67 to 74) | -0.1 points (-1.2 to 1.0) | 70% (66 to 74) | 0.3 points (-1.1 to 1.7) |
| Tilted | 68% (64 to 72) | 2.3 points (0.1 to 4.4) | 60% (56 to 64) | 10.7 points (7.2 to 14.3) |
| Heavily compressed | 64% (60 to 68) | 6.6 points (4.4 to 9.0) | 55% (51 to 59) | 15.2 points (11.8 to 18.4) |

- Mild changes cost little, except for compression.
- Compression was tested on photos of 256 pixels. Photos from a phone are larger, so it harms them less: on 60
  photos enlarged to 1,600 pixels, the error was a quarter to a half smaller.

## Can the confidence be trusted?

On our own photos, yes. How often the first answer is right, by how sure the model is, before and after a
correction:

| Confidence | Answers before | Right before | Answers after | Right after |
|---|---:|---:|---:|---:|
| up to 50% | 17% | 39% | 19% | 41% |
| 50% to 60% | 12% | 51% | 12% | 52% |
| 60% to 70% | 12% | 64% | 12% | 63% |
| 70% to 80% | 13% | 67% | 12% | 71% |
| 80% to 90% | 17% | 78% | 19% | 83% |
| 90% to 100% | 30% | 96% | 25% | 96% |

How sure the model is and how often it is right differ by 3.6 points on average. The correction (temperature
scaling, with a best value of 1.07) doesn't make the log loss lower on held-out folds (change 0.000, range -0.005
to +0.005), so the app shows the confidence as it is.

On photos from elsewhere, not always. This was looked at after the test: for the lichen planus of OralTriD the
model is about as sure as it is right, but for the benign ulcers it is far too sure (first table above).

## Every class on our own photos

| Class | Photos | Found | Right when it says so | F1 | Ranked above other photos | Cancer alarm |
|---|---:|---:|---:|---:|---:|---:|
| CaS | 60 | 83% (74 to 91) | 81% (71 to 89) | 82% (74 to 88) | 97% (94 to 99) | 5% (1 to 11) |
| CoS | 53 | 94% (87 to 99) | 84% (75 to 92) | 89% (82 to 94) | 100% (99 to 100) | 3% (0 to 8) |
| Gum | 58 | 63% (53 to 73) | 71% (60 to 81) | 67% (58 to 75) | 93% (91 to 96) | 15% (8 to 23) |
| MC | 70 | 54% (43 to 64) | 61% (50 to 72) | 57% (48 to 66) | 87% (83 to 91) | 57% (47 to 67) |
| OC | 45 | 66% (53 to 78) | 55% (43 to 67) | 60% (49 to 70) | 93% (90 to 96) | 78% (66 to 90) |
| OLP | 92 | 68% (60 to 76) | 75% (66 to 83) | 71% (64 to 77) | 91% (88 to 94) | 15% (9 to 22) |
| OT | 54 | 72% (62 to 81) | 63% (52 to 75) | 67% (58 to 75) | 93% (90 to 97) | 9% (3 to 16) |

- **Found** is the share of the photos of a class that got this answer.
- **Ranked above other photos** is how often a photo of the class gets a higher score for it than a photo of
  another class. Guessing gives 50%.
- **Cancer alarm** is right for mouth cancer (MC) and oral cancer (OC), and a false alarm for the others.

The most common mix-ups are oral cancer called mouth cancer (13% of its photos), and mouth cancer called lichen
planus, lichen planus called oral cancer and gingivostomatitis called mouth cancer (12% each). The full table is in
the [model report](models.md#where-the-picked-model-goes-wrong). The 25 models that were trained again for this
test score the same 70% macro-F1.

## Limits

- BMIOCD has 22 mouths with cancer and 22 without, so its ranges are wide.
- OralTriD doesn't say which photos show the same person. Photos of the same spot were found by matching, but
  others of the same person count as different people. The real ranges are probably wider.
- Both collections hold photos from clinics. Photos that people take at home are still untested, and the photos
  made worse only imitate them.
- The limit of the cancer alarm comes from the models of the cross-validation. The app's model has seen all of
  our photos, so its own false alarms can't be measured on them.
- No dentist has checked our labels (see the [data audit](data_audit.md)). The labels of the outside photos
  were taken as published.
