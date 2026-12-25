# When the app should name no disease (Phase 7)

The model of the app knows 7 diseases and has to pick one, whatever the photo shows. A healthy mouth, a blurry photo and a
photo of a chair all get an answer. [Phase 6](heatmaps.md) showed how much that matters: without the sore, most photos are
called lichen planus. So this phase built four checks that come before the name of a disease. Five rules, fixed before the
test, decide which of them the app uses. The tables come from the answers in [`predictions/safety/`](predictions/safety/):
`python -m oralcls.safety_rules`.

## Main findings

1. **Two of the four checks passed, two failed.** The app now asks "is the photo sharp?" and "is the model sure?". The checks
   "is it a mouth?" and "is there a sore?" broke their rules, so they stay out.
2. **The check for a mouth would have cost people with cancer their warning.** It refuses nearly every photo without a mouth
   (100% of things, animals and faces, 98% of skin). But it also refuses 3% of the real mouths, and with them about 4 of the 39
   people with cancer whom the app sends to a dentist.
3. **The check for a sore misses too many.** It sees no sore in 18% of the photos of ulcers from China, and none in half of
   the people with a spot that can turn into cancer. It would tell 55% of the healthy people that it sees no sore, which is
   just short of "clearly more than half".
4. **So the app still has no answer for a healthy mouth.** It sends 86% of the healthy people to a dentist. For 22% of
   them the cancer alarm goes off, twice as often as on our own photos of other diseases (10%).
5. **In the photos from India the cancer alarm catches 86% of the people with cancer** (68 to 100). These are only 11
   people.

![What people get for six kinds of photos: before, now, and with all four checks](figures/safety.png)

## What this means for the app

- **It has to ask first: "Can you see a sore or a patch? Tap on it."** This was the plan in case the check for a sore fails.
  Somebody who sees nothing gets no name of a disease, and no cancer alarm for a healthy mouth.
- **It has to say what it is for:** a photo of a mouth or of lips, with something on it that you can see.
- **An app that refuses a photo can hide a warning.** If a later version uses one of the two failed checks, it should only
  add a remark, such as "this doesn't look like a mouth to me", and still show the warning. That has not been tested.
- **"Not sure" now stands for a fifth of the answers** for our own photos. The app then says what it could be and sends people
  to a dentist.

## What the app asks

The first "no" ends it. In brackets: whether the check is in the app after the test.

| Question | If not, the app says |
|---|---|
| 1. Does the photo show a mouth or lips? (no) | "Please take another photo" |
| 2. Is it sharp? (**yes**) | "Please take the photo again" |
| 3. Is the cancer alarm silent? (yes, since Phase 4) | "Please see a dentist or a doctor soon" |
| 4. Is there a sore or a patch to see? (no) | "I can't see a sore in this photo. That doesn't mean that there is none" |
| 5. Is the model sure enough? (**yes**) | "I'm not sure what this is", what it could be, and to show it to a dentist |

Else it names the disease, with advice from the NHS or MedlinePlus. For lichen planus the advice is always to see a dentist,
because cancer is sometimes taken for it ([Phase 5](ulcers.md)).

## The rules, set before the test

Scored with all four checks in use:

| What | Rule | Score | Needed | Holds |
|---|---:|---:|---:|---:|
| People with cancer sent to a dentist | 1 | 83% (73 to 92) | at least 93% (85 to 99), as before | **no** |
| Healthy people in SMART-OM: no sore seen | 2 | 55% (50 to 61) | clearly more than 50% | **no** |
| Photos of Autooral: a sore is seen | 3 | 82% (74 to 88) | at least 90% | **no** |
| SMART-OM: a sick mouth scores above a healthy one | 3 | 69% (62 to 75) | at least 75% | **no** |
| Things, animals and faces: refused | 4 | 100% (100 to 100) | at least 95% | yes |
| Close-ups of skin: refused | 4 | 98% (96 to 100) | at least 90% | yes |
| Real mouths: refused | 4 | 3% (2 to 4) | at most 2% | **no** |
| Very blurry photos: sent back | 5 | 100% (100 to 100) | at least 95% | yes |
| The same photos as they are: sent back | 5 | 0% (0 to 1) | at most 5% | yes |

**By the rules, the app asks: Is it sharp? Is the model sure?**

- **Which rule is for which check.** Rule 4 is for the check for a mouth, rule 5 for the one for sharpness, rules 2 and 3 for the
  one for a sore. A check that breaks its own rule stays out. Rule 1 is for all of them together, and it holds with the two
  that are left: 40 of the 42 people with cancer are sent to a dentist, 39 were without any check. "Is the model sure?" has no rule of
  its own.
- **One try.** The checks and their limits were finished before the test, and every photo was asked about once. Nothing was
  changed afterwards to improve a score. The run over the skin photos was stopped once before it had saved anything, and then
  started again.
- **No check has learned from a photo of the test.** All photos of mouths were compared with those that something had learned
  from or was tried on. 8 cancer photos of SMART-OM are also in CODE, where they were used to try the checks, so they don't
  count. The check for a mouth would have refused one of them too. One mouth of BMIOCD is labelled both cancer and no cancer.
  It is left out.
- **Every person has one vote,** because BMIOCD has up to 19 copies of a photo. Only for the first half of rule 3 does every
  photo count.
- **"Sent to a dentist"** means the cancer alarm, the answer lichen planus and, with the checks, "I'm not sure".

## Cancer: who would not be sent to a dentist any more

With all four checks. A person with several photos counts in parts.

| People with cancer | Number | Sent to a dentist before | Lost by "Is it a mouth?" | Lost by "Is it sharp?" | Lost by "Is there a sore?" | Won, because it isn't sure | Sent with the checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| SMART-OM | 11 | 11.0 | 0.0 | 0.0 | 0.0 | 0.0 | 11.0 |
| Autooral | 9 | 8.7 | 1.0 | 0.0 | 0.0 | 0.0 | 7.7 |
| BMIOCD | 22 | 19.2 | 3.2 | 0.0 | 1.2 | 1.4 | 16.3 |
| All | 42 | 38.9 | 4.2 | 0.0 | 1.2 | 1.4 | 34.9 |

- **What the check for a mouth refuses.** In BMIOCD some of the photos were taken during an operation: tissue on a cloth, an open
  wound, a mouth between surgical drapes. Nobody would send these to the app. But others show a tumour from close up, which is
  exactly what people might send.
- **In Autooral it refuses photos from very close up,** where little more than red tissue and an ulcer can be seen. Photos like
  these were missing among the mouths that it knows.

## Healthy and sick mouths from India

| SMART-OM | People | Cancer alarm | The check sees no sore |
|---|---:|---:|---:|
| Healthy | 256 | 22% (18 to 28) | 64% (59 to 70) |
| Harmless variation | 110 | 24% (17 to 31) | 57% (48 to 64) |
| Can turn into cancer | 64 | 32% (23 to 42) | 49% (39 to 59) |
| Cancer | 11 | 86% (68 to 100) | 0% (0 to 0) |

- **SMART-OM** has photos of healthy people, of harmless variations, of spots that can turn into
  cancer (OPMD) and of cancer, all taken with phones.
- **The check sees every cancer, but only half of the spots that can turn into it.** The missed ones that were looked at are
  mostly pale or dark areas without an edge, hard to see for a non-specialist too.
- **The cancer alarm is too loud here.** On our own photos its limit gives 10% false alarms, on these healthy people 22%.
- **The first try looked better.** On healthy people from CODE, which it had not learned from but whose collection it knew, the
  check saw no sore in 72%, here in 64%.

## Ulcers from China

Whether the check sees them, and whether the piece of the photo that looks most like a sore is on the ulcer:

| Photos of | Number | A sore is seen | The best piece is on it | A random piece would be |
|---|---:|---:|---:|---:|
| Cancer | 16 | 100% (100 to 100) | 94% (82 to 100) | 32% |
| Herpes-like canker sores | 149 | 76% (64 to 87) | 70% (62 to 77) | 10% |
| Injuries | 11 | 100% (100 to 100) | 82% (60 to 100) | 18% |
| Mild canker sores | 214 | 82% (71 to 92) | 67% (50 to 78) | 7% |
| Severe canker sores | 30 | 93% (86 to 100) | 97% (93 to 100) | 16% |
| All | 420 | 82% (74 to 88) | 71% (64 to 78) | 10% |

It knows where to look: in 71% of the photos its best piece is on the ulcer, by chance it would be 10%. The heatmap of
Phase 6 reached 15%. But another limit alone would not save the check. In SMART-OM a sick mouth scores above a healthy one
in only 69% of the pairs, and that is the same for every limit.

## What the app says now

| Photos of | People | Too blurry | Cancer alarm | Not sure | Names a disease | Sent to a dentist |
|---|---:|---:|---:|---:|---:|---:|
| SMART-OM: cancer | 11 | 0% | 86% | 0% | 14% | 100% → 100% |
| SMART-OM: healthy | 256 | 0% | 22% | 39% | 39% | 64% → 86% |
| SMART-OM: can turn into cancer | 64 | 0% | 32% | 3% | 64% | 99% → 99% |
| SMART-OM: harmless variation | 110 | 0% | 24% | 28% | 48% | 81% → 94% |
| Autooral: Cancer | 9 | 0% | 81% | 4% | 15% | 96% → 96% |
| Autooral: Herpes-like canker sores | 16 | 0% | 2% | 49% | 49% | 30% → 66% |
| Autooral: Injuries | 10 | 0% | 10% | 45% | 45% | 85% → 90% |
| Autooral: Mild canker sores | 25 | 0% | 13% | 46% | 41% | 53% → 80% |
| Autooral: Severe canker sores | 21 | 5% | 28% | 38% | 30% | 54% → 86% |
| BMIOCD: Cancer | 22 | 0% | 44% | 23% | 34% | 87% → 94% |
| BMIOCD: No cancer | 22 | 0% | 6% | 57% | 37% | 55% → 88% |
| Caltech-101: faces (2 kinds) | 2 | 0% | 54% | 45% | 1% | 79% → 100% |
| Caltech-101: things, animals (49 kinds) | 49 | 0% | 58% | 36% | 7% | 65% → 95% |
| ISIC: skin | 200 | 2% | 6% | 24% | 68% | 46% → 58% |

- "Sent to a dentist" shows the time before the checks and now.
- **For things and animals the app now says "see a dentist" in 95%,** and in 58% because of the cancer alarm. So it has to say
  what it is for before somebody sends a photo.

What it would say with all four checks:

| Photos of | People | Not a mouth | Too blurry | Cancer alarm | Sees no sore | Not sure | Names a disease | Sent to a dentist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SMART-OM: cancer | 11 | 0% | 0% | 86% | 0% | 0% | 14% | 100% → 100% |
| SMART-OM: healthy | 256 | 0% | 0% | 22% | 55% | 16% | 6% | 64% → 43% |
| SMART-OM: can turn into cancer | 64 | 0% | 0% | 32% | 35% | 3% | 30% | 99% → 65% |
| SMART-OM: harmless variation | 110 | 0% | 0% | 24% | 44% | 12% | 20% | 81% → 52% |
| Autooral: Cancer | 9 | 11% | 0% | 70% | 0% | 4% | 15% | 96% → 85% |
| Autooral: Herpes-like canker sores | 16 | 28% | 0% | 2% | 17% | 28% | 26% | 30% → 38% |
| Autooral: Injuries | 10 | 0% | 0% | 10% | 0% | 45% | 45% | 85% → 90% |
| Autooral: Mild canker sores | 25 | 10% | 0% | 13% | 11% | 34% | 31% | 53% → 65% |
| Autooral: Severe canker sores | 21 | 2% | 5% | 28% | 5% | 33% | 27% | 54% → 79% |
| BMIOCD: Cancer | 22 | 15% | 0% | 32% | 5% | 19% | 29% | 87% → 74% |
| BMIOCD: No cancer | 22 | 0% | 0% | 6% | 25% | 39% | 30% | 55% → 68% |
| Caltech-101: faces (2 kinds) | 2 | 100% | 0% | 0% | 0% | 0% | 0% | 79% → 0% |
| Caltech-101: things, animals (49 kinds) | 49 | 100% | 0% | 0% | 0% | 0% | 0% | 65% → 0% |
| ISIC: skin | 200 | 98% | 0% | 0% | 2% | 0% | 0% | 46% → 0% |

Our own photos, answered by models that had not seen the person:

| Photos of | People | Cancer alarm | Not sure | Names the right disease | Names a wrong one | Sent to a dentist |
|---|---:|---:|---:|---:|---:|---:|
| CaS | 54 | 4% | 19% | 73% | 4% | 6% → 23% |
| CoS | 47 | 5% | 10% | 84% | 2% | 6% → 15% |
| Gum | 53 | 13% | 25% | 49% | 13% | 19% → 42% |
| MC | 68 | 59% | 17% | 0% | 24% | 72% → 82% |
| OC | 43 | 74% | 14% | 0% | 11% | 88% → 97% |
| OLP | 84 | 15% | 22% | 55% | 8% | 83% → 92% |
| OT | 53 | 11% | 26% | 56% | 7% | 21% → 39% |
| All | 402 | 25% | 19% | 45% | 10% | 46% → 59% |

## How the checks work

- **Is it a mouth?** [DINOv2](https://arxiv.org/abs/2304.07193), as its makers published it, describes a photo with a row of numbers. The
  check compares it with 1,540 photos of mouths and 635 other photos that it remembers. A photo has to be close to one of the
  mouths, and being close to one of the others counts a little against it. The limit (0.533) lets 99% of our own photos pass.
- **Is it sharp?** A blurry photo has no fine details, and the variance of the Laplacian measures them
  ([Pech-Pacheco et al.](https://doi.org/10.1109/ICPR.2000.903548)). The limit (2.24, a logarithm) is halfway between very
  blurry copies of the photos and the photos as they are.
- **Is there a sore?** DINOv2 also describes each of the 324 pieces of a photo. A logistic regression says how much a piece looks
  like a sore, and the five pieces that look most like one decide. The limit (1.27) lets at least 90% of our own photos of
  every disease pass.
- **Is the model sure?** The limit (0.584) is the lowest one with which 80% of the answers for our own photos are right.

**Healthy mouths with sores of others.** The check for a sore learned from the outlines in OralTriD and from healthy mouths in
CODE. These are two collections, so it could just learn to tell them apart. Therefore every healthy mouth also got two twins:
one with the sore of a photo from OralTriD, and one with a piece of such a photo without a sore. The colours were
adapted to the new place ([Pérez et al.](https://doi.org/10.1145/882262.882269)).

How the checks do on the photos that they could learn from. Every score comes from checks that had not seen the person:

| Photos of | Number | Not a mouth | The same, if only others are known | Too blurry | No sore |
|---|---:|---:|---:|---:|---:|
| own: CaS | 60 | 0% | 3% | 0% | 0% |
| own: CoS | 53 | 0% | 15% | 0% | 9% |
| own: Gum | 58 | 0% | 0% | 0% | 7% |
| own: MC | 70 | 1% | 1% | 0% | 1% |
| own: OC | 45 | 0% | 2% | 0% | 0% |
| own: OLP | 92 | 3% | 5% | 0% | 0% |
| own: OT | 54 | 0% | 2% | 0% | 9% |
| oraltrid: Benign ulcers | 227 | 0% | 1% | 0% | 0% |
| oraltrid: Leukoplakia | 288 | 0% | 0% | 0% | 0% |
| oraltrid: Lichen planus | 293 | 0% | 0% | 0% | 0% |
| caltech: Thing | 500 | 100% | 100% |  |  |
| code: Healthy | 300 | 0% | 0% | 0% | 72% |
| code: OPMD | 13 | 0% | 8% | 0% | 15% |
| code: Cancer | 7 | 14% | 14% | 0% | 0% |
| isic: Skin | 135 | 96% | 61% |  |  |

## The photos

| Collection | For learning | For the test |
|---|---|---|
| Our own | 432, only for the check for a mouth and for the limits |  |
| [OralTriD](https://zenodo.org/records/15702341), China | 808 of ulcers, lichen planus and leukoplakia |  |
| [CODE](https://doi.org/10.6084/m9.figshare.30550889.v5), India | 300 of healthy people. 20 of sick people only to try the checks |  |
| [SMART-OM](https://doi.org/10.6084/m9.figshare.31341790.v1), India |  | 580, 8 of them don't count |
| [Autooral](https://github.com/wurenkai/HF-UNet-and-Autooral-dataset), China |  | 420 |
| [BMIOCD](https://data.mendeley.com/datasets/x4rkbb9zbk), Bangladesh |  | 800, 32 of them don't count |
| [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) | 500 of 50 kinds of things and animals | 490 of 49 other kinds, 100 of faces |
| [ISIC](https://www.isic-archive.com) | 135 of skin | 200 of skin, from other hospitals |

The licences are in the [data card](../DATA_CARD.md). The 135 skin photos for learning were added to the plan while the check was
built, before the test.

## What was tried before the test

Only on the photos for learning:

- **Without the twins** the check for a sore learned the look of the collections. It saw no sore in 83% of the healthy people of CODE, but
  missed 6 of 20 sick ones. With the twins it was 67% and 1 of 20.
- **Larger photos, more pieces, or a second round** in which it learns from its own false alarms: no clear gain, or worse.
- **Only the closest known mouth:** then the check for a mouth refused 92% of the skin instead of 96%.
- **A linear model instead of the closest photos** refused only 4% of skin when it had never seen any.

## What this doesn't show

- **How the app does with photos that people take themselves.** The photos of the test come from research collections. They
  are well lit, and in many of them a wooden stick or a finger holds the cheek or the lip.
- **Whether the checks could be better.** CODE and SMART-OM come from the same team, so more healthy mouths from other places may
  help most. SMART-OM, Autooral and BMIOCD can't test a new version again, that takes new photos.
- **What a dentist would say.** The ground truth are the labels of the collections.

## How to repeat it

```bash
python -m oralcls.safety_photos                                                   # 600 MB off the web, 240 MB stay
python -m oralcls.safety_training --data-root local_assets/Teeth_Dataset          # 6 minutes on a CPU
python -m oralcls.safety_answers smart_om --data-root local_assets/Teeth_Dataset  # 9 minutes, then the other four
python -m oralcls.safety_rules --chart reports/figures/safety.png
```
