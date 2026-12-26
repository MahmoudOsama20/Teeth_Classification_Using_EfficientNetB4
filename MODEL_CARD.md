# Model card: the model of Mouth photo check

What the model of the app is for, how good it is and what it can't do. The photos behind it are described in the
[data card](DATA_CARD.md). As of December 2026.

> ⚠️ **Not a medical device, and not a diagnosis.** It misses cancer. Anyone with a sore that lasts longer than
> 3 weeks, a lump, or a red or white patch in the mouth should see a dentist or a doctor, whatever this model says.

## What it is

You give it a photo of a mouth or of lips with a sore or a patch on it. It answers in this order:

1. If the photo is very blurry, it asks for another one.
2. If the two kinds of cancer together get more than 0.3761, the cancer alarm goes off: "Please see a dentist or a doctor soon".
3. If it isn't sure, it says so, names what it could be and sends to a dentist.
4. Else it names one of 7 diseases, with general advice from public health pages. For lichen planus the advice is
   always to see a dentist.

The app asks people to tap on the sore before that. Who can't see one gets no answer from the model.

| Part | What it is | Learned from |
|---|---|---|
| The model that names a disease | [DINOv2](https://github.com/facebookresearch/dinov2) small, fine-tuned ([Phase 3](reports/models.md), [Phase 5](reports/ulcers.md)) | 520 files of our own photos, and 520 photos of harmless ulcers and lichen planus from OralTriD |
| Is the photo sharp? | The variance of the Laplacian ([Phase 7](reports/safety.md)) | Nothing, only its limit was set |
| Is the model sure? | Its highest probability has to be at least 0.584 ([Phase 7](reports/safety.md)) | Nothing, only its limit was set |
| The heatmap | Grad-CAM ([Phase 6](reports/heatmaps.md)) | Nothing |

## What it is for

- To help people with something in their mouth decide to see a dentist, and to learn about these 7 diseases.
- For sharp, upright photos of a mouth or of lips, taken from close up with a phone or in a clinic.

## What it is not for

- **Not for a diagnosis,** and not to choose a treatment.
- **Not to rule out cancer.** No alarm, or the name of a harmless disease, never means that nothing is wrong.
- **Not for healthy mouths.** It can't say that it sees no sore. A check for that was built and failed its test.
- **Not for anything else.** It takes other diseases for one of the 7, mostly for lichen planus, and it also answers a photo
  of a chair.

## How good it is

All of these people were new to the model. In brackets is the range in which the true value probably lies (95%).

| Question | Photos | Result |
|---|---|---:|
| Which of the 7 diseases is it? Macro-F1, guessing gives about 14% | Our own, 402 people | 69% (66 to 73) |
| Does the alarm catch cancer, at 10% false alarms? | Our own | 64% (56 to 74) |
| Does the alarm catch cancer? | China (Autooral), 9 people | 7 of 9 |
| | Bangladesh (BMIOCD), 22 mouths | 10 of 22 |
| | India (SMART-OM), 11 people | 86% (68 to 100) |
| Does the alarm go off for something harmless? | Ulcers from China (Autooral) | 8% (4 to 11) |
| | Healthy mouths from India (SMART-OM), 256 people | 22% (18 to 28) |
| Are people with cancer sent to a dentist, for whatever reason? | China, Bangladesh and India, 42 people | 40 of 42 |

That last number is high because the app sends most people to a dentist: also 86% of the healthy people from India.

## What to watch out for

- **It has seen few photos:** 433 different ones of the 7 diseases. No dentist has checked their labels.
- **Nobody knows for whom it works worse.** Our own photos don't say how old people are, where they live or what
  colour their skin has. The tests used photos from China, Bangladesh and India only.
- **"Mouth cancer" and "oral cancer" are nearly a label for the place in the mouth,** so the app counts them together.
- **It partly learned the look of a collection.** It calls most photos of OralTriD lichen planus.
- **The heatmap is no arrow to the sore.** Its hottest piece is on it in 15% of the photos.
- **Photos that are sideways or heavily compressed make it worse** ([Phase 4](reports/evaluation.md), tested with the model
  before this one).

## Rights

- The model file is not public, because the rights of our own photos are unclear.
- DINOv2 is published under the Apache License 2.0. The other collections are credited in the [data card](DATA_CARD.md).

## Try it

On the internet: https://huggingface.co/spaces/MahmoudOsama20/mouth-photo-check. Visitors can use the model there, but they can't copy it.

On your own computer:

```bash
python -m oralcls.app                    # the page
python -m oralcls.safety my_photo.jpg    # the same answer without it
```

It needs the model in `outputs/ulcers/app/` and `outputs/safety/checks.npz`. [All commands](docs/REPRODUCE.md) has those that
make both.
