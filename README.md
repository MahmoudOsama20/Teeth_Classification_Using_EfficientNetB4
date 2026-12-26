# 🦷 Mouth photo check

[![Tests](https://github.com/MahmoudOsama20/mouth-photo-check/actions/workflows/ci.yml/badge.svg)](https://github.com/MahmoudOsama20/mouth-photo-check/actions/workflows/ci.yml)

Add a photo of a sore in the mouth or on the lips. The app says which of 7 diseases it could be, what it looked at, and
when to see a dentist. In English and Arabic, on a phone or a computer.

### ▶ [Try it in your browser](https://huggingface.co/spaces/MahmoudOsama20/mouth-photo-check)

> [!IMPORTANT]
> **This is a research demo, not a medical service, and its answer is not a diagnosis.** For people it had never seen, it
> named the right disease in 7 of 10 photos. It misses about a third of the cancer photos, and it can't tell that a mouth is
> healthy. See a dentist or a doctor about a sore that lasts longer than 3 weeks, a lump, or a red or white patch,
> whatever the app says.

<p align="center">
  <img src="reports/figures/app.gif" width="340" alt="The app on a phone: pick a photo, tap on the sore, read the answer in English and in Arabic">
</p>

## The same model: 99% or 48%?

This began as a training project at Cellula Technologies. Its best model scored 96.5% on the test photos, and that number
meant nothing. The dataset has 5,143 files, but they show only **434 different photos**. The others are changed copies, and
they were made before the photos were divided into training and test. So every one of the 1,028 test files shows a photo
that the model had already learned from.

How much does that matter? The same small network, tested in both ways:

| Tested on | Score |
|---|---:|
| the old test files | **99%** |
| people that it had never seen | **48%** (43 to 52) |

So everything was built again. All photos of one person now stay on the same side, and every score below is for people that
the model had never seen. More: [how the copies were found](reports/data_audit.md) and
[the first honest scores](reports/baseline.md).

## How good is it now?

| Model | Score |
|---|---:|
| Guessing | 14% |
| A small network, built from scratch | 49% (45 to 52) |
| DINOv2, a network that already knows millions of other pictures, with a simple classifier on top | 62% (58 to 66) |
| The same network, trained further on these photos | 70% (67 to 74) |
| **The one in the app,** which also learned from harmless ulcers of another collection | **69%** (66 to 73) |

The score is macro-F1, a mean over the 7 diseases. In brackets is the range in which the true value probably lies (95%).
The last step made it no better at naming a disease, but it gives fewer false cancer alarms.

**Cancer is what matters most, and it is the weak point.** What the cancer alarm did with photos from collections that the
model never learned from:

| Photos from | Of | The alarm went off for |
|---|---|---:|
| Bangladesh | 22 mouths with cancer | 10 |
| China | 9 people with cancer | 7 |
| India | 11 people with cancer | 86% (68 to 100) |
| China | harmless ulcers | 8% (4 to 11) of the photos |
| India | 256 healthy people | 22% (18 to 28) |

Other answers send people to a dentist too. With them, 40 of these 42 people with cancer are told to see one. But so are most
others, also 86% of the healthy people from India. The [model card](MODEL_CARD.md) says more.

## How it was tested

- **The rules came first.** What a result had to be, and what happens if it isn't, was written down before each test. Two of
  four safety checks broke their rules, so they are not in the app.
- **Photos from other countries,** each answered once by every model.
- **Bad photos.** Very blurry ones bring the score down from 70% to 53%, so the app asks for another one. Photos that lie on
  their side (60%) or are heavily compressed (55%) hurt too. Dark or yellow ones hardly do. This was tested with the model
  before the current one.
- **Does it look at the sore?** Without the sore, a third of the answer moves to other diseases. Without the same place in a
  photo that has no sore there, 3% does. But its heatmap doesn't point at the sore, and the app says so.

| Report | What it answers |
|---|---|
| [Data audit](reports/data_audit.md) | What do the 5,143 files really show? |
| [Baseline](reports/baseline.md) | How good is a small network, honestly? |
| [Models](reports/models.md) | Which network is the best one? |
| [Evaluation](reports/evaluation.md) | Does it work on photos from elsewhere, and on bad ones? |
| [Ulcers](reports/ulcers.md) | Can it learn to give fewer false cancer alarms? |
| [Heatmaps](reports/heatmaps.md) | What does it look at? |
| [Safety](reports/safety.md) | When should it name no disease? |
| [App](reports/app.md) | Does the page do what the tested code does? |
| [Online](reports/online.md) | Does the page on the internet do it too, and are photos deleted? |

## What it can't do

- **It knows 7 diseases and nothing else.** Any other one gets one of these names, mostly lichen planus.
- **It has seen few photos,** 433 different ones of these diseases, and no dentist has checked their labels.
- **Nobody knows for whom it works worse.** The photos don't say how old people are, where they live or what colour their
  skin has.
- **Photos that people take at home are not tested.** Nearly all photos of the tests come from clinics.

## How it works

```mermaid
flowchart TD
    A["A photo, and a tap on the sore"] --> B{"Is it sharp?"}
    B -- no --> C["Please take the photo again"]
    B -- yes --> D["The network divides 100%<br>between 7 diseases"]
    D --> E{"Do the two kinds of cancer<br>get more than 37.6%?"}
    E -- yes --> F["Please see a dentist<br>or a doctor soon"]
    E -- no --> G{"Does the first one<br>get at least 58.4%?"}
    G -- no --> H["Not sure. What it could be,<br>and please see a dentist"]
    G -- yes --> I["The name of the disease,<br>with advice"]
```

The network is [DINOv2](https://github.com/facebookresearch/dinov2) small, fine-tuned in PyTorch on Kaggle. The page is made
with Gradio. Photos are deleted after 15 minutes at the latest.

| In the data | Disease |
|---|---|
| `CaS` | Canker sores |
| `CoS` | Cold sores |
| `Gum` | Gingivostomatitis |
| `MC`, `OC` | Mouth cancer and oral cancer. The app counts them as one, because they differ mostly in the place in the mouth |
| `OLP` | Oral lichen planus |
| `OT` | Oral thrush |

## What the training project asked for

| Asked for | Where it is |
|---|---|
| Normalization and augmentation | [`transforms.py`](src/oralcls/data/transforms.py) |
| Photos before and after | the first picture below |
| How the classes are distributed | the second picture below |
| A model built from scratch | [`small_cnn.py`](src/oralcls/models/small_cnn.py), with its [scores](reports/baseline.md) |

![Four photos before the training, normalized, and in four changed versions](reports/figures/augmentation.jpg)

![Image files and different photos of each disease](reports/figures/class_distribution.png)

## Run it yourself

```bash
git clone https://github.com/MahmoudOsama20/mouth-photo-check.git
cd mouth-photo-check
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -e ".[dev,data]"
pytest
```

The trained model is not public, because the rights to the photos that it learned from are unclear. If you have the photos, you
can train it yourself with the free graphics cards of Kaggle: [all commands](docs/REPRODUCE.md). Then `python -m oralcls.app`
opens the page on your own computer.

## What is where

```
src/oralcls/     the Python package: data, models, training, tests, heatmap, checks and the app
configs/         every setting, one file for each question
splits/          which photo belongs to which person and fold, and every decision about it
reports/         what was found, with the answers of every model as CSV files
app/             the example photos, and the files for the page at Hugging Face
notebooks/       start the training on Kaggle
scripts/         put the page on the internet, and check it there
tests/           run on GitHub after every change
docs/            all commands, in the order of the work
legacy/          the first version, with the 96.5% that meant nothing and wrong names for the diseases
```

## Photos, credits and licence

- **The photos of the diseases** come from the Mouth and Oral Diseases dataset by
  [Rashid et al., 2024](https://doi.org/10.1007/s11042-023-16776-x). None of them is shown here or in the app. The
  [data card](DATA_CARD.md) describes them, and credits the collections from other countries.
- **The photos on this page** are by [Abdullah Alamri, Metju12, Syed Wali Peeran and Klaus D. Peter](app/README.md) and come
  from Wikimedia Commons. They keep their own licences.
- **The code** has the [MIT licence](LICENSE).
