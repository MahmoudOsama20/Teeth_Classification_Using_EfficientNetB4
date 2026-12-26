# The page on the internet (Phase 9)

The [app](app.md) as a [page at Hugging Face](https://huggingface.co/spaces/MahmoudOsama20/mouth-photo-check). It is the same
code and the same model. Six rules were fixed before the page was there. Only its owner can open it until all six hold.

## The rules

`python scripts/check_space.py` checks what a program can check, the way a browser talks to the page. It asks about 100 photos of
[OralTriD](https://zenodo.org/records/15702341) (CC BY 4.0), never about our own.

| Rule | Result |
|---|---|
| 1. The page gives the same answer as the app on our computer for 100 photos, and no number differs by more than 1 point | 100 of 100 photos. None of the 600 numbers differs |
| 2. An answer takes at most 10 seconds while the page is awake, also when no graphics card is free | 3.6 seconds at most, 1.4 in the middle, with the way through the internet. It needs no graphics card |
| 3. 15 minutes after a visit the photo is gone. The page says where photos go, and nobody can copy the model | None of 306 files was left. It says so in both languages. 11 private files were asked for and refused, and so was the model |
| 4. It works on a real phone with mobile data, with its camera and in both languages | Open. It takes somebody with a phone |
| 5. The first page of the project is honest: every number is in a report, the limits are at the top, all links work | Yes. Every number was looked up, and a test follows the links between the pages after every change |
| 6. Nothing private can be seen: no photo of the dataset, no password, no model file | Yes. The page has only the files that it needs. No commit of the project has such a photo, a password or a model |

**The 100 photos say nothing about how good the model is.** It learned from some of them. They only show that both places give the
same answer. The [model card](../MODEL_CARD.md) says how good it is.

## Decisions

- **No graphics card.** The free place at Hugging Face lends one for seconds, but visitors have to wait for it and get only a few
  minutes a day. The model is small enough for the processor. The place only starts with a function for a graphics card, so
  there is one that does nothing (`app/space/app.py`).
- **The model can be used, not copied.** It is in a private folder at Hugging Face, which the page opens like a folder of its own. No
  password is stored in the page.
- **Private first.** Only its owner can open the page until the rules hold.
- **The page sleeps after two days without visitors.** The next one waits until it has started again.

## What this doesn't show

- **How it does with many visitors at once.** All photos of the check came one after another. Up to 100 visitors can wait in
  line.
- **What Hugging Face itself keeps,** for example the addresses of visitors. The photos are deleted by the app.
