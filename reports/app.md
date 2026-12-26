# The app (Phase 8)

A page where people add a photo, tap on the sore and get an answer, in English and Arabic, on a computer and on a phone.
It runs with one command, `python -m oralcls.app`. How it does on the internet is in the [next report](online.md). Six rules
were fixed before the app was built. All six hold.

![Three steps in the app: add a photo, tap on the sore, read the answer](figures/app.png)

## What people see

1. **A photo.** They take one, choose one, or pick one of four examples.
2. **A tap on the sore.** The check that should notice photos without a sore failed its test ([Phase 7](safety.md)), so people
   point at it themselves. Who presses "I can't see one" gets no disease and no cancer alarm. The app then says that it can't tell
   whether a mouth is healthy, and when to see a dentist.
3. **The answer:** take the photo again, see a dentist soon, not sure, or the name of a disease, with advice.
4. **What is behind it,** for those who want to know: what else it could be, the heatmap, and how often the app is right.

## The rules

They are about the app, not about the model. `python scripts/check_app.py` checks them the way a browser talks to the app, with
two processor cores.

| Rule | Result |
|---|---|
| 1. The page gives the same answers as the tested code | 100 of 100 photos, 20 of them with 12 megapixels and lying on their side |
| 2. When the cancer alarm goes off, "see a dentist soon" is at the top | 38 of 38 alarms |
| 3. An answer takes at most 5 seconds with two cores | 1.7 seconds at most, 0.5 in the middle |
| 4. After 15 minutes no photo is left on the disk, and the page talks to no other server | None of 414 files was left, no other server |
| 5. Every step works on a phone in both languages without scrolling sideways | Yes, looked at with a screen of 375 pixels in a browser on a computer |
| 6. A PDF, a broken file or a giant photo gets a friendly message | Yes, 7 of 7 bad files. Above 50 MB the message is only in English |

- **Most of the 100 photos are from our own collection, so they say nothing about how good the model is.** It learned from them. The
  [model card](../MODEL_CARD.md) says how good it is.
- **A very blurry photo is sent back before the cancer alarm is asked,** as in the tested code.
- **Nobody gets other files out of the app.** The model, the settings and the code were asked for in 30 ways, and refused.

## Decisions

- **The tap changes nothing in the answer.** The model gets the whole photo, because all tests were done like that.
- **The check for a mouth is back as a remark.** It broke its rule in Phase 7, because it would have hidden warnings. Now "This
  doesn't look like a mouth to me. If it is one, the answer counts" stands below the answer and never changes it.
- **The examples come from Wikimedia Commons, not from our own photos,** whose rights are unclear. All candidates were compared
  with those that the model learned from. Two of the first four choices were among them, and so were both usable photos of cancer that
  were found. So there is no example of cancer.
- **The examples were picked before the app had answered them.** It names three of the four as the photographer does, and isn't
  sure about lichen planus.
- **Photos are private.** They are in a folder of their own. The app looks every minute and deletes those older than 10 minutes, and
  all of them when it is stopped with Ctrl+C. If its window is closed or the computer is switched off, the last ones stay until the
  next start. Gradio's own way to delete photos left 305 pictures in the first check of rule 4, so the app does it itself.
- **The app asks no other server anything.** Only the very first start gets a file from Hugging Face, the pretrained network (85 MB).
  Before a repair it also asked there at every start whether the file was still the newest. The first checks of rule 4 missed that,
  because they ran in offline mode and looked only while photos were answered. Now they watch from the start.

## What this doesn't show

- **How it does on a real phone.** The camera button can only be tried there.
- **How many people tap on something normal.** They still get an answer, and in our test about one in five healthy people got a
  cancer alarm.
- **Whether the Arabic is right in medical terms.** No doctor has read it.
