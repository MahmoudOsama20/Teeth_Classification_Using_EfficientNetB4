# Where the model looks (Phase 6)

The app should show which parts of a photo led to its answer. A heatmap can do that, but many heatmaps look
convincing and mean little ([Adebayo et al.](https://arxiv.org/abs/1810.03292),
[Arun et al.](https://arxiv.org/abs/2008.02766)). So this phase asks two questions:

1. Can a heatmap be trusted enough to show it in the app?
2. Does the model of [Phase 5](ulcers.md) look at the sore, or did it only learn the look of a collection?

Three rules, fixed before the tests, decide what the app uses. The tables come from the answers in
[`predictions/heatmaps/`](predictions/heatmaps/): `python -m oralcls.heatmap_rules`. The "new model" is the one that
the app has had since Phase 5, the "earlier model" is the one before it.

## Main findings

1. **All three rules hold.** So the app gets a Grad-CAM heatmap and keeps the model of Phase 5.
2. **The heatmap shows what the answer depends on.** Without its hottest fifth, the model is 34% sure of its answer
   instead of 60%. Without the hottest fifth of another person's heatmap, it is still 57% sure.
3. **The sore counts.** If the sore is left out, a third of the answer moves to other diseases on average. If the same
   place is left out in a photo that has no sore there, 3% does.
4. **But the heatmap does not point at the sore.** Its hottest piece is on the sore in 15% of the photos, hardly more
   often than by chance (11%). When the cancer alarm goes off, it is 40%.
5. **A photo without its sore is mostly called lichen planus:** 71% of the photos of Autooral. A healthy mouth would
   probably get this answer too. In BMIOCD most mouths without cancer show no sore that a non-specialist can see, and
   10 of the 22 get it, more than any other answer ([Phase 5](predictions/ulcers/outside/bmiocd.csv)).
6. **In OralTriD the new model doesn't need the sore for this answer.** It calls 89% of the leukoplakia photos there
   lichen planus, and 96% if the sore is left out. So it did learn the look of this collection too.

## What this means for the app

- **The heatmap is Grad-CAM** (`configs/app.yaml`). Under it stands: "What is still in colour is what the model used,
  not where a disease is. This is not a diagnosis."
- **The app has to notice when there is no sore,** before it names a disease. That belongs to the safety layer
  (Phase 7). Testing it takes photos of healthy mouths, and the collections used here have hardly any.
- **"Lichen planus" keeps sending people to a dentist,** as decided in Phase 5. The mouths with cancer that lost their
  alarm all get this answer.
- **A later model should learn more than one disease from a collection.** From OralTriD it learned only lichen planus,
  because the ulcers there just taught "this is not cancer". So the look of these photos became a sign of lichen planus.

## Can a heatmap be trusted?

The first two rules, set before the tests. "Clearly" means that the whole 95% range is on one side.

1. **It shows what the model learned.** With the numbers of the network shuffled, the heatmap has to become another
   one: the rank correlation of the two is weaker than 0.5.
2. **It points at what matters in this photo.** Without its hottest fifth, the model gets clearly less sure of its
   answer than without the hottest fifth of another person's heatmap.

| Heatmap | Agrees with a shuffled network | Rule 1 | Effect | Rule 2 |
|---|---:|---:|---:|---:|
| Patch map | 0.25 (0.23 to 0.28) | yes | +17.6 points (+15.0 to +20.2) | yes |
| Grad-CAM | 0.22 (0.20 to 0.24) | yes | +23.2 points (+20.7 to +25.7) | yes |
| Hiding parts (yardstick) |  |  | +35.3 points (+32.9 to +37.7) |  |

**By the rules, the app uses: Grad-CAM.** If both pass, the bigger effect wins, here by 5.6 points (3.3 to 8.2).

How sure the model is of its answer:

![How sure the model is without the hottest fifth of a photo, for three heatmaps](figures/heatmaps.png)

| Heatmap | As it is | Without its hottest fifth | Without that of another person | Without a random fifth |
|---|---:|---:|---:|---:|
| Patch map | 60% (57 to 63) | 39% (35 to 43) | 57% (53 to 60) | 58% (55 to 62) |
| Grad-CAM | 60% (57 to 63) | 34% (30 to 38) | 57% (54 to 60) | 58% (55 to 62) |
| Hiding parts (yardstick) | 60% (57 to 63) | 22% (18 to 25) | 57% (53 to 60) | 58% (55 to 62) |

- **Three heatmaps.** The model cuts a photo into 18 x 18 pieces, and a heatmap says how much each of them speaks for
  the answer.
  - *Patch map*: one half of the last layer adds up what the pieces say, so the share of each can be read off. That
    costs nothing. The other half gets a summary of the whole photo, which is missing in the map.
  - *Grad-CAM*: the best-known way ([Selvaraju et al.](https://arxiv.org/abs/1610.02391)), at the last block.
  - *Hiding parts*: leaves out 81 parts one after the other and sees how much less sure the model gets. That takes too
    long for an app, so it is only the yardstick. Grad-CAM reaches two thirds of its effect.
- **The photos.** One of each of 125 people: 80 of Autooral and 45 mouths of BMIOCD. No model learned from them.
- **What is compared.** The model loses the hottest fifth of the photo's own heatmap, or that of the heatmaps of five
  other people. A heatmap that always marks the middle would not pass, because that of another person would do as well.
- **Parts are really left out.** The network works with any number of pieces, so nothing has to be painted over. A
  photo with black holes looks strange, and that alone can change an answer
  ([Jain et al.](https://arxiv.org/abs/2204.08945)). Without a random fifth, the model stays about as sure as before.
- **The heatmap depends on the answer.** For the second most likely answer, Grad-CAM marks rather the opposite places:
  the rank correlation is -0.32 (-0.37 to -0.27).

## Does the sore count?

The third rule: the place of a sore is left out in two photos, one with the sore and one of somebody else who has no
sore there. The answer has to change more where the sore is: clearly more often than by chance (50%), and not clearly
less often than with the earlier model.

| In how many pairs of photos | Earlier model | New model | Change | Rule 3 |
|---|---:|---:|---:|---:|
| The answers change more where the sore is | 98% (96 to 100) | 97% (94 to 99) | -0.9 points (-3.1 to +0.6) | yes |

**By the rules, the new model is used.** If the rule had failed, the app would have gone back to the earlier one.

How much of the answer moves to other diseases, on average. The seven percentages of a photo add up to 100%.

| Model | Without the sore | Without the same place, no sore there |
|---|---:|---:|
| Earlier model | 32% (27 to 36) | 4% (4 to 4) |
| New model | 34% (29 to 38) | 3% (3 to 4) |

- **The pairs.** 1,641 pairs from 384 of the 420 photos of Autooral. For the other 36 there is no photo of somebody else
  whose sore is elsewhere. In a pair, both places are left out in both photos. So neither the photo nor the place
  can explain a difference.
- **Where the sores are** comes with the photos: Autooral has a black and white picture of the sore for each of them.

## Does the heatmap point at the sore?

Mostly not. How often the hottest piece of a photo of Autooral is on the sore:

| Heatmap | Hottest piece on the sore | That of another person |
|---|---:|---:|
| Patch map, earlier model | 10% (6 to 16) | 9% (8 to 12) |
| Grad-CAM, earlier model | 13% (9 to 18) | 10% (8 to 13) |
| Patch map, new model | 8% (5 to 11) | 9% (7 to 11) |
| Grad-CAM, new model | 15% (11 to 21) | 11% (9 to 14) |

The same for the heatmap of the app, by what the model says:

| The model says | Photos | Hottest piece on the sore | That of another person |
|---|---:|---:|---:|
| Cancer (alarm) | 42 | 40% (23 to 61) | 16% (8 to 27) |
| Canker sores | 170 | 13% (6 to 21) | 8% (6 to 11) |
| Lichen planus | 163 | 7% (2 to 15) | 10% (7 to 14) |
| Something else | 45 | 27% (10 to 45) | 17% (9 to 26) |

- **A heatmap shows what speaks for the answer, and the sore doesn't always do that.** None of these photos shows
  lichen planus. If the model says so anyway, the ulcer is hardly the reason, and the heatmap marks other places.
- **With a cancer alarm the hottest piece is on the sore more often:** 40% against 16%. These are only 42 photos of 28
  people.
- **For canker sores the hottest piece is mostly somewhere else too,** although nearly all of these 170 answers are
  right.

## What does the model say without the sore?

| Photos of | Model | Called lichen planus | Without the sore | Same first answer without it | Cancer alarm | Without the sore |
|---|---:|---:|---:|---:|---:|---:|
| Autooral: all (420) | Earlier | 32% (23 to 41) | 58% (51 to 65) | 60% (53 to 67) | 22% (16 to 29) | 16% (10 to 21) |
| Autooral: all (420) | New | 40% (29 to 51) | 71% (64 to 78) | 57% (50 to 65) | 10% (6 to 15) | 8% (5 to 12) |
| OralTriD: benign ulcers (227) | Earlier | 9% (5 to 14) | 14% (9 to 21) | 81% (75 to 87) | 56% (46 to 65) | 48% (39 to 55) |
| OralTriD: leukoplakia (288) | Earlier | 35% (28 to 42) | 42% (36 to 49) | 69% (63 to 75) | 54% (47 to 60) | 39% (33 to 44) |
| OralTriD: leukoplakia (288) | New | 89% (85 to 93) | 96% (93 to 99) | 91% (88 to 95) | 5% (2 to 8) | 1% (0 to 2) |
| OralTriD: lichen planus (293) | Earlier | 67% (60 to 73) | 51% (44 to 56) | 72% (67 to 77) | 24% (19 to 30) | 32% (26 to 38) |

The new model learned from the ulcers and the lichen planus photos of OralTriD, so there it was only asked about the
leukoplakia.

- **The photos of OralTriD are small JPEG copies here,** because the original 2.9 GB don't fit on the computer of these
  tests. So the numbers with the sore are not those of the earlier reports. The alarm of the earlier model goes off
  for 56% of the ulcers instead of [49%](evaluation.md), for example. Both columns of a pair come from the same copies.
- **Without the sore, lichen planus takes over.** In Autooral it goes from 40% to 71% with the new model, and from 32%
  to 58% with the earlier one. There is no class for a healthy mouth, so this seems to be the answer that is left if
  nothing stands out.
- **For the leukoplakia of OralTriD the sore hardly matters to the new model.** 91% of the photos keep their first
  answer without it. The earlier model called 35% of them lichen planus. The 94% in the report of [Phase 5](ulcers.md)
  come from the models of the cross-validation, the 89% here from the one model of the app.
- **The false alarms of the earlier model didn't need the sore either.** Without the ulcer, 48% of the ulcer photos of
  OralTriD still set off its cancer alarm, against 56% with it.
- **One clue is a tool.** A yellow plastic tool that holds the cheek can be seen in 41% of the lichen planus photos of
  OralTriD, 28% of the leukoplakia and 6% of the ulcers. In the leukoplakia photos with this tool, the new model gives
  lichen planus 91% on average, and 84% if the tool is left out. The same place in photos without the tool makes no
  difference. So the tool counts a little, but 95% of these photos are still called lichen planus without it
  (`python scripts/cheek_retractor.py`).

## The five mouths with cancer that lost their alarm

In BMIOCD the new model no longer raises the alarm for 5 of 22 mouths with cancer ([Phase 5](ulcers.md)). Does it look
at the same place and only give it another name? This collection has no outlines of the sores. So "the place" is the
hottest fifth of the earlier model's heatmap for cancer.

| Mouths with cancer | Number | The new model says | Hottest fifth in common | Sure of it | Without the place where the earlier model sees cancer | Without that place of other mouths |
|---|---:|---:|---:|---:|---:|---:|
| Both raise the alarm | 10 | cancer | 48% | 73% | 60% | 72% |
| Only the earlier model does | 5 | oral lichen planus | 25% | 56% | 55% | 54% |
| None does | 7 | gingivostomatitis, oral lichen planus | 26% | 63% | 56% | 62% |
| Lost mouth 1 | 1 | oral lichen planus | 14% | 55% | 65% | 54% |
| Lost mouth 2 | 1 | oral lichen planus | 11% | 57% | 72% | 54% |
| Lost mouth 3 | 1 | oral lichen planus | 26% | 64% | 59% | 64% |
| Lost mouth 4 | 1 | oral lichen planus | 15% | 35% | 35% | 35% |
| Lost mouth 5 | 1 | oral lichen planus | 58% | 67% | 44% | 65% |

- **In four of the five it looks elsewhere.** Its hottest fifth shares 11% to 26% with the place where the earlier model
  sees cancer. By chance it would be 20%. Without this place it stays about as sure of lichen planus, or gets even
  surer.
- **In the fifth it uses the same place** and calls it lichen planus.
- **In the ten mouths where both raise the alarm,** the two models share 48%, and the new one gets less sure without the
  place.

## What this doesn't show

- **That a heatmap is complete.** The slow yardstick finds places that matter more.
- **That the places make sense.** No dentist has looked at the heatmaps.
- **What happens with photos from a phone.** The photos of Autooral are cropped close to the sore, which still touches
  only a tenth of the pieces on average.
- **Much about cancer.** Autooral has 16 cancer photos of 9 people, BMIOCD 22 mouths.
- **Anything about cold sores, gingivostomatitis and thrush.** The collections with outlines don't have them.

The rules were not changed after the first test. The table by answer, the photos of Autooral without the sore and the
look at the tool were added later, after the first results. No rule depends on them.
