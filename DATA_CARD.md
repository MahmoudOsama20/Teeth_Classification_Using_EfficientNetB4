# Data card: Mouth and Oral Diseases (MOD) photos

What the training data is, where it comes from, and what it can and cannot support. The checks behind
these numbers are in [`reports/data_audit.md`](reports/data_audit.md).

## At a glance

- **7 conditions**, defined in `oralcls.constants`: canker sores, cold sores, gingivostomatitis, mouth
  cancer, oral cancer, oral lichen planus and oral thrush.
- **5,143 JPEG files, but only 434 distinct photos.** 4,621 files are pre-made augmented copies, and
  many photos were saved several times under different names.
- All files are 256x256. Photos with other proportions were squashed to a square.
- For cross-validation, 433 photos are used, in 403 groups. A group is every photo of the same person
  from the same shoot.

| Class | Files | Distinct photos | Groups |
|---|---:|---:|---:|
| Canker sores (CaS) | 789 | 60 | 54 |
| Cold sores (CoS) | 748 | 54 | 48 |
| Gingivostomatitis (Gum) | 600 | 58 | 53 |
| Mouth cancer (MC) | 880 | 70 | 68 |
| Oral cancer (OC) | 560 | 45 | 43 |
| Oral lichen planus (OLP) | 892 | 92 | 84 |
| Oral thrush (OT) | 655 | 54 | 53 |
| **Total used** | **5,124** | **433** | **403** |

## Source and rights

- Introduced by Rashid et al., "Mouth and oral disease classification using InceptionResNetV2 method",
  Multimedia Tools and Applications 83 (2024),
  [doi:10.1007/s11042-023-16776-x](https://doi.org/10.1007/s11042-023-16776-x). According to the
  paper, the photos come from dental clinics and from websites.
- The rights are unclear: the paper offers the data on request, and at least one photo carries an "all
  rights reserved" caption. Some photos show recognisable faces. This repository therefore shows no
  dataset photos: not in the README, the reports or the app examples.

## Labels

- File name prefixes set the class (`a`=CaS, `b`=CoS, `g`=Gum, `mc`=MC, `oc`=OC, `p`=OLP, `ot`=OT).
- Three photos had two labels. Two mouth cancer files (`mc_1232`, `mc_1267`) show the same photos as
  `oc_1244` and `oc_1239`, so they count as oral cancer. One photo labelled both canker sore and
  lichen planus (`a_147`, `p_1277`) was dropped. The decisions are in
  [`splits/label_overrides.csv`](splits/label_overrides.csv).
- No dentist has checked the labels. 19 photos look out of place to a non-specialist and are listed in
  the audit report. Their labels were not changed.

## Photos from other sources

Other teams published these collections. None of their photos is in this repository.

| Collection | Used for | Photos | Published by | Licence |
|---|---|---|---|---|
| [BMIOCD](https://data.mendeley.com/datasets/x4rkbb9zbk) | Testing only | 330 files of confirmed oral cancer and 470 without cancer (ulcers, benign tumours, cysts, healthy mouths), from Bangladesh. They show only 45 mouths, see below | Laila, Rahman and Islam, 2026, [doi:10.17632/x4rkbb9zbk.1](https://doi.org/10.17632/x4rkbb9zbk.1) | CC BY 4.0 |
| [OralTriD](https://zenodo.org/records/15702341) | Testing in Phase 4. Since Phase 5, the ulcers and lichen planus also for training | 293 of oral lichen planus, 227 of benign ulcers and 288 of leukoplakia, which is not one of our classes, from two hospitals in Shanghai | Cheng et al., 2025, [doi:10.5281/zenodo.15702341](https://doi.org/10.5281/zenodo.15702341) | CC BY 4.0 |
| [Autooral](https://github.com/wurenkai/HF-UNet-and-Autooral-dataset) | Testing only | 420 of ulcers from 80 people, 16 of the photos cancerous. The article names a hospital in Nanjing in one place and one in Shanghai in another, neither of them one of OralTriD's | Jiang et al., 2024, [doi:10.1038/s41598-024-69125-9](https://doi.org/10.1038/s41598-024-69125-9) | Not stated for the photos |

Some of our own photos come from websites, so a photo could be in both. Such photos would be found by
matching (`oralcls.outside`) and wouldn't count in the test. There are none in BMIOCD, OralTriD and Autooral.

**What the photos of OralTriD teach.** The lichen planus photos count as OLP. The benign ulcers are canker sores
and injuries, and nothing says which is which. So they only teach "this is not cancer" and get none of the
seven classes. The leukoplakia photos are never used for training.

**Which photos of OralTriD belong together.** The collection doesn't say which photos show the same person.
Matching alone misses most of them: it finds 80 of the 888 pairs of photos from the same day. So photos from the
same day, or with close numbers in their original names, stay in one fold too (`splits/oraltrid.csv`). For 40 of
the 227 ulcers neither is known.

**Where the sores are.** Autooral has a black and white picture of the sore for every photo, and OralTriD has outlines
drawn by hand. They are used to test what the model looks at ([Phase 6](reports/heatmaps.md)), never for training.
Three lichen planus photos of OralTriD (`OLP-n60`, `OLP-n147`, `OLP-n169`) also carry an outline that lies outside of
the photo, so it was drawn on another one. It is left out.

**Count the mouths in BMIOCD, not the files.** It is described as 800 original photos from four institutions.
The matching shows about 50 photos of 45 mouths, each there 13 to 19 times: turned, mirrored or stretched.
Copies of every mouth are in the folders of all four institutions, so these can't be compared with each
other. One mouth is labelled both cancer and no cancer.

## Known limits

- **Few photos.** One fold has about 9 oral cancer photos, so one photo more or less changes that
  recall by about 11 points. Report averages over the repeats, with their spread.
- **Mouth cancer and oral cancer are nearly a location label.** In this data, 42 of the 45 oral cancer
  photos show the tongue or the floor of the mouth, and only 3 of the 70 mouth cancer photos do. A
  model can separate the two classes without looking at the lesion. Medically the terms overlap.
- **No healthy mouths.** The data cannot teach a model to say that nothing is wrong.
- **Mixed sources.** Clinic photos, stock photos and web images differ in lighting, framing and
  processing. Some have borders, arrows, letters or a caption.
- **Unknown people.** There is no patient information, so groups were found from the images alone.
  Ages, skin tones and countries are not recorded, so fairness across them cannot be measured.

## Use

- Meant for screening research and education, on phone or clinic photos of the mouth.
- Not for diagnosis, and not for deciding whether a patient needs treatment.
- Train and score only with the folds in [`splits/splits.csv`](splits/splits.csv). The original
  Training, Validation and Testing folders share photos and must not be used.
