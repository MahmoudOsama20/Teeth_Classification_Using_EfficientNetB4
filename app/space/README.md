---
title: Mouth photo check
emoji: 🦷
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12.12"
app_file: app.py
short_description: Research demo for photos of sores in the mouth
license: mit
models:
  - timm/vit_small_patch14_dinov2.lvd142m
preload_from_hub:
  - timm/vit_small_patch14_dinov2.lvd142m model.safetensors
---

# Mouth photo check

For a photo with a sore, a patch or a lump on it, in the mouth or on the lips. The app says what it could be and when to
see a dentist, in English and in Arabic.

**This is a research demo, not a medical service, and its answer is not a diagnosis.** It makes mistakes and misses
cancer. See a dentist or a doctor about a sore that lasts longer than 3 weeks, a lump, or a red or white patch, whatever
the app says.

- Your photo goes to a computer at Hugging Face. It is deleted there after 15 minutes at the latest. It is not kept or
  sent on.
- How the app was built and tested, with all numbers: https://github.com/MahmoudOsama20/mouth-photo-check
- The code has the MIT licence. The four example photos come from Wikimedia Commons and keep their own licences, see
  `examples/examples.yaml`.
