# app/

The example photos of the app, and in `space/` the files that only the page at Hugging Face needs. The code is in
`src/oralcls/app.py` and its words in `src/oralcls/app_words.py`:

```bash
pip install -e ".[app]"
python -m oralcls.app            # then open http://127.0.0.1:7860
python -m oralcls.app --wifi     # also for a phone in the same Wi-Fi
```

It needs the trained model, see [all commands](../docs/REPRODUCE.md). `python scripts/publish_space.py` puts the page on the
internet.

The photos in `examples/` come from Wikimedia Commons and were made smaller. They keep their own licences, the MIT licence
of the code is not for them:

| Photo | Shows | By | Licence |
|---|---|---|---|
| `canker_sore.jpg` | Canker sore | [Abdullah Alamri](https://commons.wikimedia.org/wiki/File:My_Sore.jpg) | Public domain |
| `cold_sore.jpg` | Cold sore | [Metju12](https://commons.wikimedia.org/wiki/File:Herpes_labialis.jpg) | Public domain |
| `lichen_planus.jpg` | Lichen planus | [Syed Wali Peeran](https://commons.wikimedia.org/wiki/File:Lichen_planus-intra_oral_lesion.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| `thrush.jpg` | Oral thrush | [Klaus D. Peter, Gummersbach, Germany](https://commons.wikimedia.org/wiki/File:Mykose2.jpg) | [CC BY 3.0 DE](https://creativecommons.org/licenses/by/3.0/de/deed.en) |

Pictures in this repository that show these photos keep the same licences: `app.gif`, `app.png` and `augmentation.jpg` in
`reports/figures/`.
