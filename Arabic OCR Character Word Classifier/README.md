# Arabic Handwritten Character & Word Reader

A document-AI pipeline for Arabic handwriting: **classical preprocessing and segmentation** (binarisation, deskew, connected components with Arabic-specific handling) feeding a **transfer-learned CNN** that classifies each letter, chained into a **right-to-left word reader** that is scored on word level (CER / WER / exact match), not only per letter. Built for *CSE381 Computer Vision, MSA University* (Project 14 of the capstone/portfolio catalog), including the word-reader stretch goal.

## Visual examples

The following character samples and training curves are taken from the accompanying
TensorFlow/Keras experiment notebook. They illustrate the datasets and that notebook's
training runs; they are **not outputs from the PyTorch implementation in this repository**.

![Arabic handwritten character samples from AHCD and Hijja2](assets/handwritten_character_samples.png)

**AHCD CNN training run (TensorFlow/Keras notebook):**

![AHCD CNN training and validation accuracy](assets/ahcd_cnn_accuracy.png)

**Hijja2 CNN training run (TensorFlow/Keras notebook):**

![Hijja2 CNN training and validation accuracy](assets/hijja2_cnn_accuracy.png)

The accuracy plots show training and held-out-split accuracy over epochs. The notebook
uses its supplied test split as `validation_data`; therefore, the plotted validation
accuracy should not be described as a separately tuned validation-set result.

## What goes beyond "train a CNN on AHCD"

| Idea | Why it matters |
|---|---|
| **A classical baseline first** (HOG + RBF-SVM) and a controlled model comparison: small CNN from scratch, ResNet-18 *scratch / frozen / fine-tuned*, MobileNetV3. | Shows whether ImageNet transfer learning actually helps on tiny glyphs, instead of assuming it does. |
| **Dot-aware error analysis.** Many Arabic letters differ only by dots (ب ت ث, ج ح خ, ...). Every report splits errors into *dot-only* confusions and *shape* errors. | Tells you where the errors are and how much a dedicated dot-verification stage could gain. |
| **One normalisation for training and inference.** Training images and segmented letters go through the same `normalize_glyph` (polarity, tight crop, centring, aspect ratio). | Avoids the classic train/serve mismatch that makes a 95% model fail on a real photo. |
| **Augmentation without flips.** Small rotation/shift/scale/shear on the GPU, deliberately no mirroring. | A mirrored Arabic letter is a different or invalid letter. |
| **Arabic-aware segmentation.** Dots (separate connected components) are glued back to their letters; letters are ordered right-to-left, line by line; word breaks come from a 1-D Otsu split of the gaps; letters touching through a thin neck are split at the narrowest column. | This is what turns a character classifier into a reader. |
| **Hybrid binarisation.** Sauvola (local) + a "very dark" global rule. | Plain Sauvola leaves thick strokes hollow; plain Otsu fails on uneven lighting. |
| **Your own test set in minutes** (`make_samples.py`): write the alphabet right-to-left, photograph the page, and the letter order labels it automatically. | The honest generalisation test: a writer, pen and camera the model has never seen. |
| **Word-level evaluation** (CER, WER, exact match). | The stretch goal asks for word accuracy, not just character accuracy. |

## Pipeline

```
photo -> grey -> light-background normalisation -> binarise (Sauvola+global) -> deskew (projection profile)
      -> connected components -> letters (dots attached; touching letters split) -> lines (top to bottom)
      -> letters right-to-left -> words (gap clustering)
      -> glyph normalisation (32x32) -> CNN (or HOG+SVM) -> letters -> text
```

## Data

| Dataset | What it is |
|---|---|
| **AHCD** (El-Sawy, Loey, El-Bakry, 2017) | 16,800 isolated letters from 60 writers, 28 classes (alef to yeh, no hamza), 32x32 grey; 13,440 train / 3,360 test; the writers of train and test are different people. Search Kaggle for *AHCD* by user `mloey1`, or use the author's GitHub repository `mloey/Arabic-Handwritten-Characters-Dataset`. |
| **Hijja** (Altwaijry & Al-Turaiki) | 47,434 letters from 591 children, 29 classes (adds isolated hamza), 32x32; the original also contains connected (initial/medial/final) forms. Needs `--classes` with its class order and `--format folder` or your own conversion. |
| **Your own samples** | `make_samples.py` (below). |

Check each dataset's licence on its download page and credit the authors in your report; do not commit the datasets (the `.gitignore` excludes `data/`).

For context only (published results, not ours): El-Sawy et al. report about 94.9% on AHCD, and Altwaijry & Al-Turaiki about 97% on AHCD and 88% on Hijja.

## Quick start (Windows PowerShell)

```powershell
pip install -r requirements.txt            # install PyTorch from pytorch.org first if you have a GPU
python -m pytest -q                          # logic tests (the PyTorch ones are skipped if torch is missing)
python train.py --selftest                   # 10 seconds: runs every model, the augmentation, save/reload on random data

python inspect_data.py --data C:\datasets\ahcd --format ahcd-csv          # CHECK orientation + class order first
python baseline.py     --data C:\datasets\ahcd --format ahcd-csv          # classical HOG+SVM baseline
python train.py --data C:\datasets\ahcd --model small_cnn
python train.py --data C:\datasets\ahcd --model resnet18 --mode scratch
python train.py --data C:\datasets\ahcd --model resnet18 --mode frozen
python train.py --data C:\datasets\ahcd --model resnet18 --mode finetune
python train.py --data C:\datasets\ahcd --model mobilenet_v3_small --mode finetune
```

`inspect_data.py` prints glyphs as text art: class 0 must look like a tall vertical stroke (alef). If the images are transposed or the class order is off, you will see it immediately. The pretrained models download ImageNet weights on first use (internet needed); `--mode scratch` needs none. On Colab: clone the repo, `pip install -r requirements.txt`, and run the same commands with a GPU runtime.

Each training run writes `runs/<name>/` with `model.pt`, `metrics.json`, `report.txt` (per-class precision/recall, most frequent confusions, dot-only share), `confusion.csv`, `history.csv`. The test set is used once, with the checkpoint that had the best validation accuracy.

### Test on your own handwriting

Write the alphabet from alef to yeh, **right to left, letters separated**, one alphabet per line (3-5 lines per page), photograph the page, then:

```powershell
python make_samples.py photos\page1.jpg photos\page2.jpg --out data\mine --writer salama
python evaluate.py --checkpoint runs\resnet18_finetune\model.pt --folder data\mine
python baseline.py --data C:\datasets\ahcd --format ahcd-csv --eval-folder data\mine
```

Lines that do not contain exactly 28 letters are reported and skipped (a detached dot, touching letters, a stray mark): rewrite them more carefully. More writers make a better test.

### Read words and report word-level accuracy

Write words with the letters **separated**, one or more words per image. List the true text in `words.csv` (UTF-8, columns `file,text`):

```powershell
python read_text.py data\words --checkpoint runs\resnet18_finetune\model.pt --labels data\words\words.csv --save-vis results\vis
```

It prints CER, WER and exact-match accuracy and writes the recognised text to `results\reading.csv` (UTF-8: open in VS Code or Excel; many Windows consoles show Arabic incorrectly). `--save-vis` draws the boxes and predicted letter names on the page so you can see which letter failed.

## Results

### Current PyTorch repository implementation

The model comparison below belongs to the code in this repository. No training-run
artifacts (`runs/<name>/metrics.json`) or verified metrics for these PyTorch models
were included in the supplied project archive, so these results are intentionally
marked as not yet measured.

### Results recorded in the separate TensorFlow/Keras notebook

The uploaded notebook contains a different implementation from this repository. It uses
TensorFlow/Keras and a different set of models. The values below are transcribed from
the notebook's saved outputs and are included as historical experimental results, not
as results for the PyTorch code above.

| Notebook experiment | Dataset / split | Recorded metric | Value |
|---|---|---|---:|
| K-nearest neighbors (7 neighbors) | AHCD test split | Accuracy | 51.32% |
| CNN | AHCD split passed as `validation_data` | Best recorded accuracy | 92.32% (epoch 429) |
| CNN | Hijja2 split passed as `validation_data` | Best recorded accuracy | 84.84% (epoch 121) |

**Interpretation notes:**

- The KNN accuracy is printed directly by `accuracy_score` against the AHCD test labels.
- For both CNN runs, the notebook passes the test split to Keras as `validation_data`.
  The values are therefore the highest recorded accuracy on that supplied held-out split,
  not an independent final evaluation after model selection.
- The notebook's dense neural-network run on Hijja2 reports `NaN` loss values and is
  excluded from the results table.
- These notebook metrics must not be used to populate the PyTorch model comparison table:
  the frameworks, architectures, training code, and experiment configurations differ.
- The notebook does not provide word-level CER, WER, or exact-match results. Those
  metrics remain unreported.

## Validation status

The following checks were recorded for the repository during its preparation:

- `python -m pytest -q`: 21 tests passed.
- `python train.py --selftest`: `SELFTEST OK`.

The self-test exercises model and checkpoint plumbing with synthetic tensors. It does
not measure recognition accuracy on real Arabic handwriting. The TensorFlow/Keras
notebook experiments documented above are separate from these repository checks.

## Limitations

- **Letters must be written separately** (or be isolated characters). Cursive, joined script forms one connected component per sub-word, and cutting it into letters is a different (hard) problem. A sequence model (CRNN with CTC) is the usual answer and is listed under future work.
- Isolated-letter datasets (AHCD) do not cover the **initial / medial / final forms** letters take inside words.
- Letters that touch are split only when joined by a **thin neck**; two thick overlapping letters stay merged.
- Dots that are detached far from their letter are discarded as noise; hamza and other marks above a letter are merged into it.
- AHCD has no hamza; the 28-class model cannot output it.
- ImageNet pre-training is not guaranteed to help on 32x32 glyphs: that is exactly what the scratch / frozen / fine-tuned comparison measures.
- Accuracy on AHCD's own test set (different writers, same scanning conditions) will be higher than on your photos.

## Future work

- A dot-verification stage (count and position of dots) if the dot-only share of errors is large.
- CRNN + CTC word recognition for joined script, trained on a word-level dataset.
- Positional-form classes (Hijja's original shapes) for letters inside words.
- Grad-CAM / occlusion maps to show which part of a letter the model uses.
- A small web demo (upload a photo, get the text).

## Project structure

```
arabic-ocr/
├── train.py            # CNN training (+ --selftest)
├── baseline.py         # HOG + SVM classical baseline
├── evaluate.py         # test set or your own samples
├── read_text.py        # photo -> text, CER / WER / exact match
├── make_samples.py     # photos of the alphabet -> labelled samples
├── inspect_data.py     # dataset sanity check (text-art glyphs)
├── src/
│   ├── preprocess.py   # binarise, deskew, glyph normalisation
│   ├── segment.py      # components, dots, lines, right-to-left, words
│   ├── reader.py       # page -> text
│   ├── data.py         # AHCD CSV and folder loaders
│   ├── models.py  augment.py  infer.py   # PyTorch
│   ├── baseline.py     # HOG + SVM
│   ├── metrics.py  report.py  labels.py
└── tests/
```

## License

MIT (code). Datasets have their own licences.
