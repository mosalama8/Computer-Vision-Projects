# Egyptian Crop Leaf-Disease Classifier

A student capstone comparing a classical computer-vision pipeline with transfer learning for tomato leaf-disease classification. The project is designed to be reproducible, beginner-friendly, and honest about the limits of benchmark results.

## Project overview

This project compares:

1. **Classical baseline:** HSV colour histograms + Local Binary Pattern (LBP) texture features + k-Nearest Neighbours (kNN).
2. **Transfer learning:** a pretrained ResNet18 model with a frozen feature extractor and a newly trained classification head.

Both models use the same train/validation/test split. The test set is held out until final evaluation. The project reports accuracy, macro precision, macro recall, macro F1, per-class metrics, and confusion matrices.

**Recommended scope:** start with tomato leaves. Date-palm classification is an optional extension only after you have verified a suitable dataset, its labels, image quality, and licence. Do not combine unrelated datasets or claim Egyptian field performance from a public benchmark alone.

## Repository structure

```text
Egyptian-Crop-Disease-Classifier/
├── app/
│   └── app.py
├── configs/
│   ├── config.yaml
│   └── label_mapping.json
├── data/
│   ├── raw/                 # Put downloaded dataset here (not committed)
│   ├── splits/              # Generated CSV split files (not committed)
│   └── README.md
├── models/                  # Trained weights (not committed)
├── results/                 # Metrics and plots (not committed)
├── scripts/
│   ├── inspect_dataset.py
│   ├── create_splits.py
│   ├── train_knn.py
│   ├── train_cnn.py
│   ├── evaluate_models.py
│   └── predict_image.py
├── src/
│   ├── __init__.py
│   ├── common.py
│   ├── features.py
│   └── cnn_utils.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 1. What you need

- Windows 10/11
- Python 3.10 or 3.11 (64-bit)
- Git
- A GitHub account
- Internet access to download a dataset and pretrained model weights

A GPU is helpful but not required. The starter CNN uses a frozen ResNet18 backbone to keep training relatively manageable on a CPU.

## 2. Download and extract this project

1. Download the ZIP file supplied with this project.
2. Open your **Downloads** folder.
3. Right-click `Egyptian-Crop-Disease-Classifier.zip`.
4. Choose **Extract All...**.
5. Open the extracted `Egyptian-Crop-Disease-Classifier` folder.
6. In File Explorer, click the address bar, type `cmd`, and press Enter. This opens Command Prompt in the project folder.

## 3. Create the Python environment

Run these commands one at a time:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py -3.11` is not recognised, install Python 3.11 from https://www.python.org/downloads/ and select **Add Python to PATH** during installation. Then reopen Command Prompt.

## 4. Download and arrange a dataset

Use a dataset only after checking its source, class names, licence, and permitted use. A common starting point is the PlantVillage tomato subset, but it is not a substitute for Egyptian field images.

Place images in class folders under `data/raw/`. For example:

```text
data/raw/
├── Tomato___Early_blight/
│   ├── image001.jpg
│   └── image002.jpg
├── Tomato___Late_blight/
│   ├── image003.jpg
│   └── image004.jpg
├── Tomato___healthy/
│   ├── image005.jpg
│   └── image006.jpg
└── Tomato___Leaf_Mold/
    ├── image007.jpg
    └── image008.jpg
```

The folder name is used as the class label. Keep each class in its own folder. Do not put the same image, or near-duplicate versions of it, into different splits.

**Important:** dataset licences and availability can change. Record the dataset URL, download date, licence, and any preprocessing in your report. See `DATA_SOURCES.md` for a checklist.

## 5. Inspect the dataset

From the project root:

```bat
python scripts/inspect_dataset.py --data_dir data/raw
```

This prints image counts by class and flags unreadable images. Resolve issues before splitting.

## 6. Create leakage-safe splits

```bat
python scripts/create_splits.py --data_dir data/raw --output_dir data/splits
```

This creates:
- `data/splits/train.csv`
- `data/splits/val.csv`
- `data/splits/test.csv`
- `data/splits/labels.json`

Default split proportions are 70% train, 15% validation, and 15% test, stratified by class. The script uses a fixed random seed. For a rigorous project, manually check duplicates and ensure images from the same original source/plant/session do not cross splits.

## 7. Train the classical kNN baseline

```bat
python scripts/train_knn.py --splits_dir data/splits --output_dir results --model_dir models
```

This extracts HSV colour histograms and LBP texture features, scales them, selects k using validation macro-F1, then saves the fitted pipeline.

## 8. Train the ResNet18 transfer-learning model

```bat
python scripts/train_cnn.py --splits_dir data/splits --output_dir results --model_dir models --epochs 8
```

The script uses ImageNet-pretrained ResNet18 weights, freezes the backbone, and trains the final classification layer. If your computer is slow, begin with `--epochs 3`. The first run may download pretrained weights.

## 9. Evaluate both models on the held-out test set

Only do this after model choices are complete:

```bat
python scripts/evaluate_models.py --splits_dir data/splits --model_dir models --output_dir results
```

Outputs include:
- `results/test_metrics.json`
- `results/knn_confusion_matrix.png`
- `results/cnn_confusion_matrix.png`
- `results/model_comparison.png`
- per-class classification reports

Do not repeatedly tune using the test set. Use validation results for model selection.

## 10. Predict one image

```bat
python scripts/predict_image.py --image path\to\leaf.jpg --model cnn --model_dir models --labels data/splits/labels.json
```

For the classical model, use `--model knn`.

## 11. Run the image-upload application

```bat
streamlit run app/app.py
```

Your browser should open a local page. Upload a leaf photo and choose the trained model. The app is intended as a demonstration, not a medical/agricultural diagnosis system. Predictions may be unreliable for images unlike the training data.

## 12. Push the project to GitHub

Create an empty repository on GitHub first:
1. Sign in to https://github.com/
2. Click **New repository**.
3. Name it `egyptian-crop-disease-classifier`.
4. Choose Public or Private with your team.
5. Do **not** initialise it with a README, licence, or `.gitignore` (this project already has those).
6. Click **Create repository**.

Then, in Command Prompt opened in your project folder, run:

```bat
git init
git add .
git status
git commit -m "Initial project setup"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/egyptian-crop-disease-classifier.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. If Git asks you to sign in, complete the browser sign-in flow. Do not paste passwords or personal access tokens into chat.

### If Git says `remote origin already exists`

```bat
git remote set-url origin https://github.com/YOUR-USERNAME/egyptian-crop-disease-classifier.git
git push -u origin main
```

### If Git is not recognised

Install Git for Windows from https://git-scm.com/downloads, then close and reopen Command Prompt.

## 13. What should be in the final report

- Problem statement and intended use
- Dataset sources, licence, class distribution, and limitations
- Data cleaning and split strategy
- Classical features (HSV histogram and LBP) and kNN configuration
- ResNet18 transfer-learning setup and training choices
- Validation-based model selection
- Held-out test metrics and confusion matrices
- Error analysis with representative misclassified images
- External test on separately collected Egyptian smartphone images, if permissions and labels allow
- Limitations, ethical considerations, and future work

## 14. Important scientific limitations

- A high score on PlantVillage does not prove reliable performance on Egyptian farms.
- Controlled-background images differ from real phone photos with shadows, clutter, varied cameras, and multiple symptoms.
- Disease labels may be visually ambiguous. Seek expert verification where possible.
- The model predicts one of the classes it was trained on; it cannot reliably identify unknown diseases or non-leaf images.
- Report the number and source of external images. Do not silently add external images to the benchmark test set.

## Troubleshooting

**`No images found`** — Check that images are inside class subfolders in `data/raw/`, not directly inside `data/raw/`.

**`ModuleNotFoundError`** — Activate `.venv` and run `pip install -r requirements.txt` again.

**CNN training is too slow** — Try `--epochs 3`, reduce the dataset for a smoke test, and close other heavy applications. Do not report smoke-test results as final results.

**Streamlit cannot find model files** — Train the models first and check that `models/` contains the saved model files.

**GitHub rejects a large file** — The `.gitignore` excludes datasets, model weights, and generated results. Do not force-upload large datasets or private images. Use Git LFS only if your team has a clear reason and understands its limits.
