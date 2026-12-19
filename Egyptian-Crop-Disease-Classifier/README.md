# Egyptian Crop Leaf Disease Classification

A Computer Vision Project Comparing Classical Machine Learning and Deep Learning Approaches for Tomato Leaf Disease Classification

## 1. Project Overview

This project presents an image-based crop disease classification system designed to identify common tomato leaf conditions using computer vision and machine learning techniques.

The project investigates two classification approaches:

1. **Classical Machine Learning:** HSV colour feature extraction, Local Binary Patterns (LBP) for texture representation, and a k-Nearest Neighbors (kNN) classifier.
2. **Deep Learning:** Transfer learning using a pretrained ResNet18 convolutional neural network.

In addition to the classification pipelines, an interactive web application was developed using Streamlit. The application enables users to upload leaf images, execute classification, and examine the predicted class alongside the scores of the highest-ranked predictions.

The project aims to compare the two approaches under a consistent experimental setup and investigate their suitability for agricultural image classification.

## 2. Project Objectives

- Develop a computer vision pipeline for tomato leaf disease classification.
- Implement a classical machine learning baseline using colour and texture features.
- Apply transfer learning using a pretrained ResNet18 architecture.
- Compare the performance of classical and deep learning approaches.
- Evaluate model performance using standard classification metrics.
- Develop an interactive dashboard for image upload and disease prediction.
- Investigate the challenges of applying image classification to real-world agricultural images.

## 3. System Architecture and Methodology

### 3.1 Dataset Preparation

The dataset is organised into class-specific directories, with each directory representing a tomato leaf condition.

The preparation pipeline includes:

- Image inspection and validation.
- Identification of class labels.
- Removal of unreadable images.
- Separation into training, validation, and testing subsets.

The same dataset splits are used for both classification approaches to support a consistent comparison.

### 3.2 Classical Machine Learning Approach

The first approach combines handcrafted image features with a kNN classifier.

**Feature extraction**

- **HSV colour representation:** Extracts colour information using Hue, Saturation, and Value channels.
- **Local Binary Patterns:** Captures local texture characteristics that may help distinguish different leaf conditions.

**Classification**

The extracted feature vectors are used as input to a k-Nearest Neighbors classifier. The classifier assigns a class based on the labels of nearby training samples in feature space.

This approach provides a classical baseline against which the deep learning implementation can be compared.

### 3.3 Deep Learning Approach

The second approach uses ResNet18, a convolutional neural network pretrained on ImageNet.

Transfer learning is applied to adapt the network to the tomato leaf classification task. The classification layer is configured for the target dataset, and the model is trained using the prepared training data with validation-based checkpoint selection.

This approach investigates whether learned visual representations provide an advantage over handcrafted colour and texture features.

### 3.4 Evaluation

Both approaches are evaluated using the same held-out test split.

The evaluation metrics include:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix

The comparison also considers the difference in accuracy between ResNet18 and kNN, expressed in percentage points.

## 4. Interactive Classification Dashboard

An interactive application was developed using Streamlit to provide a user-facing interface for the classification system.

The dashboard supports:

- Uploading a leaf image.
- Executing image classification.
- Displaying the predicted disease class.
- Presenting the scores associated with the top predictions.
- Displaying a cautionary notice regarding prediction reliability.

### Application Interface

![Streamlit Leaf Disease Classification Dashboard](docs/images/dashboard.webp)

*Figure 1. Implemented Streamlit dashboard displaying a tomato leaf prediction and the corresponding top classification scores.*

The dashboard provides a practical demonstration of the trained classification pipeline and makes the system accessible without requiring users to execute individual prediction scripts manually.

## 5. Preliminary Experimental Results

The following results were obtained during the initial implementation and pipeline testing.

| Evaluation Metric | kNN | ResNet18 |
|---|---:|---:|
| Accuracy | 0.00 | 0.25 |
| Macro Precision | 0.00 | 0.25 |
| Macro Recall | 0.00 | 0.25 |
| Macro F1-score | 0.00 | 0.25 |

**Initial accuracy difference:** ResNet18 achieved an accuracy 25 percentage points higher than the kNN baseline.

### Results Interpretation

These results demonstrate that both model implementations can be executed and evaluated within the developed pipeline.

However, the initial experiment used only four images per class. Consequently, the held-out test set is extremely small, and the reported metrics are highly sensitive to individual predictions.

The results should therefore be interpreted strictly as preliminary implementation checks rather than reliable evidence of comparative model performance or real-world classification capability.

A larger and more diverse dataset is required before drawing meaningful conclusions.

## 6. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Dataset and split management |
| Scikit-learn | Classical machine learning and evaluation |
| Scikit-image | Local Binary Patterns feature extraction |
| PyTorch | Deep learning implementation |
| Torchvision | ResNet18 architecture and image transformations |
| Matplotlib | Evaluation visualisation |
| Streamlit | Interactive dashboard |

## 7. Repository Structure

```text
Egyptian-Crop-Disease-Classifier/
│
├── app/
│   └── app.py
│
├── configs/
│
├── data/
│   ├── raw/
│   └── splits/
│
├── models/
│
├── scripts/
│   ├── inspect_dataset.py
│   ├── create_splits.py
│   ├── train_knn.py
│   ├── train_cnn.py
│   ├── evaluate_models.py
│   └── predict_image.py
│
├── src/
│   ├── common.py
│   ├── features.py
│   └── cnn_utils.py
│
├── docs/
│   └── images/
│       └── dashboard.webp
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Installation and Execution

### 8.1 Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Egyptian-Crop-Disease-Classifier.git
cd Egyptian-Crop-Disease-Classifier
```

### 8.2 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 8.3 Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 8.4 Prepare the Dataset

Place the tomato leaf images inside `data/raw/`, organised into separate directories according to their class labels.

Example:

```text
data/raw/
├── Tomato___Early_blight/
├── Tomato___Late_blight/
├── Tomato___healthy/
└── Tomato___Leaf_Mold/
```

Dataset sources, attribution, and licensing information should be documented before redistributing any images.

### 8.5 Inspect and Split the Dataset

```bash
python scripts/inspect_dataset.py --data_dir data/raw

python scripts/create_splits.py --data_dir data/raw --output_dir data/splits
```

### 8.6 Train the Classical Model

```bash
python scripts/train_knn.py
```

### 8.7 Train the ResNet18 Model

```bash
python scripts/train_cnn.py --epochs 8
```

### 8.8 Evaluate Both Models

```bash
python scripts/evaluate_models.py
```

### 8.9 Launch the Classification Dashboard

```bash
python -m streamlit run app/app.py
```

The application will open in the default browser and will be accessible through the local Streamlit server.
