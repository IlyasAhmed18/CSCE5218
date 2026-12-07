# Plant Disease Detection Using Convolutional Neural Networks and Transfer Learning

**Course:** CSCE 5218 — Deep Learning (Semester Project)  
**Team 8:** Mohammed Ilyas Ahmed, Syed Furqan Hussain, Phraharshith Krupal Gummadi  
**GitHub Repository:** https://github.com/IlyasAhmed18/CSCE5218  
**Prototype Demo Video:** https://www.youtube.com/watch?v=g68hHy3S3t0  

## Overview

This repository contains the source code, data preprocessing pipeline, evaluation scripts, and local prototype demonstration for supervised 15-class plant leaf disease classification (`224 × 224` RGB images). Using 20,624 deduplicated images from the PlantVillage dataset, we benchmark a classical Histogram of Oriented Gradients (HOG) + Linear SVM baseline against a lightweight custom CNN and three ResNet-18 training strategies (Frozen Backbone, Two-Stage Fine-Tuned, and From-Scratch) across clean-test accuracy, macro F1, perturbation robustness (Gaussian blur, reduced luminosity, and rotation), and single-CPU inference latency.

> **Disclaimer:** This is a closed-set research prototype trained on controlled laboratory images. Softmax outputs are uncalibrated scores and should not be used to predict disease severity, localize lesions, or make clinical/agricultural decisions.

## Repository Structure

| File / Directory | Purpose |
| :--- | :--- |
| `data_setup.py` | Image integrity audit, SHA-256 duplicate filtering, and stratified 70/15/15 train/validation/test split generation (`splits/manifest.csv`) |
| `inspect_dataset.py` | Dataset inspection, class count verification, and partition summary checks |
| `neural.py` | Custom CNN and ResNet-18 model architectures, preprocessing transforms, data augmentations, training loops, and validation logic |
| `run_project.py` | Main CLI entry point for model training, clean/perturbed test evaluation, and single-image inference |
| `leaf_demo.py` | Standard local interactive leaf classification demo |
| `leaf_demo_pro.py` | Enhanced interactive leaf classification demo interface |
| `leaf_demo_research.py` | Local browser-based research prototype displaying predicted class labels and softmax scores |
| `requirements.txt` | Python package dependencies required to run the pipeline |
| `splits/manifest.csv` | Reproducible dataset partition manifest (file paths, class labels, partitions, SHA-256 hashes) — generated locally |
| `runs/` | Saved checkpoints, training logs (`training.json`), confusion matrices, and evaluation reports — excluded from Git |
| `data/` | Raw extracted PlantVillage class folders — excluded from Git |

## Dataset Information & Setup

Large datasets (`data/`, `*.zip`) and model checkpoints (`runs/`) are excluded from this repository in accordance with submission guidelines.

### 1. Download Instructions

* **Dataset:** PlantVillage Dataset (Kaggle — *Plant Disease Dataset* by `emmarex`)
* **URL:** https://www.kaggle.com/datasets/emmarex/plantdisease
* **Citation:** Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. `arXiv:1511.08060`.

### 2. Local Folder Organization

Download the dataset archive from Kaggle and extract the 15 crop-condition class folders into a `data/` directory at the root of the repository:

```text
CSCE5218/
├── data/
│   ├── Pepper__bell___Bacterial_spot/
│   ├── Pepper__bell___healthy/
│   ├── Potato___Early_blight/
│   ├── Potato___Late_blight/
│   ├── Potato___healthy/
│   ├── Tomato_Bacterial_spot/
│   ├── Tomato_Early_blight/
│   ├── Tomato_Late_blight/
│   ├── Tomato_Leaf_Mold/
│   ├── Tomato_Septoria_leaf_spot/
│   ├── Tomato_Spider_mites_Two_spotted_spider_mite/
│   ├── Tomato__Target_Spot/
│   ├── Tomato__Tomato_YellowLeaf__Curl_Virus/
│   ├── Tomato__Tomato_mosaic_virus/
│   └── Tomato_healthy/
├── data_setup.py
├── inspect_dataset.py
├── neural.py
├── run_project.py
├── leaf_demo.py
├── leaf_demo_pro.py
├── leaf_demo_research.py
├── requirements.txt
└── README.md
```

### 3. Dataset Statistics & Partitions

After SHA-256 deduplication and audit verification, the dataset comprises **20,624 unique images** across **15 classes** (class imbalance ratio ~21:1, ranging from 152 to 3,208 images), partitioned via stratified sampling (seed `42`) into **70% Train (14,436)**, **15% Validation (3,094)**, and **15% Test (3,094)**:

| Class | Train | Val | Test | Total |
| :--- | :---: | :---: | :---: | :---: |
| Bell pepper: Bacterial spot | 698 | 149 | 150 | 997 |
| Bell pepper: healthy | 1,035 | 222 | 221 | 1,478 |
| Potato: Early blight | 700 | 150 | 150 | 1,000 |
| Potato: Late blight | 700 | 150 | 150 | 1,000 |
| Potato: healthy | 106 | 23 | 23 | 152 |
| Tomato: Bacterial spot | 1,489 | 319 | 319 | 2,127 |
| Tomato: Early blight | 700 | 150 | 150 | 1,000 |
| Tomato: Late blight | 1,331 | 285 | 285 | 1,901 |
| Tomato: Leaf Mold | 666 | 143 | 143 | 952 |
| Tomato: Septoria leaf spot | 1,240 | 266 | 265 | 1,771 |
| Tomato: Spider mites (Two-spotted) | 1,173 | 251 | 252 | 1,676 |
| Tomato: Target Spot | 983 | 210 | 211 | 1,404 |
| Tomato: Yellow Leaf Curl Virus | 2,245 | 482 | 481 | 3,208 |
| Tomato: Mosaic virus | 261 | 56 | 56 | 373 |
| Tomato: healthy | 1,109 | 238 | 238 | 1,585 |
| **Total** | **14,436** | **3,094** | **3,094** | **20,624** |

## Installation & Environment Setup

Create a virtual environment and install all required dependencies from `requirements.txt`:

```bash
python -m venv .venv

# Windows (Command Prompt):
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## How to Run & Reproduce Experiments

### Step 1: Audit Dataset & Generate Stratified Split

Create the deduplicated SHA-256 manifest (`splits/manifest.csv`) using seed `42`:

```bash
python data_setup.py --data data --manifest splits/manifest.csv --seed 42
```

*(Optional)* Verify folder counts and class integrity:

```bash
python inspect_dataset.py
```

### Step 2: Train All Models

Reproduce the main experimental pipeline (HOG + Linear SVM, Custom CNN, Frozen ResNet-18, Two-Stage Fine-Tuned ResNet-18, and From-Scratch ResNet-18). Pretrained ImageNet weights (`ResNet18_Weights.IMAGENET1K_V1`) download automatically on the first run. Always specify a fresh `--out` folder when repeating completed experiments:

```bash
python run_project.py --device cpu train \
  --data data \
  --manifest splits/manifest.csv \
  --out runs/final \
  --epochs 8 \
  --finetune-epochs 5 \
  --batch-sizes 32 \
  --learning-rates 0.001 \
  --svm-c 1 \
  --seed 42
```

### Step 3: Evaluate Clean & Perturbed Test Performance

Evaluate all trained models on the held-out 3,094 test images under clean conditions and artificial perturbations (Gaussian blur radius 2, 70% brightness, and 15° rotation):

```bash
python run_project.py --device cpu evaluate \
  --data data \
  --manifest splits/manifest.csv \
  --out runs/final
```

Outputs saved inside `runs/final/evaluation/` include metric comparison tables, per-image predictions, per-class precision/recall/F1 reports, and confusion matrices.

### Step 4: Launch the Local Browser Demo

1. Place or extract the trained fine-tuned ResNet-18 checkpoint directory into `~/plant-disease-runs` (`plant-disease-runs` in your user home folder).
2. Start the local browser application:
   
```bash
   python leaf_demo_research.py
   
```
3. Open the local URL shown in the terminal to upload leaf images and inspect predicted labels and softmax outputs.

## Summary of Experimental Results (Held-Out Test Set, N = 3,094)

| Model | Trainable / Total Params | Clean Acc. | Clean Macro F1 | Blur F1 | Dim (70%) F1 | Rotated (15°) F1 | CPU Latency (ms/img) | Model Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HOG + Linear SVM** | — | 58.05% | 51.63% | 23.18% | 50.13% | 21.45% | 2.89 | 0.73 |
| **Custom CNN** | 54,447 / 54,447 | 83.74% | 80.33% | 39.51% | 55.53% | 83.05% | 1.05 | 0.23 |
| **Frozen ResNet-18** | 7,695 / 11,184,207 | 90.43% | 88.23% | 72.99% | 86.74% | 88.15% | 7.15 | 44.82 |
| **Scratch ResNet-18** | 11,184,207 / 11,184,207 | 95.28% | 94.30% | 73.28% | 85.61% | 91.85% | 7.87 | 44.82 |
| **Fine-Tuned ResNet-18** | 8,401,423 / 11,184,207 | **97.61%** | **97.20%** | **82.02%** | **97.02%** | **96.87%** | 7.19 | 44.82 |
