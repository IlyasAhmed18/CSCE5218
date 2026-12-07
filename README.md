# Plant Disease Detection Using Convolutional Neural Networks and Transfer Learning

**Course:** CSCE 5218 — Deep Learning (Semester Project)  
**Team 8:** Mohammed Ilyas Ahmed, Syed Furqan Hussain, Phraharshith Krupal Gummadi  
**Repository:** https://github.com/IlyasAhmed18/CSCE5218  
**Prototype Demo Video:** https://www.youtube.com/watch?v=g68hHy3S3t0  

---

## Overview

This project evaluates classical computer vision and deep learning models for supervised 15-class plant leaf disease classification using RGB leaf images resized to `224 × 224`. We compare a traditional Histogram of Oriented Gradients (HOG) + Linear SVM baseline against a lightweight custom CNN and three ResNet-18 training strategies (Frozen Backbone, Two-Stage Fine-Tuned, and From-Scratch) across clean-test accuracy, macro F1, robustness to visual perturbations (blur, reduced brightness, rotation), and single-CPU inference latency.

> **Disclaimer:** This is a closed-set research prototype trained on controlled laboratory images. Softmax outputs are uncalibrated scores and must not be used for clinical or agricultural diagnosis.

---

## Repository Structure

| File / Directory | Description |
| :--- | :--- |
| `data_setup.py` | Image integrity audit, SHA-256 duplicate filtering, and stratified 70/15/15 train/val/test splitting (`splits/manifest.csv`) |
| `inspect_dataset.py` | Dataset inspection, class count verification, and partition summary checks |
| `neural.py` | Custom CNN and ResNet-18 architectures, image transforms/augmentations, training loops, and validation logic |
| `run_project.py` | Main CLI entry point for training, clean/perturbed evaluation, and single-image inference |
| `leaf_demo.py` | Standard local interactive leaf classification demo |
| `leaf_demo_pro.py` | Enhanced interactive leaf classification demo interface |
| `leaf_demo_research.py` | Local browser-based research prototype displaying predictions and class softmax scores |
| `requirements.txt` | Python package dependencies |
| `splits/manifest.csv` | Reproducible dataset manifest (file paths, class labels, partitions, SHA-256 hashes) — generated locally |
| `runs/` | Saved model checkpoints, training histories (`training.json`), and evaluation reports — excluded from Git |
| `data/` | Raw extracted PlantVillage dataset folders — excluded from Git |

---

## Dataset Information & Setup

Large datasets (`data/`, `*.zip`) and model checkpoints (`runs/`) are excluded from this repository via `.gitignore`.

### 1. Obtain the Dataset
* **Source:** PlantVillage Dataset (Kaggle — *Plant Disease Dataset* by emmarex)  
* **Download URL:** https://www.kaggle.com/datasets/emmarex/plantdisease  
* **Original Reference:** Hughes & Salathé (2015), *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (`arXiv:1511.08060`)

### 2. Directory Layout
1. Download the archive from Kaggle and extract the 15 target crop/disease class folders into a local `data/` folder in the repository root:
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
   ├── neural.py
   ├── run_project.py
   └── ...
