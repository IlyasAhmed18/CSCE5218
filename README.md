# Team 8 Plant Disease Detection

A Windows PowerShell and VS Code guide for the Team 8 project. You will compare
HOG + a linear SVM, a small CNN, and a pretrained ResNet18 before and after
fine-tuning. A randomly initialized ResNet18 is included so you can compare the
same architecture with and without ImageNet initialization.

## 1. Copy the project files into your existing folder

Open your existing `plant-disease-project` folder in VS Code. Extract this ZIP
and put the included files directly beside your existing `data` folder. Keep
your existing dataset and virtual environment. Open **Terminal → New Terminal**
in VS Code and run `Get-Location` to confirm you are in the project folder.

```text
plant-disease-project/
  data/
  .venv/
  data_setup.py
  neural.py
  run_project.py
  requirements.txt
  README.md
```

If the data folder is missing and you have the original ZIP, extract it first.

```powershell
.\.venv\Scripts\python.exe -m zipfile -e .\plant_disease.zip .\data
```

## 2. Install dependencies

If you already have `.venv`, skip the first line.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Commands use the environment's Python directly, so activation is optional.
The scripts use CUDA when your PyTorch installation can see an NVIDIA GPU and
otherwise use the CPU. Check before a full training run.

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

If the answer is False and you want GPU training, see the PyTorch install
selector at https://pytorch.org/get-started/locally/ for a Windows CUDA build.
ResNet18 downloads ImageNet weights the first time it trains.

## 3. Run a short practice experiment

Run each line after the previous one finishes. This uses up to 20 unique
images per class and one epoch per training stage to check the pipeline.

```powershell
.\.venv\Scripts\python.exe data_setup.py --manifest splits/smoke.csv --limit-per-class 20
.\.venv\Scripts\python.exe run_project.py train --manifest splits/smoke.csv --out runs/smoke --epochs 1 --finetune-epochs 1 --batch-sizes 8
.\.venv\Scripts\python.exe run_project.py evaluate --manifest splits/smoke.csv --out runs/smoke
```

Open `runs/smoke/evaluation/model_comparison.csv` to verify there are results.
Use a new output folder to repeat completed training. You can reuse the smoke
manifest for repeat runs.

## 4. Audit and agree on the full split with your team

```powershell
.\.venv\Scripts\python.exe data_setup.py
```

The audit prints image counts by source folder and label and writes unreadable
or conflicting images to `splits/manifest.issues.csv`. The reported 41,276
images may include two copies. The audit decodes each image and uses a hash of
its RGB pixels to retain one representative of each exact duplicate
automatically. Identical images assigned to different classes are excluded
for review. Review example images and their folder labels with your team.
RGB hashing catches exact decoded matches. Near-duplicates, altered copies
and distinct photos of the same leaf require additional dataset review.
Patient or plant identifiers are not inferred. If the team has reliable leaf
or plant IDs, agree on a group-aware manifest before training.

The split is approximately 70% training, 15% validation, and 15% testing, with
stratification by label. Share `splits/manifest.csv` with your teammates and
agree on the same extracted folder layout so the relative paths resolve.
If your team already has a split, use its approved manifest for every run.
The expected CSV columns are `path,label,split,sha256`. Use paths relative to
`data`, split values `train`, `val`, and `test`, and the file's SHA-256
for provenance. Run the duplicate audit before agreeing on an external split.
The manifest signature in the run metadata ensures you use the same CSV
for evaluation. Keep the underlying data files fixed across runs.

## 5. Train and tune on the full dataset

```powershell
.\.venv\Scripts\python.exe run_project.py train --epochs 8 --finetune-epochs 5 --batch-sizes 16 32 --learning-rates 0.001 0.0003 --svm-c 0.1 1
```

Start with a single configuration by omitting the batch-size, learning-rate,
and SVM settings if GPU time is tight. The script keeps the best checkpoint
for each model based on validation macro F1. All transformations at
evaluation are deterministic. Random cropping, flips, rotation, and color
jitter are only used to train the CNNs. Fine-tuning unfreezes ResNet18's last
block and uses a lower learning rate.

To measure the effect of augmentation, repeat the same training settings
with `--no-augmentation --out runs/no_augmentation`. Compare the validation
scores first and decide which runs to report before evaluating the test split.

## 6. Evaluate the selected models

```powershell
.\.venv\Scripts\python.exe run_project.py evaluate
```

Use the clean test results for the main comparison. The other rows show
robustness on the same test images with Gaussian blur, reduced brightness, or
15-degree rotation. Evaluate the augmentation comparison run with
`run_project.py evaluate --out runs/no_augmentation` if you trained it.

| Output | What it contains |
| --- | --- |
| `runs/final/training.json` | Settings, validation scores, loss history, training time, and environment |
| `runs/final/evaluation/model_comparison.csv` | Accuracy, macro F1, macro precision, macro recall, model size, training time, and inference time |
| `runs/final/evaluation/*.json` | Per-class precision, recall, F1, support, and confusion matrices for each condition |
| `runs/final/evaluation/*.png` | Confusion matrix plots for clean test images |
| `runs/final/evaluation/*_clean.csv` | True and predicted labels for clean test images |

Inference time measures one image at a time after warm-up and includes
feature extraction or image transforms, device transfer, and prediction.
It excludes opening the image file and applying robustness distortions.
Record actual cloud charges or other project costs in your report if incurred.
Use the comparison with ResNet18 trained from scratch to discuss the effect
of ImageNet initialization under the tested training protocols. The dataset
was collected under controlled conditions. Scores on these images and their
synthetic distortions do not establish field performance.

## 7. Try a prediction

Replace the example path with a real image path. Use a checkpoint from your
own training run.

```powershell
.\.venv\Scripts\python.exe run_project.py predict --model runs/final/resnet18_finetuned.pt --image "C:/path/to/leaf.jpg"
```
