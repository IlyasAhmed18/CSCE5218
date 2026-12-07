"""Train, compare, and use the Team 8 plant disease classifiers."""
import argparse
import hashlib
import json
import platform
from itertools import product
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from skimage.feature import hog
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate

from data_setup import read_split, write_csv
from neural import Leaves, fit, image_transform, make_model

NEURAL_MODELS = ("cnn", "resnet18", "resnet18_scratch")
DEFAULT_MODELS = ("hog", "cnn", "resnet18", "resnet18_scratch")
CONDITIONS = ("clean", "blur", "brightness", "rotation")


def hog_features(image):
    gray = image.convert("L").resize((224, 224), Image.Resampling.BILINEAR)
    return hog(np.asarray(gray), orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)


def feature_matrix(root, rows):
    features = []
    for path, _ in rows:
        with Image.open(root / path) as image:
            features.append(hog_features(image))
    return np.stack(features)


def macro_f1(actual, predicted, class_count):
    return float(f1_score(actual, predicted, labels=range(class_count),
                          average="macro", zero_division=0))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_torch(path, model, name, classes):
    temporary = path.with_suffix(".tmp")
    torch.save({"name": name, "classes": classes, "weights": model.state_dict()}, temporary)
    temporary.replace(path)


def train_models(args, partitions, classes, device, fingerprint):
    indices = {label: i for i, label in enumerate(classes)}
    train_rows, val_rows = partitions["train"], partitions["val"]
    train_data = Leaves(args.data, train_rows, classes, image_transform(training=args.augment))
    val_data = Leaves(args.data, val_rows, classes, image_transform())
    args.out.mkdir(parents=True, exist_ok=True)
    metadata_path = args.out / "training.json"
    if metadata_path.exists():
        raise SystemExit("This run already has completed training. Choose a new --out folder.")

    stats = {}
    experiments = []
    all_started = perf_counter()
    if "hog" in args.models:
        print("Extracting HOG features for train and validation", flush=True)
        started = perf_counter()
        train_features = feature_matrix(args.data, train_rows)
        feature_seconds = perf_counter() - started
        val_features = feature_matrix(args.data, val_rows)
        train_labels = [indices[label] for _, label in train_rows]
        val_labels = [indices[label] for _, label in val_rows]
        best_score = -1.0
        for c in args.svm_c:
            started = perf_counter()
            model = LinearSVC(C=c, dual="auto", max_iter=5000, random_state=args.seed)
            model.fit(train_features, train_labels)
            training_seconds = feature_seconds + perf_counter() - started
            score = macro_f1(val_labels, model.predict(val_features), len(classes))
            record = {"model": "hog", "C": c, "validation_macro_f1": score,
                      "training_seconds": training_seconds}
            print(f"HOG + SVM (C={c}): val macro F1 {score:.4f}", flush=True)
            experiments.append(record)
            if score > best_score:
                best_score = score
                stats["hog"] = record
                joblib.dump({"model": model, "classes": classes}, args.out / "hog.joblib")

    best_scores = {}
    for name in NEURAL_MODELS:
        if name not in args.models:
            continue
        for batch_size, lr in product(args.batch_sizes, args.learning_rates):
            args.batch_size = batch_size
            torch.manual_seed(args.seed)
            model = make_model(name, len(classes), pretrained=name == "resnet18").to(device)
            first_stage = "frozen" if name == "resnet18" else "all"
            first_name = "resnet18_frozen" if name == "resnet18" else name
            print(f"Training {first_name}, batch {batch_size}, learning rate {lr}", flush=True)
            first = fit(model, train_data, val_data, device, args, lr,
                        first_stage, len(classes), args.epochs)
            # Persist this stage before fine-tuning changes its weights.
            record = {"model": first_name, "batch_size": batch_size, "learning_rate": lr, **first}
            experiments.append(record)
            if first["validation_macro_f1"] > best_scores.get(first_name, -1):
                best_scores[first_name] = first["validation_macro_f1"]
                stats[first_name] = record
                save_torch(args.out / f"{first_name}.pt", model, name, classes)

            if name == "resnet18":
                fine_lr = lr * args.finetune_factor
                fine = fit(model, train_data, val_data, device, args, fine_lr,
                           "finetuned", len(classes), args.finetune_epochs)
                fine_name = "resnet18_finetuned"
                record = {"model": fine_name, "batch_size": batch_size,
                          "learning_rate": fine_lr, "head_learning_rate": lr, **fine}
                record["training_seconds"] += first["training_seconds"]
                experiments.append(record)
                if fine["validation_macro_f1"] > best_scores.get(fine_name, -1):
                    best_scores[fine_name] = fine["validation_macro_f1"]
                    stats[fine_name] = record
                    save_torch(args.out / f"{fine_name}.pt", model, name, classes)

    save_json(metadata_path, {
        "manifest_sha256": fingerprint, "classes": classes, "selected": stats, "trials": experiments,
        "total_seconds": perf_counter() - all_started, "train_augmentation": args.augment,
        "seed": args.seed, "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "platform": platform.platform(), "torch": str(torch.__version__),
    })
    print("Saved selected checkpoints and validation results to", args.out)


def load_model(path, device):
    if path.suffix == ".joblib":
        saved = joblib.load(path)
        model = saved["model"]

        def classify(image):
            return int(model.predict(hog_features(image)[None, :])[0]), None
    else:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = make_model(saved["name"], len(saved["classes"]))
        model.load_state_dict(saved["weights"])
        model.to(device).eval()
        transform = image_transform()

        @torch.inference_mode()
        def classify(image):
            logits = model(transform(image).unsqueeze(0).to(device))
            probabilities = logits.softmax(1).cpu()[0]
            return int(probabilities.argmax()), probabilities.tolist()
    return classify, saved["classes"]


def perturb(image, condition):
    if condition == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2))
    if condition == "brightness":
        return ImageEnhance.Brightness(image).enhance(0.7)
    if condition == "rotation":
        return rotate(image, 15, interpolation=InterpolationMode.BILINEAR)
    return image


def evaluate(args, partitions, classes, device, fingerprint):
    training = json.loads((args.out / "training.json").read_text(encoding="utf-8"))
    if training["manifest_sha256"] != fingerprint or training["classes"] != classes:
        raise SystemExit("Use the exact same manifest file used for training.")
    results = args.out / "evaluation"
    results.mkdir(exist_ok=True)
    test_rows = partitions["test"]
    indices = {label: i for i, label in enumerate(classes)}
    true = [indices[label] for _, label in test_rows]
    labels = list(range(len(classes)))
    summary = []

    for name, info in training["selected"].items():
        path = args.out / (f"{name}.joblib" if name == "hog" else f"{name}.pt")
        classify, saved_classes = load_model(path, device)
        if saved_classes != classes:
            raise ValueError("Model label mapping does not match the manifest.")
        with Image.open(args.data / test_rows[0][0]) as image:
            for _ in range(3):
                classify(image.convert("RGB"))
        for condition in CONDITIONS:
            predicted = []
            prediction_seconds = 0.0
            for relative, _ in test_rows:
                with Image.open(args.data / relative) as image:
                    altered = perturb(image.convert("RGB"), condition)
                start = perf_counter()
                index, _ = classify(altered)
                prediction_seconds += perf_counter() - start
                predicted.append(index)
            report = classification_report(true, predicted, labels=labels,
                                           target_names=classes, output_dict=True, zero_division=0)
            cm = confusion_matrix(true, predicted, labels=labels)
            for i, class_name in enumerate(classes):
                report[class_name]["recall"] = float(cm[i, i] / cm[i].sum())
            summary.append({
                "model": name, "condition": condition,
                "accuracy": report["accuracy"], "macro_f1": report["macro avg"]["f1-score"],
                "macro_precision": report["macro avg"]["precision"],
                "macro_recall": report["macro avg"]["recall"],
                "inference_ms_per_image": prediction_seconds * 1000 / len(true),
                "training_seconds": info["training_seconds"], "model_bytes": path.stat().st_size,
            })
            prediction_rows = [
                {"path": relative, "actual": label, "predicted": classes[index]}
                for (relative, label), index in zip(test_rows, predicted)
            ]
            stem = results / f"{name}_{condition}"
            write_csv(stem.with_suffix(".csv"), ["path", "actual", "predicted"], prediction_rows)
            save_json(stem.with_suffix(".json"), {
                "per_class_and_aggregate": report, "labels": classes, "confusion_matrix": cm.tolist()
            })
            if condition == "clean":
                fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
                ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues",
                                                                        xticks_rotation=75)
                fig.savefig(stem.with_suffix(".png"), dpi=130)
                plt.close(fig)
            print(f"{name} / {condition}: macro F1 {summary[-1]['macro_f1']:.4f}", flush=True)

    write_csv(results / "model_comparison.csv", list(summary[0]), summary)
    save_json(results / "environment.json", {"device": str(device), "platform": platform.platform(),
              "timing": "Warm single-image classification including model preprocessing and prediction"})
    print("Evaluation saved to", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    evaluate_parser = commands.add_parser("evaluate")
    for command in (train, evaluate_parser):
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--manifest", type=Path, default=Path("splits/manifest.csv"))
        command.add_argument("--out", type=Path, default=Path("runs/final"))
    train.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=DEFAULT_MODELS)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--finetune-epochs", type=int, default=5)
    train.add_argument("--patience", type=int, default=3)
    train.add_argument("--batch-sizes", type=int, nargs="+", default=[32])
    train.add_argument("--learning-rates", type=float, nargs="+", default=[0.001])
    train.add_argument("--finetune-factor", type=float, default=0.1)
    train.add_argument("--svm-c", type=float, nargs="+", default=[1.0])
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--no-augmentation", action="store_false", dest="augment")
    predict = commands.add_parser("predict")
    predict.add_argument("--model", required=True, type=Path)
    predict.add_argument("--image", required=True, type=Path)

    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    print("Device:", device)
    if args.command == "predict":
        classify, classes = load_model(args.model, device)
        with Image.open(args.image) as image:
            index, probabilities = classify(image.convert("RGB"))
        print("Predicted label:", classes[index])
        if probabilities is not None:
            print(f"Model probability: {probabilities[index]:.1%}")
        return

    partitions, classes = read_split(args.manifest)
    fingerprint = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if args.command == "train":
        if min(args.epochs, args.finetune_epochs, args.patience, *args.batch_sizes) < 1:
            parser.error("Epoch, patience, and batch-size values must be positive.")
        if (not all(np.isfinite(value) and value > 0 for value in args.learning_rates + args.svm_c)
                or not 0 < args.finetune_factor <= 1):
            parser.error("Use positive learning rates and SVM C values, and a fine-tune factor in (0, 1].")
        train_models(args, partitions, classes, device, fingerprint)
    else:
        evaluate(args, partitions, classes, device, fingerprint)


if __name__ == "__main__":
    main()
