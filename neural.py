"""PyTorch models, image transforms, and validation-based training."""
from copy import deepcopy
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import f1_score


def image_transform(training=False):
    steps = [transforms.Resize((224, 224))]
    if training:
        steps += [transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
                  transforms.RandomHorizontalFlip(), transforms.RandomRotation(12),
                  transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    return transforms.Compose(steps + [
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


class Leaves(Dataset):
    def __init__(self, root, rows, classes, transform):
        self.root = root
        self.rows = rows
        self.indices = {label: index for index, label in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        with Image.open(self.root / path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.indices[label]


def make_model(name, classes, pretrained=False):
    if name == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96),
            nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.25), nn.Linear(96, classes),
        )
    if name not in {"resnet18", "resnet18_scratch"}:
        raise ValueError(f"Unknown model: {name}")
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, classes)
    return model


def fit(model, train, val, device, args, lr, stage, classes, epochs):
    torch.manual_seed(args.seed)
    model.requires_grad_(stage == "all")
    if stage in {"frozen", "finetuned"}:
        model.fc.requires_grad_(True)
    if stage == "finetuned":
        model.layer4.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad), lr=lr
    )
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, num_workers=0)
    best_score = -1.0
    stale = 0
    history = []
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        if stage in {"frozen", "finetuned"}:
            # Keep frozen BatchNorm running statistics fixed as well as the weights.
            model.eval()
            if stage == "finetuned":
                model.layer4.train()
            model.fc.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        model.eval()
        actual, predicted = [], []
        with torch.inference_mode():
            for images, labels in val_loader:
                actual.extend(labels.tolist())
                predicted.extend(model(images.to(device)).argmax(1).cpu().tolist())
        score = f1_score(actual, predicted, labels=range(classes), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": total_loss / len(train),
                        "validation_macro_f1": float(score)})
        print(f"{stage} epoch {epoch}: loss {total_loss / len(train):.4f}, val macro F1 {score:.4f}",
              flush=True)
        if score > best_score:
            best_score = float(score)
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    return {"validation_macro_f1": best_score, "training_seconds": perf_counter() - start,
            "history": history}
