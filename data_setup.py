"""Audit leaf images and create a reproducible, shared split."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
FIELDS = ["path", "label", "split", "sha256"]


def prepare(root, manifest, seed, limit):
    images = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_TYPES
        and not any(part.startswith(".") or part == "__MACOSX"
                    for part in path.relative_to(root).parts)
    )
    copies = Counter(path.relative_to(root).parent.parent.as_posix() for path in images)
    print("Images by dataset folder:", dict(copies), flush=True)
    groups = defaultdict(list)
    bad = []
    for path in images:
        relative = path.relative_to(root).as_posix()
        try:
            raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                digest = hashlib.sha256(
                    f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()
                ).hexdigest()
            groups[digest].append((relative, path.parent.name, raw_hash))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            bad.append({"path": relative, "error": str(error)})

    rows = []
    skipped = Counter()
    rejected = []
    for group in groups.values():
        if len({label for _, label, _ in group}) != 1:
            skipped["conflicting_labels"] += len(group)
            rejected.extend({"path": path, "error": "Identical pixels with conflicting labels"}
                            for path, _, _ in group)
            continue
        path, label, digest = group[0]
        skipped["duplicate_images"] += len(group) - 1
        rows.append({"path": path, "label": label, "sha256": digest})

    manifest.parent.mkdir(parents=True, exist_ok=True)
    write_csv(manifest.with_suffix(".issues.csv"), ["path", "error"], bad + rejected)
    print(f"Scanned {len(images):,}. Unreadable: {len(bad):,}. Excluded: {dict(skipped)}.")
    print("Unique images per class:", dict(sorted(Counter(row["label"] for row in rows).items())))
    if not rows:
        raise SystemExit("No usable images found. Check the --data path.")
    if limit:
        # Apply the cap independently per class after deterministic random sampling.
        import random
        random.Random(seed).shuffle(rows)
        counts = Counter()
        capped = []
        for row in rows:
            label = row["label"]
            if counts[label] < limit:
                capped.append(row)
                counts[label] += 1
        rows = capped

    try:
        train, remainder = train_test_split(
            rows, test_size=0.30, random_state=seed, stratify=[r["label"] for r in rows]
        )
        val, test = train_test_split(
            remainder, test_size=0.50, random_state=seed,
            stratify=[r["label"] for r in remainder]
        )
    except ValueError as error:
        raise SystemExit(f"Could not create a stratified split: {error}") from error

    labels = {row["label"] for row in rows}
    for name, partition in (("train", train), ("val", val), ("test", test)):
        if {row["label"] for row in partition} != labels:
            raise SystemExit(f"The {name} split is missing a class. Use more images per class.")
        for row in partition:
            row["split"] = name
        print(f"{name}: {len(partition):,} images")
    write_csv(manifest, FIELDS, sorted(rows, key=lambda row: row["path"]))
    print("Manifest:", manifest)


def write_csv(path, fields, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_split(manifest):
    with manifest.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain {FIELDS}")
        rows = list(reader)
    paths = set()
    partitions = {name: [] for name in ("train", "val", "test")}
    for row in rows:
        path = Path(row["path"])
        if (path.is_absolute() or path.drive or ".." in path.parts
                or row["path"] in paths or row["split"] not in partitions):
            raise ValueError(f"Invalid or repeated manifest row: {row}")
        paths.add(row["path"])
        partitions[row["split"]].append((row["path"], row["label"]))
    classes = sorted({row["label"] for row in rows})
    if not classes or any(set(label for _, label in part) != set(classes)
                          for part in partitions.values()):
        raise ValueError("Every split must contain every class.")
    return partitions, classes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int)
    args = parser.parse_args()
    if args.limit_per_class is not None and args.limit_per_class < 10:
        parser.error("--limit-per-class must be at least 10")
    if args.manifest.exists():
        parser.error("Manifest already exists. Use a different --manifest path to make another split.")
    prepare(args.data, args.manifest, args.seed, args.limit_per_class)
