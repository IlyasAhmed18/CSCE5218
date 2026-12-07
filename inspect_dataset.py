from collections import Counter
from pathlib import Path

from PIL import Image

data_folder = Path(__file__).resolve().parent / "data"
image_extensions = {".jpg", ".jpeg", ".png"}

images = sorted(
    path for path in data_folder.rglob("*")
    if path.is_file()
    and path.suffix.lower() in image_extensions
    and not any(
        part.startswith(".") or part == "__MACOSX"
        for part in path.relative_to(data_folder).parts
    )
)

if not images:
    raise SystemExit("No images found. Check that the ZIP was extracted into data.")

folder_counts = Counter(path.parent.name for path in images)
sample = images[0]

print(f"Images found: {len(images):,}")
print(f"Image folder names found: {len(folder_counts)}")
print(f"Sample label: {sample.parent.name}")
print(f"Sample file: {sample.relative_to(data_folder)}")

with Image.open(sample) as image:
    image.show()

images_by_dataset_folder = Counter(
    path.parent.parent.relative_to(data_folder).as_posix()
    for path in images
)

print("\nImage counts by dataset folder")
for folder, count in images_by_dataset_folder.most_common():
    print(f"{folder}: {count:,} images")