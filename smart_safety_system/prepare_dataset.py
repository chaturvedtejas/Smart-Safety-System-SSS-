"""
prepare_dataset.py
────────────────────────────────────────────────────────────────
Utility to prepare the training dataset.

Option A — Use a Kaggle dataset (recommended):
  Dataset: "Face Mask Detection" by Prajna Bhandary
  kaggle datasets download -d prajna/face-mask-detection

Option B — Use MAFA + LFW + RMFD combination:
  Detailed download links printed below.

This script:
  1. Splits a flat downloaded folder into train/val/test (70/15/15)
  2. Renames/normalises filenames
  3. Prints per-class distribution
"""

import os, shutil, random
from pathlib import Path
from config import TRAIN_PATH, VAL_PATH, TEST_PATH, CLASSES

SPLIT = (0.70, 0.15, 0.15)


def split_dataset(source_dir: str):
    """
    source_dir/ must look like:
      source_dir/
        proper_mask/    ← *.jpg files
        improper_mask/
        no_mask/
    """
    source = Path(source_dir)
    random.seed(42)

    for cls in CLASSES:
        cls_dir = source / cls
        if not cls_dir.exists():
            print(f"[!] Folder not found: {cls_dir}")
            continue

        images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png"))
        random.shuffle(images)

        n = len(images)
        n_train = int(n * SPLIT[0])
        n_val   = int(n * SPLIT[1])

        splits = {
            "train": images[:n_train],
            "val":   images[n_train:n_train + n_val],
            "test":  images[n_train + n_val:],
        }

        for split_name, files in splits.items():
            out_dir = Path({"train": TRAIN_PATH, "val": VAL_PATH, "test": TEST_PATH}[split_name]) / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(files):
                dest = out_dir / f"{cls}_{i:05d}{f.suffix}"
                shutil.copy2(f, dest)

        print(f"[{cls}]  Total: {n}  →  train: {n_train}  val: {n_val}  test: {n - n_train - n_val}")

    print("\n[✓] Dataset split complete")


def print_dataset_stats():
    for split, path in [("train", TRAIN_PATH), ("val", VAL_PATH), ("test", TEST_PATH)]:
        print(f"\n── {split.upper()} ──")
        for cls in CLASSES:
            d = Path(path) / cls
            count = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png"))) if d.exists() else 0
            print(f"  {cls:<20} {count:>5} images")


def print_download_instructions():
    print("""
╔══════════════════════════════════════════════════════════════╗
║              DATASET DOWNLOAD INSTRUCTIONS                   ║
╚══════════════════════════════════════════════════════════════╝

RECOMMENDED — Kaggle Face Mask Dataset (12,000 images, 3 classes):
  1. Install kaggle CLI:  pip install kaggle
  2. Get API key from https://www.kaggle.com/account
  3. Run:
       kaggle datasets download -d vijaykumar1799/face-mask-detection
       unzip face-mask-detection.zip -d raw_data/

  Folder structure after unzip:
    raw_data/
      with_mask/           ← rename to proper_mask/
      without_mask/        ← rename to no_mask/
      mask_weared_incorrect/  ← rename to improper_mask/

  Then run:
    python prepare_dataset.py --source raw_data/ --split

ALTERNATIVE — Build your own using:
  • MAFA dataset   (masked faces)     → http://www.escience.cn/people/geshiming/mafa.html
  • LFW dataset    (no-mask baseline) → http://vis-www.cs.umass.edu/lfw/
  • RMFD dataset   (masked + unmasked)→ https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset
""")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, help="Path to raw dataset folder")
    parser.add_argument("--split", action="store_true", help="Perform train/val/test split")
    parser.add_argument("--stats", action="store_true", help="Print dataset stats")
    args = parser.parse_args()

    if not args.source and not args.stats:
        print_download_instructions()
    elif args.split and args.source:
        split_dataset(args.source)
        print_dataset_stats()
    elif args.stats:
        print_dataset_stats()
