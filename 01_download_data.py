"""
Step 1: Download and prepare the skin disease dataset.

We use the HAM10000 dataset (Human Against Machine with 10000 training images).
This is a well-known dermatoscopic image dataset for skin lesion classification.

Since Kaggle requires authentication, this script provides instructions
and then organizes the data into train/val/test splits.
"""

import os
import shutil
import random
import pandas as pd
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

# We'll use 5 classes to keep it manageable
# These are the most common and visually distinct classes
CLASSES_TO_USE = {
    "nv": "melanocytic_nevi",        # Benign moles (most common)
    "mel": "melanoma",               # Melanoma (dangerous)
    "bkl": "benign_keratosis",       # Benign keratosis
    "bcc": "basal_cell_carcinoma",   # Basal cell carcinoma
    "akiec": "actinic_keratoses",    # Actinic keratoses (pre-cancerous)
}

# Max images per class (to keep training fast)
MAX_PER_CLASS = 600

# Split ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

def print_instructions():
    """Print instructions for downloading the dataset."""
    print("=" * 60)
    print("  SKIN DISEASE DETECTOR - Dataset Setup")
    print("=" * 60)
    print()
    print("You need to download the HAM10000 dataset from Kaggle:")
    print()
    print("  1. Go to: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000")
    print("  2. Click 'Download' (you'll need a free Kaggle account)")
    print("  3. Extract the ZIP file")
    print("  4. Copy the following into the 'data/raw/' folder:")
    print(f"     → {RAW_DIR}")
    print()
    print("  You need these files:")
    print("     - HAM10000_metadata.csv")
    print("     - All image folders (HAM10000_images_part_1, HAM10000_images_part_2)")
    print("       OR all .jpg images directly in data/raw/")
    print()
    print("  After placing the files, run this script again.")
    print("=" * 60)


def find_images(raw_dir):
    """Find all jpg images in the raw directory (including subfolders)."""
    images = {}
    for path in raw_dir.rglob("*.jpg"):
        images[path.stem] = path
    return images


def organize_data():
    """Organize the raw data into train/val/test splits by class."""

    # Check if metadata exists
    metadata_path = RAW_DIR / "HAM10000_metadata.csv"
    if not metadata_path.exists():
        # Try alternative location
        for p in RAW_DIR.rglob("HAM10000_metadata.csv"):
            metadata_path = p
            break

    if not metadata_path.exists():
        print_instructions()
        return False

    print("Found metadata! Loading...")
    df = pd.read_csv(metadata_path)
    print(f"Total images in dataset: {len(df)}")
    print(f"\nClass distribution:")
    print(df['dx'].value_counts())

    # Find all images
    images = find_images(RAW_DIR)
    print(f"\nFound {len(images)} image files")

    if len(images) == 0:
        print("\nERROR: No .jpg images found in data/raw/")
        print("Make sure to copy the image files into that folder.")
        return False

    # Create output directories
    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        for class_name in CLASSES_TO_USE.values():
            (split_dir / class_name).mkdir(parents=True, exist_ok=True)

    # Process each class
    total_copied = 0
    for short_name, full_name in CLASSES_TO_USE.items():
        class_df = df[df['dx'] == short_name]
        class_image_ids = class_df['image_id'].tolist()

        # Filter to images we actually have
        available = [img_id for img_id in class_image_ids if img_id in images]
        random.shuffle(available)

        # Limit per class
        available = available[:MAX_PER_CLASS]

        # Split
        n = len(available)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        train_ids = available[:n_train]
        val_ids = available[n_train:n_train + n_val]
        test_ids = available[n_train + n_val:]

        # Copy images
        for img_id in train_ids:
            shutil.copy2(images[img_id], TRAIN_DIR / full_name / f"{img_id}.jpg")
        for img_id in val_ids:
            shutil.copy2(images[img_id], VAL_DIR / full_name / f"{img_id}.jpg")
        for img_id in test_ids:
            shutil.copy2(images[img_id], TEST_DIR / full_name / f"{img_id}.jpg")

        print(f"\n{full_name} ({short_name}):")
        print(f"  Train: {len(train_ids)} | Val: {len(val_ids)} | Test: {len(test_ids)}")
        total_copied += len(train_ids) + len(val_ids) + len(test_ids)

    print(f"\n{'=' * 60}")
    print(f"  Done! Total images organized: {total_copied}")
    print(f"  Train: {TRAIN_DIR}")
    print(f"  Val:   {VAL_DIR}")
    print(f"  Test:  {TEST_DIR}")
    print(f"{'=' * 60}")
    return True


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    organize_data()
