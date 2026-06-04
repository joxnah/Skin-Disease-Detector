"""
Step 1: Download and prepare the skin disease dataset.

We use the HAM10000 dataset (Human Against Machine with 10000 training images).
This is a well-known dermatoscopic image dataset for skin lesion classification.

This script supports:
1. Programmatic dataset download via Kaggle API (if configured)
2. Manual download instructions
3. Balancing the dataset (capping at 600 per class)
4. Splitting into train (80%), val (10%), and test (10%) splits
5. Splitting the tabular demographic metadata to match the image splits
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
    print("To download the HAM10000 dataset programmatically, please set up your Kaggle API key:")
    print("  1. Go to: https://www.kaggle.com (register/login)")
    print("  2. Go to your Account page, scroll to API, click 'Create New API Token'")
    print("  3. Place the downloaded 'kaggle.json' in your home folder (~/.kaggle/ on Linux/Mac, C:\\Users\\<username>\\.kaggle\\ on Windows)")
    print("  4. Then, run this script to let it download automatically.")
    print()
    print("OR download it manually:")
    print("  1. Go to: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000")
    print("  2. Click 'Download' (zip size ~5.2 GB)")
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

def download_dataset_programmatically():
    """Attempt to download the HAM10000 dataset using the Kaggle API."""
    print("Attempting programmatic download using Kaggle API...")
    try:
        import kaggle
        # Authenticate (automatically loads kaggle.json)
        kaggle.api.authenticate()
        print("Kaggle API successfully authenticated! Downloading dataset...")
        
        # Download skin-cancer-mnist-ham10000 dataset
        kaggle.api.dataset_download_files(
            "kmader/skin-cancer-mnist-ham10000",
            path=str(RAW_DIR),
            unzip=True
        )
        print("Dataset downloaded and extracted successfully!")
        return True
    except Exception as e:
        print(f"Programmatic download failed: {e}")
        print("Falling back to manual setup instructions.")
        return False

def find_images(raw_dir):
    """Find all jpg images in the raw directory (including subfolders)."""
    images = {}
    for path in raw_dir.rglob("*.jpg"):
        images[path.stem] = path
    return images

def organize_data():
    """Organize the raw data into train/val/test splits by class, and save metadata."""
    # Set seed for reproducibility
    random.seed(42)

    # Check if metadata exists. If not, try downloading it.
    metadata_path = RAW_DIR / "HAM10000_metadata.csv"
    if not metadata_path.exists():
        # Try alternative location in raw
        for p in RAW_DIR.rglob("HAM10000_metadata.csv"):
            metadata_path = p
            break

    if not metadata_path.exists():
        # Let's try downloading programmatically
        download_success = download_dataset_programmatically()
        if download_success:
            # Recheck metadata path after download
            metadata_path = RAW_DIR / "HAM10000_metadata.csv"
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
        # Check if we have zipped files we need to unzip
        print("\nERROR: No .jpg images found in data/raw/")
        print("Please ensure your images are extracted in data/raw/")
        return False

    # Create output directories
    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        for class_name in CLASSES_TO_USE.values():
            (split_dir / class_name).mkdir(parents=True, exist_ok=True)

    # We will build metadata lists for train, val, and test to write them as matching CSVs
    train_metadata_rows = []
    val_metadata_rows = []
    test_metadata_rows = []

    # Process each class
    total_copied = 0
    for short_name, full_name in CLASSES_TO_USE.items():
        class_df = df[df['dx'] == short_name]
        
        # Filter class_df to rows where we actually have the image file
        class_df = class_df[class_df['image_id'].isin(images)]
        
        # Shuffle records deterministically using random.sample
        records = class_df.to_dict('records')
        random.shuffle(records)

        # Limit per class
        records = records[:MAX_PER_CLASS]

        # Split indices
        n = len(records)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        train_records = records[:n_train]
        val_records = records[n_train:n_train + n_val]
        test_records = records[n_train + n_val:]

        # Copy images and keep metadata
        for r in train_records:
            img_id = r['image_id']
            shutil.copy2(images[img_id], TRAIN_DIR / full_name / f"{img_id}.jpg")
            r['class_name'] = full_name
            train_metadata_rows.append(r)
            
        for r in val_records:
            img_id = r['image_id']
            shutil.copy2(images[img_id], VAL_DIR / full_name / f"{img_id}.jpg")
            r['class_name'] = full_name
            val_metadata_rows.append(r)
            
        for r in test_records:
            img_id = r['image_id']
            shutil.copy2(images[img_id], TEST_DIR / full_name / f"{img_id}.jpg")
            r['class_name'] = full_name
            test_metadata_rows.append(r)

        print(f"\n{full_name} ({short_name}):")
        print(f"  Train: {len(train_records)} | Val: {len(val_records)} | Test: {len(test_records)}")
        total_copied += len(train_records) + len(val_records) + len(test_records)

    # Save matching metadata files
    pd.DataFrame(train_metadata_rows).to_csv(DATA_DIR / "train_metadata.csv", index=False)
    pd.DataFrame(val_metadata_rows).to_csv(DATA_DIR / "val_metadata.csv", index=False)
    pd.DataFrame(test_metadata_rows).to_csv(DATA_DIR / "test_metadata.csv", index=False)

    print(f"\n{'=' * 60}")
    print(f"  Done! Total images organized: {total_copied}")
    print(f"  Train: {TRAIN_DIR}")
    print(f"  Val:   {VAL_DIR}")
    print(f"  Test:  {TEST_DIR}")
    print(f"  Metadata files saved to:")
    print(f"     → {DATA_DIR / 'train_metadata.csv'}")
    print(f"     → {DATA_DIR / 'val_metadata.csv'}")
    print(f"     → {DATA_DIR / 'test_metadata.csv'}")
    print(f"{'=' * 60}")
    return True

if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    organize_data()
