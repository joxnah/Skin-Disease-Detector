# Skin Disease Detector — Multi-Modal AI Classification

A medical computer vision project that classifies dermoscopic skin lesion images into 5 categories using a multi-modal late-fusion approach: a PyTorch CNN image model combined with a Random Forest trained on patient demographic metadata.

---

> **Disclaimer:** This application is for educational and research purposes only. It is not a certified medical device and must never replace professional clinical diagnosis. Always consult a qualified dermatologist for any skin health concern.

---

## What It Does

1. Accepts a dermoscopic image (upload or camera) and optional patient metadata (age, sex, lesion site).
2. Runs three parallel inference paths: a CNN image model, a tabular Random Forest, and a late-fusion ensemble combining both (80% image / 20% demographic).
3. Displays confidence scores per class, a clinical severity rating, and a recommended action.
4. Escalates to a melanoma warning if the ensemble melanoma probability exceeds a configurable threshold.

---

## Target Classes

| Code | Condition | Severity |
|:---:|:---|:---:|
| `mel` | Melanoma | Dangerous / Malignant |
| `bcc` | Basal Cell Carcinoma | Cancerous |
| `akiec` | Actinic Keratosis | Pre-cancerous |
| `bkl` | Benign Keratosis | Benign |
| `nv` | Melanocytic Nevus (Mole) | Benign |

---

## Project Structure

```
skin-disease-detector/
├── 01_download_data.py          # Dataset download, balancing, and train/val/test split
├── 02_train_model.py            # CNN transfer learning training pipeline (Phase 1 + fine-tune)
├── 02_train_tabular_ensemble.py # Random Forest tabular model + late-fusion evaluation
├── app/
│   └── app.py                   # Streamlit multi-modal inference dashboard
├── data/
│   ├── raw/                     # HAM10000 raw images + metadata CSV (manual download)
│   ├── train/                   # Organized training split by class (80%)
│   ├── val/                     # Validation split (10%)
│   ├── test/                    # Test split (10%)
│   ├── train_metadata.csv       # Demographic metadata aligned to train split
│   ├── val_metadata.csv
│   └── test_metadata.csv
├── models/
│   ├── best_model.pth           # Best CNN weights (saved by validation accuracy)
│   ├── best_tabular_model.joblib
│   ├── tabular_pipeline.joblib  # Fitted preprocessing pipeline for tabular features
│   ├── class_names.json
│   ├── model_info.json          # Records which CNN backbone was used
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_auc_curves.png       # Tri-model ROC comparison
│   └── clinical_safety_audit.json
└── requirements.txt
```

---

## Setup

### 1. Create virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

PyTorch must be installed with the CUDA build separately — the default `pip install torch` gives the CPU-only version.

```powershell
# Install PyTorch with CUDA 12.8 support (for NVIDIA GPUs)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install remaining dependencies
pip install -r requirements.txt
```

Verify GPU is detected:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### 3. Download the dataset

This project uses the [HAM10000 dataset](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000).

**Option A — Kaggle API (automatic):**
1. Go to your Kaggle account → API → Create New API Token.
2. Place `kaggle.json` in `C:\Users\<username>\.kaggle\`.
3. Run `python 01_download_data.py` — it will download and extract automatically.

**Option B — Manual:**
1. Download the dataset ZIP from Kaggle (~5.2 GB).
2. Extract and place the following inside `data/raw/`:
   - `HAM10000_metadata.csv`
   - All `.jpg` images (from `HAM10000_images_part_1` and `HAM10000_images_part_2`)
3. Run `python 01_download_data.py`.

The script caps each class at 600 images and splits into 80/10/10 train/val/test, then saves matching demographic metadata CSVs.

---

## Training

### Step 1 — Train the CNN image model

```powershell
python 02_train_model.py
```

Default: MobileNetV2, 8 epochs head-only + 12 epochs full fine-tune.

Available arguments:

| Argument | Default | Description |
|:---|:---:|:---|
| `--model` | `mobilenet_v2` | Backbone: `mobilenet_v2`, `resnet18`, `efficientnet_b0` |
| `--epochs-head` | `8` | Phase 1 epochs (classifier head only, base frozen) |
| `--epochs-fine` | `12` | Phase 2 epochs (all layers unfrozen, lower LR) |
| `--lr-head` | `1e-3` | Learning rate for Phase 1 |
| `--lr-fine` | `1e-5` | Learning rate for Phase 2 |
| `--tune` | off | Run a quick hyperparameter search before training |
| `--num-workers` | `2` | DataLoader worker count (use `0` if you get multiprocessing errors on Windows) |

Example:

```powershell
python 02_train_model.py --model efficientnet_b0 --epochs-head 10 --epochs-fine 15
```

Outputs saved to `models/`: best weights, training curves, confusion matrix, and per-class ROC/AUC curves.

### Step 2 — Train the tabular ensemble

Requires the CNN model from Step 1 to already exist.

```powershell
python 02_train_tabular_ensemble.py
```

This trains a 150-tree balanced Random Forest on age, sex, and anatomical site using stratified 5-fold cross-validation, then evaluates all three systems (image-only, tabular-only, late-fusion ensemble) on the test set. Also runs a melanoma false-negative rate audit and a demographic subgroup fairness analysis.

Outputs: `best_tabular_model.joblib`, `tabular_pipeline.joblib`, `roc_auc_curves.png`, `clinical_safety_audit.json`.

---

## Running the App

Both model files (`best_model.pth` and `best_tabular_model.joblib`) must exist before launching.

```powershell
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.

**App features:**
- Upload or capture a dermoscopic image
- Enter patient age, sex, and lesion site
- View predictions from all three models side-by-side
- Configurable melanoma sensitivity escalation threshold (sidebar)
- Clinical guidance and condition descriptions per prediction
- Fitzpatrick skin tone bias warning (HAM10000 skews toward fair skin types I–III)

---

## Known Limitations

- **Dataset bias:** HAM10000 predominantly represents Fitzpatrick skin types I–III. Performance on darker skin tones is not validated.
- **GPU requirement for fast training:** CPU training is possible but slow. Install the CUDA build of PyTorch for GPU acceleration.
- **Windows multiprocessing:** If DataLoader errors occur, pass `--num-workers 0` to the training script.
