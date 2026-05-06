# 🔬 Skin Disease Detector

An AI-powered skin lesion classification app built with PyTorch and Streamlit. Upload or photograph a skin lesion and get an instant prediction across 5 common skin conditions.

> ⚠️ **Medical Disclaimer:** This project is for **educational purposes only** and is NOT a substitute for professional medical advice. Always consult a qualified dermatologist for any skin concerns.

---

## 🧠 How It Works

The model uses **transfer learning** on top of **MobileNetV2** (pretrained on ImageNet). Only the classifier head is trained — the base feature extractor is frozen — which makes training fast even on CPU.

**Dataset:** [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) — 10,000+ dermatoscopic images.

**5 Detected Conditions:**

| Class | Label | Type |
|---|---|---|
| Melanocytic Nevus | Common mole | 🟢 Benign |
| Melanoma | Skin cancer | 🔴 Dangerous |
| Benign Keratosis | Seborrheic keratosis | 🟢 Benign |
| Basal Cell Carcinoma | Skin cancer | 🔴 Cancerous |
| Actinic Keratoses | Pre-cancerous lesion | ⚠️ Pre-cancerous |

---

## 📁 Project Structure

```
skin-disease-detector/
├── app/
│   └── app.py                # Streamlit web app
├── data/                     # Auto-populated after Step 1
│   ├── raw/                  # Place HAM10000 files here
│   ├── train/
│   ├── val/
│   └── test/
├── models/                   # Auto-populated after Step 2
│   ├── best_model.pth
│   ├── class_names.json
│   ├── training_curves.png
│   └── confusion_matrix.png
├── 01_download_data.py       # Data preparation script
├── 02_train_model.py         # Model training script
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/joxnah/Skin-Disease-Detector.git
cd Skin-Disease-Detector
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Step 1 — Download & Prepare Data

The model trains on the **HAM10000** dataset from Kaggle. You need a free Kaggle account to download it.

1. Go to: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
2. Click **Download** and extract the ZIP
3. Copy the following into `data/raw/`:
   - `HAM10000_metadata.csv`
   - All `.jpg` images (from `HAM10000_images_part_1` and `HAM10000_images_part_2`)

4. Run the data preparation script:

```bash
python 01_download_data.py
```

This splits the images into `train/`, `val/`, and `test/` folders (80/10/10 split, up to 600 images per class).

---

## 🏋️ Step 2 — Train the Model

```bash
python 02_train_model.py
```

Training runs for **20 epochs** using Adam optimizer with a learning rate scheduler. It will automatically use your GPU if one is available (CUDA), otherwise falls back to CPU.

After training you'll find in `models/`:
- `best_model.pth` — the best checkpoint by validation accuracy
- `class_names.json` — class label mapping
- `training_curves.png` — loss & accuracy plots
- `confusion_matrix.png` — per-class breakdown

**Expected training time:** ~10–30 minutes on GPU, longer on CPU.

---

## 🌐 Step 3 — Run the Web App

```bash
streamlit run app/app.py
```

Then open your browser at **http://localhost:8501**

The app lets you:
- 📱 Take a photo directly with your smartphone camera
- 📁 Upload an existing image (JPG, PNG, BMP)
- See the **predicted condition**, **confidence score**, and a **breakdown for all 5 classes**

---

## ⚙️ Requirements

- Python 3.8+
- PyTorch (CPU or CUDA)
- See `requirements.txt` for the full list:

```
torch
torchvision
numpy
pandas
matplotlib
scikit-learn
streamlit
opencv-python
Pillow
```

---

## 📊 Model Architecture

```
MobileNetV2 (frozen, pretrained on ImageNet)
    └── Custom Classifier Head
        ├── Dropout(0.3)
        ├── Linear(1280 → 128)
        ├── ReLU
        ├── Dropout(0.3)
        └── Linear(128 → 5)
```

Input images are resized to **224×224** and normalized with ImageNet mean/std.

Training augmentations: horizontal/vertical flip, rotation (±20°), color jitter.

---

## 🤝 Contributing

Pull requests are welcome! If you find a bug or want to improve the model or UI, feel free to open an issue or submit a PR.

---

*Built with PyTorch & Streamlit — AI Olympiad student project.*
