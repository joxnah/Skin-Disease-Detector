"""
Step 2b: Train structured ML model and evaluate Multi-Modal Late-Fusion Ensemble.

Trains a Random Forest classifier on structured demographic patient metadata (age, sex, localization).
Defines a late-fusion ensemble joining the image model and the tabular model:
    P_ensemble = alpha * P_image + (1 - alpha) * P_tabular

Performs:
1. Stratified 5-Fold Cross-Validation on Tabular features.
2. Complete test set evaluation of Tabular model, Image model, and Ensemble model.
3. Generates unified ROC/AUC curves comparing the three services.
4. Performs a clinical fairness audit across biological sex and age brackets.
5. Computes the critical Melanoma False Negative Rate (FNR).
"""

import os
import json
import joblib
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from tabular_pipeline import TabularPipeline

# ============================================================
# CONFIGURATION
# ============================================================
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Weight for the image model in the ensemble (images are much more diagnostic than metadata)
ALPHA = 0.8  

# ============================================================
# IMAGE INFERENCE LOOPS
# ============================================================
def load_image_model(class_names):
    """Dynamically reconstructs and loads the trained PyTorch image model."""
    info_path = MODEL_DIR / "model_info.json"
    model_name = "mobilenet_v2" # fallback
    if info_path.exists():
        with open(info_path, "r") as f:
            info = json.load(f)
            model_name = info.get("model_name", "mobilenet_v2")

    print(f"Loading trained image model architecture: {model_name}...")
    num_classes = len(class_names)
    
    if model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.last_channel, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    elif model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
    # Load weights
    weights_path = MODEL_DIR / "best_model.pth"
    if not weights_path.exists():
        raise FileNotFoundError("Missing trained image model weights inside models/best_model.pth")
        
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model

def predict_images(model, image_ids, class_names):
    """Generates image model predictions for a list of image IDs."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    # Pre-build directory mapping
    id_to_path = {}
    for path in DATA_DIR.rglob("*.jpg"):
        id_to_path[path.stem] = path

    probs = []
    with torch.no_grad():
        for img_id in image_ids:
            if img_id not in id_to_path:
                # Mock uniform probs if image is missing
                probs.append(np.ones(len(class_names)) / len(class_names))
                continue
                
            img_path = id_to_path[img_id]
            try:
                img = Image.open(img_path).convert("RGB")
                tensor = transform(img).unsqueeze(0).to(DEVICE)
                output = model(tensor)
                p = torch.nn.functional.softmax(output, dim=1).cpu().numpy()[0]
                probs.append(p)
            except Exception as e:
                print(f"Error predicting image {img_id}: {e}")
                probs.append(np.ones(len(class_names)) / len(class_names))
                
    return np.array(probs)

# ============================================================
# MAIN PIPELINE
# ============================================================
def train_and_evaluate():
    # Load class names
    with open(MODEL_DIR / "class_names.json", "r") as f:
        class_names = json.load(f)
    num_classes = len(class_names)
    class_map = {name: i for i, name in enumerate(class_names)}

    # Load Metadata splits
    print("Loading demographic metadata...")
    train_df = pd.read_csv(DATA_DIR / "train_metadata.csv")
    val_df = pd.read_csv(DATA_DIR / "val_metadata.csv")
    test_df = pd.read_csv(DATA_DIR / "test_metadata.csv")

    # Combine train + val for tabular training cross-validation
    cv_df = pd.concat([train_df, val_df], ignore_index=True)

    # Initialize Preprocessor
    pipeline = TabularPipeline()
    pipeline.fit(cv_df)

    # Transform inputs
    X_cv = pipeline.transform(cv_df)
    y_cv = cv_df['class_name'].map(class_map).values

    X_test = pipeline.transform(test_df)
    y_test = test_df['class_name'].map(class_map).values

    print(f"Tabular features processed. Structured Feature Count: {X_cv.shape[1]}")
    print(f"Features: {pipeline.feature_names}")

    # --------------------------------------------------------
    # 1. STRATIFIED 5-FOLD CROSS-VALIDATION
    # --------------------------------------------------------
    print("\n" + "-" * 50)
    print("  Stratified 5-Fold Cross-Validation (Tabular RF Model)")
    print("-" * 50)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_accuracies = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_cv, y_cv)):
        fold_X_train, fold_X_val = X_cv[train_idx], X_cv[val_idx]
        fold_y_train, fold_y_val = y_cv[train_idx], y_cv[val_idx]
        
        clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        clf.fit(fold_X_train, fold_y_train)
        score = clf.score(fold_X_val, fold_y_val)
        cv_accuracies.append(score)
        print(f"Fold {fold+1}: Accuracy = {score * 100:.1f}%")
        
    print(f"Average CV Accuracy: {np.mean(cv_accuracies) * 100:.1f}% (+/- {np.std(cv_accuracies) * 100:.1f}%)")

    # Train final Tabular Model
    print("\nTraining final Random Forest Classifier on demographic features...")
    tabular_model = RandomForestClassifier(n_estimators=150, class_weight='balanced', random_state=42)
    tabular_model.fit(X_cv, y_cv)

    # Save Tabular Model & pipeline
    joblib.dump(tabular_model, MODEL_DIR / "best_tabular_model.joblib")
    joblib.dump(pipeline, MODEL_DIR / "tabular_pipeline.joblib")
    print("Saved Tabular Model and preprocessing pipeline successfully!")

    # --------------------------------------------------------
    # 2. IMAGE MODEL INFERENCE ON TEST SET
    # --------------------------------------------------------
    image_model = load_image_model(class_names)
    print("\nRunning Image Model inference on Test split...")
    test_image_ids = test_df['image_id'].tolist()
    image_probs = predict_images(image_model, test_image_ids, class_names)

    # --------------------------------------------------------
    # 3. TABULAR MODEL INFERENCE ON TEST SET
    # --------------------------------------------------------
    print("Running Tabular Model inference on Test split...")
    tabular_probs = tabular_model.predict_proba(X_test)

    # --------------------------------------------------------
    # 4. LATE-FUSION ENSEMBLE SYSTEM
    # --------------------------------------------------------
    print("\nCombining models using Multi-Modal Late Fusion...")
    ensemble_probs = ALPHA * image_probs + (1 - ALPHA) * tabular_probs
    ensemble_preds = np.argmax(ensemble_probs, axis=1)

    # --------------------------------------------------------
    # 5. TEST SET EVALUATIONS
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("  TEST SPLIT BENCHMARK RESULTS")
    print("=" * 60)

    image_preds = np.argmax(image_probs, axis=1)
    tabular_preds = np.argmax(tabular_probs, axis=1)

    print("\n📢 1. IMAGE MODEL ALONE:")
    print(classification_report(y_test, image_preds, target_names=class_names))

    print("\n📢 2. TABULAR MODEL ALONE:")
    print(classification_report(y_test, tabular_preds, target_names=class_names))

    print("\n📢 3. MULTI-MODAL LATE-FUSION ENSEMBLE:")
    print(classification_report(y_test, ensemble_preds, target_names=class_names))

    # --------------------------------------------------------
    # 6. ROC/AUC GENERATION (COMPARISON PLOT)
    # --------------------------------------------------------
    bin_y_test = label_binarize(y_test, classes=range(num_classes))
    
    plt.figure(figsize=(12, 10))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i in range(num_classes):
        # Image model ROC
        fpr_img, tpr_img, _ = roc_curve(bin_y_test[:, i], image_probs[:, i])
        auc_img = auc(fpr_img, tpr_img)
        
        # Tabular model ROC
        fpr_tab, tpr_tab, _ = roc_curve(bin_y_test[:, i], tabular_probs[:, i])
        auc_tab = auc(fpr_tab, tpr_tab)

        # Ensemble model ROC
        fpr_ens, tpr_ens, _ = roc_curve(bin_y_test[:, i], ensemble_probs[:, i])
        auc_ens = auc(fpr_ens, tpr_ens)

        plt.plot(fpr_img, tpr_img, linestyle=':', color=colors[i], alpha=0.6,
                 label=f'Image {class_names[i]} (AUC = {auc_img:.3f})')
        plt.plot(fpr_tab, tpr_tab, linestyle='--', color=colors[i], alpha=0.6,
                 label=f'Tabular {class_names[i]} (AUC = {auc_tab:.3f})')
        plt.plot(fpr_ens, tpr_ens, linestyle='-', color=colors[i], linewidth=2,
                 label=f'Ensemble {class_names[i]} (AUC = {auc_ens:.3f})')

    plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Multi-Modal Tri-Model Comparison ROC/AUC Curves')
    plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "roc_auc_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nUnified Tri-Model ROC/AUC curves saved successfully to {MODEL_DIR / 'roc_auc_curves.png'}")

    # --------------------------------------------------------
    # 7. CLINICAL SAFETY AUDIT: MELANOMA FALSE NEGATIVE RATE (FNR)
    # --------------------------------------------------------
    mel_idx = class_map.get("melanoma")
    if mel_idx is not None:
        print("\n" + "-" * 50)
        print("  Clinical Safety: Melanoma Sensitivity Audit")
        print("-" * 50)
        
        # True Melanoma cases mask
        mel_mask = (y_test == mel_idx)
        total_mel = np.sum(mel_mask)
        
        if total_mel > 0:
            # Image alone misses
            img_mel_preds = image_preds[mel_mask]
            img_fn = np.sum(img_mel_preds != mel_idx)
            img_fnr = img_fn / total_mel
            
            # Tabular alone misses
            tab_mel_preds = tabular_preds[mel_mask]
            tab_fn = np.sum(tab_mel_preds != mel_idx)
            tab_fnr = tab_fn / total_mel
            
            # Ensemble misses
            ens_mel_preds = ensemble_preds[mel_mask]
            ens_fn = np.sum(ens_mel_preds != mel_idx)
            ens_fnr = ens_fn / total_mel

            print(f"Total Melanoma cases in Test split: {total_mel}")
            print(f"Image Model Alone  - Missed: {img_fn} | False Negative Rate: {img_fnr * 100:.1f}% (Sensitivity: {(1 - img_fnr)*100:.1f}%)")
            print(f"Tabular Model Alone- Missed: {tab_fn} | False Negative Rate: {tab_fnr * 100:.1f}% (Sensitivity: {(1 - tab_fnr)*100:.1f}%)")
            print(f"Late-Fusion Ensemble- Missed: {ens_fn} | False Negative Rate: {ens_fnr * 100:.1f}% (Sensitivity: {(1 - ens_fnr)*100:.1f}%)")
            
            # Save clinical report
            clinical_stats = {
                "total_melanomas": int(total_mel),
                "image_fn": int(img_fn),
                "image_fnr": float(img_fnr),
                "tabular_fn": int(tab_fn),
                "tabular_fnr": float(tab_fnr),
                "ensemble_fn": int(ens_fn),
                "ensemble_fnr": float(ens_fnr)
            }
            with open(MODEL_DIR / "clinical_safety_audit.json", "w") as sf:
                json.dump(clinical_stats, sf, indent=4)
        else:
            print("No Melanoma cases present in test split for audit.")

    # --------------------------------------------------------
    # 8. PATIENT DEMOGRAPHIC SUBGROUP FAIRNESS AUDIT
    # --------------------------------------------------------
    print("\n" + "-" * 50)
    print("  Subgroup Fairness Audit: Demographic Analysis")
    print("-" * 50)

    # Sex Subgroup
    for sex in ['male', 'female']:
        sub_mask = (test_df['sex'].fillna('unknown').str.lower() == sex)
        sub_y = y_test[sub_mask]
        sub_preds = ensemble_preds[sub_mask]
        
        if len(sub_y) > 0:
            acc = np.mean(sub_preds == sub_y) * 100
            print(f"Biological Sex Subgroup [{sex.capitalize():<6}]: Accuracy = {acc:.1f}% (Sample Size = {len(sub_y)})")
            
    # Age Subgroup Brackets
    test_df['age_bracket'] = 'unknown'
    test_df.loc[test_df['age'] <= 40, 'age_bracket'] = 'Young (<=40)'
    test_df.loc[(test_df['age'] > 40) & (test_df['age'] <= 60), 'age_bracket'] = 'Middle-aged (41-60)'
    test_df.loc[test_df['age'] > 60, 'age_bracket'] = 'Senior (>60)'

    for bracket in ['Young (<=40)', 'Middle-aged (41-60)', 'Senior (>60)']:
        sub_mask = (test_df['age_bracket'] == bracket)
        sub_y = y_test[sub_mask]
        sub_preds = ensemble_preds[sub_mask]
        
        if len(sub_y) > 0:
            acc = np.mean(sub_preds == sub_y) * 100
            print(f"Age Bracket Subgroup     [{bracket:<18}]: Accuracy = {acc:.1f}% (Sample Size = {len(sub_y)})")

    print("\n" + "=" * 60)
    print("  MULTI-MODAL TRAINING COMPLETE & SAVED!")
    print("=" * 60)

if __name__ == "__main__":
    # Safety Check
    if not (DATA_DIR / "train_metadata.csv").exists():
        print("ERROR: Metadata splits not found inside data/ directory.")
        print("Please execute python 01_download_data.py first to build dataset splits.")
        exit(1)
        
    train_and_evaluate()
