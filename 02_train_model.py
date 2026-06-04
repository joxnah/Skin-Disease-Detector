"""
Step 2: Train the skin disease classification model.

Uses transfer learning with a choice of pre-trained models (MobileNetV2, ResNet18, EfficientNet_B0).
Implements a 2-stage training process:
- Phase 1: Freeze the base model and train the custom classifier head.
- Phase 2: Unfreeze the base model and fine-tune all layers with a lower learning rate.

Includes hyperparameter tuning, model comparison options, and ROC/AUC curve generation.
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import time
import argparse

# ============================================================
# CONFIGURATION
# ============================================================
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Device Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Data Hyperparameters
IMAGE_SIZE = 224
BATCH_SIZE = 32

# ============================================================
# DATA TRANSFORMS (with augmentation for training)
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ============================================================
# HELPER: BUILD MODEL
# ============================================================
def build_model(model_name, num_classes):
    """Build the model architecture based on name and configure custom head."""
    print(f"\nBuilding model architecture: {model_name}...")
    
    if model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        in_features = model.last_channel
        # Replace the classifier head
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        classifier_params = model.classifier.parameters()
        
    elif model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        # Replace the classifier head
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        classifier_params = model.fc.parameters()
        
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        # Replace the classifier head
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        classifier_params = model.classifier.parameters()
        
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose from mobilenet_v2, resnet18, efficientnet_b0.")
        
    return model, classifier_params

# ============================================================
# TRAIN FUNCTION
# ============================================================
def run_training_pipeline(model_name, epochs_head, epochs_fine, lr_head, lr_fine, num_workers=2):
    # Load Datasets
    print("Loading datasets...")
    train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(DATA_DIR / "val", transform=val_test_transform)
    test_dataset = datasets.ImageFolder(DATA_DIR / "test", transform=val_test_transform)

    # Use multi-threaded data loading for speed, falling back to 0 on Windows if issues occur
    try:
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers)
    except Exception:
        print("Falling back to num_workers=0...")
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"\nClasses ({num_classes}): {class_names}")
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    # Save class names for the app
    with open(MODEL_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f)

    # Build model
    model, classifier_params = build_model(model_name, num_classes)
    model = model.to(DEVICE)

    # Loss criterion
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0

    # --------------------------------------------------------
    # PHASE 1: TRAIN CLASSIFIER HEAD ONLY
    # --------------------------------------------------------
    if epochs_head > 0:
        print(f"\n=== PHASE 1: Training classifier head only for {epochs_head} epochs ===")
        # Freeze base parameters
        for name, param in model.named_parameters():
            if model_name == "resnet18" and "fc" in name:
                param.requires_grad = True
            elif model_name in ["mobilenet_v2", "efficientnet_b0"] and "classifier" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        optimizer = optim.Adam(classifier_params, lr=lr_head)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

        for epoch in range(epochs_head):
            start_time = time.time()
            
            # Train
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            train_loss = running_loss / len(train_loader)
            train_acc = 100. * correct / total
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # Val
            model.eval()
            val_loss = 0.0
            correct_val = 0
            total_val = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    total_val += labels.size(0)
                    correct_val += predicted.eq(labels).sum().item()

            val_loss /= len(val_loader)
            val_acc = 100. * correct_val / total_val
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            scheduler.step(val_loss)

            elapsed = time.time() - start_time
            print(f"Epoch Head [{epoch+1:2d}/{epochs_head}] "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% | Time: {elapsed:.1f}s")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), MODEL_DIR / "best_model.pth")
                print(f"  → Saved best model (val_acc: {val_acc:.1f}%)")

    # --------------------------------------------------------
    # PHASE 2: UNFREEZE & FINE-TUNE ALL LAYERS
    # --------------------------------------------------------
    if epochs_fine > 0:
        print(f"\n=== PHASE 2: Fine-tuning all layers for {epochs_fine} epochs ===")
        # Unfreeze all layers
        for param in model.parameters():
            param.requires_grad = True

        # Use a much lower learning rate for fine-tuning
        optimizer = optim.Adam(model.parameters(), lr=lr_fine)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

        # In case we didn't train head, load best model if it exists
        if epochs_head == 0 and (MODEL_DIR / "best_model.pth").exists():
            try:
                model.load_state_dict(torch.load(MODEL_DIR / "best_model.pth", map_location=DEVICE))
            except Exception:
                pass

        for epoch in range(epochs_fine):
            start_time = time.time()
            
            # Train
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            train_loss = running_loss / len(train_loader)
            train_acc = 100. * correct / total
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # Val
            model.eval()
            val_loss = 0.0
            correct_val = 0
            total_val = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    total_val += labels.size(0)
                    correct_val += predicted.eq(labels).sum().item()

            val_loss /= len(val_loader)
            val_acc = 100. * correct_val / total_val
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            scheduler.step(val_loss)

            elapsed = time.time() - start_time
            print(f"Epoch Fine [{epoch+1:2d}/{epochs_fine}] "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% | Time: {elapsed:.1f}s")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), MODEL_DIR / "best_model.pth")
                print(f"  → Saved best model (val_acc: {val_acc:.1f}%)")

    print(f"\nTraining complete! Best validation accuracy: {best_val_acc:.1f}%")

    # Save final model info
    with open(MODEL_DIR / "model_info.json", "w") as f:
        json.dump({"model_name": model_name, "best_val_acc": best_val_acc}, f)

    # --------------------------------------------------------
    # PLOT TRAINING CURVES
    # --------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(train_losses, label='Train Loss', linewidth=2)
    ax1.plot(val_losses, label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(train_accs, label='Train Accuracy', linewidth=2)
    ax2.plot(val_accs, label='Val Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training & Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "training_curves.png", dpi=150, bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------
    # EVALUATE ON TEST SET
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("  EVALUATING ON TEST SET")
    print("=" * 60)

    # Load best model
    model, _ = build_model(model_name, num_classes)
    model.load_state_dict(torch.load(MODEL_DIR / "best_model.pth", map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Print classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel='True Label',
           xlabel='Predicted Label',
           title=f'Confusion Matrix ({model_name})')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {MODEL_DIR / 'confusion_matrix.png'}")

    # --------------------------------------------------------
    # PLOT ROC/AUC CURVES (One-vs-Rest)
    # --------------------------------------------------------
    bin_labels = label_binarize(all_labels, classes=range(num_classes))
    
    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(bin_labels[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'ROC {class_names[i]} (AUC = {roc_auc:.3f})')
        
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves per Class (Image Model: {model_name})')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(MODEL_DIR / "roc_auc_curves_image.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Multi-class ROC/AUC curves saved to {MODEL_DIR / 'roc_auc_curves_image.png'}")

    # Melanoma specific analysis
    try:
        mel_idx = class_names.index("melanoma")
        mel_tp = cm[mel_idx, mel_idx]
        mel_fn = sum(cm[mel_idx, :]) - mel_tp
        mel_total = sum(cm[mel_idx, :])
        mel_fnr = (mel_fn / mel_total) if mel_total > 0 else 0.0
        print(f"\nMelanoma Sensitivity Details:")
        print(f"  Total Melanoma Cases in Test Set: {mel_total}")
        print(f"  Melanoma Correctly Identified: {mel_tp}")
        print(f"  Melanoma Missed (False Negatives): {mel_fn}")
        print(f"  Melanoma False Negative Rate (FNR): {mel_fnr*100:.1f}% (Sensitivity: {(1-mel_fnr)*100:.1f}%)")
    except ValueError:
        pass

    return best_val_acc

# ============================================================
# HYPERPARAMETER TUNING
# ============================================================
def run_hyperparameter_search(model_name):
    """Executes a small, quick search over important hyperparams using train/val data."""
    print("\n" + "=" * 60)
    print("  RUNNING HYPERPARAMETER SEARCH")
    print("=" * 60)
    
    lrs = [1e-3, 5e-4]
    dropouts = [0.3, 0.5]
    best_acc = 0.0
    best_params = {}
    
    # We run small 2-epoch trials for speed
    for lr in lrs:
        for dob in dropouts:
            print(f"\nEvaluating Trial: Learning Rate={lr}, Dropout={dob}")
            # Load dataset subsets
            train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
            val_dataset = datasets.ImageFolder(DATA_DIR / "val", transform=val_test_transform)
            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            
            num_classes = len(train_dataset.classes)
            model, classifier_params = build_model(model_name, num_classes)
            
            # Adjust dropout in the head dynamically
            if hasattr(model, 'classifier') and isinstance(model.classifier, nn.Sequential):
                model.classifier[0] = nn.Dropout(dob)
                model.classifier[3] = nn.Dropout(dob)
            elif hasattr(model, 'fc') and isinstance(model.fc, nn.Sequential):
                model.fc[0] = nn.Dropout(dob)
                model.fc[3] = nn.Dropout(dob)
                
            model = model.to(DEVICE)
            
            # Freeze base
            for name, param in model.named_parameters():
                if "classifier" in name or "fc" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
                    
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(classifier_params, lr=lr)
            
            # Train 2 epochs
            for epoch in range(2):
                model.train()
                for images, labels in train_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
            # Evaluate on validation
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    outputs = model(images)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
            acc = 100. * correct / total
            print(f"Trial validation accuracy: {acc:.1f}%")
            
            if acc > best_acc:
                best_acc = acc
                best_params = {'lr': lr, 'dropout': dob}
                
    print(f"\nBest Hyperparameters Found: LR={best_params['lr']}, Dropout={best_params['dropout']} (Val Acc: {best_acc:.1f}%)")
    return best_params

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Skin Disease Image Classifier")
    parser.add_argument("--model", type=str, default="mobilenet_v2", 
                        choices=["mobilenet_v2", "resnet18", "efficientnet_b0"],
                        help="CNN model backbone (default: mobilenet_v2)")
    parser.add_argument("--epochs-head", type=int, default=8,
                        help="Epochs for Phase 1 (head training, default: 8)")
    parser.add_argument("--epochs-fine", type=int, default=12,
                        help="Epochs for Phase 2 (fine-tuning, default: 12)")
    parser.add_argument("--lr-head", type=float, default=1e-3,
                        help="Learning rate for Phase 1 (default: 1e-3)")
    parser.add_argument("--lr-fine", type=float, default=1e-5,
                        help="Learning rate for Phase 2 (default: 1e-5)")
    parser.add_argument("--tune", action="store_true",
                        help="Run quick hyperparameter search first")
    parser.add_argument("--num-workers", type=int, default=2,
                        help="Number of workers for data loaders (default: 2)")
                        
    args = parser.parse_args()
    
    # Check if data exists
    if not (DATA_DIR / "train").exists():
        print(f"ERROR: Train dataset folder not found at {DATA_DIR / 'train'}.")
        print("Please run python 01_download_data.py first to construct data splits.")
        exit(1)
        
    lr_head_opt = args.lr_head
    
    if args.tune:
        best_hparams = run_hyperparameter_search(args.model)
        lr_head_opt = best_hparams['lr']
        print(f"Updating Phase 1 learning rate to tuned value: {lr_head_opt}")

    run_training_pipeline(
        model_name=args.model,
        epochs_head=args.epochs_head,
        epochs_fine=args.epochs_fine,
        lr_head=lr_head_opt,
        lr_fine=args.lr_fine,
        num_workers=args.num_workers
    )
