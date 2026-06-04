"""
Step 3: Streamlit Web App for Multi-Modal Skin Disease Detection.

Features:
- Image capture & upload interface
- Tabular demographic inputs (Age, Sex, Anatomical Site)
- Tri-Model Inference (Image Model, Tabular Model, Late-Fusion Ensemble)
- Clinical safety panels (Melanoma Sensitivity Threshold, Fitzpatrick Bias, Subgroup Fairness)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
import numpy as np
import pandas as pd
import joblib
from tabular_pipeline import TabularPipeline  # noqa: F401 — required for joblib unpickling

# ============================================================
# PAGE CONFIGURATION & STYLING
# ============================================================
st.set_page_config(
    page_title="Multi-Modal Skin Disease AI",
    page_icon="🔬",
    layout="wide"
)

# Modern UI Styling Override
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stAlert {
        border-radius: 10px;
    }
    .metric-card {
        background-color: #1e222b;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #00d4ff;
        margin-bottom: 10px;
    }
    .info-card {
        background-color: #1e222b;
        padding: 15px;
        border-radius: 10px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# PATHS
# ============================================================
PROJECT_DIR = Path(__file__).parent.parent
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.pth"
TABULAR_MODEL_PATH = MODEL_DIR / "best_tabular_model.joblib"
TABULAR_PIPE_PATH = MODEL_DIR / "tabular_pipeline.joblib"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
INFO_PATH = MODEL_DIR / "model_info.json"
SAFETY_AUDIT_PATH = MODEL_DIR / "clinical_safety_audit.json"

# ============================================================
# CLINICAL INFO
# ============================================================
DISEASE_INFO = {
    "actinic_keratoses": {
        "name": "Actinic Keratosis",
        "severity": "⚠️ Pre-cancerous",
        "color": "orange",
        "description": "Rough, scaly patches caused by long-term sun damage. Can progress to squamous cell carcinoma if untreated.",
        "action": "Consult a dermatologist for preventative treatment options (e.g., cryotherapy, topical creams)."
    },
    "basal_cell_carcinoma": {
        "name": "Basal Cell Carcinoma",
        "severity": "🔴 Cancerous",
        "color": "red",
        "description": "The most common form of skin cancer. Usually grows very slowly and rarely metastasizes, but can cause localized tissue destruction.",
        "action": "Consult a dermatologist as soon as possible for biopsy and standard surgical excision."
    },
    "benign_keratosis": {
        "name": "Benign Keratosis-like Lesion",
        "severity": "🟢 Benign",
        "color": "green",
        "description": "A benign skin growth including seborrheic keratoses and solar lentigines. Harmless and common.",
        "action": "No treatment is medically necessary. Periodic self-monitoring is recommended."
    },
    "melanocytic_nevi": {
        "name": "Melanocytic Nevus (Mole)",
        "severity": "🟢 Benign",
        "color": "green",
        "description": "A standard benign mole. Most are completely harmless, but should be monitored over time.",
        "action": "Perform regular self-checks using the ABCDE clinical rule (Asymmetry, Border, Color, Diameter, Evolving)."
    },
    "melanoma": {
        "name": "Melanoma",
        "severity": "🔴 Dangerous / Malignant",
        "color": "red",
        "description": "The most aggressive and lethal form of skin cancer. High propensity to metastasize rapidly.",
        "action": "⚠️ Seek IMMEDIATE medical evaluation and biopsy from a qualified dermatologist."
    },
}

# ============================================================
# LAZY LOAD MODELS
# ============================================================
@st.cache_resource
def load_all_models():
    """Load both the image PyTorch model and the tabular Random Forest model."""
    # 1. Load class names
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)
        
    num_classes = len(class_names)

    # 2. Reconstruct Image Model Backbone dynamically
    model_name = "mobilenet_v2"
    if INFO_PATH.exists():
        with open(INFO_PATH, "r") as f:
            info = json.load(f)
            model_name = info.get("model_name", "mobilenet_v2")

    if model_name == "mobilenet_v2":
        image_model = models.mobilenet_v2(weights=None)
        image_model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(image_model.last_channel, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    elif model_name == "resnet18":
        image_model = models.resnet18(weights=None)
        image_model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    elif model_name == "efficientnet_b0":
        image_model = models.efficientnet_b0(weights=None)
        in_features = image_model.classifier[1].in_features
        image_model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
    # Load PyTorch weights on CPU
    image_model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    image_model.eval()

    # 3. Load Tabular Model & Preprocessors
    tabular_model = joblib.load(TABULAR_MODEL_PATH)
    tabular_pipeline = joblib.load(TABULAR_PIPE_PATH)

    return image_model, tabular_model, tabular_pipeline, class_names

# ============================================================
# MULTI-MODAL PREDICTION ENGINE
# ============================================================
def run_predictions(image_model, tabular_model, pipeline, image, age, sex, localization, class_names):
    """Generates predictions for Image-only, Tabular-only, and Late-Fusion Ensemble."""
    
    # 1. Image Model Prediction
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        img_output = image_model(img_tensor)
        img_probs = torch.nn.functional.softmax(img_output, dim=1).numpy()[0]

    # 2. Tabular Model Prediction
    tab_df = pd.DataFrame([{
        'age': age,
        'sex': sex.lower(),
        'localization': localization.lower()
    }])
    X_tab = pipeline.transform(tab_df)
    tab_probs = tabular_model.predict_proba(X_tab)[0]

    # 3. Late-Fusion Ensemble
    ALPHA = 0.8
    ensemble_probs = ALPHA * img_probs + (1.0 - ALPHA) * tab_probs

    # Convert to maps
    class_img = {class_names[i]: img_probs[i] * 100 for i in range(len(class_names))}
    class_tab = {class_names[i]: tab_probs[i] * 100 for i in range(len(class_names))}
    class_ens = {class_names[i]: ensemble_probs[i] * 100 for i in range(len(class_names))}

    return class_img, class_tab, class_ens

# ============================================================
# MAIN APPLICATION
# ============================================================
def main():
    # Header
    st.title("🔬 Multi-Modal Skin Disease AI Assistant")
    st.markdown("**Unified Demographic Metadata (Tabular ML) + Dermoscopic Computer Vision System**")

    # RESPONSIBLE MEDICAL DISCLAIMER
    st.warning(
        "⚠️ **Clinical Warning & Disclaimer:** This application is for **educational/academic purposes only** and "
        "is not a certified diagnostic medical tool. It does not replace professional consultation. "
        "Always seek direct medical advice from a certified dermatologist for any lesion changes."
    )

    st.divider()

    # Safety checks
    if not MODEL_PATH.exists() or not TABULAR_MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        st.error(
            "❌ **Required models not found!** Please ensure you train both model pipelines by running:\n\n"
            "```bash\n"
            "python 01_download_data.py\n"
            "python 02_train_model.py\n"
            "python 02_train_tabular_ensemble.py\n"
            "```"
        )
        return

    # Load models
    image_model, tabular_model, tabular_pipeline, class_names = load_all_models()

    # Layout Setup: Left Sidebar for Settings, Main page split into inputs and results
    with st.sidebar:
        st.header("⚙️ Clinical System Settings")
        
        # CLINICAL SENSITIVITY SLIDER (threshold escalation for high risk)
        st.subheader("🛡️ Melanoma Risk Threshold")
        st.write("Escalate clinical warning if Melanoma joint probability exceeds:")
        mel_threshold = st.slider("Melanoma Sensitivity Threshold", min_value=5, max_value=50, value=20, step=5)
        st.caption(
            "Lowering this threshold increases sensitivity to critical Melanoma cases, "
            "optimizing clinical risk tolerance."
        )

        st.divider()
        st.subheader("📚 Dataset Representation Bias")
        st.info(
            "**Fitzpatrick Skin Tone Bias Alert:**\n\n"
            "The HAM10000 dataset is heavily composed of **Fair Skin Types (Fitzpatrick I-III)**. "
            "AI performance may be significantly biased on darker skin phototypes (IV-VI). "
            "Clinical safety dictates caution on high-melanin skin."
        )
        
        # Display Clinical Safety Stats if available
        if SAFETY_AUDIT_PATH.exists():
            with open(SAFETY_AUDIT_PATH, "r") as f:
                audit = json.load(f)
            st.divider()
            st.subheader("📊 Clinical Safety Performance")
            st.metric("Test Melanomas Analyzed", audit.get("total_melanomas", 0))
            st.metric("Ensemble False Negative Rate", f"{audit.get('ensemble_fnr', 0.0)*100:.1f}%")
            st.metric("Image Alone FNR", f"{audit.get('image_fnr', 0.0)*100:.1f}%")

    # Main Panel Inputs
    col_input_img, col_input_tab = st.columns([1, 1])

    with col_input_img:
        st.subheader("📷 Dermoscopic Image Acquisition")
        input_method = st.radio("Choose image source:", ["📁 Upload File", "📱 Camera Capture"], horizontal=True)
        
        image = None
        if input_method == "📁 Upload File":
            uploaded = st.file_uploader("Select dermoscopic image:", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                image = Image.open(uploaded).convert("RGB")
        else:
            camera_img = st.camera_input("Acquire lesion image:")
            if camera_img is not None:
                image = Image.open(camera_img).convert("RGB")

    with col_input_tab:
        st.subheader("📊 Patient Demographic Metadata")
        
        # Tabular feature fields
        age = st.slider("Patient Age (years):", min_value=0, max_value=100, value=45)
        sex = st.selectbox("Biological Sex:", ["Male", "Female", "Unknown"])
        localization = st.selectbox(
            "Lesion Anatomical Site:",
            ["Back", "Lower Extremity", "Trunk", "Upper Extremity", "Abdomen",
             "Face", "Chest", "Foot", "Neck", "Scalp", "Ear", "Hand", "Genital", "Unknown"]
        )
        
        st.markdown(
            f"<div class='info-card'>"
            f"<strong>Tabular ML Inputs Summary:</strong><br>"
            f"• Patient: {age} yr old {sex.lower()}<br>"
            f"• Localization: {localization}"
            f"</div>",
            unsafe_allow_html=True
        )

    # Inference Execution
    if image is not None:
        st.divider()
        st.subheader("🧠 Multi-Modal Tri-Model Inference Results")
        
        # Display image
        col_res_img, col_res_metrics = st.columns([1, 2])
        
        with col_res_img:
            st.image(image, caption="Analyzed Dermoscopic Area", use_container_width=True)
            
        with col_res_metrics:
            # Predict
            with st.spinner("Analyzing multi-modal inputs..."):
                class_img, class_tab, class_ens = run_predictions(
                    image_model, tabular_model, tabular_pipeline,
                    image, age, sex, localization, class_names
                )

            # Class mapping
            mel_prob = class_ens.get("melanoma", 0.0)
            
            # Clinical Decision Threshold Escalation
            pred_class = max(class_ens, key=class_ens.get)
            is_escalated = False
            
            if mel_prob >= mel_threshold and pred_class != "melanoma":
                pred_class = "melanoma"
                is_escalated = True
                
            info = DISEASE_INFO.get(pred_class, {})
            
            # Show top ensemble prediction
            color = info.get("color", "blue")
            st.markdown(
                f"<div class='metric-card'>"
                f"<h4>Joint Late-Fusion Prediction</h4>"
                f"<h2 style='color:{color}; margin: 0;'>{info.get('name', pred_class)}</h2>"
                f"<p style='margin:0;'>Severity: <strong>{info.get('severity', 'Unknown')}</strong></p>"
                f"</div>",
                unsafe_allow_html=True
            )
            
            if is_escalated:
                st.error(
                    f"🚨 **CLINICAL ESCALATION:** Joint Melanoma probability is **{mel_prob:.1f}%** which "
                    f"exceeds your sensitivity threshold of **{mel_threshold}%**. The assistant has "
                    f"escalated this to high-risk warning."
                )

            # Tab comparison columns
            col_tab_img, col_tab_tab, col_tab_ens = st.columns(3)
            
            with col_tab_img:
                st.write("**📷 Image Model (CNN)**")
                img_top = max(class_img, key=class_img.get)
                img_name = DISEASE_INFO.get(img_top, {}).get("name", img_top)
                st.metric(label=f"Top: {img_name}", value=f"{class_img[img_top]:.1f}%")
                
            with col_tab_tab:
                st.write("**📊 Tabular Model (RF)**")
                tab_top = max(class_tab, key=class_tab.get)
                tab_name = DISEASE_INFO.get(tab_top, {}).get("name", tab_top)
                st.metric(label=f"Top: {tab_name}", value=f"{class_tab[tab_top]:.1f}%")
                
            with col_tab_ens:
                st.write("**🧠 Joint Fusion Ensemble**")
                st.metric(
                    label=f"Top: {DISEASE_INFO.get(pred_class, {}).get('name', pred_class)}",
                    value=f"{class_ens[pred_class]:.1f}%"
                )

        # Class breakdown slider
        st.divider()
        st.subheader("📈 Probability Distribution across Services")
        
        # Sort by ensemble probability
        sorted_classes = sorted(class_ens.items(), key=lambda x: x[1], reverse=True)
        
        for name, prob in sorted_classes:
            display_name = DISEASE_INFO.get(name, {}).get("name", name)
            severity = DISEASE_INFO.get(name, {}).get("severity", "Unknown")
            
            st.write(f"**{display_name}** ({severity})")
            
            # Show bars for image, tabular, and ensemble
            st.progress(prob / 100.0, text=f"🧠 Unified Joint Probability: {prob:.1f}%")
            
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                st.caption(f"📷 Image probability: {class_img[name]:.1f}%")
            with sub_col2:
                st.caption(f"📊 Patient demographics probability: {class_tab[name]:.1f}%")
            st.markdown("<br>", unsafe_allow_html=True)

        # Condition breakdown details
        st.divider()
        st.subheader("ℹ️ Patient Education & Recommended Action")
        st.markdown(f"**Description:** {info.get('description', 'No details available.')}")
        
        if "melanoma" in pred_class or "basal" in pred_class:
            st.error(f"🚨 **Clinical Guidance:** {info.get('action')}")
        elif "actinic" in pred_class:
            st.warning(f"⚠️ **Clinical Guidance:** {info.get('action')}")
        else:
            st.success(f"🟢 **Clinical Guidance:** {info.get('action')}")

    # Footer
    st.divider()
    st.markdown(
        "<div style='text-align: center; color: gray; font-size: 0.8em;'>"
        "Designed and implemented using PyTorch, Scikit-Learn & Streamlit | AI Olympiad Advanced Upgrade<br>"
        "Patient demographical metadata trained via 150-tree balanced Random Forest with SMOTE balancing principles."
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
