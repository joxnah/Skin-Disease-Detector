"""
Step 3: Streamlit Web App for Skin Disease Detection.

Features:
- Smartphone camera capture
- Image upload fallback
- Real-time prediction with confidence scores
- Medical disclaimer
"""

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
import numpy as np
from pathlib import Path

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Skin Disease Detector",
    page_icon="🔬",
    layout="centered"
)

# ============================================================
# PATHS
# ============================================================
PROJECT_DIR = Path(__file__).parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"
CLASS_NAMES_PATH = PROJECT_DIR / "models" / "class_names.json"

# ============================================================
# DISEASE INFO (for displaying to the user)
# ============================================================
DISEASE_INFO = {
    "actinic_keratoses": {
        "name": "Actinic Keratosis",
        "severity": "⚠️ Pre-cancerous",
        "description": "Rough, scaly patches caused by sun damage. Can develop into skin cancer if untreated.",
        "action": "Consult a dermatologist for evaluation and possible treatment."
    },
    "basal_cell_carcinoma": {
        "name": "Basal Cell Carcinoma",
        "severity": "🔴 Cancerous",
        "description": "The most common type of skin cancer. Usually grows slowly and rarely spreads.",
        "action": "See a dermatologist as soon as possible for diagnosis and treatment."
    },
    "benign_keratosis": {
        "name": "Benign Keratosis",
        "severity": "🟢 Benign",
        "description": "A non-cancerous skin growth, such as seborrheic keratosis. Common and harmless.",
        "action": "Generally no treatment needed, but monitor for changes."
    },
    "melanocytic_nevi": {
        "name": "Melanocytic Nevus (Mole)",
        "severity": "🟢 Benign",
        "description": "A common mole. Most are harmless but should be monitored for changes.",
        "action": "Monitor using the ABCDE rule (Asymmetry, Border, Color, Diameter, Evolving)."
    },
    "melanoma": {
        "name": "Melanoma",
        "severity": "🔴 Dangerous",
        "description": "The most serious type of skin cancer. Early detection is critical for survival.",
        "action": "Seek immediate medical attention from a dermatologist."
    },
}

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    """Load the trained model and class names."""
    # Load class names
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)

    # Build model architecture (must match training)
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, len(class_names))
    )

    # Load trained weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    return model, class_names


# ============================================================
# PREDICTION FUNCTION
# ============================================================
def predict(model, image, class_names):
    """Run prediction on an image."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Preprocess
    img_tensor = transform(image).unsqueeze(0)  # Add batch dimension

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    predicted_class = class_names[predicted_idx.item()]
    confidence_pct = confidence.item() * 100

    # Get all class probabilities
    all_probs = {class_names[i]: probabilities[0][i].item() * 100
                 for i in range(len(class_names))}

    return predicted_class, confidence_pct, all_probs


# ============================================================
# UI
# ============================================================
def main():
    # Header
    st.title("🔬 Skin Disease Detector")
    st.markdown("**AI-powered skin lesion classification using Machine Learning**")

    # Disclaimer
    st.warning(
        "⚠️ **Medical Disclaimer:** This app is for **educational purposes only** "
        "and is NOT a substitute for professional medical advice. "
        "Always consult a qualified dermatologist for skin concerns."
    )

    st.divider()

    # Check if model exists
    if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        st.error(
            "❌ Model not found! Please train the model first by running:\n\n"
            "```\npython 01_download_data.py\npython 02_train_model.py\n```"
        )
        return

    # Load model
    model, class_names = load_model()

    # Input method selection
    st.subheader("📸 Capture or Upload an Image")
    input_method = st.radio(
        "Choose input method:",
        ["📱 Camera (smartphone)", "📁 Upload image"],
        horizontal=True
    )

    image = None

    if input_method == "📱 Camera (smartphone)":
        camera_image = st.camera_input("Take a photo of the skin lesion")
        if camera_image is not None:
            image = Image.open(camera_image).convert("RGB")

    else:
        uploaded_file = st.file_uploader(
            "Upload a skin lesion image",
            type=["jpg", "jpeg", "png", "bmp"]
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")

    # Run prediction
    if image is not None:
        # Show the image
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Input Image", use_container_width=True)

        # Predict
        with st.spinner("🧠 Analyzing..."):
            predicted_class, confidence, all_probs = predict(model, image, class_names)

        # Display results
        with col2:
            info = DISEASE_INFO.get(predicted_class, {})

            st.subheader("📊 Results")
            st.metric(
                label="Prediction",
                value=info.get("name", predicted_class)
            )
            st.metric(
                label="Confidence",
                value=f"{confidence:.1f}%"
            )

            severity = info.get("severity", "Unknown")
            st.markdown(f"**Severity:** {severity}")

        # Detailed info
        st.divider()
        st.subheader("ℹ️ About this condition")
        st.markdown(f"**{info.get('description', 'No description available.')}**")
        st.info(f"💡 **Recommended action:** {info.get('action', 'Consult a doctor.')}")

        # Confidence chart for all classes
        st.divider()
        st.subheader("📈 Confidence for all classes")

        # Sort by probability
        sorted_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))
        for class_name, prob in sorted_probs.items():
            display_name = DISEASE_INFO.get(class_name, {}).get("name", class_name)
            st.progress(prob / 100, text=f"{display_name}: {prob:.1f}%")

        # Low confidence warning
        if confidence < 60:
            st.warning(
                "⚠️ The model has **low confidence** in this prediction. "
                "The image may not be clear enough or the condition may not be "
                "in the training dataset. Please consult a professional."
            )

    # Footer
    st.divider()
    st.markdown(
        "<div style='text-align: center; color: gray; font-size: 0.8em;'>"
        "Built with PyTorch & Streamlit | AI Olympiad Project<br>"
        "This is a student project for educational purposes only."
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
