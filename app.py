import os
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model

# Streamlit Page Setup
st.set_page_config(
    page_title="Rice Leaf Disease Detector",
    page_icon="🌾",
    layout="centered"
)

MODEL_PATH = 'rice_leaf_model.h5'
DATASET_PATH = 'dataset'
IMG_SIZE = (224, 224)

# 10 Target Rice Leaf Categories
DEFAULT_CLASS_NAMES = [
    'Bacterial Leaf Blight',
    'Brown Spot',
    'Healthy',
    'Leaf Blast',
    'Leaf Blight',
    'Leaf Scald',
    'Narrow Brown Spot',
    'Rice Hispa',
    'Sheath Blight',
    'Tungro'
]


@st.cache_resource
def load_trained_model():
    """Load the trained Keras neural network model."""
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    return None


def get_class_labels():
    """Dynamically read subfolder names if available, else use default list."""
    if os.path.exists(DATASET_PATH):
        subfolders = sorted([
            f for f in os.listdir(DATASET_PATH)
            if os.path.isdir(os.path.join(DATASET_PATH, f)) and not f.startswith('.')
        ])
        if len(subfolders) == 10:
            return subfolders
    return DEFAULT_CLASS_NAMES


def preprocess_image(image):
    """Preprocess uploaded image tensor for MobileNetV2 inference."""
    image = image.resize(IMG_SIZE)
    img_array = np.array(image, dtype=np.float32)

    # Handle grayscale or RGBA image channels
    if img_array.ndim == 2:
        img_array = np.stack((img_array,) * 3, axis=-1)
    elif img_array.shape[-1] == 4:
        img_array = img_array[..., :3]

    # Normalize pixel intensity range to [0, 1]
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)
    return img_array


def main():
    st.title("🌾 Rice Leaf Disease Detection System")
    st.markdown("### EEI6278 / EES5229 Mini-Project Demonstration (Question 5)")
    st.markdown("Upload a rice leaf image to predict the disease category and confidence score.")
    st.divider()

    # Load Model & Categories
    model = load_trained_model()
    class_labels = get_class_labels()

    if model is None:
        st.error(f"❌ Error: Model file '{MODEL_PATH}' not found. Please ensure 'rice_leaf_model.h5' exists in the folder.")
        return

    # Image Uploader Component
    uploaded_file = st.file_uploader(
        "Choose a Rice Leaf Image...",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        # Display Uploaded Image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Input Image", use_column_width=True)

        if st.button("🔍 Predict Disease"):
            with st.spinner("Analyzing leaf patterns using Neural Network..."):
                # Run Model Inference
                processed_img = preprocess_image(image)
                predictions = model.predict(processed_img)[0]
                predicted_class_idx = np.argmax(predictions)
                confidence_score = float(predictions[predicted_class_idx]) * 100
                predicted_label = class_labels[predicted_class_idx]

            # Output Diagnostic Results
            st.divider()
            st.subheader("🎯 Diagnostic Output")

            if 'healthy' in predicted_label.lower():
                st.success(f"**Predicted Status:** {predicted_label}")
            else:
                st.warning(f"**Predicted Disease:** {predicted_label}")

            st.metric(label="Prediction Confidence Score", value=f"{confidence_score:.2f}%")

            # Probability Breakdown
            st.markdown("#### Probability Distribution Across 10 Classes:")
            for idx, prob in enumerate(predictions):
                st.progress(float(prob), text=f"{class_labels[idx]}: {prob * 100:.2f}%")


if __name__ == '__main__':
    main()
