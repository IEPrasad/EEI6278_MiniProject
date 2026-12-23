import os
import numpy as np

# Set non-interactive Matplotlib backend BEFORE importing pyplot to prevent macOS GUI crashes
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Configuration Parameters
DATASET_PATH = 'dataset'
MODEL_PATH = 'rice_leaf_model.h5'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CONFUSION_MATRIX_SAVE_PATH = 'confusion_matrix.png'


def main():
    print("=" * 70)
    print("EEI6278/EES5229 Mini-Project: Question 4 - Model Performance Evaluation")
    print("=" * 70)

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found. Please train the model first.")
        return

    # 1. Load Trained Model
    print(f"\n[Step 1/3] Loading trained model from '{MODEL_PATH}'...")
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")

    # 2. Setup Validation Data Generator (Without Shuffling for Evaluation)
    print("\n[Step 2/3] Preparing Validation Dataset for Evaluation...")
    datagen = ImageDataGenerator(
        rescale=1. / 255,
        validation_split=0.2  # 20% Validation split
    )

    val_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False  # Keep order consistent for evaluation metrics
    )

    class_labels = list(val_generator.class_indices.keys())
    true_classes = val_generator.classes

    # 3. Predict Probabilities across Validation Set
    print("\n[Step 3/3] Generating predictions across validation samples...")
    predictions = model.predict(val_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)

    # Calculate Overall Accuracy & Loss
    loss, accuracy = model.evaluate(val_generator, verbose=0)
    print("\n" + "=" * 50)
    print(f"Overall Evaluation Accuracy: {accuracy * 100:.2f}%")
    print(f"Overall Evaluation Loss: {loss:.4f}")
    print("=" * 50)

    # 4. Generate Classification Report (Precision, Recall, F1-Score)
    print("\n--- CLASSIFICATION REPORT ---")
    report = classification_report(true_classes, predicted_classes, target_names=class_labels)
    print(report)

    # Save classification report to a text file
    with open('classification_report.txt', 'w') as f:
        f.write("EEI6278 Mini-Project - Model Evaluation Metrics\n")
        f.write(f"Overall Accuracy: {accuracy * 100:.2f}%\n")
        f.write(f"Overall Loss: {loss:.4f}\n\n")
        f.write(report)

    # 5. Plot and Save Confusion Matrix Heatmap
    cm = confusion_matrix(true_classes, predicted_classes)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_labels,
        yticklabels=class_labels
    )
    plt.title('EEI6278 Mini-Project: Rice Leaf Disease Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Ground Truth Label', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_SAVE_PATH, dpi=300)
    plt.close()

    print(f"\nConfusion matrix plot saved to: '{CONFUSION_MATRIX_SAVE_PATH}'")
    print(f"Metrics text summary saved to: 'classification_report.txt'")


if __name__ == '__main__':
    main()
