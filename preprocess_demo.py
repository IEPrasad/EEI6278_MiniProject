import os
import glob
import numpy as np

# Set non-interactive Matplotlib backend BEFORE importing pyplot to prevent macOS malloc crash
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

# Dataset Directory Configuration
DATASET_PATH = 'dataset'

# Image Preprocessing Configurations
IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def main():
    print("=" * 65)
    print("EEI6278/EES5229 Mini-Project: Rice Leaf Dataset Preprocessing Demo")
    print("=" * 65)

    # Check if dataset directory exists
    if not os.path.exists(DATASET_PATH):
        print(f"Error: '{DATASET_PATH}' directory not found. Please ensure the dataset folder exists.")
        return

    # Data Augmentation & Normalization Pipeline Setup (Question 2)
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,       # Pixel Normalization (0 to 1 range)
        rotation_range=20,      # Random Rotation (20 degrees)
        width_shift_range=0.1,  # Horizontal Shift
        height_shift_range=0.1, # Vertical Shift
        shear_range=0.1,        # Shear Transformation
        zoom_range=0.2,         # Random Zoom
        horizontal_flip=True,   # Horizontal Flip
        fill_mode='nearest'
    )

    # Scan Directory and Initialize Data Generator
    try:
        train_generator = train_datagen.flow_from_directory(
            DATASET_PATH,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical'
        )
        print(f"\nClasses Found ({train_generator.num_classes}): {list(train_generator.class_indices.keys())}")
        print(f"Total Images Scanned: {train_generator.samples}")
    except Exception as e:
        print(f"Warning loading dataset flow: {e}")

    # Automatically find a sample image inside dataset folder
    extensions = ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(DATASET_PATH, "*", ext)))
        image_paths.extend(glob.glob(os.path.join(DATASET_PATH, "*", "*", ext)))

    if not image_paths:
        print(f"Error: No image files (.jpg, .png, .jpeg) found inside '{DATASET_PATH}'.")
        return

    sample_path = image_paths[0]
    category_name = os.path.basename(os.path.dirname(sample_path))
    print(f"\nSelected Sample Image: {sample_path}")
    print(f"Category: {category_name}")

    # Load images for visualization
    orig_img = load_img(sample_path)
    resized_img = load_img(sample_path, target_size=IMG_SIZE)

    # Process image for Data Augmentation
    img_array = img_to_array(resized_img)
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)

    # Generate an augmented sample
    aug_iter = train_datagen.flow(img_array, batch_size=1)
    aug_img = next(aug_iter)[0]  # Extract first image from generated batch

    # Create Visualization Plot for Question 2 Report
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(orig_img)
    axes[0].set_title(f"1. Original Image\nCategory: {category_name}", fontsize=11, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(resized_img)
    axes[1].set_title(f"2. Resized Image\n({IMG_SIZE[0]} x {IMG_SIZE[1]} pixels)", fontsize=11, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(aug_img)
    axes[2].set_title("3. Augmented & Normalized\n(Rescaled + Rotation/Flip)", fontsize=11, fontweight='bold')
    axes[2].axis('off')

    plt.suptitle("EEI6278 Mini-Project: Question 2 Image Preprocessing Pipeline", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Save output image directly to project directory
    output_filename = 'preprocessing_example.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"\nImage successfully generated and saved as '{output_filename}' in your directory!")


if __name__ == '__main__':
    main()
