import os
import numpy as np

# Set non-interactive Matplotlib backend BEFORE importing pyplot to prevent macOS GUI crashes
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# Configuration Parameters
DATASET_PATH = 'dataset'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 5
LEARNING_RATE = 1e-4
MODEL_SAVE_PATH = 'rice_leaf_model.h5'
PLOT_SAVE_PATH = 'training_history.png'


def main():
    print("=" * 70)
    print("EEI6278/EES5229 Mini-Project: Question 3 - Model Training Pipeline")
    print("=" * 70)

    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset directory '{DATASET_PATH}' not found!")
        return

    # 1. Data Augmentation & Train/Validation Split (80% Train, 20% Val)
    print("\n[Step 1/5] Setting up Data Generators...")
    datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2  # 80% Training, 20% Validation
    )

    # Training Data Stream
    train_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    # Validation Data Stream
    val_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    num_classes = train_generator.num_classes
    print(f"Detected {num_classes} Classes: {list(train_generator.class_indices.keys())}")
    print(f"Training Samples: {train_generator.samples} | Validation Samples: {val_generator.samples}")

    # 2. Build Model Architecture using Transfer Learning (MobileNetV2)
    print("\n[Step 2/5] Building MobileNetV2 Neural Network Architecture...")
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )

    # Freeze base convolutional layer weights during initial training phase
    base_model.trainable = False

    # Construct Custom Classification Head
    x = base_model.output
    x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = Dropout(0.3, name='dropout_regularization')(x)
    outputs = Dense(num_classes, activation='softmax', name='classification_head')(x)
    model = Model(inputs=base_model.input, outputs=outputs, name='Rice_Leaf_MobileNetV2')

    # Compile Model
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # 3. Define Training Callbacks
    callbacks = [
        ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)
    ]

    # 4. Phase 1: Train Top Classification Layers
    print("\n[Step 3/5] Starting Phase 1 Training (Base Model Frozen)...")
    history_phase1 = model.fit(
        train_generator,
        epochs=INITIAL_EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks
    )

    # 5. Phase 2: Fine-Tuning Top Convolutional Layers
    print("\n[Step 4/5] Starting Phase 2 Fine-Tuning (Unfreezing Base Model Top Layers)...")
    base_model.trainable = True

    # Freeze initial 100 layers and unfreeze top layers for fine-tuning
    for layer in base_model.layers[:100]:
        layer.trainable = False

    # Recompile model with lower learning rate for fine-tuning
    fine_tune_lr = LEARNING_RATE / 10
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history_phase2 = model.fit(
        train_generator,
        epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
        initial_epoch=history_phase1.epoch[-1] + 1,
        validation_data=val_generator,
        callbacks=callbacks
    )

    # 6. Plot & Save Training History Curves
    print("\n[Step 5/5] Plotting Training Performance Metrics...")
    acc = history_phase1.history['accuracy'] + history_phase2.history['accuracy']
    val_acc = history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy']
    loss = history_phase1.history['loss'] + history_phase2.history['loss']
    val_loss = history_phase1.history['val_loss'] + history_phase2.history['val_loss']
    epochs_range = range(len(acc))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy Plot
    ax1.plot(epochs_range, acc, label='Training Accuracy', color='blue', linewidth=2)
    ax1.plot(epochs_range, val_acc, label='Validation Accuracy', color='green', linewidth=2)
    ax1.axvline(x=INITIAL_EPOCHS - 1, color='red', linestyle='--', label='Fine-Tuning Start')
    ax1.set_title('Training vs Validation Accuracy', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy')
    ax1.legend(loc='lower right')
    ax1.grid(True)

    # Loss Plot
    ax2.plot(epochs_range, loss, label='Training Loss', color='blue', linewidth=2)
    ax2.plot(epochs_range, val_loss, label='Validation Loss', color='green', linewidth=2)
    ax2.axvline(x=INITIAL_EPOCHS - 1, color='red', linestyle='--', label='Fine-Tuning Start')
    ax2.set_title('Training vs Validation Loss', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True)

    plt.suptitle("EEI6278 Mini-Project: Model Training Curves (Question 3)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(PLOT_SAVE_PATH, dpi=300)
    plt.close(fig)

    print("\nModel training complete!")
    print(f"Best trained model saved to: '{MODEL_SAVE_PATH}'")
    print(f"Training performance curves saved to: '{PLOT_SAVE_PATH}'")


if __name__ == '__main__':
    main()
