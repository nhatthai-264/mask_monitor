"""
train.py — Face Mask Classifier Training Script
================================================
Model: EfficientNetB0 Transfer Learning
Classes: with_mask | without_mask | mask_incorrect
"""

import os
import sys
import random
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dense, Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator, img_to_array, load_img
)
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings('ignore')

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
CLASS_NAMES = ["with_mask", "without_mask", "mask_incorrect"]
# Index:        0             1               2
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 30
LR         = 1e-4

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
MODEL_DIR   = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH  = os.path.join(MODEL_DIR, "mask_classifier.keras")
PLOT_PATH   = os.path.join(MODEL_DIR, "training_plot.png")

os.makedirs(MODEL_DIR, exist_ok=True)


# ─── DATA LOADING ─────────────────────────────────────────────────────────────
def load_dataset(dataset_dir: str, class_names: list, img_size: int):
    """Load images from dataset/<class_name>/ folders into arrays."""
    X, y = [], []

    print("\n" + "=" * 50)
    print("  LOADING DATASET")
    print("=" * 50)

    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.isdir(cls_dir):
            print(f"  [WARNING] Folder not found: {cls_dir}")
            continue

        files = [
            f for f in os.listdir(cls_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))
        ]

        if len(files) == 0:
            print(f"  [WARNING] No images found in: {cls_dir}")
            continue

        print(f"  [{cls}] Loading {len(files)} images...")

        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            try:
                img = load_img(fpath, target_size=(img_size, img_size))
                arr = img_to_array(img)          # float32, 0-255
                arr = preprocess_input(arr)      # EfficientNet normalization
                X.append(arr)
                y.append(idx)
            except Exception as e:
                print(f"    [SKIP] {fname}: {e}")

    if len(X) == 0:
        print("\n[ERROR] No images loaded! Check dataset folders.")
        print("  Expected structure:")
        for cls in class_names:
            print(f"    dataset/{cls}/  ← put images here")
        sys.exit(1)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    print("\n  Class distribution (raw):")
    for i, cls in enumerate(class_names):
        count = np.sum(y == i)
        print(f"    [{i}] {cls:20s}: {count:5d} images")

    return X, y


# ─── AUGMENTATION GENERATORS ──────────────────────────────────────────────────
normal_aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

minority_aug = ImageDataGenerator(
    rotation_range=35,
    zoom_range=0.3,
    brightness_range=[0.5, 1.5],
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.25,
    horizontal_flip=True,
    fill_mode='nearest'
)


# ─── MANUAL OVERSAMPLING ──────────────────────────────────────────────────────
def oversample_minority(X_train: np.ndarray, y_train_cat: np.ndarray,
                        minority_idx: int = 2) -> tuple:
    """
    Oversample the mask_incorrect class (index 2) up to 75% of the
    largest class count using minority_aug.random_transform().
    """
    y_indices = y_train_cat.argmax(axis=1)
    counts = [np.sum(y_indices == i) for i in range(len(CLASS_NAMES))]
    max_count = max(counts)
    target = int(max_count * 0.75)

    current_count = counts[minority_idx]
    if current_count >= target:
        print(f"\n  [Oversample] mask_incorrect already at {current_count} "
              f"(target {target}), skipping.")
        return X_train, y_train_cat

    print(f"\n  [Oversample] mask_incorrect: {current_count} → target {target}")

    minority_mask = (y_indices == minority_idx)
    minority_X = X_train[minority_mask]

    new_X, new_y = [], []
    needed = target - current_count

    for _ in range(needed):
        src_img = minority_X[random.randint(0, len(minority_X) - 1)]
        aug_img = minority_aug.random_transform(src_img)
        new_X.append(aug_img)
        new_y.append(minority_idx)

    new_X = np.array(new_X, dtype=np.float32)
    new_y_cat = to_categorical(new_y, num_classes=len(CLASS_NAMES))

    X_out = np.concatenate([X_train, new_X], axis=0)
    y_out = np.concatenate([y_train_cat, new_y_cat], axis=0)

    perm = np.random.permutation(len(X_out))
    X_out, y_out = X_out[perm], y_out[perm]

    # Print updated distribution
    y_new_idx = y_out.argmax(axis=1)
    print("\n  Class distribution AFTER oversampling:")
    for i, cls in enumerate(CLASS_NAMES):
        count = np.sum(y_new_idx == i)
        print(f"    [{i}] {cls:20s}: {count:5d} images")

    return X_out, y_out


# ─── MODEL BUILDING ───────────────────────────────────────────────────────────
def build_model(img_size: int = IMG_SIZE, lr: float = LR) -> Model:
    """Build EfficientNetB0 transfer learning model."""
    base = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    out = Dense(3, activation='softmax')(x)

    model = Model(inputs=base.input, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ─── TRAINING PLOT ────────────────────────────────────────────────────────────
def save_training_plot(history, save_path: str):
    """Save loss + accuracy curves to PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Face Mask Classifier — Training History', fontsize=14)

    # Loss
    axes[0].plot(history.history['loss'],     label='Train Loss',     color='#2196F3')
    axes[0].plot(history.history['val_loss'], label='Val Loss',       color='#F44336')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history.history['accuracy'],     label='Train Acc', color='#4CAF50')
    axes[1].plot(history.history['val_accuracy'], label='Val Acc',   color='#FF9800')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  [Saved] Training plot → {save_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 50)
    print("  FACE MASK CLASSIFIER — TRAINING")
    print("=" * 50)

    # ── 1. Load dataset ──────────────────────────────────────────────────────
    X, y = load_dataset(DATASET_DIR, CLASS_NAMES, IMG_SIZE)

    # ── 2. Train/Val split (80/20, stratified) ──────────────────────────────
    y_cat = to_categorical(y, num_classes=len(CLASS_NAMES))
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"\n  Split → Train: {len(X_train)} | Val: {len(X_val)}")

    # ── 3. Class Weighting ───────────────────────────────────────────────────
    y_indices = y_train.argmax(axis=1)
    unique_classes = np.unique(y_indices)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=y_indices
    )
    class_weight_dict = {int(cls): float(w) for cls, w in zip(unique_classes, weights)}
    print(f"\n  Class weights: {class_weight_dict}")

    # ── 4. Oversample mask_incorrect ────────────────────────────────────────
    X_train, y_train = oversample_minority(X_train, y_train, minority_idx=2)

    # ── 5. Build model ───────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  BUILDING MODEL")
    print("=" * 50)
    model = build_model()
    model.summary()

    # ── 6. Callbacks ─────────────────────────────────────────────────────────
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            patience=3,
            factor=0.5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    # ── 7. Training ──────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  TRAINING")
    print("=" * 50)

    train_gen = normal_aug.flow(X_train, y_train, batch_size=BATCH_SIZE)
    steps_per_epoch = max(1, len(X_train) // BATCH_SIZE)

    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )

    # ── 8. Evaluation ────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  EVALUATION")
    print("=" * 50)

    y_val_true = y_val.argmax(axis=1)
    y_val_pred_proba = model.predict(X_val, verbose=0)
    y_val_pred = y_val_pred_proba.argmax(axis=1)

    print("\n  Classification Report:")
    print(classification_report(
        y_val_true,
        y_val_pred,
        target_names=CLASS_NAMES,
        digits=4
    ))

    # ── 9. Save plot ─────────────────────────────────────────────────────────
    save_training_plot(history, PLOT_PATH)

    print("\n" + "=" * 50)
    print(f"  Training complete!")
    print(f"  Model saved → {MODEL_PATH}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
