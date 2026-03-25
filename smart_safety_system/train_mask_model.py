"""
train_mask_model.py
────────────────────────────────────────────────────────────────
Multi-class face mask classifier using MobileNetV3Large.

Training strategy:
  Phase 1 — Freeze base, train top classifier (10 epochs)
  Phase 2 — Unfreeze from FINE_TUNE_AT, lower LR (20 epochs)

Classes:
  0 → no_mask
  1 → improper_mask   (chin strap, nose out, under-chin)
  2 → proper_mask
"""

import os, pickle, warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import *


# ── Data augmentation ────────────────────────────────────────

def build_generators():
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.10,
        zoom_range=0.20,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        channel_shift_range=30.0,
        fill_mode="nearest",
    )
    val_aug = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_aug.flow_from_directory(
        TRAIN_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=True,
    )
    val_gen = val_aug.flow_from_directory(
        VAL_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=False,
    )
    return train_gen, val_gen


# ── Model architecture ───────────────────────────────────────

def build_model(num_classes=3):
    base = MobileNetV3Large(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        include_preprocessing=True,
    )
    base.trainable = False          # Phase-1: frozen

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    return model, base


# ── Callbacks ────────────────────────────────────────────────

def get_callbacks(phase):
    return [
        callbacks.ModelCheckpoint(
            MASK_MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.TensorBoard(
            log_dir=os.path.join(BASE_DIR, "logs", f"phase_{phase}"),
            histogram_freq=1,
        ),
    ]


# ── Class weights (handles imbalance) ────────────────────────

def get_class_weights(train_gen):
    labels = train_gen.classes
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(labels),
        y=labels,
    )
    return dict(enumerate(weights))


# ── Evaluation & plots ───────────────────────────────────────

def evaluate_and_plot(model, val_gen, history_p1, history_p2=None):
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)

    # ── Accuracy / loss curves ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for hist, label in [(history_p1, "Phase 1"), (history_p2, "Phase 2")]:
        if hist is None:
            continue
        axes[0].plot(hist.history["accuracy"],     label=f"{label} Train")
        axes[0].plot(hist.history["val_accuracy"], label=f"{label} Val",   linestyle="--")
        axes[1].plot(hist.history["loss"],         label=f"{label} Train")
        axes[1].plot(hist.history["val_loss"],     label=f"{label} Val",   linestyle="--")

    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].set_xlabel("Epoch")
    axes[1].set_title("Loss");     axes[1].legend(); axes[1].set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "logs", "training_curves.png"), dpi=150)
    plt.close()
    print("[✓] Training curves saved → logs/training_curves.png")

    # ── Confusion matrix ─────────────────────────────────────
    val_gen.reset()
    preds      = np.argmax(model.predict(val_gen, verbose=0), axis=1)
    true_labels = val_gen.classes
    cm = confusion_matrix(true_labels, preds)

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=list(CLASS_LABELS.values()),
        yticklabels=list(CLASS_LABELS.values()),
    )
    plt.title("Confusion Matrix — Validation Set")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "logs", "confusion_matrix.png"), dpi=150)
    plt.close()
    print("[✓] Confusion matrix saved → logs/confusion_matrix.png")

    # ── Classification report ─────────────────────────────────
    report = classification_report(
        true_labels, preds,
        target_names=list(CLASS_LABELS.values()),
    )
    print("\n── Classification Report ──────────────────────────")
    print(report)
    with open(os.path.join(BASE_DIR, "logs", "classification_report.txt"), "w") as f:
        f.write(report)


# ── Main training loop ───────────────────────────────────────

def train():
    print("=" * 60)
    print("  Smart Safety System — Mask Classifier Training")
    print("=" * 60)

    # GPU memory growth (prevents OOM on smaller GPUs)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    train_gen, val_gen = build_generators()
    print(f"\n[✓] Train samples : {train_gen.samples}")
    print(f"[✓] Val samples   : {val_gen.samples}")
    print(f"[✓] Classes       : {train_gen.class_indices}\n")

    class_weights = get_class_weights(train_gen)
    print(f"[✓] Class weights : {class_weights}\n")

    model, base = build_model(num_classes=len(CLASSES))
    model.compile(
        optimizer=optimizers.Adam(LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # ── Phase 1: Train top layers only ───────────────────────
    print("\n── Phase 1: Training classifier head ──────────────")
    history_p1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=10,
        class_weight=class_weights,
        callbacks=get_callbacks(1),
    )

    # ── Phase 2: Fine-tune deeper layers ─────────────────────
    print("\n── Phase 2: Fine-tuning base from layer", FINE_TUNE_AT, "──")
    base.trainable = True
    for layer in base.layers[:FINE_TUNE_AT]:
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(FINE_TUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history_p2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        initial_epoch=len(history_p1.history["loss"]),
        class_weight=class_weights,
        callbacks=get_callbacks(2),
    )

    # ── Evaluate ─────────────────────────────────────────────
    evaluate_and_plot(model, val_gen, history_p1, history_p2)

    print("\n[✓] Best model saved →", MASK_MODEL_PATH)
    return model


if __name__ == "__main__":
    train()
