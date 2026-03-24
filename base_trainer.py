"""
base_trainer.py
---------------
Shared training infrastructure used by all 6 cancer-specific scripts.
Provides:
  - build_model()       : EfficientNetB0 backbone + custom head
  - get_data_loaders()  : Auto-detects train/val folder OR flat layout
  - get_callbacks()     : ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
  - train()             : Full training loop with fine-tuning phase
  - plot_history()      : Save accuracy/loss curves as PNG
  - evaluate()          : Print classification report + confusion matrix
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# -----------------------------------------------------------------------------
#  Model
# -----------------------------------------------------------------------------

def build_model(
    num_classes: int,
    img_size: int = 224,
    dropout_rate: float = 0.4,
    l2_lambda: float = 1e-4,
    freeze_base: bool = True,
) -> tf.keras.Model:
    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = not freeze_base

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(l2_lambda))(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2_lambda))(x)
    x = layers.Dropout(dropout_rate / 2)(x)

    activation = "softmax" if num_classes > 2 else "sigmoid"
    outputs = layers.Dense(num_classes, activation=activation)(x)

    model = models.Model(inputs, outputs)
    _compile(model, num_classes)
    return model


def _compile(model: tf.keras.Model, num_classes: int, lr: float = 1e-3):
    loss = "categorical_crossentropy" if num_classes > 2 else "binary_crossentropy"
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )


# -----------------------------------------------------------------------------
#  Data  --  supports BOTH pre-split and flat layouts
# -----------------------------------------------------------------------------

def get_data_loaders(
    data_dir: str,
    img_size: int = 224,
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 42,
):
    """
    Auto-detects one of two dataset layouts:

    Layout A  --  pre-split  (YOUR dataset):
        data_dir/
            train/
                class_A/   img1.jpg  img2.jpg ...
                class_B/   ...
            val/
                class_A/   img1.jpg  ...
                class_B/   ...

    Layout B  --  flat directory (auto-split 80/20):
        data_dir/
            class_A/   img1.jpg  img2.jpg ...
            class_B/   ...

    Returns  (train_gen, val_gen, class_names)
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")

    # ---- Layout A : pre-split train/ and val/ -------------------------------
    if os.path.isdir(train_dir) and os.path.isdir(val_dir):
        print("\n[DATA] Pre-split layout detected --> using train/ and val/ directly")

        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            shear_range=0.1,
            zoom_range=0.15,
            horizontal_flip=True,
            vertical_flip=False,
            brightness_range=[0.8, 1.2],
            fill_mode="nearest",
        )
        val_datagen = ImageDataGenerator(rescale=1.0 / 255)   # no augmentation

        common = dict(
            target_size=(img_size, img_size),
            batch_size=batch_size,
            class_mode="categorical",
            seed=seed,
            shuffle=True,
        )

        train_gen = train_datagen.flow_from_directory(train_dir, **common)
        val_gen   = val_datagen.flow_from_directory(val_dir,     **common)

    # ---- Layout B : flat folder, auto-split ---------------------------------
    else:
        pct = int((1 - val_split) * 100)
        print(f"\n[DATA] Flat layout detected --> auto-splitting {pct}/{100-pct} train/val")

        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            validation_split=val_split,
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            shear_range=0.1,
            zoom_range=0.15,
            horizontal_flip=True,
            vertical_flip=False,
            brightness_range=[0.8, 1.2],
            fill_mode="nearest",
        )
        val_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            validation_split=val_split,
        )

        common = dict(
            target_size=(img_size, img_size),
            batch_size=batch_size,
            class_mode="categorical",
            seed=seed,
            shuffle=True,
        )

        train_gen = train_datagen.flow_from_directory(data_dir, subset="training",   **common)
        val_gen   = val_datagen.flow_from_directory(  data_dir, subset="validation", **common)

    class_names = list(train_gen.class_indices.keys())
    print(f"       Classes : {class_names}")
    print(f"       Train   : {train_gen.samples} images")
    print(f"       Val     : {val_gen.samples} images\n")

    return train_gen, val_gen, class_names


# -----------------------------------------------------------------------------
#  Callbacks
# -----------------------------------------------------------------------------

def get_callbacks(checkpoint_path: str, log_dir: str, patience_es: int = 10, patience_lr: int = 5):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    return [
        callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience_es,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1),
    ]


# -----------------------------------------------------------------------------
#  Training loop
# -----------------------------------------------------------------------------

def train(
    model: tf.keras.Model,
    train_gen,
    val_gen,
    output_dir: str,
    cancer_type: str,
    epochs_warmup: int = 10,
    epochs_finetune: int = 30,
    unfreeze_layers: int = 20,
):
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, f"{cancer_type}.h5")
    log_dir         = os.path.join(output_dir, "logs", cancer_type)
    cb              = get_callbacks(checkpoint_path, log_dir)

    # Phase 1 : warm-up (head only, base frozen)
    print("=" * 60)
    print(f"  Phase 1 -- Warm-up  ({epochs_warmup} epochs, base frozen)")
    print("=" * 60)
    hist1 = model.fit(train_gen, validation_data=val_gen, epochs=epochs_warmup, callbacks=cb, verbose=1)

    # Phase 2 : fine-tune (top layers unfrozen)
    print("\n" + "=" * 60)
    print(f"  Phase 2 -- Fine-tune  (last {unfreeze_layers} layers unfrozen, lr=1e-5)")
    print("=" * 60)
    base_model = model.layers[1]
    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False
    _compile(model, train_gen.num_classes, lr=1e-5)
    hist2 = model.fit(train_gen, validation_data=val_gen, epochs=epochs_finetune, callbacks=cb, verbose=1)

    # Merge and save history
    full_history = {k: hist1.history[k] + hist2.history.get(k, []) for k in hist1.history}
    # Convert float32 values to native Python float for JSON serialization
    full_history = {k: [float(v) for v in vals] for k, vals in full_history.items()}
    history_path = os.path.join(output_dir, f"{cancer_type}_history.json")
    with open(history_path, "w") as f:
        json.dump(full_history, f, indent=2)

    print(f"\n[OK]  Model saved   --> {checkpoint_path}")
    print(f"[OK]  History saved --> {history_path}")
    return full_history


# -----------------------------------------------------------------------------
#  Visualisation
# -----------------------------------------------------------------------------

def plot_history(history: dict, cancer_type: str, output_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{cancer_type.title()} Cancer -- Training History", fontsize=14, fontweight="bold")
    for ax, (tk, vk), title in zip(axes, [("accuracy","val_accuracy"),("loss","val_loss")], ["Accuracy","Loss"]):
        if tk in history: ax.plot(history[tk], label="Train", linewidth=2)
        if vk in history: ax.plot(history[vk], label="Validation", linewidth=2, linestyle="--")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{cancer_type}_training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] Training curves --> {path}")


# -----------------------------------------------------------------------------
#  Evaluation
# -----------------------------------------------------------------------------

def evaluate(model: tf.keras.Model, val_gen, class_names: list, cancer_type: str, output_dir: str):
    print(f"\n{'='*60}\n  Evaluation -- {cancer_type.title()} Cancer\n{'='*60}")

    # Use a fresh generator to avoid exhausted sequence error after training
    from tensorflow.keras.preprocessing.image import ImageDataGenerator as _IDG
    fresh_gen = _IDG(rescale=1.0/255).flow_from_directory(
        val_gen.directory,
        target_size=val_gen.target_size,
        batch_size=val_gen.batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    if fresh_gen.samples == 0:
        print("[SKIP] No validation samples found -- skipping evaluation.")
        return

    y_pred_prob = model.predict(fresh_gen, verbose=0)
    y_pred      = np.argmax(y_pred_prob, axis=1)
    y_true      = fresh_gen.classes[:len(y_pred)]
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f"{cancer_type.title()} Cancer -- Confusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{cancer_type}_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] Confusion matrix --> {path}")
