"""
train_liver.py
--------------
Train a liver cancer classifier on CT / MRI images.

Classes (from train/ subfolders)
---------------------------------
  0 - Angiosarcoma
  1 - Cholangiocarcinoma
  2 - healthy
  3 - hemangioma
  4 - Hepatocellular_Carcinoma

Dataset Layout (YOUR structure)
--------------------------------
  data/liver/
    train/
      Angiosarcoma/
      Cholangiocarcinoma/
      healthy/
      hemangioma/
      Hepatocellular_Carcinoma/
    val/
      img001.jpg   <-- images directly here, NO subfolders

NOTE: Since val/ has no class labels, validation loss/accuracy
      will not be monitored. Training runs on train/ only and
      the best model is saved after the final epoch.

Usage
-----
  python train_liver.py --data_dir training\data\liver --output_dir models
"""

import argparse
import sys
import os
import json
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from base_trainer import build_model, plot_history, get_callbacks, _compile

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

CANCER_TYPE = "liver"
IMG_SIZE    = 224


def parse_args():
    p = argparse.ArgumentParser(description="Train Liver Cancer Classifier")
    p.add_argument("--data_dir",        default=f"data/{CANCER_TYPE}")
    p.add_argument("--output_dir",      default="../models")
    p.add_argument("--img_size",        type=int,   default=IMG_SIZE)
    p.add_argument("--batch_size",      type=int,   default=32)
    p.add_argument("--epochs_warmup",   type=int,   default=10)
    p.add_argument("--epochs_finetune", type=int,   default=30)
    p.add_argument("--unfreeze_layers", type=int,   default=20)
    p.add_argument("--dropout",         type=float, default=0.4)
    return p.parse_args()


def check_has_subfolders(directory: str) -> bool:
    try:
        return any(
            os.path.isdir(os.path.join(directory, e))
            for e in os.listdir(directory)
        )
    except FileNotFoundError:
        return False


def make_flat_tf_dataset(img_dir: str, img_size: int, batch_size: int, num_classes: int):
    """
    Load flat images (no subfolders) using tf.data.
    Returns dummy one-hot labels so the model shape is satisfied.
    Loss on this set is meaningless but prevents shape errors.
    """
    exts  = ["jpg", "jpeg", "png", "bmp", "tiff"]
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(img_dir, f"*.{ext}"))
        files += glob.glob(os.path.join(img_dir, f"*.{ext.upper()}"))
    files = list(set(files))

    if len(files) == 0:
        return None, 0

    print(f"       Found {len(files)} flat images in {img_dir}")

    # Assign dummy label 0 to every image
    labels = [0] * len(files)
    dataset = tf.data.Dataset.from_tensor_slices((files, labels))

    def load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, [img_size, img_size])
        img = tf.cast(img, tf.float32) / 255.0
        img.set_shape([img_size, img_size, 3])
        return img, tf.one_hot(label, num_classes)

    dataset = (dataset
               .map(load, num_parallel_calls=tf.data.AUTOTUNE)
               .batch(batch_size)
               .prefetch(tf.data.AUTOTUNE))

    return dataset, len(files)


def main():
    args = parse_args()

    train_dir = os.path.join(args.data_dir, "train")
    val_dir   = os.path.join(args.data_dir, "val")

    print(f"\n{'='*60}")
    print(f"  Multi Cancer Detection System Training -- {CANCER_TYPE.upper()} CANCER")
    print(f"{'='*60}\n")

    # ---- Validate train/ has class subfolders -------------------------------
    if not check_has_subfolders(train_dir):
        raise RuntimeError(
            f"[ERROR] train/ has no class subfolders.\n"
            f"        Expected: Angiosarcoma/, Cholangiocarcinoma/, healthy/, "
            f"hemangioma/, Hepatocellular_Carcinoma/ inside {train_dir}"
        )

    # ---- Build train generator ----------------------------------------------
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

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="categorical",
        seed=42,
        shuffle=True,
    )

    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)
    print(f"[DATA] Train classes : {class_names}")
    print(f"       Train samples : {train_gen.samples}\n")

    # ---- Handle val/ --------------------------------------------------------
    val_has_subfolders = check_has_subfolders(val_dir)

    if val_has_subfolders:
        print(f"[DATA] val/ has subfolders --> supervised validation")
        val_datagen = ImageDataGenerator(rescale=1.0 / 255)
        val_data = val_datagen.flow_from_directory(
            val_dir,
            target_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
            class_mode="categorical",
            seed=42,
            shuffle=False,
        )
        print(f"       Val samples   : {val_data.samples}\n")
        use_flat_val = False

    else:
        print(f"[DATA] val/ has flat images --> using tf.data with dummy labels")
        print(f"[NOTE] Val loss will not reflect true class accuracy.\n")
        val_data, val_count = make_flat_tf_dataset(
            val_dir, args.img_size, args.batch_size, num_classes
        )
        use_flat_val = True
        if val_data is None:
            print("[WARN] No images found in val/ -- training without validation.")
            val_data = None

    # ---- Model --------------------------------------------------------------
    model = build_model(
        num_classes  = num_classes,
        img_size     = args.img_size,
        dropout_rate = args.dropout,
        freeze_base  = True,
    )
    model.summary()

    # ---- Callbacks ----------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, f"{CANCER_TYPE}.h5")
    log_dir         = os.path.join(args.output_dir, "logs", CANCER_TYPE)

    # Use simpler callbacks when val data has no real labels
    if use_flat_val and val_data is not None:
        # Monitor train loss instead of val_accuracy
        from tensorflow.keras import callbacks as K
        cb = [
            K.ModelCheckpoint(checkpoint_path, monitor="loss", save_best_only=True, verbose=1),
            K.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1),
            K.TensorBoard(log_dir=log_dir),
        ]
    elif val_data is None:
        from tensorflow.keras import callbacks as K
        cb = [
            K.ModelCheckpoint(checkpoint_path, monitor="loss", save_best_only=True, verbose=1),
            K.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1),
        ]
    else:
        from base_trainer import get_callbacks
        cb = get_callbacks(checkpoint_path, log_dir)

    # ---- Phase 1 : Warm-up --------------------------------------------------
    print("=" * 60)
    print(f"  Phase 1 -- Warm-up ({args.epochs_warmup} epochs, base frozen)")
    print("=" * 60)
    hist1 = model.fit(
        train_gen,
        validation_data=val_data,
        epochs=args.epochs_warmup,
        callbacks=cb,
        verbose=1,
    )

    # ---- Phase 2 : Fine-tune ------------------------------------------------
    print("\n" + "=" * 60)
    print(f"  Phase 2 -- Fine-tune (last {args.unfreeze_layers} layers unfrozen)")
    print("=" * 60)
    base_model = model.layers[1]
    base_model.trainable = True
    for layer in base_model.layers[:-args.unfreeze_layers]:
        layer.trainable = False
    _compile(model, num_classes, lr=1e-5)

    hist2 = model.fit(
        train_gen,
        validation_data=val_data,
        epochs=args.epochs_finetune,
        callbacks=cb,
        verbose=1,
    )

    # ---- Save history -------------------------------------------------------
    full_history = {
        k: [float(v) for v in hist1.history[k] + hist2.history.get(k, [])]
        for k in hist1.history
    }
    with open(os.path.join(args.output_dir, f"{CANCER_TYPE}_history.json"), "w") as f:
        json.dump(full_history, f, indent=2)

    print(f"\n[OK] Model saved   --> {checkpoint_path}")
    plot_history(full_history, CANCER_TYPE, args.output_dir)

    # ---- Evaluation (only if val has real class labels) ---------------------
    if not use_flat_val and val_data is not None:
        from base_trainer import evaluate
        evaluate(model, val_data, class_names, CANCER_TYPE, args.output_dir)
    else:
        print("\n[SKIP] Confusion matrix skipped -- val/ has no class labels.")
        print("[TIP]  Add class subfolders to val/ for full evaluation metrics.")
        print("       Subfolders needed: Angiosarcoma/, Cholangiocarcinoma/,")
        print("       healthy/, hemangioma/, Hepatocellular_Carcinoma/")

    print(f"\n[DONE] Liver model ready --> {args.output_dir}/{CANCER_TYPE}.h5\n")


if __name__ == "__main__":
    main()
