"""
train_bone.py
-------------
Train a bone cancer classifier on X-Ray / MRI images.

Dataset Layout (YOUR structure)
--------------------------------
  data/bone/
    train/
      img001.jpg   <-- images directly here, no subfolders
      img002.jpg
      ...
    val/
      img001.jpg
      ...

Since there are no class subfolders, this script uses tf.data to load
images directly without needing symlinks or copies.
The model is saved as bone.h5 and can be used for feature extraction
or fine-tuned once labelled class subfolders are available.

--> TO SWITCH TO SUPERVISED TRAINING: organise images into class
    subfolders inside train/ and val/ and re-run. The script will
    automatically detect subfolders and switch to supervised mode.

Usage
-----
  python train_bone.py --data_dir training\data\bone --output_dir models
"""

import argparse
import sys
import os
import json
import numpy as np
import glob

sys.path.insert(0, os.path.dirname(__file__))
from base_trainer import build_model, plot_history, get_callbacks, _compile

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

CANCER_TYPE = "bone"
IMG_SIZE    = 224


def parse_args():
    p = argparse.ArgumentParser(description="Train Bone Cancer Classifier")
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


def load_image_dataset(img_dir: str, img_size: int, batch_size: int, augment: bool = False):
    """
    Load images directly from a flat directory using tf.data.
    No subfolders needed. No symlinks. No file copies.
    Works regardless of filename length.
    """
    exts  = ["jpg", "jpeg", "png", "bmp", "tiff"]
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(img_dir, f"*.{ext}"))
        files += glob.glob(os.path.join(img_dir, f"*.{ext.upper()}"))
    files = list(set(files))

    if len(files) == 0:
        raise FileNotFoundError(f"No images found in {img_dir}")

    print(f"       Found {len(files)} images in {img_dir}")

    # Dummy labels (0 for all — single class feature extraction)
    labels = [0] * len(files)

    dataset = tf.data.Dataset.from_tensor_slices((files, labels))

    def load_and_preprocess(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, [img_size, img_size])
        img = tf.cast(img, tf.float32) / 255.0
        if augment:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.2)
            img = tf.image.random_contrast(img, 0.8, 1.2)
        img.set_shape([img_size, img_size, 3])
        return img, tf.one_hot(label, 2)  # 2-class head (benign/malignant placeholder)

    dataset = (dataset
               .map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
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

    # ---- Detect layout ------------------------------------------------------
    train_has_subfolders = check_has_subfolders(train_dir)
    val_has_subfolders   = check_has_subfolders(val_dir)

    if train_has_subfolders and val_has_subfolders:
        # Normal supervised multi-class layout -- use standard flow_from_directory
        print("[DATA] Subfolders detected --> standard supervised training")

        train_datagen = ImageDataGenerator(
            rescale=1.0/255, rotation_range=20, width_shift_range=0.15,
            height_shift_range=0.15, shear_range=0.1, zoom_range=0.15,
            horizontal_flip=True, fill_mode="nearest",
        )
        val_datagen = ImageDataGenerator(rescale=1.0/255)

        common = dict(
            target_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
            class_mode="categorical",
            seed=42, shuffle=True,
        )

        train_ds = train_datagen.flow_from_directory(train_dir, **common)
        val_ds   = val_datagen.flow_from_directory(val_dir,     **common)
        num_classes  = len(train_ds.class_indices)
        use_tfdata   = False

    else:
        # Flat layout -- use tf.data to avoid symlink/path-length issues on Windows
        print("[DATA] No subfolders detected --> using tf.data direct loader")
        print("[DATA] Bypassing symlinks to avoid Windows path-length errors")
        print("[NOTE] For supervised classification, add class subfolders.\n")

        train_ds, train_count = load_image_dataset(train_dir, args.img_size, args.batch_size, augment=True)
        val_ds,   val_count   = load_image_dataset(val_dir,   args.img_size, args.batch_size, augment=False)
        num_classes = 2   # placeholder binary head
        use_tfdata  = True

        print(f"       Train : {train_count} images")
        print(f"       Val   : {val_count} images\n")

    # ---- Model --------------------------------------------------------------
    model = build_model(
        num_classes  = num_classes,
        img_size     = args.img_size,
        dropout_rate = args.dropout,
        freeze_base  = True,
    )
    model.summary()

    # ---- Train --------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, f"{CANCER_TYPE}.h5")
    log_dir         = os.path.join(args.output_dir, "logs", CANCER_TYPE)
    cb              = get_callbacks(checkpoint_path, log_dir)

    print("Phase 1 -- Warm-up")
    hist1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.epochs_warmup, callbacks=cb, verbose=1,
    )

    print("\nPhase 2 -- Fine-tune")
    base_model = model.layers[1]
    base_model.trainable = True
    for layer in base_model.layers[:-args.unfreeze_layers]:
        layer.trainable = False
    _compile(model, num_classes, lr=1e-5)

    hist2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.epochs_finetune, callbacks=cb, verbose=1,
    )

    # ---- Save history -------------------------------------------------------
    full_history = {
        k: [float(v) for v in hist1.history[k] + hist2.history.get(k, [])]
        for k in hist1.history
    }
    with open(os.path.join(args.output_dir, f"{CANCER_TYPE}_history.json"), "w") as f:
        json.dump(full_history, f, indent=2)

    print(f"\n[OK] Model saved --> {checkpoint_path}")
    plot_history(full_history, CANCER_TYPE, args.output_dir)

    if not use_tfdata:
        from base_trainer import evaluate
        evaluate(model, val_ds, list(train_ds.class_indices.keys()), CANCER_TYPE, args.output_dir)
    else:
        print("\n[INFO] Evaluation skipped for flat dataset (no class labels).")
        print("[TIP]  Add class subfolders to val/ for full classification metrics.")

    print(f"\n[DONE] Bone model ready --> {args.output_dir}/{CANCER_TYPE}.h5\n")


if __name__ == "__main__":
    main()
