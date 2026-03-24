"""
train_brain.py
──────────────
Train a brain cancer classifier on MRI scans.

Classes
-------
  0 — Glioma
  1 — Meningioma
  2 — Pituitary Tumor
  3 — No Tumor

Recommended Dataset
-------------------
  Kaggle: "Brain Tumor MRI Dataset" by Masoud Nickparvar
  URL   : https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
  ~7,000 MRI images across 4 classes

Expected Data Layout
--------------------
  data/brain/
    glioma/
    meningioma/
    pituitary/
    notumor/

Usage
-----
  python train_brain.py --data_dir data/brain --output_dir ../models
  python train_brain.py --data_dir data/brain --output_dir ../models --batch_size 16 --epochs_warmup 15
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from base_trainer import build_model, get_data_loaders, train, plot_history, evaluate

# ─── Config ──────────────────────────────────────────────
CANCER_TYPE  = "brain"
NUM_CLASSES  = 4
CLASS_NAMES  = ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"]
IMG_SIZE     = 224
# ─────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description="Train Brain Cancer Classifier")
    p.add_argument("--data_dir",       default=f"data/{CANCER_TYPE}",  help="Root folder with class subdirs")
    p.add_argument("--output_dir",     default="../models",             help="Where to save .h5 and plots")
    p.add_argument("--img_size",       type=int,   default=IMG_SIZE,   help="Input image size (square)")
    p.add_argument("--batch_size",     type=int,   default=32,         help="Batch size")
    p.add_argument("--epochs_warmup",  type=int,   default=10,         help="Warm-up epochs (frozen base)")
    p.add_argument("--epochs_finetune",type=int,   default=30,         help="Fine-tune epochs")
    p.add_argument("--unfreeze_layers",type=int,   default=20,         help="# top EfficientNet layers to unfreeze")
    p.add_argument("--dropout",        type=float, default=0.4,        help="Dropout rate")
    p.add_argument("--val_split",      type=float, default=0.2,        help="Validation split fraction")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print(f"  Multi Cancer Detection System Training — {CANCER_TYPE.upper()} CANCER")
    print(f"{'='*60}\n")

    # 1. Data
    train_gen, val_gen, class_names = get_data_loaders(
        data_dir   = args.data_dir,
        img_size   = args.img_size,
        batch_size = args.batch_size,
        val_split  = args.val_split,
    )

    # 2. Model
    model = build_model(
        num_classes  = NUM_CLASSES,
        img_size     = args.img_size,
        dropout_rate = args.dropout,
        freeze_base  = True,
    )
    model.summary()

    # 3. Train
    history = train(
        model           = model,
        train_gen       = train_gen,
        val_gen         = val_gen,
        output_dir      = args.output_dir,
        cancer_type     = CANCER_TYPE,
        epochs_warmup   = args.epochs_warmup,
        epochs_finetune = args.epochs_finetune,
        unfreeze_layers = args.unfreeze_layers,
    )

    # 4. Plots & evaluation
    plot_history(history, CANCER_TYPE, args.output_dir)
    evaluate(model, val_gen, class_names, CANCER_TYPE, args.output_dir)

    print(f"\n🎉  Brain model ready: {args.output_dir}/{CANCER_TYPE}.h5\n")


if __name__ == "__main__":
    main()
