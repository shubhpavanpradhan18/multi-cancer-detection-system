"""
train_lung.py
-------------
Train a lung cancer classifier on CT / X-Ray scans.

Classes (YOUR dataset)
----------------------
  0 - benign
  1 - malignant
  2 - normal

Dataset Layout (YOUR structure)
--------------------------------
  data/lung/
    train/
      benign/       img1.jpg ...
      malignant/    ...
      normal/       ...
    val/
      benign/       ...
      malignant/    ...
      normal/       ...

Usage
-----
  python train_lung.py --data_dir data/lung --output_dir ../models
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from base_trainer import build_model, get_data_loaders, train, plot_history, evaluate

CANCER_TYPE = "lung"
NUM_CLASSES = 3        # benign, malignant, normal
IMG_SIZE    = 224


def parse_args():
    p = argparse.ArgumentParser(description="Train Lung Cancer Classifier")
    p.add_argument("--data_dir",        default=f"data/{CANCER_TYPE}")
    p.add_argument("--output_dir",      default="../models")
    p.add_argument("--img_size",        type=int,   default=IMG_SIZE)
    p.add_argument("--batch_size",      type=int,   default=32)
    p.add_argument("--epochs_warmup",   type=int,   default=10)
    p.add_argument("--epochs_finetune", type=int,   default=30)
    p.add_argument("--unfreeze_layers", type=int,   default=20)
    p.add_argument("--dropout",         type=float, default=0.4)
    p.add_argument("--val_split",       type=float, default=0.2)
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print(f"  Multi Cancer Detection System Training -- {CANCER_TYPE.upper()} CANCER")
    print(f"  Classes : benign | malignant | normal")
    print(f"{'='*60}\n")

    train_gen, val_gen, class_names = get_data_loaders(
        args.data_dir, args.img_size, args.batch_size, args.val_split
    )

    model = build_model(
        num_classes  = NUM_CLASSES,
        img_size     = args.img_size,
        dropout_rate = args.dropout,
        freeze_base  = True,
    )
    model.summary()

    history = train(
        model, train_gen, val_gen,
        output_dir      = args.output_dir,
        cancer_type     = CANCER_TYPE,
        epochs_warmup   = args.epochs_warmup,
        epochs_finetune = args.epochs_finetune,
        unfreeze_layers = args.unfreeze_layers,
    )

    plot_history(history, CANCER_TYPE, args.output_dir)
    evaluate(model, val_gen, class_names, CANCER_TYPE, args.output_dir)

    print(f"\n[DONE] Lung model ready --> {args.output_dir}/{CANCER_TYPE}.h5\n")


if __name__ == "__main__":
    main()
