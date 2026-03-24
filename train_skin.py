"""
train_skin.py
-------------
Train a skin cancer classifier on dermoscopy images.

Classes (YOUR dataset)
----------------------
  0 - benign
  1 - malignant

Dataset Layout (YOUR structure)
--------------------------------
  data/skin/
    train/
      benign/       img1.jpg ...
      malignant/    ...
    val/
      benign/       ...
      malignant/    ...

Usage
-----
  python train_skin.py --data_dir data/skin --output_dir ../models
  python train_skin.py --data_dir data/skin --output_dir ../models --use_class_weights
"""

import argparse
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from base_trainer import build_model, get_data_loaders, plot_history, evaluate, get_callbacks, _compile

CANCER_TYPE = "skin"
NUM_CLASSES = 2        # benign, malignant
IMG_SIZE    = 224


def parse_args():
    p = argparse.ArgumentParser(description="Train Skin Cancer Classifier")
    p.add_argument("--data_dir",          default=f"data/{CANCER_TYPE}")
    p.add_argument("--output_dir",        default="../models")
    p.add_argument("--img_size",          type=int,   default=IMG_SIZE)
    p.add_argument("--batch_size",        type=int,   default=32)
    p.add_argument("--epochs_warmup",     type=int,   default=12)
    p.add_argument("--epochs_finetune",   type=int,   default=40)
    p.add_argument("--unfreeze_layers",   type=int,   default=30)
    p.add_argument("--dropout",           type=float, default=0.5)
    p.add_argument("--val_split",         type=float, default=0.2)
    p.add_argument("--use_class_weights", action="store_true",
                   help="Apply class weights to handle class imbalance")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print(f"  Multi Cancer Detection System Training -- {CANCER_TYPE.upper()} CANCER")
    print(f"  Classes : benign | malignant  (binary)")
    print(f"{'='*60}\n")

    train_gen, val_gen, class_names = get_data_loaders(
        args.data_dir, args.img_size, args.batch_size, args.val_split
    )

    class_weight = None
    if args.use_class_weights:
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(train_gen.classes)
        w = compute_class_weight("balanced", classes=classes, y=train_gen.classes)
        class_weight = dict(zip(classes, w))
        print(f"[INFO] Class weights: {class_weight}")

    # Binary classification -- use sigmoid output (NUM_CLASSES=2 triggers this in build_model)
    model = build_model(
        num_classes  = NUM_CLASSES,
        img_size     = args.img_size,
        dropout_rate = args.dropout,
        freeze_base  = True,
    )
    model.summary()

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, f"{CANCER_TYPE}.h5")
    log_dir         = os.path.join(args.output_dir, "logs", CANCER_TYPE)
    cb              = get_callbacks(checkpoint_path, log_dir)

    print("Phase 1 -- Warm-up")
    hist1 = model.fit(
        train_gen, validation_data=val_gen,
        epochs=args.epochs_warmup, callbacks=cb,
        class_weight=class_weight, verbose=1,
    )

    print("\nPhase 2 -- Fine-tune")
    base_model = model.layers[1]
    base_model.trainable = True
    for layer in base_model.layers[:-args.unfreeze_layers]:
        layer.trainable = False
    _compile(model, NUM_CLASSES, lr=1e-5)

    hist2 = model.fit(
        train_gen, validation_data=val_gen,
        epochs=args.epochs_finetune, callbacks=cb,
        class_weight=class_weight, verbose=1,
    )

    full_history = {k: [float(v) for v in hist1.history[k] + hist2.history.get(k, [])] for k in hist1.history}
    with open(os.path.join(args.output_dir, f"{CANCER_TYPE}_history.json"), "w") as f:
        json.dump(full_history, f, indent=2)

    print(f"\n[OK] Model saved --> {checkpoint_path}")
    plot_history(full_history, CANCER_TYPE, args.output_dir)
    evaluate(model, val_gen, class_names, CANCER_TYPE, args.output_dir)

    print(f"\n[DONE] Skin model ready --> {args.output_dir}/{CANCER_TYPE}.h5\n")


if __name__ == "__main__":
    main()
