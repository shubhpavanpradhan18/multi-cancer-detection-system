"""
train_all.py
------------
Convenience script to train all 6 cancer models sequentially.

Usage
-----
  # Train all (data assumed at training/data/<cancer>/train and .../val)
  python train_all.py

  # Override shared args
  python train_all.py --output_dir ../models --batch_size 16 --epochs_warmup 8

  # Train specific cancers only
  python train_all.py --only brain skin breast

Dataset layout expected (YOUR structure):
-----------------------------------------
  training/data/
    brain/
      train/
        glioma/        img1.jpg ...
        meningioma/    ...
        pituitary/     ...
        notumor/       ...
      val/
        glioma/        ...
        meningioma/    ...
        pituitary/     ...
        notumor/       ...
    lung/
      train/ ...
      val/   ...
    skin/
      train/ ...
      val/   ...
    breast/
      train/ ...
      val/   ...
    liver/
      train/ ...
      val/   ...
    bone/
      train/ ...
      val/   ...
"""

import argparse
import subprocess
import sys
import os

CANCER_SCRIPTS = {
    "brain":  "train_brain.py",
    "lung":   "train_lung.py",
    "skin":   "train_skin.py",
    "breast": "train_breast.py",
    "liver":  "train_liver.py",
    "bone":   "train_bone.py",
}


def parse_args():
    p = argparse.ArgumentParser(description="Train all Multi Cancer Detection System cancer models")
    p.add_argument("--data_root",        default="data",       help="Root folder containing one subdir per cancer type")
    p.add_argument("--output_dir",       default="../models",  help="Where to save all .h5 files")
    p.add_argument("--img_size",         type=int,   default=224)
    p.add_argument("--batch_size",       type=int,   default=32)
    p.add_argument("--epochs_warmup",    type=int,   default=10)
    p.add_argument("--epochs_finetune",  type=int,   default=30)
    p.add_argument("--only", nargs="+",  choices=list(CANCER_SCRIPTS.keys()),
                   help="Train only these cancer types")
    return p.parse_args()


def main():
    args    = parse_args()
    targets = args.only if args.only else list(CANCER_SCRIPTS.keys())

    print(f"\n{'='*60}")
    print(f"  Multi Cancer Detection System -- Training {len(targets)} model(s)")
    print(f"  Targets : {', '.join(targets)}")
    print(f"  Output  : {args.output_dir}")
    print(f"{'='*60}\n")

    results     = {}
    scripts_dir = os.path.dirname(os.path.abspath(__file__))

    for cancer in targets:
        script   = os.path.join(scripts_dir, CANCER_SCRIPTS[cancer])
        data_dir = os.path.join(args.data_root, cancer)

        cmd = [
            sys.executable, script,
            "--data_dir",        data_dir,
            "--output_dir",      args.output_dir,
            "--img_size",        str(args.img_size),
            "--batch_size",      str(args.batch_size),
            "--epochs_warmup",   str(args.epochs_warmup),
            "--epochs_finetune", str(args.epochs_finetune),
        ]

        # Pass class-weight flag for datasets known to be imbalanced
        if cancer in ("skin", "breast"):
            cmd.append("--use_class_weights")

        print(f"\n[START] {cancer.upper()} training...")
        print(f"        Command : {' '.join(cmd)}\n")

        ret = subprocess.run(cmd, check=False)
        results[cancer] = "OK" if ret.returncode == 0 else "FAILED"

    # Summary
    print(f"\n{'='*60}")
    print("  Training Summary")
    print(f"{'='*60}")
    for cancer, status in results.items():
        mark = "[OK]" if status == "OK" else "[FAILED]"
        print(f"  {mark}  {cancer}")
    print()


if __name__ == "__main__":
    main()
