# Multi Cancer Detection System

An AI-powered full-stack web application for detecting 6 types of cancer from medical scan images, with Grad-CAM heatmap visualisation.

---

## Supported Cancer Types

| Cancer  | Classes | Dataset Layout |
|---------|---------|----------------|
| Brain   | Glioma, Meningioma, Pituitary Tumor, No Tumor | train/ + val/ with class subfolders |
| Lung    | Benign, Malignant, Normal | train/ + val/ with class subfolders |
| Skin    | Benign, Malignant (binary) | train/ + val/ with class subfolders |
| Breast  | Benign, Malignant, Normal | train/ + val/ with class subfolders |
| Liver   | Angiosarcoma, Cholangiocarcinoma, Healthy, Hemangioma, Hepatocellular Carcinoma | train/ with class subfolders, val/ flat images |
| Bone    | Feature extraction (no class labels) | train/ + val/ flat images |

---

## Project Structure

```
MultiCancerDetectionSystem/
├── app.py                  Flask backend (inference + Grad-CAM)
├── requirements.txt
├── run.bat / run.sh        App startup scripts
├── train.bat / train.sh    Training launcher scripts
├── models/                 Trained .h5 files go here
├── templates/
│   └── index.html          Frontend UI
└── training/
    ├── base_trainer.py     Shared training engine
    ├── train_brain.py
    ├── train_lung.py
    ├── train_skin.py
    ├── train_breast.py
    ├── train_liver.py
    ├── train_bone.py
    └── train_all.py
```

---

## Quick Start

```bash
# Windows
run.bat

# Mac / Linux
chmod +x run.sh && ./run.sh

# Manual
pip install flask numpy Pillow
python app.py
# Open http://localhost:5000
```

---

## Training Models

```bash
# Windows
train.bat

# Mac / Linux
chmod +x train.sh && ./train.sh

# Manual - single model
pip install tensorflow scikit-learn matplotlib seaborn
python training/train_brain.py --data_dir training/data/brain --output_dir models

# Manual - all models
python training/train_all.py --data_root training/data --output_dir models
```

Once a `.h5` file is placed in `models/`, the app loads it automatically on next start.

---

## Disclaimer
For research and educational purposes only. Not a substitute for medical diagnosis.
