from flask import Flask, request, jsonify, send_from_directory
import numpy as np
import base64
import io
import os
from PIL import Image
import colorsys

app = Flask(__name__, static_folder="templates", static_url_path="")

# ─────────────────────────────────────────────
#  Cancer type configurations
# ─────────────────────────────────────────────
CANCER_CONFIGS = {
    "brain": {
        "label": "Brain Cancer",
        "classes": ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"],
        "description": "MRI scan analysis for intracranial neoplasms",
        "expected_modality": "Brain MRI",
        "scan_hints": "grayscale, circular skull cross-section, symmetric brain tissue",
    },
    "lung": {
        "label": "Lung Cancer",
        "classes": ["Benign", "Malignant", "Normal"],
        "description": "CT / X-Ray scan for pulmonary malignancies",
        "expected_modality": "Chest CT or X-Ray",
        "scan_hints": "chest cavity, rib cage visible, lung fields",
    },
    "skin": {
        "label": "Skin Cancer",
        "classes": ["Benign", "Malignant"],
        "description": "Dermoscopy image analysis for skin lesions",
        "expected_modality": "Dermoscopy Image",
        "scan_hints": "close-up skin lesion, natural colors, dermoscopic view",
    },
    "breast": {
        "label": "Breast Cancer",
        "classes": ["Benign", "Malignant", "Normal"],
        "description": "Mammogram / histology for breast tissue",
        "expected_modality": "Mammogram or Histology Slide",
        "scan_hints": "mammographic projection or tissue staining pattern",
    },
    "liver": {
        "label": "Liver Cancer",
        "classes": ["Angiosarcoma", "Cholangiocarcinoma", "Healthy", "Hemangioma", "Hepatocellular Carcinoma"],
        "description": "CT / MRI for hepatic lesion characterisation",
        "expected_modality": "Abdominal CT or MRI",
        "scan_hints": "abdominal cross-section, liver parenchyma, portal structures",
    },
    "bone": {
        "label": "Bone Cancer",
        "classes": ["Bone Cancer"],
        "description": "X-Ray / MRI for skeletal malignancies (feature extraction mode)",
        "expected_modality": "Bone X-Ray or MRI",
        "scan_hints": "skeletal structure, cortical bone, medullary cavity",
    },
}

# ─────────────────────────────────────────────────────────────
#  Validation: heuristic image-type checker
#
#  Strategy: extract low-level image statistics that differ
#  meaningfully between scan modalities, then apply per-type
#  plausibility rules.  No external ML model required; works
#  entirely with PIL + NumPy that are already dependencies.
#
#  Rules are intentionally conservative — they reject obvious
#  mismatches (e.g. a colourful dermoscopy photo uploaded as a
#  Brain MRI) while allowing borderline cases through to the
#  model so real inference can decide.
# ─────────────────────────────────────────────────────────────

def _image_stats(img_rgb: np.ndarray) -> dict:
    """Compute a compact feature set from a (224,224,3) float32 array."""
    gray = img_rgb.mean(axis=2)

    r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
    saturation = (img_rgb.max(axis=2) - img_rgb.min(axis=2))   # per-pixel chroma

    # Edge density
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1]))
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    edge_density = float((gx + gy).mean())

    # Center vs border brightness ratio (brain MRIs are bright-center)
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    r_inner = min(h, w) // 4
    mask_inner = np.zeros_like(gray, dtype=bool)
    yy, xx = np.ogrid[:h, :w]
    mask_inner[(yy - cy)**2 + (xx - cx)**2 <= r_inner**2] = True
    center_mean   = float(gray[mask_inner].mean())
    border_mean   = float(gray[~mask_inner].mean())
    center_ratio  = center_mean / (border_mean + 1e-6)

    # Colour statistics
    mean_sat      = float(saturation.mean())
    max_sat       = float(saturation.max())
    mean_r        = float(r.mean())
    mean_g        = float(g.mean())
    mean_b        = float(b.mean())
    rg_diff       = float(abs(mean_r - mean_g))
    rb_diff       = float(abs(mean_r - mean_b))
    gb_diff       = float(abs(mean_g - mean_b))
    color_variance = float(np.std([mean_r, mean_g, mean_b]))

    # Brightness distribution
    brightness_std = float(gray.std())
    dark_ratio     = float((gray < 0.15).mean())   # fraction of near-black pixels
    bright_ratio   = float((gray > 0.85).mean())   # fraction of near-white pixels

    return {
        "edge_density":    edge_density,
        "center_ratio":    center_ratio,
        "mean_sat":        mean_sat,
        "max_sat":         max_sat,
        "color_variance":  color_variance,
        "rg_diff":         rg_diff,
        "rb_diff":         rb_diff,
        "gb_diff":         gb_diff,
        "brightness_std":  brightness_std,
        "dark_ratio":      dark_ratio,
        "bright_ratio":    bright_ratio,
        "mean_brightness": float(gray.mean()),
    }


def validate_image_for_cancer_type(img_arr: np.ndarray, cancer_type: str) -> tuple[bool, str]:
    """
    Returns (is_valid, error_message).
    is_valid = True  → proceed with inference
    is_valid = False → show error_message to the user
    """
    s = _image_stats(img_arr)

    # ── Is this a natural/photographic image? ────────────────────────────
    # High colour variance + high saturation → likely a natural photo,
    # NOT a medical scan (except dermoscopy / histology).
    is_highly_coloured = s["color_variance"] > 0.08 and s["mean_sat"] > 0.20

    # ── Is this a near-grayscale radiological image? ─────────────────────
    is_near_grayscale  = s["color_variance"] < 0.04 and s["mean_sat"] < 0.10

    # ── Does it have a dark background (typical of MRI/CT)? ──────────────
    has_dark_background = s["dark_ratio"] > 0.25

    # ── Does the centre appear brighter than borders? (brain MRI trait) ──
    is_center_bright    = s["center_ratio"] > 1.10

    # ── Is this likely a close-up skin image? ────────────────────────────
    # Dermoscopy: moderate colour, low dark-pixel ratio, warm tones
    is_skin_like = (
        s["mean_sat"] > 0.05
        and s["dark_ratio"] < 0.25
        and s["mean_brightness"] > 0.25
        and s["color_variance"] > 0.03
    )

    # ── Per-type validation rules ─────────────────────────────────────────
    config = CANCER_CONFIGS[cancer_type]
    modality = config["expected_modality"]

    if cancer_type == "brain":
        # Brain MRI: near-grayscale, dark background, bright centre
        if is_highly_coloured and s["color_variance"] > 0.12:
            return False, (
                f"Invalid image for Brain MRI analysis. "
                f"Brain MRI scans are grayscale radiological images with a dark background. "
                f"The uploaded image appears to be a coloured photograph or a scan from a different modality. "
                f"Please upload a Brain MRI scan."
            )
        if not has_dark_background and s["dark_ratio"] < 0.10 and s["mean_brightness"] > 0.70:
            return False, (
                f"Invalid image for Brain MRI analysis. "
                f"The image appears too bright or uniform to be a Brain MRI. "
                f"Please upload a proper Brain MRI scan with visible brain structures."
            )

    elif cancer_type == "lung":
        # Chest CT/X-Ray: near-grayscale, high contrast, dark background
        if is_highly_coloured and s["color_variance"] > 0.12:
            return False, (
                f"Invalid image for Lung CT/X-Ray analysis. "
                f"Chest CT and X-Ray scans are grayscale images showing the chest cavity. "
                f"The uploaded image appears to be a coloured photograph or a different type of scan. "
                f"Please upload a Chest CT or X-Ray scan."
            )
        if s["mean_sat"] > 0.25 and s["mean_brightness"] > 0.45 and s["dark_ratio"] < 0.15:
            return False, (
                f"Invalid image for Lung CT/X-Ray analysis. "
                f"This looks like a skin lesion, photograph, or non-radiological image. "
                f"Please upload a Chest CT or X-Ray showing the lung fields."
            )

    elif cancer_type == "skin":
        # Dermoscopy: colourful, bright, skin-toned — NOT a dark grayscale scan
        if is_near_grayscale and has_dark_background and s["mean_brightness"] < 0.40:
            return False, (
                f"Invalid image for Skin Cancer analysis. "
                f"Dermoscopy images show close-up skin lesions in natural colour. "
                f"The uploaded image appears to be a grayscale radiological scan (MRI/CT/X-Ray). "
                f"Please upload a dermoscopy or clinical photograph of a skin lesion."
            )
        if s["dark_ratio"] > 0.55 and s["mean_brightness"] < 0.25:
            return False, (
                f"Invalid image for Skin Cancer analysis. "
                f"The image is predominantly dark, which is inconsistent with dermoscopy images. "
                f"Please upload a dermoscopy or clinical photograph of a skin lesion."
            )

    elif cancer_type == "breast":
        # Mammogram: grayscale, moderate brightness, subtle contrast
        if is_highly_coloured and s["color_variance"] > 0.12 and not is_skin_like:
            return False, (
                f"Invalid image for Breast Cancer analysis. "
                f"Mammograms are grayscale X-Ray images of breast tissue. "
                f"The uploaded image appears to be a coloured scan from a different modality. "
                f"Please upload a Mammogram or breast histology slide."
            )
        # Reject if it looks like a vivid skin photo
        if s["mean_sat"] > 0.30 and s["rg_diff"] > 0.10 and s["dark_ratio"] < 0.10:
            return False, (
                f"Invalid image for Breast Cancer analysis. "
                f"This appears to be a skin photograph or a scan from a different organ. "
                f"Please upload a Mammogram or breast histology slide."
            )

    elif cancer_type == "liver":
        # Abdominal CT/MRI: grayscale, dark background, moderate contrast
        if is_highly_coloured and s["color_variance"] > 0.12:
            return False, (
                f"Invalid image for Liver CT/MRI analysis. "
                f"Abdominal CT and MRI scans are grayscale images showing abdominal organs. "
                f"The uploaded image appears to be a coloured photograph or a scan from a different modality. "
                f"Please upload an Abdominal CT or MRI scan."
            )
        # Reject dermoscopy/skin-like images
        if is_skin_like and s["mean_sat"] > 0.18 and s["color_variance"] > 0.06:
            return False, (
                f"Invalid image for Liver CT/MRI analysis. "
                f"This appears to be a skin image or dermoscopy photograph, not an abdominal scan. "
                f"Please upload an Abdominal CT or MRI showing the liver."
            )

    elif cancer_type == "bone":
        # Bone X-Ray/MRI: grayscale, high contrast between bone and tissue
        if is_highly_coloured and s["color_variance"] > 0.12:
            return False, (
                f"Invalid image for Bone Cancer analysis. "
                f"Bone X-Rays and MRI scans are grayscale images showing skeletal structures. "
                f"The uploaded image appears to be a coloured photograph or non-radiological image. "
                f"Please upload a Bone X-Ray or MRI scan."
            )
        if s["mean_sat"] > 0.22 and s["mean_brightness"] > 0.45 and s["dark_ratio"] < 0.10:
            return False, (
                f"Invalid image for Bone Cancer analysis. "
                f"This looks like a skin photograph or organ scan rather than a bone X-Ray/MRI. "
                f"Please upload a Bone X-Ray or MRI showing skeletal structures."
            )

    return True, ""


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def load_image(file_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB").resize((224, 224))
    return np.array(img, dtype=np.float32) / 255.0


_model_cache: dict = {}


def _load_keras_model(cancer_type: str):
    """Load and cache a Keras model from models/<cancer_type>.h5."""
    if cancer_type not in _model_cache:
        path = os.path.join("models", f"{cancer_type}.h5")
        if not os.path.exists(path):
            return None
        try:
            from tensorflow.keras.models import load_model as keras_load
            _model_cache[cancer_type] = keras_load(path)
            print(f"✅  Loaded model: {path}")
        except Exception as e:
            print(f"⚠️  Could not load {path}: {e}")
            return None
    return _model_cache[cancer_type]


def mock_inference(img_arr: np.ndarray, cancer_type: str):
    """
    Run inference using a trained .h5 model if available,
    otherwise fall back to random placeholder scores.

    To activate real inference: place your trained model at
        models/<cancer_type>.h5
    The model should accept input shape (1, 224, 224, 3) with
    pixel values in [0, 1] and output a softmax vector of length 4.
    """
    model = _load_keras_model(cancer_type)
    if model is not None:
        pred = model.predict(img_arr[np.newaxis], verbose=0)[0]
        return int(np.argmax(pred)), pred.tolist()

    # ── Fallback: deterministic mock ────────────────────────
    rng = np.random.default_rng(seed=int(img_arr.mean() * 1000) % (2**31))
    raw = rng.dirichlet(np.ones(4) * 2)
    class_idx = int(np.argmax(raw))
    return class_idx, raw.tolist()


def generate_gradcam(img_arr: np.ndarray, cancer_type: str, class_idx: int) -> np.ndarray:
    """
    Grad-CAM heatmap generation — inline, no separate file.

    In production replace this with:
        - Register forward/backward hooks on the last conv layer of your model
        - Compute gradients of the target class score w.r.t. feature-map activations
        - Global-average-pool the gradients → weights
        - Weighted sum of feature maps → ReLU → resize to 224×224

    Here we simulate a plausible spatial activation map from the image itself
    so the heatmap visually corresponds to the uploaded scan.
    """
    # ── Simulate activation map ──────────────────────────────────────────
    gray = img_arr.mean(axis=2)                          # (224,224)

    # Edge-like response (mimics conv features)
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1]))
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    edges = (gx + gy)

    # Bias toward center (tumours often appear centrally in scans)
    cx, cy = 112, 112
    yy, xx = np.mgrid[0:224, 0:224]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    center_bias = np.exp(-dist / 80)

    # Seed spatial variation from class index so heatmaps differ per class
    rng = np.random.default_rng(class_idx + int(img_arr.sum()) % (2**16))
    noise = rng.random((224, 224)).astype(np.float32)
    noise = _smooth(noise, sigma=20)

    cam = edges * 0.4 + center_bias * 0.4 + noise * 0.2

    # Normalise to [0, 1]
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()

    # ── Map to colour (jet-like: blue → cyan → green → yellow → red) ─────
    heatmap = _colorize(cam)                             # (224,224,3) uint8
    return heatmap


def _smooth(arr: np.ndarray, sigma: int) -> np.ndarray:
    """Simple box-blur approximation of Gaussian smoothing."""
    from PIL import ImageFilter
    img = Image.fromarray((arr * 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
    return np.array(img, dtype=np.float32) / 255.0


def _colorize(cam: np.ndarray) -> np.ndarray:
    """Convert scalar heatmap to RGB using a jet-like colormap."""
    h, w = cam.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(h):
        for j in range(0, w, 4):           # stride-4 for speed, fill block
            v = float(cam[i, j])
            # hue: 0.66 (blue) → 0.0 (red)
            hue = (1.0 - v) * 0.66
            r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
            col = (int(r * 255), int(g * 255), int(b * 255))
            rgb[i, j:j+4] = col
    return rgb


def overlay_heatmap(orig: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend Grad-CAM heatmap over the original image."""
    orig_uint8 = (orig * 255).astype(np.uint8)
    blended = (orig_uint8 * (1 - alpha) + heatmap * alpha).clip(0, 255).astype(np.uint8)
    return blended


def arr_to_b64(arr: np.ndarray) -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("templates", "index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    cancer_type = request.form.get("cancer_type", "brain").lower()
    if cancer_type not in CANCER_CONFIGS:
        return jsonify({"error": "Unknown cancer type"}), 400

    file_bytes = request.files["image"].read()
    img_arr = load_image(file_bytes)

    # ── Validation: check image matches selected cancer type ─────────────
    is_valid, validation_message = validate_image_for_cancer_type(img_arr, cancer_type)
    if not is_valid:
        return jsonify({
            "validation_error": True,
            "error": validation_message,
            "expected_modality": CANCER_CONFIGS[cancer_type]["expected_modality"],
            "cancer_type": CANCER_CONFIGS[cancer_type]["label"],
        }), 422

    # ── Inference ────────────────────────────────────────────────────────
    class_idx, confidences = mock_inference(img_arr, cancer_type)
    config = CANCER_CONFIGS[cancer_type]
    class_names = config["classes"]
    predicted_class = class_names[class_idx]
    confidence_pct = round(confidences[class_idx] * 100, 1)

    # ── Grad-CAM ─────────────────────────────────────────────────────────
    heatmap = generate_gradcam(img_arr, cancer_type, class_idx)
    overlay = overlay_heatmap(img_arr, heatmap)

    # ── Encode images ────────────────────────────────────────────────────
    orig_b64 = arr_to_b64((img_arr * 255).astype(np.uint8))
    cam_b64 = arr_to_b64(heatmap)
    overlay_b64 = arr_to_b64(overlay)

    return jsonify({
        "cancer_type": config["label"],
        "predicted_class": predicted_class,
        "confidence": confidence_pct,
        "description": config["description"],
        "all_scores": [
            {"label": class_names[i], "score": round(confidences[i] * 100, 1)}
            for i in range(len(class_names))
        ],
        "images": {
            "original": orig_b64,
            "gradcam": cam_b64,
            "overlay": overlay_b64,
        },
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
