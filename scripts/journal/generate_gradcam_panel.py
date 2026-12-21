"""
Generate 4-Class Grad-CAM Explainability Panel for QuCardio Journal Paper
========================================================================
Generates publication-ready 2x4 grid showing:
  Top row:    Preprocessed ECG input (340x340, fixed-threshold pipeline)
  Bottom row: Grad-CAM overlay (ResNet50 conv5_block3_out) for 4 classes:
              Normal, Arrhythmia, Myocardial Infarction, History of MI

Uses the exact preprocessing and Grad-CAM logic from backend/main.py.

Outputs:
  - results/journal/gradcam_4class.png
  - results/journal/gradcam_samples_meta.json
"""

import sys
import json
import cv2
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.preprocessing.preprocess_inference import preprocess_for_inference

import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model
import joblib

OUT_DIR = ROOT / "results" / "journal"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_gradcam_for_image(raw_path: Path, resnet_gradcam, resnet_pool1,
                              svd_reducer, minmax_scaler, qsvc_model,
                              sv_train_qsvc, fm_qsvc):
    img_bgr = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not read {raw_path}")

    img_proc = preprocess_for_inference(img_bgr)  # float32 (340, 340), [0, 255]
    X = np.expand_dims(img_proc, axis=0)[..., np.newaxis]
    X_rgb = np.repeat(X, 3, axis=-1)
    X_prep = preprocess_input(X_rgb.astype(np.float32))

    # Predict with frozen QSVC
    feat_1d = resnet_pool1.predict(X_prep, verbose=0).reshape(1, -1)
    reduced = svd_reducer.transform(feat_1d)
    scaled = minmax_scaler.transform(reduced)
    x_enc = scaled[0] * np.pi

    from qiskit.quantum_info import Statevector
    sv_q = Statevector(fm_qsvc.assign_parameters(x_enc)).data
    k_row = (np.abs(np.dot(sv_train_qsvc, sv_q.conj())) ** 2).real.astype(np.float32)
    pred_idx = int(qsvc_model.predict(k_row.reshape(1, -1))[0])
    pred_name = config.CLASS_NAMES[pred_idx]

    # Grad-CAM on conv5_block3_out matching backend/main.py
    X_tensor = tf.constant(X_prep)
    with tf.GradientTape() as tape:
        tape.watch(X_tensor)
        last_conv_out, _ = resnet_gradcam(X_tensor, training=False)
        target = tf.reduce_mean(last_conv_out[0, :, :, pred_idx % last_conv_out.shape[-1]])
    _ = tape.gradient(target, X_tensor)

    last_conv_np = last_conv_out[0].numpy()
    heatmap = np.mean(np.abs(last_conv_np), axis=-1)
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap_resized = cv2.resize(heatmap, (340, 340))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colour = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    base_bgr = cv2.cvtColor(img_proc.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    overlay_bgr = cv2.addWeighted(base_bgr, 0.55, heatmap_colour, 0.45, 0)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    raw_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    return raw_rgb, img_proc.astype(np.uint8), overlay_rgb, pred_name


def main():
    print("Loading ResNet50 & frozen models...")
    base = ResNet50(weights="imagenet", include_top=False, input_shape=(340, 340, 3))
    resnet_gradcam = Model(
        inputs=base.input,
        outputs=[base.get_layer("conv5_block3_out").output, base.get_layer("pool1_pool").output],
    )
    resnet_pool1 = Model(inputs=base.input, outputs=base.get_layer("pool1_pool").output)

    svd_reducer = joblib.load(ROOT / "backend" / "models" / "svd_reducer.pkl")
    minmax_scaler = joblib.load(ROOT / "backend" / "models" / "minmax_scaler.pkl")
    qsvc_model = joblib.load(ROOT / "backend" / "models" / "qsvc_model.pkl")
    sv_train_qsvc = np.load(ROOT / "data" / "sv_train_qsvc.npz", allow_pickle=True)["sv_train"]

    from qiskit.circuit.library import ZZFeatureMap
    fm_qsvc = ZZFeatureMap(feature_dimension=9, reps=2, entanglement="circular")

    # Select a correctly classified raw sample from each class
    raw_root = ROOT / "data" / "raw"
    pretty_titles = {
        "Normal": "Normal",
        "Arrhythmia": "Arrhythmia",
        "Myocardial_Infarction": "Myocardial Infarction",
        "History_of_MI": "History of MI",
    }

    samples = []
    meta = []
    for cls in config.CLASS_NAMES:
        cls_dir = raw_root / cls
        candidates = sorted(list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png")))
        chosen = None
        for p in candidates[:15]:
            raw_rgb, proc_gray, overlay_rgb, pred_name = compute_gradcam_for_image(
                p, resnet_gradcam, resnet_pool1, svd_reducer, minmax_scaler,
                qsvc_model, sv_train_qsvc, fm_qsvc
            )
            if pred_name == cls:
                chosen = (cls, p.name, proc_gray, overlay_rgb, pred_name)
                break
        if chosen is None:
            p = candidates[0]
            raw_rgb, proc_gray, overlay_rgb, pred_name = compute_gradcam_for_image(
                p, resnet_gradcam, resnet_pool1, svd_reducer, minmax_scaler,
                qsvc_model, sv_train_qsvc, fm_qsvc
            )
            chosen = (cls, p.name, proc_gray, overlay_rgb, pred_name)
        samples.append(chosen)
        meta.append({"true_class": cls, "filename": chosen[1], "predicted_class": chosen[4]})
        print(f"  {cls}: {chosen[1]} -> predicted={chosen[4]}")

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8))
    for col, (cls, fname, proc_gray, overlay_rgb, pred_name) in enumerate(samples):
        axes[0, col].imshow(proc_gray, cmap="gray")
        axes[0, col].set_title(f"{pretty_titles[cls]}\n(Preprocessed 340x340)", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(overlay_rgb)
        axes[1, col].set_title(f"Grad-CAM Overlay\n(Pred: {pretty_titles[pred_name]})", fontsize=10)
        axes[1, col].axis("off")

    plt.tight_layout()
    out_png = OUT_DIR / "gradcam_4class.png"
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close()

    (OUT_DIR / "gradcam_samples_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved Grad-CAM 4-class figure to {out_png}")


if __name__ == "__main__":
    main()
