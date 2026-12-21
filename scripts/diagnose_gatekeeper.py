"""
scripts/diagnose_gatekeeper.py
==============================
Run this to see exactly what scores the gatekeeper checks produce for a given
image, so you can tune thresholds with real data.

Usage:
    python scripts/diagnose_gatekeeper.py <image_path> [<image_path> ...]

Example:
    python scripts/diagnose_gatekeeper.py /tmp/PMI_7.png /tmp/screenshot_ecg.png
"""

import sys
import os
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ood.ood_guards import ecg_periodicity_score, axis_angle_fraction
from src.preprocessing.preprocess_inference import preprocess_for_inference

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    _TF = True
except ImportError:
    _TF = False

# Try to load the ML gatekeeper
gatekeeper = None
for _p in ["backend/models/ecg_detector.keras", "models/ecg_detector.keras"]:
    if os.path.exists(_p):
        if _TF:
            gatekeeper = load_model(_p)
            print(f"[ML Gatekeeper] Loaded from {_p}\n")
        break
if gatekeeper is None:
    print("[ML Gatekeeper] NOT FOUND — skipping ML check\n")

SEP = "─" * 60

def diagnose(path: str):
    print(SEP)
    print(f"Image: {path}")
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        print("  ERROR: cannot read image")
        return

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = img_gray.shape
    print(f"  Dimensions : {w}×{h}")

    # ── ML Gatekeeper ────────────────────────────────────────────────────────
    if gatekeeper is not None:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        img_prep = tf.keras.applications.mobilenet_v2.preprocess_input(
            img_resized.astype(np.float32)[np.newaxis, ...]
        )
        prob_ecg = float(gatekeeper.predict(img_prep, verbose=0)[0][0])
        old_result = "PASS" if prob_ecg >= 0.50 else f"REJECT (old thresh 0.50)"
        new_result = "PASS" if prob_ecg >= 0.20 else f"REJECT (new thresh 0.20)"
        print(f"  ML prob_ecg: {prob_ecg:.4f}  |  old={old_result}  new={new_result}")
    else:
        print("  ML Gatekeeper: skipped (model not found)")

    # ── Heuristic checks on RAW image ────────────────────────────────────────
    dark_mask  = img_gray < 80
    dark_ratio = dark_mask.sum() / img_gray.size
    rows_with_dark = np.any(dark_mask, axis=1).sum()
    cols_with_dark = np.any(dark_mask, axis=0).sum()
    row_coverage = rows_with_dark / h
    col_coverage = cols_with_dark / w
    print(f"  dark_ratio : {dark_ratio:.4f}  (need 0.005–0.30)")
    print(f"  row_coverage: {row_coverage:.4f}  (need ≥0.25)")
    print(f"  col_coverage: {col_coverage:.4f}  (need ≥0.80)")

    # ── Preprocessed image checks ─────────────────────────────────────────────
    print()
    print("  [After preprocess_for_inference (340×340, grid removed)]")
    try:
        proc = preprocess_for_inference(img_bgr)
        proc_gray = proc.astype(np.uint8)

        per_score, period_px = ecg_periodicity_score(proc_gray)
        axis_frac = axis_angle_fraction(proc_gray)

        per_old = "PASS" if per_score >= 0.14 else f"REJECT (old thresh 0.14)"
        per_new = "PASS" if per_score >= 0.10 else f"REJECT (new thresh 0.10)"
        ax_old  = "PASS" if axis_frac <= 0.42 else f"REJECT (old thresh 0.42)"
        ax_new  = "PASS" if axis_frac <= 0.60 else f"REJECT (new thresh 0.60)"

        print(f"  periodicity : {per_score:.4f}  period_px={period_px}")
        print(f"    old → {per_old}")
        print(f"    new → {per_new}")
        print(f"  axis_frac   : {axis_frac:.4f}")
        print(f"    old → {ax_old}")
        print(f"    new → {ax_new}")
    except Exception as e:
        print(f"  ERROR during preprocessing: {e}")

    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/diagnose_gatekeeper.py <image> [<image> ...]")
        sys.exit(1)
    for p in sys.argv[1:]:
        diagnose(p)
    print(SEP)
