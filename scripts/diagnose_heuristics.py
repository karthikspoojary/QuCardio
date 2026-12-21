"""
scripts/diagnose_heuristics.py  — run locally with venv activated
Tests is_valid_ecg_image() + periodicity/axis checks on sample images.
"""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ood.ood_guards import ecg_periodicity_score, axis_angle_fraction
from src.preprocessing.preprocess_inference import preprocess_for_inference

# ── inline the updated is_valid_ecg_image logic so we can test without server ──
def check_image(path):
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        print(f"  UNREADABLE: {path}")
        return
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = img_gray.shape
    print(f"=== {os.path.basename(path)}  {w}x{h}")

    aspect = w / h
    print(f"  aspect      : {aspect:.3f}  ({'OK' if aspect >= 1.1 else 'FAIL <1.1'})")

    # polarity normalisation
    median_v = float(np.median(img_gray))
    inverted = median_v < 128
    if inverted:
        img_gray = 255 - img_gray
        img_bgr  = 255 - img_bgr
        print(f"  polarity    : INVERTED (median={median_v:.0f}) — flipped for checks")
    else:
        print(f"  polarity    : normal (median={median_v:.0f})")

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat = float(np.sum(hsv[:,:,1] > 50) / hsv[:,:,1].size)
    print(f"  sat_ratio   : {sat:.4f}  ({'OK' if sat <= 0.08 else 'FAIL >0.08'})")

    avg = img_gray.mean()
    print(f"  avg bright  : {avg:.1f}   ({'OK' if avg >= 100 else 'FAIL <100'})")

    light = np.sum(img_gray > 180) / img_gray.size
    print(f"  light_ratio : {light:.4f}  ({'OK' if light >= 0.85 else 'FAIL <0.85'})")

    dark_mask  = img_gray < 80
    dark_ratio = dark_mask.sum() / img_gray.size
    print(f"  dark_ratio  : {dark_ratio:.4f}  ({'OK' if 0.002 <= dark_ratio <= 0.3 else 'FAIL'})")

    row_cov = np.any(dark_mask, axis=1).sum() / h
    col_cov = np.any(dark_mask, axis=0).sum() / w
    print(f"  row_cov     : {row_cov:.4f}  ({'OK' if row_cov >= 0.15 else 'FAIL <0.15'})")
    print(f"  col_cov     : {col_cov:.4f}  ({'OK' if col_cov >= 0.80 else 'FAIL <0.80'})")

    # preprocessed checks
    proc = preprocess_for_inference(img_bgr)
    pg   = proc.astype("uint8")
    per, ppx = ecg_periodicity_score(pg)
    ax   = axis_angle_fraction(pg)
    print(f"  periodicity : {per:.4f}  ({'OK' if per >= 0.10 else 'FAIL <0.10'})  period_px={ppx}")
    print(f"  axis_frac   : {ax:.4f}  ({'OK' if ax <= 0.60 else 'FAIL >0.60'})")
    print()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = ROOT + "/data/ECG Dataset for Heart Condition Classification/ECG Dataset/ECG Dataset"

imgs = [
    BASE + "/History of MI/PMI_(133).png",
    BASE + "/History of MI/PMI_(130).png",
    BASE + "/Normal Person/Normal(1).png",
    BASE + "/Abnormal heartbeat/HB_(1).png",
    BASE + "/Abnormal heartbeat/HB_(26).png",  # dark-background ECG
]
for p in imgs:
    check_image(p)
