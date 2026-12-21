import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ood.ood_guards import ecg_periodicity_score, axis_angle_fraction
from src.preprocessing.preprocess_inference import preprocess_for_inference

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = ROOT + "/data/ECG Dataset for Heart Condition Classification/ECG Dataset/ECG Dataset"
imgs = [
    BASE + "/History of MI/PMI_(133).png",
    BASE + "/History of MI/PMI_(130).png",
    BASE + "/History of MI/PMI_(129).png",
    BASE + "/Normal Person/Normal(1).png",
    BASE + "/Abnormal heartbeat/HB_(1).png",
]

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    gk = load_model(ROOT + "/backend/models/ecg_detector.keras")
    print("ML Gatekeeper: loaded")
except Exception as e:
    gk = None
    print("ML Gatekeeper: NOT loaded -", e)

print()
for path in imgs:
    if not os.path.exists(path):
        print("MISSING:", path)
        continue
    img = cv2.imread(path)
    if img is None:
        print("UNREADABLE:", path)
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    print("===", os.path.basename(path), str(w)+"x"+str(h))

    # ML gatekeeper score
    if gk is not None:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rs  = cv2.resize(rgb, (224, 224))
        pr  = tf.keras.applications.mobilenet_v2.preprocess_input(rs.astype("float32")[np.newaxis])
        prob = float(gk.predict(pr, verbose=0)[0][0])
        old = "PASS" if prob >= 0.50 else "REJECT(old>=0.50)"
        new = "PASS" if prob >= 0.20 else "REJECT(new>=0.20)"
        print("  ML prob_ecg:", round(prob,4), "  old:", old, " new:", new)

    # Preprocessed heuristics
    proc = preprocess_for_inference(img)
    pg   = proc.astype("uint8")
    per, ppx = ecg_periodicity_score(pg)
    ax   = axis_angle_fraction(pg)
    print("  periodicity:", round(per,4), "period_px:", ppx,
          "  pass(0.10):", per >= 0.10)
    print("  axis_frac  :", round(ax,4),
          "  pass(0.60):", ax  <= 0.60)
    print()
