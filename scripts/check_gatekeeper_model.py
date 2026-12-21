import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tensorflow as tf
from tensorflow.keras.models import load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
gk = load_model(ROOT + "/backend/models/ecg_detector.keras")
print("Output layer activation:", gk.layers[-1].get_config().get("activation","?"))
print("Input shape:", gk.input_shape)

# Test with white, black, and noise images
white = np.ones((1,224,224,3), dtype="float32") * 200
black = np.zeros((1,224,224,3), dtype="float32")
noise = np.random.randint(0,255,(1,224,224,3)).astype("float32")
for name, arr in [("white", white), ("black", black), ("noise", noise)]:
    prep = tf.keras.applications.mobilenet_v2.preprocess_input(arr.copy())
    p = float(gk.predict(prep, verbose=0)[0][0])
    print(f"  {name:8s} prob_ecg={p:.4f}")

# Test with a few actual ECG images
import cv2
BASE = ROOT + "/data/ECG Dataset for Heart Condition Classification/ECG Dataset/ECG Dataset"
test_imgs = [
    ("PMI_(133)  [HMI]",  BASE + "/History of MI/PMI_(133).png"),
    ("Normal(1)  [NRM]",  BASE + "/Normal Person/Normal(1).png"),
    ("HB_(1)     [ABN]",  BASE + "/Abnormal heartbeat/HB_(1).png"),
]
print()
for label, path in test_imgs:
    img = cv2.imread(path)
    if img is None:
        print(label, "MISSING")
        continue
    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rs   = cv2.resize(rgb, (224, 224)).astype("float32")
    prep = tf.keras.applications.mobilenet_v2.preprocess_input(rs[np.newaxis])
    p    = float(gk.predict(prep, verbose=0)[0][0])
    verdict = "ECG" if p >= 0.5 else "NOT-ECG"
    print(f"  {label}  prob_ecg={p:.4f}  -> {verdict}")
