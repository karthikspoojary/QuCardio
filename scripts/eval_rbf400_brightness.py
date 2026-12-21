import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_prep
from tensorflow.keras.models import Model

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.preprocessing.preprocess_inference import preprocess_for_inference

split = np.load(ROOT / "data/exact_split_indices.npz", allow_pickle=True)
paths = [str(p) for p in split["paths"]]
labels = split["labels"]
te_idx = split["test_idx"]
y_te = labels[te_idx]

svd_dep = joblib.load(ROOT / "backend/models/svd_reducer.pkl")
sc_dep = joblib.load(ROOT / "backend/models/minmax_scaler.pkl")
d9 = np.load(ROOT / "data/features_9d.npz")
X9_tr, y9_tr = d9["train_features"], d9["y_train"]

base_res = ResNet50(weights="imagenet", include_top=False, input_shape=(340, 340, 3))
pool1 = Model(inputs=base_res.input, outputs=base_res.get_layer("pool1_pool").output)

raw_te_paths = [ROOT / "data/raw" / Path(p).parent.name / Path(p).name for p in np.array(paths)[te_idx]]
clean_pre, bmult_pre, badd_pre = [], [], []
for rp in raw_te_paths:
    bgr = cv2.imread(str(rp))
    clean_pre.append(preprocess_for_inference(bgr))
    bmult_pre.append(preprocess_for_inference(np.clip(bgr.astype(np.float32) * 1.30, 0, 255).astype(np.uint8)))
    badd_pre.append(preprocess_for_inference(cv2.convertScaleAbs(bgr, alpha=1.0, beta=int(0.30 * 255))))

def extract_9d(imgs):
    arr = np.asarray(imgs, dtype=np.float32)[..., None]
    feats = pool1.predict(resnet_prep(np.repeat(arr, 3, axis=-1)), batch_size=32, verbose=0).reshape(len(arr), -1)
    return sc_dep.transform(svd_dep.transform(feats))

X9_clean = extract_9d(clean_pre)
X9_bmult = extract_9d(bmult_pre)
X9_badd = extract_9d(badd_pre)

rbf400_uncal = SVC(kernel="rbf", C=10, gamma=75.0, class_weight=None, random_state=42).fit(X9_tr, y9_tr)
rbf400_cal = CalibratedClassifierCV(
    SVC(kernel="rbf", C=10, gamma=75.0, class_weight=None, random_state=42),
    cv=3, method="isotonic",
).fit(X9_tr, y9_tr)
rbf135_cal = CalibratedClassifierCV(
    SVC(kernel="rbf", C=5, gamma=100.0, class_weight="balanced", random_state=42),
    cv=3, method="isotonic",
).fit(X9_tr, y9_tr)

out = {}
for cond, Xc in [("clean", X9_clean), ("bright_mult_1.30", X9_bmult), ("bright_add_76", X9_badd)]:
    out[cond] = {}
    for name, clf in [("rbf400_cal", rbf400_cal), ("rbf400_uncal", rbf400_uncal), ("rbf135_cal", rbf135_cal)]:
        pr = clf.predict(Xc)
        cnt = Counter(int(x) for x in pr)
        out[cond][name] = {
            "acc": round(float(accuracy_score(y_te, pr) * 100), 2),
            "macro_f1": round(float(f1_score(y_te, pr, average="macro")), 4),
            "arrhythmia_pred_cnt": cnt.get(1, 0),
        }

out_path = ROOT / "results/conference_crc/rbf400_brightness.json"
out_path.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
