import json
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import joblib
import numpy as np
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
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
tr_idx, te_idx = split["train_idx"], split["test_idx"]
y_tr, y_te = labels[tr_idx], labels[te_idx]

X_tr_img = np.array([cv2.imread(str(ROOT / p), cv2.IMREAD_GRAYSCALE) for p in np.array(paths)[tr_idx]], dtype=np.float32)
X_te_img = np.array([cv2.imread(str(ROOT / p), cv2.IMREAD_GRAYSCALE) for p in np.array(paths)[te_idx]], dtype=np.float32)

base_res = ResNet50(weights="imagenet", include_top=False, input_shape=(340, 340, 3))
pool1 = Model(inputs=base_res.input, outputs=base_res.get_layer("pool1_pool").output)

def extract_pool1(imgs):
    feats = np.empty((len(imgs), 462400), dtype=np.float32)
    for s in range(0, len(imgs), 32):
        e = min(s + 32, len(imgs))
        pr = resnet_prep(np.repeat(imgs[s:e][..., None], 3, axis=-1))
        feats[s:e] = pool1.predict_on_batch(pr).reshape(e - s, -1)
    return feats

print("1. Extracting pool1_pool features (742 train + 186 test)...", flush=True)
F_tr = extract_pool1(X_tr_img)
F_te = extract_pool1(X_te_img)

# --- A. Gram-matrix exact 9-D Centered PCA vs saved TruncatedSVD ---
print("2. Computing exact 9-D centered PCA via 742x742 Gram eigendecomposition...", flush=True)
mu = F_tr.mean(axis=0, keepdims=True)
F_tr -= mu
G_tr = (F_tr @ F_tr.T).astype(np.float64)
eigvals, eigvecs = np.linalg.eigh(G_tr)
idx_top = np.argsort(eigvals)[::-1][:9]
S_top = np.sqrt(np.maximum(eigvals[idx_top], 1e-12))
U_top = eigvecs[:, idx_top]
Z_tr_pca = (G_tr @ U_top) / S_top
F_te -= mu
Z_te_pca = ((F_te @ F_tr.T).astype(np.float64) @ U_top) / S_top
F_tr += mu
F_te += mu
del G_tr
import gc; gc.collect()

sc_pca = MinMaxScaler()
X_tr_pca = sc_pca.fit_transform(Z_tr_pca)
X_te_pca = sc_pca.transform(Z_te_pca)

# Nested QSVC ([0,pi], full, r=1, C=5) + Deployed QSVC ([0,pi], circ, r=2, C=5) + 400-cfg RBF SVM on PCA
def eval_qsvc(Xtr, Xte, ent, reps):
    fm = ZZFeatureMap(9, reps=reps, entanglement=ent)
    sv_tr = np.array([Statevector(fm.assign_parameters(x * np.pi)).data for x in Xtr])
    sv_te = np.array([Statevector(fm.assign_parameters(x * np.pi)).data for x in Xte])
    K_tr = (np.abs(sv_tr @ sv_tr.conj().T) ** 2).real
    K_te = (np.abs(sv_te @ sv_tr.conj().T) ** 2).real
    clf = SVC(kernel="precomputed", C=5.0, random_state=42).fit(K_tr, y_tr)
    pr = clf.predict(K_te)
    return round(float(accuracy_score(y_te, pr) * 100), 2), round(float(f1_score(y_te, pr, average="macro")), 4), pr

acc_pca_nest, f1_pca_nest, pr_pca_nest = eval_qsvc(X_tr_pca, X_te_pca, "full", 1)
acc_pca_dep, f1_pca_dep, pr_pca_dep = eval_qsvc(X_tr_pca, X_te_pca, "circular", 2)

rbf_grid = {
    "C": [0.1, 0.5, 1, 5, 10, 20, 50, 100, 500, 1000],
    "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0,
              10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 350.0, 500.0],
    "class_weight": [None, "balanced"],
}
gs_pca_rbf = GridSearchCV(SVC(kernel="rbf", random_state=42), rbf_grid,
                          cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1).fit(X_tr_pca, y_tr)
acc_pca_rbf = round(float(accuracy_score(y_te, gs_pca_rbf.best_estimator_.predict(X_te_pca)) * 100), 2)

# --- B. 64-D Randomized SVD -> McNemar vs Nested QSVC ---
print("3. Computing 64-D SVD SVM/RF and exact McNemar vs Nested QSVC...", flush=True)
rng = np.random.RandomState(42)
Omega = rng.normal(size=(462400, 80)).astype(np.float32)
Q_ov, _ = np.linalg.qr(F_tr @ Omega, mode="reduced")
_, _, Vt_ov = np.linalg.svd(Q_ov.T @ F_tr, full_matrices=False)
Vt_64 = Vt_ov[:64].astype(np.float32)
sc64 = MinMaxScaler()
X_tr_64 = sc64.fit_transform(F_tr @ Vt_64.T)
X_te_64 = sc64.transform(F_te @ Vt_64.T)
del F_tr, F_te, Omega, Q_ov, Vt_ov, Vt_64
gc.collect()
ext_grid = {
    "C": [0.1, 1, 5, 10, 50, 100, 500, 1000, 5000],
    "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0],
}
gs_64 = GridSearchCV(SVC(kernel="rbf", class_weight="balanced", random_state=42), ext_grid,
                     cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1).fit(X_tr_64, y_tr)
pr_64_svm = CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=42, **gs_64.best_params_), cv=3, method="isotonic").fit(X_tr_64, y_tr).predict(X_te_64)
pr_64_rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1).fit(X_tr_64, y_tr).predict(X_te_64)

sv_tr_nest = np.load(ROOT / "data/sv_cache/sv_minmax_0pi_reps1_full_train.npz", allow_pickle=True)["sv"]
sv_te_nest = np.load(ROOT / "data/sv_cache/sv_minmax_0pi_reps1_full_test.npz", allow_pickle=True)["sv"]
pr_qn = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(
    (np.abs(sv_tr_nest @ sv_tr_nest.conj().T) ** 2).real, y_tr
).predict((np.abs(sv_te_nest @ sv_tr_nest.conj().T) ** 2).real)

def mc(a, b):
    ca, cb = (a == y_te), (b == y_te)
    bc, cc = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    chi2 = (abs(bc - cc) - 1.0) ** 2 / max(bc + cc, 1)
    pe = float(stats.binomtest(min(bc, cc), bc + cc, 0.5).pvalue) if bc + cc > 0 else 1.0
    return {"b": bc, "c": cc, "chi2": round(chi2, 4), "p_exact": pe,
            "diff_pp": round(float((accuracy_score(y_te, b) - accuracy_score(y_te, a)) * 100), 2)}

# --- C. Border-masked QSVC & SVM test (mask outer 30 px of raw image to white background 255) ---
print("4. Testing outer-30px border masking on QSVC & 400-cfg RBF SVM...", flush=True)
raw_te_paths = [ROOT / "data/raw" / Path(p).parent.name / Path(p).name for p in np.array(paths)[te_idx]]
masked_imgs = []
for rp in raw_te_paths:
    bgr = cv2.imread(str(rp))
    m = bgr.copy()
    m[:30, :, :] = 255; m[-30:, :, :] = 255; m[:, :30, :] = 255; m[:, -30:, :] = 255
    masked_imgs.append(preprocess_for_inference(m))
F_te_mask = extract_pool1(np.array(masked_imgs, dtype=np.float32))
svd_dep = joblib.load(ROOT / "backend/models/svd_reducer.pkl")
sc_dep = joblib.load(ROOT / "backend/models/minmax_scaler.pkl")
X9_mask = sc_dep.transform(svd_dep.transform(F_te_mask))
d9 = np.load(ROOT / "data/features_9d.npz")
fm_nest = ZZFeatureMap(9, reps=1, entanglement="full")
sv_mask_n = np.array([Statevector(fm_nest.assign_parameters(x * np.pi)).data for x in X9_mask])
pr_mask_qn = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(
    (np.abs(sv_tr_nest @ sv_tr_nest.conj().T) ** 2).real, y_tr
).predict((np.abs(sv_mask_n @ sv_tr_nest.conj().T) ** 2).real)
pr_mask_rbf = SVC(kernel="rbf", C=10, gamma=75.0, random_state=42).fit(d9["train_features"], d9["y_train"]).predict(X9_mask)

out = {
    "gram_pca_9d": {
        "qsvc_nested_cfg": {"acc": acc_pca_nest, "f1": f1_pca_nest},
        "qsvc_deployed_cfg": {"acc": acc_pca_dep, "f1": f1_pca_dep},
        "rbf_400_uncal": {"acc": acc_pca_rbf, "params": gs_pca_rbf.best_params_},
    },
    "hi64_mcnemar_vs_nested": {
        "svm_64_acc": round(float(accuracy_score(y_te, pr_64_svm) * 100), 2),
        "svm_64_mc": mc(pr_qn, pr_64_svm),
        "rf_64_acc": round(float(accuracy_score(y_te, pr_64_rf) * 100), 2),
        "rf_64_mc": mc(pr_qn, pr_64_rf),
    },
    "border_masked_30px": {
        "qsvc_nested_acc": round(float(accuracy_score(y_te, pr_mask_qn) * 100), 2),
        "rbf400_uncal_acc": round(float(accuracy_score(y_te, pr_mask_rbf) * 100), 2),
        "agree_qsvc_pct": round(float(np.mean(pr_mask_qn == pr_qn) * 100), 2),
    },
}
(ROOT / "results/conference_crc/deep_audit.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
