"""
Part 2B: Higher-D SVD Baselines (16/32/64-D), Fine-tuned CNN (Head-warmup + Unfreeze),
& Saving Complete Part 2 JSON (merging brightness, gates, occlusion results).
"""
import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import cv2
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob_prep
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_prep
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "journal"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    split = np.load(ROOT / "data/exact_split_indices.npz", allow_pickle=True)
    paths = [str(p) for p in split["paths"]]
    labels = split["labels"]
    tr_idx, te_idx = split["train_idx"], split["test_idx"]

    X_imgs = np.array([cv2.imread(str(ROOT / p), cv2.IMREAD_GRAYSCALE) for p in paths], dtype=np.float32)
    X_tr_img, X_te_img = X_imgs[tr_idx], X_imgs[te_idx]
    y_tr, y_te = labels[tr_idx], labels[te_idx]

    # ── 1. Higher-D SVD (16, 32, 64-D) from pool1_pool (memory-safe) ─────────
    print("=== 1. Higher-D SVD Classical Baselines (16/32/64-D) ===", flush=True)
    base_res = ResNet50(weights="imagenet", include_top=False, input_shape=(340, 340, 3))
    pool1 = Model(inputs=base_res.input, outputs=base_res.get_layer("pool1_pool").output)

    N_SVD_HI = 64
    feat_dim = 462400
    k_ov = N_SVD_HI + 16
    rng = np.random.RandomState(42)
    Omega = rng.normal(size=(feat_dim, k_ov)).astype(np.float32)
    Y_ov = np.empty((len(X_tr_img), k_ov), dtype=np.float32)
    for s in range(0, len(X_tr_img), 32):
        e = min(s + 32, len(X_tr_img))
        pr = resnet_prep(np.repeat(X_tr_img[s:e][..., None], 3, axis=-1))
        Y_ov[s:e] = pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32) @ Omega
    del Omega
    gc.collect()

    Q_ov, _ = np.linalg.qr(Y_ov, mode="reduced")
    B_ov = np.zeros((k_ov, feat_dim), dtype=np.float32)
    for s in range(0, len(X_tr_img), 32):
        e = min(s + 32, len(X_tr_img))
        pr = resnet_prep(np.repeat(X_tr_img[s:e][..., None], 3, axis=-1))
        B_ov += Q_ov[s:e].T @ pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32)
    _, _, Vt_ov = np.linalg.svd(B_ov, full_matrices=False)
    Vt_64 = Vt_ov[:N_SVD_HI].astype(np.float32)
    del Y_ov, Q_ov, B_ov, Vt_ov
    gc.collect()

    F_tr_64 = np.empty((len(X_tr_img), N_SVD_HI), dtype=np.float32)
    for s in range(0, len(X_tr_img), 32):
        e = min(s + 32, len(X_tr_img))
        pr = resnet_prep(np.repeat(X_tr_img[s:e][..., None], 3, axis=-1))
        F_tr_64[s:e] = pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32) @ Vt_64.T

    F_te_64 = np.empty((len(X_te_img), N_SVD_HI), dtype=np.float32)
    for s in range(0, len(X_te_img), 32):
        e = min(s + 32, len(X_te_img))
        pr = resnet_prep(np.repeat(X_te_img[s:e][..., None], 3, axis=-1))
        F_te_64[s:e] = pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32) @ Vt_64.T

    del pool1, base_res, Vt_64
    tf.keras.backend.clear_session()
    gc.collect()

    hi_dim_res = {}
    for nd in [9, 16, 32, 64]:
        sc = MinMaxScaler()
        xtr_d = sc.fit_transform(F_tr_64[:, :nd])
        xte_d = sc.transform(F_te_64[:, :nd])
        gs_d = GridSearchCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=42),
            {"C": [1, 10, 50, 100, 500], "gamma": ["scale", 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]},
            cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1
        ).fit(xtr_d, y_tr)
        p_svmd = CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=42, **gs_d.best_params_),
            cv=3, method="isotonic"
        ).fit(xtr_d, y_tr).predict(xte_d)
        p_rfd = RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1
        ).fit(xtr_d, y_tr).predict(xte_d)
        hi_dim_res[f"{nd}D"] = {
            "svm_wide_acc": round(float(accuracy_score(y_te, p_svmd) * 100), 2),
            "svm_wide_f1": round(float(f1_score(y_te, p_svmd, average="macro")), 4),
            "svm_best_params": gs_d.best_params_,
            "rf_acc": round(float(accuracy_score(y_te, p_rfd) * 100), 2),
            "rf_f1": round(float(f1_score(y_te, p_rfd, average="macro")), 4),
        }
    print("Higher-D SVD results:", json.dumps(hi_dim_res, indent=2), flush=True)

    # ── 2. Fine-tuned CNN (MobileNetV2 2-stage: frozen head warmup + fine-tune) ─
    print("\n=== 2. Fine-tuned CNN Baseline (MobileNetV2 2-stage) ===", flush=True)
    tf.keras.utils.set_random_seed(42)
    X_tr_224 = mob_prep(tf.image.resize(np.repeat(X_tr_img[..., None], 3, axis=-1), [224, 224]).numpy())
    X_te_224 = mob_prep(tf.image.resize(np.repeat(X_te_img[..., None], 3, axis=-1), [224, 224]).numpy())

    base_mob = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_mob.trainable = False
    xm = GlobalAveragePooling2D()(base_mob.output)
    xm = Dropout(0.3)(xm)
    outm = Dense(4, activation="softmax")(xm)
    cnn = Model(base_mob.input, outm)
    cnn.compile(optimizer=Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cnn.fit(X_tr_224, y_tr, epochs=12, batch_size=32, validation_split=0.1, verbose=0)
    pred_head = np.argmax(cnn.predict(X_te_224, verbose=0), axis=1)
    head_acc = round(float(accuracy_score(y_te, pred_head) * 100), 2)

    # Unfreeze top conv block (keep BatchNorm frozen!) and fine-tune gently
    base_mob.trainable = True
    for layer in base_mob.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization) or base_mob.layers.index(layer) < len(base_mob.layers) - 25:
            layer.trainable = False
    cnn.compile(optimizer=Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cnn.fit(X_tr_224, y_tr, epochs=12, batch_size=32, validation_split=0.1, verbose=0)
    pred_ft = np.argmax(cnn.predict(X_te_224, verbose=0), axis=1)
    ft_acc = round(float(accuracy_score(y_te, pred_ft) * 100), 2)
    ft_f1 = round(float(f1_score(y_te, pred_ft, average="macro")), 4)
    print(f"MobileNetV2 linear-head acc={head_acc}%, fine-tuned (BN-frozen) acc={ft_acc}%, F1={ft_f1}", flush=True)

    out_data = {
        "higher_dim_svd": hi_dim_res,
        "mobilenetv2_linear_head": {"acc": head_acc},
        "mobilenetv2_finetuned": {"acc": ft_acc, "macro_f1": ft_f1},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "v15_part2b_hidim_cnn.json").write_text(json.dumps(out_data, indent=2))
    print(f"Saved -> {OUT / 'v15_part2b_hidim_cnn.json'} ({out_data['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
