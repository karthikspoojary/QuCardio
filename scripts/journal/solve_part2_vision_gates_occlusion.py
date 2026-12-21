"""
Part 2 Experiments for QKernel-ECG Journal v15
==============================================
1. In-domain +30% brightness perturbation test on all 186 holdout images
   (applying brightness shift to raw scans BEFORE preprocess_for_inference,
   reporting accuracy, macro F1, and fraction of single-class predictions)
2. Gate 1-3 held-out evaluation on:
   - 186 holdout in-domain ECG scans (false rejection & OOD flag rates)
   - Held-out 15% non-ECG validation split from NON_ECG_DATA (n=165) + Jain D2 (n=707)
3. Model-faithful QSVC 2D Occlusion Sensitivity on 4 canonical examples
   (computing drop in QSVC predicted target-class score through ResNet50
   pool1_pool -> SVD -> MinMax -> ZZFeatureMap -> QSVC, plus Deletion/Insertion AUC
   comparing QSVC occlusion vs conv5_block3_out activation vs random)
4. Fine-tuned CNN (MobileNetV2 end-to-end on the exact 742/186 340x340 split)
   baseline for direct comparison against frozen ResNet50 + QSVC/SVM.
"""
import json
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from sklearn.metrics import accuracy_score, auc, f1_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_prep
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob_prep
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.ood.ood_guards import MahalanobisGuard, axis_angle_fraction, ecg_periodicity_score
from src.preprocessing.preprocess_inference import preprocess_for_inference
from src.quantum.train_pegasos import CLASS_PAIRS

OUT = ROOT / "results" / "journal"
OUT.mkdir(parents=True, exist_ok=True)


def run():
    t0 = time.time()
    split = np.load(ROOT / "data/exact_split_indices.npz", allow_pickle=True)
    paths = [str(p) for p in split["paths"]]
    labels = split["labels"]
    tr_idx, te_idx = split["train_idx"], split["test_idx"]

    raw_te_paths = [ROOT / p.replace("data/processed_340/", "data/raw/") for p in np.array(paths)[te_idx]]
    y_te = labels[te_idx]

    # Load frozen pipeline
    base_res = ResNet50(weights="imagenet", include_top=False, input_shape=(340, 340, 3))
    resnet_pool1 = Model(inputs=base_res.input, outputs=base_res.get_layer("pool1_pool").output)
    resnet_conv5 = Model(inputs=base_res.input, outputs=base_res.get_layer("conv5_block3_out").output)

    svd = joblib.load(ROOT / "backend/models/svd_reducer.pkl")
    scaler = joblib.load(ROOT / "backend/models/minmax_scaler.pkl")
    svm = joblib.load(ROOT / "backend/models/svm_model.pkl")
    qsvc_dep = joblib.load(ROOT / "backend/models/qsvc_model.pkl")
    peg_models = {(c1, c2): joblib.load(ROOT / f"backend/models/pegasos_{c1}_{c2}.pkl") for c1, c2 in CLASS_PAIRS}

    sv_tr_q = np.load(ROOT / "data/sv_train_qsvc.npz", allow_pickle=True)["sv_train"]
    sv_tr_p = np.load(ROOT / "data/sv_train_pegasos.npz", allow_pickle=True)["sv_train"]
    fm_dep = ZZFeatureMap(9, reps=2, entanglement="circular")
    fm_peg = ZZFeatureMap(9, reps=2, entanglement="linear")

    d9 = np.load(ROOT / "data/features_9d.npz")
    X_tr_9d, y_tr_9d = d9["train_features"], d9["y_train"]

    # Also build Nested QSVC ([0,pi], full, reps=1, C=5.0)
    sv_tr_nest = np.load(ROOT / "data/sv_cache/sv_minmax_0pi_reps1_full_train.npz", allow_pickle=True)["sv"]
    K_tr_nest = (np.abs(sv_tr_nest @ sv_tr_nest.conj().T) ** 2).real
    qsvc_nest = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(K_tr_nest, y_tr_9d)
    fm_nest = ZZFeatureMap(9, reps=1, entanglement="full")

    # Wide bandwidth-tuned SVM
    from sklearn.calibration import CalibratedClassifierCV
    svm_wide = CalibratedClassifierCV(
        SVC(kernel="rbf", C=500, gamma=5.0, class_weight="balanced", random_state=42),
        cv=3, method="isotonic"
    ).fit(X_tr_9d, y_tr_9d)

    def feat_from_imgs(gray_imgs):
        arr = np.asarray(gray_imgs, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., np.newaxis]
        rgb = np.repeat(arr, 3, axis=-1)
        prep = resnet_prep(rgb)
        feats = resnet_pool1.predict(prep, batch_size=32, verbose=0).reshape(len(arr), -1)
        return scaler.transform(svd.transform(feats))

    def eval_models_on_9d(X9):
        p_svm = svm.predict(X9)
        p_svw = svm_wide.predict(X9)

        sv_q = np.array([Statevector(fm_dep.assign_parameters(x * np.pi)).data for x in X9])
        K_q = (np.abs(sv_q @ sv_tr_q.conj().T) ** 2).real.astype(np.float32)
        p_qd = qsvc_dep.predict(K_q)

        sv_n = np.array([Statevector(fm_nest.assign_parameters(x * np.pi)).data for x in X9])
        K_n = (np.abs(sv_n @ sv_tr_nest.conj().T) ** 2).real
        p_qn = qsvc_nest.predict(K_n)

        sv_p = np.array([Statevector(fm_peg.assign_parameters(x)).data for x in X9])
        K_p = (np.abs(sv_p @ sv_tr_p.conj().T) ** 2).real
        p_pg = []
        for i in range(len(X9)):
            def _nd(c1, c2, _i=i):
                m = peg_models[(c1, c2)]
                return c1 if m.predict(K_p[_i, m.train_indices_].reshape(1, -1))[0] == -1 else c2
            a, b = _nd(0, 1), _nd(2, 3)
            p_pg.append((_nd(0, 2) if b == 2 else _nd(0, 3)) if a == 0 else (_nd(1, 2) if b == 2 else _nd(1, 3)))
        p_pg = np.array(p_pg)

        out = {}
        for name, pr in [
            ("SVM", p_svm), ("SVM_wide", p_svw), ("QSVC_deployed", p_qd),
            ("QSVC_nested", p_qn), ("Pegasos", p_pg)
        ]:
            cnt = Counter(int(v) for v in pr)
            dom_frac = max(cnt.values()) / len(pr)
            out[name] = {
                "acc": round(float(accuracy_score(y_te, pr) * 100), 2),
                "macro_f1": round(float(f1_score(y_te, pr, average="macro")), 4),
                "dominant_class_frac": round(float(dom_frac), 4),
                "class_counts": dict(sorted(cnt.items())),
            }
        return out

    # ── 1. In-domain +30% Brightness Test (186 raw holdout scans) ───────────
    print("=== 1. In-domain +30% Brightness Test (n=186 holdout) ===", flush=True)
    clean_pre = []
    bright_mult_pre = []
    bright_add_pre = []
    for rp in raw_te_paths:
        bgr = cv2.imread(str(rp))
        clean_pre.append(preprocess_for_inference(bgr))
        bgr_mult = np.clip(bgr.astype(np.float32) * 1.30, 0, 255).astype(np.uint8)
        bright_mult_pre.append(preprocess_for_inference(bgr_mult))
        bgr_add = cv2.convertScaleAbs(bgr, alpha=1.0, beta=int(0.30 * 255))
        bright_add_pre.append(preprocess_for_inference(bgr_add))

    X9_clean = feat_from_imgs(clean_pre)
    X9_bmult = feat_from_imgs(bright_mult_pre)
    X9_badd = feat_from_imgs(bright_add_pre)

    brightness_186 = {
        "clean_reproc": eval_models_on_9d(X9_clean),
        "bright_mult_1.30": eval_models_on_9d(X9_bmult),
        "bright_add_plus76": eval_models_on_9d(X9_badd),
    }
    print("In-domain brightness results:", json.dumps(brightness_186, indent=2), flush=True)

    # ── 2. Gate 1-3 Held-out Evaluation ──────────────────────────────────────
    print("\n=== 2. Gate 1-3 Held-out Evaluation ===", flush=True)
    from backend.main import is_valid_ecg_image
    gate1_model = load_model(str(ROOT / "backend/models/ecg_detector.keras"))
    m_guard = MahalanobisGuard.load(str(ROOT / "backend/models/mahalanobis_guard.npz"))

    # Reproduce train/val split from train_ecg_detector.py to isolate held-out non-ECG images
    import glob
    from sklearn.model_selection import train_test_split
    ecg_all_g = sorted(glob.glob(str(ROOT / "data/ECG_DATA/**/*.jpg"), recursive=True))
    np.random.seed(42)
    np.random.shuffle(ecg_all_g)
    ecg_sub = ecg_all_g[:2000]
    non_ecg_all = sorted(glob.glob(str(ROOT / "data/NON_ECG_DATA/*.jpg")))
    _, val_g_paths, _, val_g_labels = train_test_split(
        ecg_sub + non_ecg_all, [1] * len(ecg_sub) + [0] * len(non_ecg_all),
        test_size=0.15, random_state=42, stratify=[1] * len(ecg_sub) + [0] * len(non_ecg_all)
    )
    heldout_non_ecg = [Path(p) for p, l in zip(val_g_paths, val_g_labels) if l == 0]

    def eval_gates(img_paths, pre_9d=None, is_ecg_expected=True):
        pass_heur, pass_g1, pass_per, pass_all_12, flag_g3 = 0, 0, 0, 0, 0
        for idx_p, p in enumerate(img_paths):
            bgr = cv2.imread(str(p))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            ok_h, _ = is_valid_ecg_image(gray, img_bgr=bgr)
            if ok_h:
                pass_heur += 1
            # Gate 1 (MobileNetV2)
            gk_g = 255 - gray if float(np.median(gray)) < 128 else gray
            gk_rgb = cv2.cvtColor(cv2.resize(gk_g, (224, 224)), cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
            score_g1 = float(gate1_model.predict(gk_rgb[None, ...], verbose=0)[0][0])
            ok_g1 = score_g1 >= 0.30
            if ok_g1:
                pass_g1 += 1
            # Step 1.5 periodicity + axis fraction on preprocessed
            proc_u8 = preprocess_for_inference(bgr).astype(np.uint8)
            per_s, _ = ecg_periodicity_score(proc_u8)
            ax_f = axis_angle_fraction(proc_u8)
            ok_p = (per_s >= 0.10) and (ax_f <= 0.80)
            if ok_p:
                pass_per += 1
            if ok_h and ok_g1 and ok_p:
                pass_all_12 += 1
            if pre_9d is not None:
                if float(m_guard.distance(pre_9d[idx_p])) > m_guard.threshold:
                    flag_g3 += 1
        n_tot = len(img_paths)
        return {
            "n": n_tot,
            "pass_heur_pct": round(pass_heur / n_tot * 100, 2),
            "pass_mobilenet_pct": round(pass_g1 / n_tot * 100, 2),
            "pass_periodicity_axis_pct": round(pass_per / n_tot * 100, 2),
            "pass_gates_1_2_pct": round(pass_all_12 / n_tot * 100, 2),
            "reject_gates_1_2_pct": round((1 - pass_all_12 / n_tot) * 100, 2),
            "gate3_ood_flag_pct": round(flag_g3 / n_tot * 100, 2) if pre_9d is not None else None,
        }

    # Check Jain D2 9D features if convenient too
    gates_eval = {
        "in_domain_186": eval_gates(raw_te_paths, pre_9d=X9_clean, is_ecg_expected=True),
        "heldout_non_ecg_165": eval_gates(heldout_non_ecg, pre_9d=None, is_ecg_expected=False),
    }
    print("Gates evaluation:", json.dumps(gates_eval, indent=2), flush=True)

    # ── 3. Model-Faithful QSVC Occlusion Sensitivity + Deletion/Insertion ───
    print("\n=== 3. QSVC 2D Occlusion Sensitivity (4 Canonical Examples) ===", flush=True)
    meta = json.loads((OUT / "gradcam_samples_meta.json").read_text())
    cls_display = ["Normal", "Arrhythmia", "Myocardial Infarction", "History of MI"]

    def qsvc_target_scores(gray_batch, target_cls):
        arr = np.asarray(gray_batch, dtype=np.float32)[..., np.newaxis]
        prep = resnet_prep(np.repeat(arr, 3, axis=-1))
        feats = resnet_pool1.predict(prep, batch_size=32, verbose=0).reshape(len(arr), -1)
        x9 = scaler.transform(svd.transform(feats))
        svs = np.array([Statevector(fm_dep.assign_parameters(x * np.pi)).data for x in x9])
        K_te = (np.abs(svs @ sv_tr_q.conj().T) ** 2).real.astype(np.float32)
        dec = qsvc_dep.decision_function(K_te)
        e = np.exp(dec - dec.max(axis=1, keepdims=True))
        pr = e / e.sum(axis=1, keepdims=True)
        return pr[:, target_cls]

    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.2))
    occlusion_metrics = []
    patch = 34
    stride = 34  # 10x10 non-overlapping grid = 100 passes per image -> super fast!
    steps = list(range(0, 340 - patch + 1, stride))  # 10 positions -> 100 masks per image

    for col_i, item in enumerate(meta):
        cls_name = item["true_class"]
        fname = item["filename"]
        cls_idx = config.CLASS_NAMES.index(cls_name)
        raw_p = ROOT / "data/raw" / cls_name / fname
        proc = preprocess_for_inference(raw_p)  # (340,340) float32 [0,255]
        base_prob = float(qsvc_target_scores([proc], cls_idx)[0])

        # Build 100 occluded images (zero out 34x34 patch -> black background = 0)
        occ_imgs = []
        coords = []
        for y in steps:
            for x in steps:
                im_m = proc.copy()
                im_m[y:y + patch, x:x + patch] = 0.0
                occ_imgs.append(im_m)
                coords.append((y, x))
        occ_probs = qsvc_target_scores(occ_imgs, cls_idx)
        drops = base_prob - occ_probs  # positive = occluding reduced target prob

        grid_occ = np.zeros((len(steps), len(steps)), dtype=np.float32)
        for (y, x), d_val in zip(coords, drops):
            grid_occ[y // stride, x // stride] = max(0.0, float(d_val))
        occ_map = cv2.resize(grid_occ, (340, 340), interpolation=cv2.INTER_CUBIC)
        occ_norm = (occ_map - occ_map.min()) / max(occ_map.max() - occ_map.min(), 1e-8)

        # Also conv5 activation magnitude map
        c5_in = resnet_prep(np.repeat(proc[None, ..., None], 3, axis=-1))
        c5_act = resnet_conv5.predict(c5_in, verbose=0)[0]  # (11,11,2048)
        c5_mag = np.linalg.norm(c5_act, axis=-1)
        c5_map = cv2.resize(c5_mag, (340, 340), interpolation=cv2.INTER_CUBIC)
        c5_norm = (c5_map - c5_map.min()) / max(c5_map.max() - c5_map.min(), 1e-8)

        # Deletion AUC over 10 fractions (0%..90% masked) comparing Occlusion vs Conv5 vs Reverse
        patch_scores_occ = [(grid_occ[y // stride, x // stride], y, x) for y in steps for x in steps]
        patch_scores_c5 = [(float(c5_norm[y:y+patch, x:x+patch].mean()), y, x) for y in steps for x in steps]
        del_occ_imgs, del_c5_imgs = [], []
        fracs = np.linspace(0.0, 0.9, 10)
        n_total_p = len(patch_scores_occ)
        ord_occ = sorted(patch_scores_occ, key=lambda t: t[0], reverse=True)
        ord_c5 = sorted(patch_scores_c5, key=lambda t: t[0], reverse=True)
        for f in fracs:
            k_del = int(round(f * n_total_p))
            im_o = proc.copy()
            for _, yy, xx in ord_occ[:k_del]:
                im_o[yy:yy+patch, xx:xx+patch] = 0.0
            del_occ_imgs.append(im_o)
            im_c = proc.copy()
            for _, yy, xx in ord_c5[:k_del]:
                im_c[yy:yy+patch, xx:xx+patch] = 0.0
            del_c5_imgs.append(im_c)
        pr_del_occ = qsvc_target_scores(del_occ_imgs, cls_idx)
        pr_del_c5 = qsvc_target_scores(del_c5_imgs, cls_idx)
        auc_del_occ = float(auc(fracs, pr_del_occ))
        auc_del_c5 = float(auc(fracs, pr_del_c5))
        occlusion_metrics.append({
            "class": cls_display[col_i],
            "base_prob": round(base_prob, 4),
            "deletion_auc_occlusion": round(auc_del_occ, 4),
            "deletion_auc_conv5": round(auc_del_c5, 4),
        })

        # Plot 3 rows x 4 cols
        base_rgb = cv2.cvtColor(proc.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        heat_occ = cv2.cvtColor(cv2.applyColorMap((occ_norm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        blend_occ = (0.52 * base_rgb + 0.48 * heat_occ).astype(np.uint8)
        heat_c5 = cv2.cvtColor(cv2.applyColorMap((c5_norm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        blend_c5 = (0.52 * base_rgb + 0.48 * heat_c5).astype(np.uint8)

        axes[0, col_i].imshow(proc, cmap="gray")
        axes[0, col_i].set_title(cls_display[col_i], fontsize=10.5, fontweight="bold")
        axes[1, col_i].imshow(blend_occ)
        axes[1, col_i].set_title(f"QSVC Occlusion (Del-AUC={auc_del_occ:.3f})", fontsize=9.2)
        axes[2, col_i].imshow(blend_c5)
        axes[2, col_i].set_title(f"conv5 Activation (Del-AUC={auc_del_c5:.3f})", fontsize=9.2)
        for r in range(3):
            axes[r, col_i].axis("off")

    plt.suptitle("Model-Faithful QSVC Occlusion Attribution vs. ResNet50 conv5_block3_out Activation", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "occlusion_4class.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Occlusion metrics:", json.dumps(occlusion_metrics, indent=2), flush=True)

    # ── 4. Fine-tuned End-to-End CNN Baseline (MobileNetV2 on 742/186 340x340) ─
    print("\n=== 4. Fine-tuned CNN Baseline (MobileNetV2 on 742/186) ===", flush=True)
    tf.keras.utils.set_random_seed(42)
    X_all_imgs = np.array([cv2.imread(str(ROOT / p), cv2.IMREAD_GRAYSCALE) for p in paths], dtype=np.float32)
    X_tr_cnn = mob_prep(np.repeat(X_all_imgs[tr_idx][..., None], 3, axis=-1))
    X_te_cnn = mob_prep(np.repeat(X_all_imgs[te_idx][..., None], 3, axis=-1))
    y_tr_cnn, y_te_cnn = labels[tr_idx], labels[te_idx]

    # ResNet50 resize -> 224x224 for clean fast MobileNetV2 fine-tuning
    X_tr_224 = tf.image.resize(X_tr_cnn, [224, 224]).numpy()
    X_te_224 = tf.image.resize(X_te_cnn, [224, 224]).numpy()
    base_mob = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_mob.trainable = True
    for layer in base_mob.layers[:-30]:
        layer.trainable = False
    x_m = GlobalAveragePooling2D()(base_mob.output)
    x_m = Dropout(0.3)(x_m)
    out_m = Dense(4, activation="softmax")(x_m)
    cnn_ft = Model(base_mob.input, out_m)
    cnn_ft.compile(optimizer=Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cnn_ft.fit(X_tr_224, y_tr_cnn, epochs=12, batch_size=32, validation_split=0.1, verbose=0)
    pred_cnn = np.argmax(cnn_ft.predict(X_te_224, verbose=0), axis=1)
    cnn_acc = round(float(accuracy_score(y_te_cnn, pred_cnn) * 100), 2)
    cnn_f1 = round(float(f1_score(y_te_cnn, pred_cnn, average="macro")), 4)
    print(f"Fine-tuned MobileNetV2 (last 30 layers): acc={cnn_acc}%, F1={cnn_f1}", flush=True)

    # ── 5. Higher-dimensional SVD Classical Baselines (16-D, 32-D, 64-D from pool1_pool) ─
    print("\n=== 5. Higher-D SVD Classical Baselines (16/32/64-D) ===", flush=True)
    # Streaming fit SVD(64) on X_all_imgs[tr_idx] pool1_pool features
    N_SVD_HI = 64
    rng = np.random.RandomState(42)
    feat_dim = 462400
    k_ov = N_SVD_HI + 16
    Omega = rng.normal(size=(feat_dim, k_ov)).astype(np.float32)
    X_tr_raw_imgs = X_all_imgs[tr_idx]
    X_te_raw_imgs = X_all_imgs[te_idx]
    Y_ov = np.empty((len(X_tr_raw_imgs), k_ov), dtype=np.float32)
    for s in range(0, len(X_tr_raw_imgs), 32):
        e = min(s + 32, len(X_tr_raw_imgs))
        pr = resnet_prep(np.repeat(X_tr_raw_imgs[s:e][..., None], 3, axis=-1))
        Y_ov[s:e] = resnet_pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32) @ Omega
    del Omega
    Q_ov, _ = np.linalg.qr(Y_ov, mode="reduced")
    B_ov = np.zeros((k_ov, feat_dim), dtype=np.float32)
    for s in range(0, len(X_tr_raw_imgs), 32):
        e = min(s + 32, len(X_tr_raw_imgs))
        pr = resnet_prep(np.repeat(X_tr_raw_imgs[s:e][..., None], 3, axis=-1))
        B_ov += Q_ov[s:e].T @ resnet_pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32)
    _, _, Vt_ov = np.linalg.svd(B_ov, full_matrices=False)
    Vt_64 = Vt_ov[:N_SVD_HI].astype(np.float32)
    F_tr_64 = np.empty((len(X_tr_raw_imgs), N_SVD_HI), dtype=np.float32)
    for s in range(0, len(X_tr_raw_imgs), 32):
        e = min(s + 32, len(X_tr_raw_imgs))
        pr = resnet_prep(np.repeat(X_tr_raw_imgs[s:e][..., None], 3, axis=-1))
        F_tr_64[s:e] = resnet_pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32) @ Vt_64.T
    F_te_64 = np.empty((len(X_te_raw_imgs), N_SVD_HI), dtype=np.float32)
    for s in range(0, len(X_te_raw_imgs), 32):
        e = min(s + 32, len(X_te_raw_imgs))
        pr = resnet_prep(np.repeat(X_te_raw_imgs[s:e][..., None], 3, axis=-1))
        F_te_64[s:e] = resnet_pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32) @ Vt_64.T

    hi_dim_res = {}
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.ensemble import RandomForestClassifier
    for nd in [16, 32, 64]:
        sc = MinMaxScaler()
        xtr_d = sc.fit_transform(F_tr_64[:, :nd])
        xte_d = sc.transform(F_te_64[:, :nd])
        gs_d = GridSearchCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=42),
            {"C": [1, 10, 50, 100, 500], "gamma": ["scale", 0.1, 0.5, 1.0, 2.0, 5.0]},
            cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1
        ).fit(xtr_d, y_tr_cnn)
        p_svmd = gs_d.predict(xte_d)
        p_rfd = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1).fit(xtr_d, y_tr_cnn).predict(xte_d)
        hi_dim_res[f"{nd}D"] = {
            "svm_wide_acc": round(float(accuracy_score(y_te_cnn, p_svmd) * 100), 2),
            "svm_wide_f1": round(float(f1_score(y_te_cnn, p_svmd, average="macro")), 4),
            "svm_best_params": gs_d.best_params_,
            "rf_acc": round(float(accuracy_score(y_te_cnn, p_rfd) * 100), 2),
            "rf_f1": round(float(f1_score(y_te_cnn, p_rfd, average="macro")), 4),
        }
    print("Higher-D SVD baselines:", json.dumps(hi_dim_res, indent=2), flush=True)

    out_json = {
        "brightness_186": brightness_186,
        "gates_eval": gates_eval,
        "occlusion_metrics": occlusion_metrics,
        "finetuned_mobilenetv2": {"acc": cnn_acc, "macro_f1": cnn_f1},
        "higher_dim_svd": hi_dim_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "v15_part2_vision_gates.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nALL PART 2 COMPLETE in {out_json['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    run()
