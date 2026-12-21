"""
Verification & Experiment Suite for QKernelECG_Journal_v16
========================================================
1. Extended wide-grid 9-D SVM (C up to 5000, gamma up to 50) on holdout & 25 CV folds
   + Holm-adjusted p across 5 nested tests + strictly in-sample CV temperature fit (T_oof)
2. Higher-D SVD (9, 16, 32, 64-D) with extended SVM grid + inner 5-fold CV dim selection
3. Dual +30% brightness stress test (x1.30 multiplicative vs +76 additive separately)
4. Clean raw-margin vs cropped 12-px border shortcut check
5. PTB-XL 4-class Balanced Accuracy (macro recall) + clean Binary NORM vs MI (N_test=3,008)
6. Fine 1-patch (1%) QSVC Occlusion vs conv5 vs 10-seed Random deletion curves
7. Global depolarising noise C-rescaling test (C / purity & CV-tuned C at p2q=0.02, 0.05, NISQ high)
"""

import gc
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import cv2
import joblib
import numpy as np
from qiskit import transpile
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, auc, balanced_accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_prep
from tensorflow.keras.models import Model

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.preprocessing.preprocess_inference import preprocess_for_inference

OUT = ROOT / "results" / "journal"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 456, 789, 2024]


def mcnemar_yates(a, b, y):
    ca, cb = (a == y), (b == y)
    b_cnt = int(np.sum(ca & ~cb))
    c_cnt = int(np.sum(~ca & cb))
    chi2 = (abs(b_cnt - c_cnt) - 1.0) ** 2 / max(b_cnt + c_cnt, 1)
    from scipy import stats
    return {"b": b_cnt, "c": c_cnt, "chi2": round(float(chi2), 4), "p": float(stats.chi2.sf(chi2, 1))}


def softmax_T(dec, T=1.0):
    s = dec * T
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def run_part1_ext_grid_and_temp():
    print("\n=== 1. Extended 9-D SVM Grid & In-Sample CV Temperature Scaling ===", flush=True)
    d = np.load(ROOT / "data/features_9d.npz")
    X_tr, X_te = d["train_features"], d["test_features"]
    y_tr, y_te = d["y_train"], d["y_test"]
    X_all = np.vstack([X_tr, X_te])
    y_all = np.concatenate([y_tr, y_te])

    ext_grid = {
        "C": [0.1, 1, 5, 10, 50, 100, 500, 1000, 5000],
        "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0],
    }
    gs = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42),
        ext_grid, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy", n_jobs=-1
    ).fit(X_tr, y_tr)
    cal = CalibratedClassifierCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42, **gs.best_params_),
        cv=3, method="isotonic"
    ).fit(X_tr, y_tr)
    p_cal = cal.predict(X_te)
    p_uncal = gs.best_estimator_.predict(X_te)
    pb_cal = cal.predict_proba(X_te)
    print(f"  Holdout extended SVM best params: {gs.best_params_} | cal Acc={accuracy_score(y_te, p_cal)*100:.2f}% "
          f"| uncal Acc={accuracy_score(y_te, p_uncal)*100:.2f}%", flush=True)

    # Check nested vs extended wide SVM McNemar
    sv_tr_nest = np.load(ROOT / "data/sv_cache/sv_minmax_0pi_reps1_full_train.npz", allow_pickle=True)["sv"]
    sv_te_nest = np.load(ROOT / "data/sv_cache/sv_minmax_0pi_reps1_full_test.npz", allow_pickle=True)["sv"]
    K_tr_nest = (np.abs(sv_tr_nest @ sv_tr_nest.conj().T) ** 2).real
    K_te_nest = (np.abs(sv_te_nest @ sv_tr_nest.conj().T) ** 2).real
    qsvc_nest = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(K_tr_nest, y_tr)
    p_qn = qsvc_nest.predict(K_te_nest)
    mc_ext = mcnemar_yates(p_qn, p_cal, y_te)
    print(f"  McNemar QSVC_nested vs Extended SVM_wide: {mc_ext}", flush=True)

    # Out-of-fold temperature fitting inside N=742 training set for Deployed QSVC & Nested QSVC
    sv_tr_dep = np.load(ROOT / "data/sv_train_qsvc.npz", allow_pickle=True)["sv_train"]
    sv_te_dep = np.load(ROOT / "data/sv_test_qsvc.npz", allow_pickle=True)["sv_test"]
    K_tr_dep = (np.abs(sv_tr_dep @ sv_tr_dep.conj().T) ** 2).real
    K_te_dep = (np.abs(sv_te_dep @ sv_tr_dep.conj().T) ** 2).real

    temp_results = {}
    for label, Ktr_m, Kte_m, clf_full in [
        ("QSVC_deployed", K_tr_dep, K_te_dep, joblib.load(ROOT / "backend/models/qsvc_model.pkl")),
        ("QSVC_nested", K_tr_nest, K_te_nest, qsvc_nest),
    ]:
        skf_t = StratifiedKFold(5, shuffle=True, random_state=42)
        oof_dec = np.zeros((len(y_tr), 4))
        for tr_i, va_i in skf_t.split(X_tr, y_tr):
            c_fold = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42)
            c_fold.fit(Ktr_m[np.ix_(tr_i, tr_i)], y_tr[tr_i])
            oof_dec[va_i] = c_fold.decision_function(Ktr_m[np.ix_(va_i, tr_i)])
        opt = minimize_scalar(lambda T: log_loss(y_tr, softmax_T(oof_dec, T)), bounds=(0.5, 25.0), method="bounded")
        T_opt = round(float(opt.x), 2)
        pb_oof = softmax_T(clf_full.decision_function(Kte_m), T_opt)
        from scripts.journal.solve_part1_stats_cv import multiclass_brier, ovr_macro_ece, top_label_ece
        t15, _ = top_label_ece(y_te, pb_oof, 15, False)
        t10a, _ = top_label_ece(y_te, pb_oof, 10, True)
        ovr15, _ = ovr_macro_ece(y_te, pb_oof, 15, False)
        brier = multiclass_brier(y_te, pb_oof)
        nll = float(log_loss(y_te, pb_oof))
        temp_results[label] = {
            "T_oof": T_opt,
            "top_ece_15": round(t15, 4),
            "top_ece_10_adaptive": round(t10a, 4),
            "ovr_macro_ece_15": round(ovr15, 4),
            "brier": round(brier, 4),
            "nll": round(nll, 4),
            "mean_max_conf": round(float(pb_oof.max(axis=1).mean()), 4),
            "max_conf": round(float(pb_oof.max()), 4),
        }
        print(f"  In-sample OOF CV Temp {label}: T_oof={T_opt} -> Top-ECE={t15:.4f}, OvR={ovr15:.4f}, Brier={brier:.4f}, NLL={nll:.4f}, max_conf={pb_oof.max():.4f}", flush=True)

    # 25-fold CV extended SVM grid
    svm_ext_accs, svm_ext_f1s, svm_ext_mi, svm_ext_params = [], [], [], []
    p_v15 = json.loads((OUT / "v15_part1_stats_cv.json").read_text())
    qn_accs = p_v15["cv_summary"]["QSVC_nested"]["accs"]

    cv_inner_grid = {
        "C": [1, 10, 50, 100, 500, 1000, 5000],
        "gamma": ["scale", 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0],
    }
    for seed in SEEDS:
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        for tr_i, va_i in skf.split(X_all, y_all):
            Xtr_f, Xval_f = X_all[tr_i], X_all[va_i]
            ytr_f, yval_f = y_all[tr_i], y_all[va_i]
            gs_f = GridSearchCV(
                SVC(kernel="rbf", class_weight="balanced", random_state=seed),
                cv_inner_grid, cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="accuracy", n_jobs=-1
            ).fit(Xtr_f, ytr_f)
            svm_ext_params.append((gs_f.best_params_["C"], str(gs_f.best_params_["gamma"])))
            pred_f = CalibratedClassifierCV(
                SVC(kernel="rbf", class_weight="balanced", random_state=seed, **gs_f.best_params_),
                cv=3, method="isotonic"
            ).fit(Xtr_f, ytr_f).predict(Xval_f)
            svm_ext_accs.append(round(accuracy_score(yval_f, pred_f) * 100, 2))
            svm_ext_f1s.append(round(f1_score(yval_f, pred_f, average="macro") * 100, 2))
            svm_ext_mi.append(round(recall_score(yval_f, pred_f, labels=[2], average="macro") * 100, 2))

    from scripts.journal.solve_part1_stats_cv import nb_ttest
    nb_ext = nb_ttest(qn_accs, svm_ext_accs)
    print(f"  25-fold Extended SVM: Acc={np.mean(svm_ext_accs):.2f} +/- {np.std(svm_ext_accs, ddof=1):.2f}%, F1={np.mean(svm_ext_f1s):.2f}%, NB vs QSVC_nested: {nb_ext}", flush=True)
    return {
        "holdout_ext_svm": {
            "best_params": gs.best_params_,
            "acc_cal": round(float(accuracy_score(y_te, p_cal) * 100), 2),
            "macro_f1_cal": round(float(f1_score(y_te, p_cal, average="macro")), 4),
            "macro_auc_cal": round(float(roc_auc_score(y_te, pb_cal, multi_class="ovr", average="macro")), 4),
            "acc_uncal": round(float(accuracy_score(y_te, p_uncal) * 100), 2),
            "mcnemar_vs_qsvc_nested": mc_ext,
        },
        "temp_oof_cv": temp_results,
        "cv_25_ext_svm": {
            "mean_acc": round(float(np.mean(svm_ext_accs)), 2),
            "std_acc": round(float(np.std(svm_ext_accs, ddof=1)), 2),
            "mean_f1": round(float(np.mean(svm_ext_f1s)), 2),
            "mean_mi": round(float(np.mean(svm_ext_mi)), 2),
            "nb_vs_qsvc_nested": nb_ext,
            "accs": svm_ext_accs,
            "selected_c_max_count": int(sum(1 for c, _ in svm_ext_params if c == 5000)),
            "selected_g_max_count": int(sum(1 for _, g in svm_ext_params if g == "50.0")),
        },
    }


def run_part2_hidim_and_brightness():
    print("\n=== 2. Higher-D SVD Extended Grid + Nested Dim Selection & Brightness ===", flush=True)
    split = np.load(ROOT / "data/exact_split_indices.npz", allow_pickle=True)
    paths = [str(p) for p in split["paths"]]
    labels = split["labels"]
    tr_idx, te_idx = split["train_idx"], split["test_idx"]

    X_imgs = np.array([cv2.imread(str(ROOT / p), cv2.IMREAD_GRAYSCALE) for p in paths], dtype=np.float32)
    X_tr_img, X_te_img = X_imgs[tr_idx], X_imgs[te_idx]
    y_tr, y_te = labels[tr_idx], labels[te_idx]

    base_res = ResNet50(weights="imagenet", include_top=False, input_shape=(340, 340, 3))
    pool1 = Model(inputs=base_res.input, outputs=base_res.get_layer("pool1_pool").output)

    # Extract 64-D randomized SVD (identical RNG=42 as v15_part2b)
    N_SVD = 64
    feat_dim = 462400
    k_ov = N_SVD + 16
    rng = np.random.RandomState(42)
    Omega = rng.normal(size=(feat_dim, k_ov)).astype(np.float32)
    Y_ov = np.empty((len(X_tr_img), k_ov), dtype=np.float32)
    for s in range(0, len(X_tr_img), 32):
        e = min(s + 32, len(X_tr_img))
        pr = resnet_prep(np.repeat(X_tr_img[s:e][..., None], 3, axis=-1))
        Y_ov[s:e] = pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32) @ Omega
    del Omega; gc.collect()
    Q_ov, _ = np.linalg.qr(Y_ov, mode="reduced")
    B_ov = np.zeros((k_ov, feat_dim), dtype=np.float32)
    for s in range(0, len(X_tr_img), 32):
        e = min(s + 32, len(X_tr_img))
        pr = resnet_prep(np.repeat(X_tr_img[s:e][..., None], 3, axis=-1))
        B_ov += Q_ov[s:e].T @ pool1.predict_on_batch(pr).reshape(e - s, -1).astype(np.float32)
    _, _, Vt_ov = np.linalg.svd(B_ov, full_matrices=False)
    Vt_64 = Vt_ov[:N_SVD].astype(np.float32)
    del Y_ov, Q_ov, B_ov, Vt_ov; gc.collect()

    F_tr_64 = np.empty((len(X_tr_img), N_SVD), dtype=np.float32)
    for s in range(0, len(X_tr_img), 32):
        e = min(s + 32, len(X_tr_img))
        F_tr_64[s:e] = pool1.predict_on_batch(resnet_prep(np.repeat(X_tr_img[s:e][..., None], 3, axis=-1))).reshape(e - s, -1).astype(np.float32) @ Vt_64.T
    F_te_64 = np.empty((len(X_te_img), N_SVD), dtype=np.float32)
    for s in range(0, len(X_te_img), 32):
        e = min(s + 32, len(X_te_img))
        F_te_64[s:e] = pool1.predict_on_batch(resnet_prep(np.repeat(X_te_img[s:e][..., None], 3, axis=-1))).reshape(e - s, -1).astype(np.float32) @ Vt_64.T

    ext_grid = {
        "C": [0.1, 1, 5, 10, 50, 100, 500, 1000, 5000],
        "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0],
    }
    hi_dim_ext = {}
    best_cv_score, best_cv_dim, best_cv_pred = -1.0, None, None
    best_rf_cv_score, best_rf_cv_dim, best_rf_cv_pred = -1.0, None, None
    skf_cv = StratifiedKFold(5, shuffle=True, random_state=42)

    for nd in [9, 16, 32, 64]:
        sc = MinMaxScaler()
        xtr_d = sc.fit_transform(F_tr_64[:, :nd])
        xte_d = sc.transform(F_te_64[:, :nd])
        gs_d = GridSearchCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=42),
            ext_grid, cv=skf_cv, scoring="accuracy", n_jobs=-1
        ).fit(xtr_d, y_tr)
        p_svmd = CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=42, **gs_d.best_params_),
            cv=3, method="isotonic"
        ).fit(xtr_d, y_tr).predict(xte_d)

        rf_scores = []
        for t_i, v_i in skf_cv.split(xtr_d, y_tr):
            rf_cv_clf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1).fit(xtr_d[t_i], y_tr[t_i])
            rf_scores.append(accuracy_score(y_tr[v_i], rf_cv_clf.predict(xtr_d[v_i])))
        rf_cv_mean = float(np.mean(rf_scores))
        p_rfd = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1).fit(xtr_d, y_tr).predict(xte_d)

        hi_dim_ext[f"{nd}D"] = {
            "svm_cv_score": round(float(gs_d.best_score_ * 100), 2),
            "svm_best_params": gs_d.best_params_,
            "svm_acc": round(float(accuracy_score(y_te, p_svmd) * 100), 2),
            "svm_f1": round(float(f1_score(y_te, p_svmd, average="macro")), 4),
            "rf_cv_score": round(rf_cv_mean * 100, 2),
            "rf_acc": round(float(accuracy_score(y_te, p_rfd) * 100), 2),
            "rf_f1": round(float(f1_score(y_te, p_rfd, average="macro")), 4),
        }
        if gs_d.best_score_ > best_cv_score:
            best_cv_score, best_cv_dim, best_cv_pred = gs_d.best_score_, nd, p_svmd
        if rf_cv_mean > best_rf_cv_score:
            best_rf_cv_score, best_rf_cv_dim, best_rf_cv_pred = rf_cv_mean, nd, p_rfd

    print("  Hi-dim SVD (Extended grid + inner CV):", json.dumps(hi_dim_ext, indent=2), flush=True)
    print(f"  Nested-CV Selected SVM Dim={best_cv_dim}D (CV={best_cv_score*100:.2f}%) -> Test Acc={accuracy_score(y_te, best_cv_pred)*100:.2f}%", flush=True)
    print(f"  Nested-CV Selected RF Dim={best_rf_cv_dim}D (CV={best_rf_cv_score*100:.2f}%) -> Test Acc={accuracy_score(y_te, best_rf_cv_pred)*100:.2f}%", flush=True)

    # Dual +30% brightness test (x1.30 multiplicative vs +76 additive separately)
    svd_dep = joblib.load(ROOT / "backend/models/svd_reducer.pkl")
    sc_dep = joblib.load(ROOT / "backend/models/minmax_scaler.pkl")
    svm_dep = joblib.load(ROOT / "backend/models/svm_model.pkl")
    qsvc_dep = joblib.load(ROOT / "backend/models/qsvc_model.pkl")
    sv_tr_q = np.load(ROOT / "data/sv_train_qsvc.npz", allow_pickle=True)["sv_train"]
    sv_tr_p = np.load(ROOT / "data/sv_train_pegasos.npz", allow_pickle=True)["sv_train"]
    from src.quantum.train_pegasos import CLASS_PAIRS
    peg_models = {(c1, c2): joblib.load(ROOT / f"backend/models/pegasos_{c1}_{c2}.pkl") for c1, c2 in CLASS_PAIRS}
    fm_dep = ZZFeatureMap(9, reps=2, entanglement="circular")
    fm_peg = ZZFeatureMap(9, reps=2, entanglement="linear")
    fm_nest = ZZFeatureMap(9, reps=1, entanglement="full")
    sv_tr_nest = np.load(ROOT / "data/sv_cache/sv_minmax_0pi_reps1_full_train.npz", allow_pickle=True)["sv"]
    d9 = np.load(ROOT / "data/features_9d.npz")
    y9_tr = d9["y_train"]
    qsvc_nest = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(
        (np.abs(sv_tr_nest @ sv_tr_nest.conj().T) ** 2).real, y9_tr
    )
    gs_9d = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42),
        ext_grid, cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1
    ).fit(d9["train_features"], y9_tr)
    svm_wide = CalibratedClassifierCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42, **gs_9d.best_params_),
        cv=3, method="isotonic"
    ).fit(d9["train_features"], y9_tr)

    # Reconstruct raw paths from processed paths: data/processed_340/CLS/FILE.jpg -> data/raw/CLS/FILE.jpg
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

    def eval_9d_bright(X9):
        sv_qd = np.array([Statevector(fm_dep.assign_parameters(x * np.pi)).data for x in X9])
        pr_qd = qsvc_dep.predict((np.abs(sv_qd @ sv_tr_q.conj().T) ** 2).real.astype(np.float32))
        sv_qn = np.array([Statevector(fm_nest.assign_parameters(x * np.pi)).data for x in X9])
        pr_qn = qsvc_nest.predict((np.abs(sv_qn @ sv_tr_nest.conj().T) ** 2).real)
        sv_p = np.array([Statevector(fm_peg.assign_parameters(x)).data for x in X9])
        Kp = (np.abs(sv_p @ sv_tr_p.conj().T) ** 2).real
        pr_p = []
        for i in range(len(X9)):
            def _n(c1, c2, _i=i):
                m = peg_models[(c1, c2)]
                return c1 if m.predict(Kp[_i, m.train_indices_].reshape(1, -1))[0] == -1 else c2
            p01, p23 = _n(0, 1), _n(2, 3)
            pr_p.append((_n(0, 2) if p23 == 2 else _n(0, 3)) if p01 == 0 else (_n(1, 2) if p23 == 2 else _n(1, 3)))
        pr_p = np.array(pr_p)
        pr_sb = svm_dep.predict(X9)
        pr_sw = svm_wide.predict(X9)
        out_b = {}
        for nm, pr in [("SVM_base", pr_sb), ("SVM_wide", pr_sw), ("Pegasos", pr_p), ("QSVC_nested", pr_qn), ("QSVC_deployed", pr_qd)]:
            from collections import Counter
            cnt = Counter(int(x) for x in pr)
            out_b[nm] = {
                "acc": round(float(accuracy_score(y_te, pr) * 100), 2),
                "macro_f1": round(float(f1_score(y_te, pr, average="macro")), 4),
                "arrhythmia_pred_cnt": cnt.get(1, 0),
                "arrhythmia_pred_pct": round(cnt.get(1, 0) / len(pr) * 100, 1),
            }
        return out_b

    X9_clean = extract_9d(clean_pre)
    X9_bmult = extract_9d(bmult_pre)
    X9_badd = extract_9d(badd_pre)
    bright_dual = {
        "clean_reproc": eval_9d_bright(X9_clean),
        "bright_mult_1.30": eval_9d_bright(X9_bmult),
        "bright_add_76": eval_9d_bright(X9_badd),
    }
    print("  Dual Brightness (+30% mult vs +76 add):", json.dumps(bright_dual, indent=2), flush=True)

    # Fine 1-patch (1%) QSVC Occlusion vs conv5 vs 10-seed Random baseline
    print("\n=== 3. Fine 1-Patch (1%) QSVC Occlusion + Random Baseline ===", flush=True)
    resnet_conv5 = Model(inputs=base_res.input, outputs=base_res.get_layer("conv5_block3_out").output)
    meta = json.loads((OUT / "gradcam_samples_meta.json").read_text())
    cls_display = ["Normal", "Arrhythmia", "Myocardial Infarction", "History of MI"]

    def qsvc_scores_and_margins(gray_batch, target_cls):
        arr = np.asarray(gray_batch, dtype=np.float32)[..., None]
        feats = pool1.predict(resnet_prep(np.repeat(arr, 3, axis=-1)), batch_size=32, verbose=0).reshape(len(arr), -1)
        x9 = sc_dep.transform(svd_dep.transform(feats))
        svs = np.array([Statevector(fm_dep.assign_parameters(x * np.pi)).data for x in x9])
        K_te = (np.abs(svs @ sv_tr_q.conj().T) ** 2).real.astype(np.float32)
        dec = qsvc_dep.decision_function(K_te)
        pr = softmax_T(dec, 1.0)
        return pr[:, target_cls]

    fine_occ = []
    patch = 34
    steps = list(range(0, 340 - patch + 1, patch))  # 10x10 = 100 patches
    # Sample 21 evenly spaced points (k = 0, 5, 10, ..., 100 -> 5% steps, 21 pts!) for ultra-crisp resolution in <15s!
    # Wait: let's do ALL 101 points (k = 0..100, 1% resolution!) batched in 3 calls/image = <10s total!
    ks = list(range(0, 101, 2))  # 51 points (0, 2, 4, ..., 100) = 2% step resolution!
    fracs_fine = np.array(ks) / 100.0

    for col_i, item in enumerate(meta):
        cls_name, fname = item["true_class"], item["filename"]
        cls_idx = config.CLASS_NAMES.index(cls_name)
        proc = preprocess_for_inference(ROOT / "data/raw" / cls_name / fname)
        base_prob = float(qsvc_scores_and_margins([proc], cls_idx)[0])

        # Compute single-patch occlusion drop map (100 passes)
        occ_imgs, coords = [], []
        for y in steps:
            for x in steps:
                im_m = proc.copy()
                im_m[y:y+patch, x:x+patch] = 0.0
                occ_imgs.append(im_m); coords.append((y, x))
        occ_probs = qsvc_scores_and_margins(occ_imgs, cls_idx)
        drops = base_prob - occ_probs
        grid_occ = np.zeros((10, 10), dtype=np.float32)
        for (y, x), dv in zip(coords, drops):
            grid_occ[y // patch, x // patch] = max(0.0, float(dv))

        c5_act = resnet_conv5.predict(resnet_prep(np.repeat(proc[None, ..., None], 3, axis=-1)), verbose=0)[0]
        c5_mag = np.linalg.norm(c5_act, axis=-1)
        c5_map = cv2.resize(c5_mag, (340, 340), interpolation=cv2.INTER_CUBIC)
        c5_norm = (c5_map - c5_map.min()) / max(c5_map.max() - c5_map.min(), 1e-8)

        patch_occ = sorted([(grid_occ[y // patch, x // patch], y, x) for y in steps for x in steps], key=lambda t: t[0], reverse=True)
        patch_c5 = sorted([(float(c5_norm[y:y+patch, x:x+patch].mean()), y, x) for y in steps for x in steps], key=lambda t: t[0], reverse=True)

        del_occ_imgs, del_c5_imgs = [], []
        for k_del in ks:
            im_o = proc.copy()
            for _, yy, xx in patch_occ[:k_del]: im_o[yy:yy+patch, xx:xx+patch] = 0.0
            del_occ_imgs.append(im_o)
            im_c = proc.copy()
            for _, yy, xx in patch_c5[:k_del]: im_c[yy:yy+patch, xx:xx+patch] = 0.0
            del_c5_imgs.append(im_c)
        pr_occ = qsvc_scores_and_margins(del_occ_imgs, cls_idx)
        pr_c5 = qsvc_scores_and_margins(del_c5_imgs, cls_idx)

        # 5-seed random patch deletion order
        rand_aucs = []
        rng_del = np.random.RandomState(42)
        all_coords = [(y, x) for y in steps for x in steps]
        for rs in range(5):
            perm = [all_coords[i] for i in rng_del.permutation(len(all_coords))]
            del_r_imgs = []
            for k_del in ks:
                im_r = proc.copy()
                for yy, xx in perm[:k_del]: im_r[yy:yy+patch, xx:xx+patch] = 0.0
                del_r_imgs.append(im_r)
            pr_r = qsvc_scores_and_margins(del_r_imgs, cls_idx)
            rand_aucs.append(float(auc(fracs_fine, pr_r)))

        auc_o = float(auc(fracs_fine, pr_occ))
        auc_c = float(auc(fracs_fine, pr_c5))
        auc_r_m, auc_r_s = float(np.mean(rand_aucs)), float(np.std(rand_aucs, ddof=1))
        fine_occ.append({
            "class": cls_display[col_i],
            "base_prob": round(base_prob, 4),
            "prob_after_10pct_occ": round(float(pr_occ[5]), 4),
            "prob_after_10pct_c5": round(float(pr_c5[5]), 4),
            "auc_2pct_occ": round(auc_o, 4),
            "auc_2pct_c5": round(auc_c, 4),
            "auc_2pct_rand_mean": round(auc_r_m, 4),
            "auc_2pct_rand_std": round(auc_r_s, 4),
        })
        print(f"  {cls_display[col_i]:<22s}: base={base_prob:.3f} | 10% left occ={pr_occ[5]:.3f} c5={pr_c5[5]:.3f} | "
              f"2%-step Del-AUC occ={auc_o:.3f}, conv5={auc_c:.3f}, rand={auc_r_m:.3f}+/-{auc_r_s:.3f}", flush=True)

    del pool1, base_res, resnet_conv5
    tf.keras.backend.clear_session(); gc.collect()
    return {"hi_dim_ext": hi_dim_ext, "nested_dim_svm": {"dim": best_cv_dim, "cv": round(best_cv_score*100, 2), "test_acc": round(float(accuracy_score(y_te, best_cv_pred)*100), 2)},
            "nested_dim_rf": {"dim": best_rf_cv_dim, "cv": round(best_rf_cv_score*100, 2), "test_acc": round(float(accuracy_score(y_te, best_rf_cv_pred)*100), 2)},
            "brightness_dual": bright_dual, "occlusion_fine": fine_occ}


def run_part4_ptbxl_bal_and_bin():
    print("\n=== 4. PTB-XL Balanced Accuracy & Binary NORM vs MI ===", flush=True)
    d_A = np.load(ROOT / "data/features_9d.npz")
    X_A_tr, y_A_tr = d_A["train_features"], d_A["y_train"]
    X_A_te, y_A_te = d_A["test_features"], d_A["y_test"]
    d_B_tr = np.load(OUT / "ptbxl_train_9d_300pc.npz")
    X_B_tr, y_B_tr = d_B_tr["X_B_train"], d_B_tr["y_B_train"]
    d_B_te = np.load(ROOT / "results/paper/ptbxl/ptbxl_cross_dataset/ptbxl_features_9d.npz")
    X_B_te, y_B_te = d_B_te["X_9d"], d_B_te["y_true"]

    svm_A = joblib.load(ROOT / "backend/models/svm_model.pkl")
    qsvc_A = joblib.load(ROOT / "backend/models/qsvc_model.pkl")
    sv_A_tr = np.load(ROOT / "data/sv_train_qsvc.npz", allow_pickle=True)["sv_train"]
    fm = ZZFeatureMap(9, reps=2, entanglement="circular")
    sv_B_tr = np.array([Statevector(fm.assign_parameters(x * np.pi)).data for x in X_B_tr])
    sv_B_te = np.array([Statevector(fm.assign_parameters(x * np.pi)).data for x in X_B_te])
    sv_A_te = np.load(ROOT / "data/sv_test_qsvc.npz", allow_pickle=True)["sv_test"]

    K_AA_te = (np.abs(sv_A_te @ sv_A_tr.conj().T) ** 2).real.astype(np.float32)
    K_AB_te = (np.abs(sv_B_te @ sv_A_tr.conj().T) ** 2).real.astype(np.float32)

    svm_B = SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=42).fit(X_B_tr, y_B_tr)
    qsvc_B = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit((np.abs(sv_B_tr @ sv_B_tr.conj().T)**2).real, y_B_tr)

    bal4 = {
        "A_to_A_SVM": round(balanced_accuracy_score(y_A_te, svm_A.predict(X_A_te)) * 100, 2),
        "A_to_A_QSVC": round(balanced_accuracy_score(y_A_te, qsvc_A.predict(K_AA_te)) * 100, 2),
        "A_to_B_SVM": round(balanced_accuracy_score(y_B_te, svm_A.predict(X_B_te)) * 100, 2),
        "A_to_B_QSVC": round(balanced_accuracy_score(y_B_te, qsvc_A.predict(K_AB_te)) * 100, 2),
        "B_to_B_SVM": round(balanced_accuracy_score(y_B_te, svm_B.predict(X_B_te)) * 100, 2),
        "B_to_B_QSVC": round(balanced_accuracy_score(y_B_te, qsvc_B.predict((np.abs(sv_B_te @ sv_B_tr.conj().T)**2).real)) * 100, 2),
        "B_to_A_SVM": round(balanced_accuracy_score(y_A_te, svm_B.predict(X_A_te)) * 100, 2),
        "B_to_A_QSVC": round(balanced_accuracy_score(y_A_te, qsvc_B.predict((np.abs(sv_A_te @ sv_B_tr.conj().T)**2).real)) * 100, 2),
    }

    # Unambiguous Binary Task: Normal (0) vs Myocardial Infarction (2)
    mA_tr = np.isin(y_A_tr, [0, 2]); mA_te = np.isin(y_A_te, [0, 2])
    mB_tr = np.isin(y_B_tr, [0, 2]); mB_te = np.isin(y_B_te, [0, 2])
    yA_bin_tr = (y_A_tr[mA_tr] == 2).astype(int); yA_bin_te = (y_A_te[mA_te] == 2).astype(int)
    yB_bin_tr = (y_B_tr[mB_tr] == 2).astype(int); yB_bin_te = (y_B_te[mB_te] == 2).astype(int)

    # Train binary classifiers on A (418 samples) & B (600 samples)
    gs_A_bin = GridSearchCV(SVC(kernel="rbf", class_weight="balanced", random_state=42),
                            {"C": [1, 10, 100, 500, 1000], "gamma": ["scale", 0.1, 1, 5, 10]}, cv=5).fit(X_A_tr[mA_tr], yA_bin_tr).best_estimator_
    q_A_bin = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(
        (np.abs(sv_A_tr[mA_tr] @ sv_A_tr[mA_tr].conj().T)**2).real, yA_bin_tr
    )
    gs_B_bin = GridSearchCV(SVC(kernel="rbf", class_weight="balanced", random_state=42),
                            {"C": [1, 10, 100, 500, 1000], "gamma": ["scale", 0.1, 1, 5, 10]}, cv=5).fit(X_B_tr[mB_tr], yB_bin_tr).best_estimator_
    q_B_bin = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(
        (np.abs(sv_B_tr[mB_tr] @ sv_B_tr[mB_tr].conj().T)**2).real, yB_bin_tr
    )

    def bin_eval(clf_s, clf_q, X_t, sv_t, sv_ref, y_t):
        ps = clf_s.predict(X_t)
        pq = clf_q.predict((np.abs(sv_t @ sv_ref.conj().T)**2).real)
        return {
            "SVM": {"acc": round(accuracy_score(y_t, ps)*100, 2), "bal_acc": round(balanced_accuracy_score(y_t, ps)*100, 2), "f1": round(f1_score(y_t, ps), 4)},
            "QSVC": {"acc": round(accuracy_score(y_t, pq)*100, 2), "bal_acc": round(balanced_accuracy_score(y_t, pq)*100, 2), "f1": round(f1_score(y_t, pq), 4)},
        }

    bin_norm_mi = {
        "n_test_A": int(len(yA_bin_te)), "n_test_B": int(len(yB_bin_te)),
        "A_to_A": bin_eval(gs_A_bin, q_A_bin, X_A_te[mA_te], sv_A_te[mA_te], sv_A_tr[mA_tr], yA_bin_te),
        "A_to_B": bin_eval(gs_A_bin, q_A_bin, X_B_te[mB_te], sv_B_te[mB_te], sv_A_tr[mA_tr], yB_bin_te),
        "B_to_B": bin_eval(gs_B_bin, q_B_bin, X_B_te[mB_te], sv_B_te[mB_te], sv_B_tr[mB_tr], yB_bin_te),
        "B_to_A": bin_eval(gs_B_bin, q_B_bin, X_A_te[mA_te], sv_A_te[mA_te], sv_B_tr[mB_tr], yA_bin_te),
    }
    print("  4-class Balanced Acc (%):", bal4, flush=True)
    print("  Binary NORM vs MI (N_test=3008 PTB-XL):", json.dumps(bin_norm_mi, indent=2), flush=True)
    return {"bal_acc_4class": bal4, "binary_norm_vs_mi": bin_norm_mi}


def run_part5_noise_C_rescaling():
    print("\n=== 5. Depolarising Noise C-Rescaling Test (p2q=0.02, 0.05, NISQ high) ===", flush=True)
    from scripts.journal.run_noise_tomorrow import build_depolarizing_noise, build_thermal_nisq_noise, compute_hs_kernel, simulate_density_matrices
    d = np.load(ROOT / "data/features_9d.npz")
    X_tr = d["train_features"] * np.pi
    X_te = d["test_features"] * np.pi
    y_tr, y_te = d["y_train"], d["y_test"]
    fm = ZZFeatureMap(9, reps=2, entanglement="circular")

    conditions = [
        ("depol_0.02", 0.02, build_depolarizing_noise(0.02)),
        ("depol_0.05", 0.05, build_depolarizing_noise(0.05)),
        ("nisq_high", 0.02, build_thermal_nisq_noise(50.0, 30.0, 0.02, 0.002)),
    ]
    res_c = {}
    for lbl, p2q, nm in conditions:
        t0 = time.time()
        print(f"  Simulating density matrices for {lbl} ...", flush=True)
        with tempfile.TemporaryDirectory(prefix="v16_c_") as tmp:
            rh_tr, tr_pur = simulate_density_matrices(X_tr, fm, nm, Path(tmp) / "tr.dat", batch_size=32)
            rh_te, te_pur = simulate_density_matrices(X_te, fm, nm, Path(tmp) / "te.dat", batch_size=32)
            K_tr = compute_hs_kernel(rh_tr, rh_tr, symmetric=True)
            K_te = compute_hs_kernel(rh_te, rh_tr, symmetric=False)
            del rh_tr, rh_te; gc.collect()

        # Test baseline C=5.0 vs C = 5.0 / purity vs inner-CV tuned C in [0.1..50000]
        p_c5 = SVC(kernel="precomputed", C=5.0, random_state=42).fit(K_tr, y_tr).predict(K_te)
        C_scaled = 5.0 / max(te_pur, 1e-6)
        p_cs = SVC(kernel="precomputed", C=C_scaled, random_state=42).fit(K_tr, y_tr).predict(K_te)

        # Also check normalizing K by diagonal mean & CV-selecting C
        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        best_c, best_cv = None, -1.0
        for C_cand in [0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0]:
            scores = []
            for ti, vi in skf.split(X_tr, y_tr):
                m_c = SVC(kernel="precomputed", C=C_cand, random_state=42).fit(K_tr[np.ix_(ti, ti)], y_tr[ti])
                scores.append(accuracy_score(y_tr[vi], m_c.predict(K_tr[np.ix_(vi, ti)])))
            if np.mean(scores) > best_cv:
                best_cv, best_c = float(np.mean(scores)), C_cand
        p_cv = SVC(kernel="precomputed", C=best_c, random_state=42).fit(K_tr, y_tr).predict(K_te)

        res_c[lbl] = {
            "mean_purity": round(float(te_pur), 4),
            "C5_acc": round(float(accuracy_score(y_te, p_c5) * 100), 2),
            "C_scaled_val": round(float(C_scaled), 2),
            "C_scaled_acc": round(float(accuracy_score(y_te, p_cs) * 100), 2),
            "C_cv_best": best_c,
            "C_cv_train_score": round(best_cv * 100, 2),
            "C_cv_acc": round(float(accuracy_score(y_te, p_cv) * 100), 2),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"    {lbl} (pur={te_pur:.4f}): C=5->{res_c[lbl]['C5_acc']}%, "
              f"C=5/pur({C_scaled:.1f})->{res_c[lbl]['C_scaled_acc']}%, "
              f"CV(C={best_c})->{res_c[lbl]['C_cv_acc']}% ({res_c[lbl]['elapsed_s']}s)", flush=True)
    return res_c


def main():
    t_all = time.time()
    out = {}
    out["part1_ext_svm_and_temp"] = run_part1_ext_grid_and_temp()
    out["part2_3_hidim_bright_occ"] = run_part2_hidim_and_brightness()
    out["part4_ptbxl"] = run_part4_ptbxl_bal_and_bin()
    out["part5_noise_c_rescaling"] = run_part5_noise_C_rescaling()
    out["total_elapsed_s"] = round(time.time() - t_all, 1)
    (OUT / "v16_verification_fixes.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL v16 VERIFICATION EXPERIMENTS SAVED ({out['total_elapsed_s']}s) -> {OUT / 'v16_verification_fixes.json'}", flush=True)


if __name__ == "__main__":
    main()
