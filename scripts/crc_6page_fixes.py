"""
Verification & Consistency Fixes for 6-Page 2027 AISEE CRC
==========================================================
1. Actual PCA(9) vs TruncatedSVD(9) on pool1_pool (462,400-D) + fit times + QSVC accuracies
2. Exact McNemar test: QSVC (nested, 93.01%) vs 64-D SVM (95.70%) and 64-D RF (95.70%)
3. Consistent 400-config RBF SVM across:
   - Holdout per-class P/R/F1
   - Holdout calibration (OvR-ECE, Top-ECE, Adapt-ECE, Brier, NLL)
   - 25-fold (5x5) CV + MI recall + Nadeau-Bengio test
4. 25-fold CV MI recall for Cosine SVM and Periodic SVM
5. Holm-Bonferroni adjustment across the 4 factorial Nadeau-Bengio contrasts
"""
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process.kernels import ExpSineSquared
from sklearn.metrics import (
    accuracy_score, f1_score, log_loss, precision_recall_fscore_support, recall_score
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model

warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "conference_crc"
OUT.mkdir(parents=True, exist_ok=True)
SV_CACHE = ROOT / "data" / "sv_cache"
SEEDS = [42, 123, 456, 789, 2024]


def top_label_ece(y_true, proba, n_bins=15, adaptive=False):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    if adaptive:
        bins = np.percentile(conf, np.linspace(0, 100, n_bins + 1))
        bins[0], bins[-1] = 0.0, 1.0001
    else:
        bins = np.linspace(0.0, 1.0001, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def ovr_macro_ece(y_true, proba, n_bins=15):
    n = len(y_true)
    per_cls = []
    bins = np.linspace(0.0, 1.0001, n_bins + 1)
    for c in range(proba.shape[1]):
        yb = (y_true == c).astype(float)
        pc = proba[:, c]
        ece_c = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (pc >= lo) & (pc < hi)
            if mask.sum() > 0:
                ece_c += (mask.sum() / n) * abs(float(yb[mask].mean()) - float(pc[mask].mean()))
        per_cls.append(ece_c)
    return float(np.mean(per_cls))


def multiclass_brier(y_true, proba):
    Y = np.eye(proba.shape[1])[y_true]
    return float(np.mean(np.sum((proba - Y) ** 2, axis=1)))


def mcnemar_stats(a, b, y):
    ca, cb = (a == y), (b == y)
    b_cnt = int(np.sum(ca & ~cb))
    c_cnt = int(np.sum(~ca & cb))
    n_disc = b_cnt + c_cnt
    chi2 = (abs(b_cnt - c_cnt) - 1.0) ** 2 / max(n_disc, 1)
    p_yates = float(stats.chi2.sf(chi2, 1)) if n_disc > 0 else 1.0
    p_exact = float(stats.binomtest(min(b_cnt, c_cnt), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"b": b_cnt, "c": c_cnt, "chi2_yates": round(float(chi2), 4),
            "p_yates": round(p_yates, 6), "p_exact": round(p_exact, 6)}


def nb_ttest(x, y):
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    k = len(d)
    sd2 = float(np.var(d, ddof=1))
    t_nb = float(np.mean(d) / np.sqrt((1.0 / k + 0.25) * sd2))
    p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=k - 1))
    return {"diff_mean": round(float(np.mean(d)), 2), "t_nb": round(t_nb, 3), "p_nb": p_nb,
            "wins": int(np.sum(d > 0)), "ties": int(np.sum(d == 0)), "losses": int(np.sum(d < 0))}


def holm_adjust(p_dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    prev = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[k] = round(float(val), 6)
        prev = val
    return adj


def extract_pool1_and_run_pca_64d():
    print("=== 1. Extracting pool1_pool (462,400-D) for PCA vs SVD & 64-D McNemar ===", flush=True)
    sp = np.load(ROOT / "data" / "exact_split_indices.npz", allow_pickle=True)
    paths, labels = sp["paths"], sp["labels"]
    tr_idx, te_idx = sp["train_idx"], sp["test_idx"]

    base = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    feat_model = Model(inputs=base.input, outputs=base.get_layer("pool1_pool").output)

    def _extract(indices):
        feats = []
        for i in range(0, len(indices), 64):
            batch_idx = indices[i:i + 64]
            imgs = []
            for idx in batch_idx:
                im = cv2.imread(str(ROOT / paths[idx]))
                im = cv2.resize(im, (224, 224))
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)
                imgs.append(preprocess_input(im))
            out = feat_model.predict(np.array(imgs), verbose=0)
            feats.append(out.reshape(len(batch_idx), -1).astype(np.float32))
        return np.vstack(feats)

    X_tr_raw = _extract(tr_idx)
    X_te_raw = _extract(te_idx)
    y_tr, y_te = labels[tr_idx], labels[te_idx]
    sparsity = float(np.mean(X_tr_raw == 0.0) * 100.0)
    print(f"  pool1_pool shape: {X_tr_raw.shape}, zero sparsity: {sparsity:.2f}%", flush=True)

    # Compare TruncatedSVD(9) vs PCA(9)
    t0 = time.time()
    svd9 = TruncatedSVD(n_components=9, random_state=42)
    Ztr_svd = svd9.fit_transform(X_tr_raw)
    Zte_svd = svd9.transform(X_te_raw)
    t_svd = time.time() - t0

    t0 = time.time()
    pca9 = PCA(n_components=9, svd_solver="randomized", random_state=42)
    Ztr_pca = pca9.fit_transform(X_tr_raw)
    Zte_pca = pca9.transform(X_te_raw)
    t_pca = time.time() - t0

    def _eval_qsvc(Ztr, Zte, reps, ent, cw=None):
        sc = MinMaxScaler().fit(Ztr)
        Etr = sc.transform(Ztr) * np.pi
        Ete = sc.transform(Zte) * np.pi
        fm = ZZFeatureMap(9, reps=reps, entanglement=ent)
        sv_tr = np.array([Statevector(fm.assign_parameters(x)).data for x in Etr])
        sv_te = np.array([Statevector(fm.assign_parameters(x)).data for x in Ete])
        K_tr = (np.abs(sv_tr @ sv_tr.conj().T) ** 2).real
        K_te = (np.abs(sv_te @ sv_tr.conj().T) ** 2).real
        clf = SVC(kernel="precomputed", C=5.0, class_weight=cw, random_state=42).fit(K_tr, y_tr)
        pred = clf.predict(K_te)
        return round(float(accuracy_score(y_te, pred) * 100), 2), round(float(f1_score(y_te, pred, average="macro")), 4), pred

    svd_nest_acc, svd_nest_f1, _ = _eval_qsvc(Ztr_svd, Zte_svd, 1, "full", "balanced")
    pca_nest_acc, pca_nest_f1, p_pca_nest = _eval_qsvc(Ztr_pca, Zte_pca, 1, "full", "balanced")
    svd_circ_acc, svd_circ_f1, _ = _eval_qsvc(Ztr_svd, Zte_svd, 2, "circular", None)
    pca_circ_acc, pca_circ_f1, _ = _eval_qsvc(Ztr_pca, Zte_pca, 2, "circular", None)

    print(f"  TruncatedSVD(9): fit={t_svd:.2f}s | nested-cfg={svd_nest_acc}% | circ-r2={svd_circ_acc}%", flush=True)
    print(f"  PCA(9, rand):    fit={t_pca:.2f}s | nested-cfg={pca_nest_acc}% | circ-r2={pca_circ_acc}%", flush=True)

    # 64-D SVD SVM & RF + McNemar vs nested QSVC
    svd64 = TruncatedSVD(n_components=64, random_state=42)
    Ztr_64 = MinMaxScaler().fit(svd64.fit_transform(X_tr_raw))
    Xtr64 = Ztr_64.transform(svd64.transform(X_tr_raw))
    Xte64 = Ztr_64.transform(svd64.transform(X_te_raw))

    gs64 = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42),
        {"C": [0.1, 1, 5, 10, 50, 100, 500, 1000, 5000],
         "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]},
        cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy", n_jobs=-1
    ).fit(Xtr64, y_tr)
    p_svm64 = CalibratedClassifierCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42, **gs64.best_params_),
        cv=3, method="isotonic"
    ).fit(Xtr64, y_tr).predict(Xte64)
    p_rf64 = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1).fit(Xtr64, y_tr).predict(Xte64)

    # Nested QSVC predictions on canonical features_9d
    d9 = np.load(ROOT / "data" / "features_9d.npz")
    y_tr9, y_te9 = d9["y_train"], d9["y_test"]
    sv_tr_nest = np.load(SV_CACHE / "sv_minmax_0pi_reps1_full_train.npz", allow_pickle=True)["sv"]
    sv_te_nest = np.load(SV_CACHE / "sv_minmax_0pi_reps1_full_test.npz", allow_pickle=True)["sv"]
    K_tr_nest = (np.abs(sv_tr_nest @ sv_tr_nest.conj().T) ** 2).real
    K_te_nest = (np.abs(sv_te_nest @ sv_tr_nest.conj().T) ** 2).real
    p_q_nest = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(K_tr_nest, y_tr9).predict(K_te_nest)

    mc_64_svm = mcnemar_stats(p_svm64, p_q_nest, y_te9)
    mc_64_rf = mcnemar_stats(p_rf64, p_q_nest, y_te9)
    mc_svd_pca = mcnemar_stats(p_q_nest, p_pca_nest, y_te9)
    print(f"  64-D SVM acc={accuracy_score(y_te9, p_svm64)*100:.2f}% | McNemar vs nested QSVC: {mc_64_svm}", flush=True)
    print(f"  64-D RF  acc={accuracy_score(y_te9, p_rf64)*100:.2f}% | McNemar vs nested QSVC: {mc_64_rf}", flush=True)

    return {
        "pool1_sparsity_pct": round(sparsity, 2),
        "svd_vs_pca": {
            "svd_fit_s": round(t_svd, 2),
            "pca_fit_s": round(t_pca, 2),
            "svd_nested_cfg_acc": svd_nest_acc,
            "pca_nested_cfg_acc": pca_nest_acc,
            "svd_circ_r2_acc": svd_circ_acc,
            "pca_circ_r2_acc": pca_circ_acc,
            "mcnemar_nested_svd_vs_pca": mc_svd_pca,
        },
        "dim64_vs_nested_qsvc": {
            "svm64_acc": round(float(accuracy_score(y_te9, p_svm64) * 100), 2),
            "svm64_best_params": gs64.best_params_,
            "rf64_acc": round(float(accuracy_score(y_te9, p_rf64) * 100), 2),
            "mcnemar_svm64_vs_qsvc_nested": mc_64_svm,
            "mcnemar_rf64_vs_qsvc_nested": mc_64_rf,
        },
    }


def run_rbf400_and_cv_alignment():
    print("\n=== 2. 400-cfg RBF SVM Calibration, Per-Class, and 25-Fold CV + MI Recall ===", flush=True)
    d = np.load(ROOT / "data" / "features_9d.npz")
    X_tr, X_te = d["train_features"], d["test_features"]
    y_tr, y_te = d["y_train"], d["y_test"]
    X_all = np.vstack([X_tr, X_te])
    y_all = np.concatenate([y_tr, y_te])

    # Holdout 400-cfg RBF SVM (C=10, gamma=75.0, class_weight=None)
    cal400 = CalibratedClassifierCV(
        SVC(kernel="rbf", C=10, gamma=75.0, class_weight=None, random_state=42),
        cv=3, method="isotonic"
    ).fit(X_tr, y_tr)
    pred400 = cal400.predict(X_te)
    proba400 = cal400.predict_proba(X_te)
    names = ["Normal", "Arrhythmia", "MI", "History_of_MI"]
    p, r, f, _ = precision_recall_fscore_support(y_te, pred400, labels=[0, 1, 2, 3], zero_division=0)
    per_class_400 = {names[i]: {"prec": round(float(p[i]), 3), "rec": round(float(r[i]), 3), "f1": round(float(f[i]), 3)} for i in range(4)}
    calib_400 = {
        "ovr_ece_15": round(ovr_macro_ece(y_te, proba400, 15), 3),
        "top_ece_15": round(top_label_ece(y_te, proba400, 15, False), 3),
        "adapt_ece_10": round(top_label_ece(y_te, proba400, 10, True), 3),
        "brier": round(multiclass_brier(y_te, proba400), 3),
        "nll": round(float(log_loss(y_te, proba400)), 3),
    }
    print(f"  400-cfg RBF SVM calibration: {calib_400}", flush=True)
    print(f"  400-cfg RBF SVM per-class: {per_class_400}", flush=True)

    # 25-fold CV for exact 400-cfg RBF SVM + MI recall for Cosine & Periodic
    rbf_grid = {
        "C": [0.1, 0.5, 1, 5, 10, 20, 50, 100, 500, 1000],
        "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0,
                  10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 350.0, 500.0],
        "class_weight": [None, "balanced"],
    }
    K_cos_all = cosine_similarity(X_all, X_all)
    per_grid_small = [(ls, per) for ls in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0] for per in [0.5, 1.0, float(np.pi), float(2 * np.pi)]]
    K_per_bank = {(ls, round(per, 4)): ExpSineSquared(length_scale=ls, periodicity=per)(X_all, X_all) for ls, per in per_grid_small}

    rbf400_accs, rbf400_f1s, rbf400_mi = [], [], []
    cos_mi, per_mi = [], []

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_i, va_i in skf.split(X_all, y_all):
            Xtr_f, ytr_f = X_all[tr_i], y_all[tr_i]
            Xva_f, yva_f = X_all[va_i], y_all[va_i]
            in_splits = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr_f, ytr_f))

            gs = GridSearchCV(SVC(kernel="rbf", random_state=seed), rbf_grid, cv=in_splits, scoring="accuracy", n_jobs=-1).fit(Xtr_f, ytr_f)
            pr_r = CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed, **gs.best_params_), cv=3, method="isotonic").fit(Xtr_f, ytr_f).predict(Xva_f)
            rbf400_accs.append(round(accuracy_score(yva_f, pr_r) * 100, 2))
            rbf400_f1s.append(round(f1_score(yva_f, pr_r, average="macro") * 100, 2))
            rbf400_mi.append(round(recall_score(yva_f, pr_r, labels=[2], average="macro") * 100, 2))

            # Cosine MI recall
            b_sc, b_cfg = -1.0, None
            K_c_tr = K_cos_all[np.ix_(tr_i, tr_i)]
            for C_val in [1.0, 10.0, 50.0, 100.0, 500.0]:
                for cw in [None, "balanced"]:
                    sc = np.mean([accuracy_score(ytr_f[ia], SVC(kernel="precomputed", C=C_val, class_weight=cw, random_state=seed).fit(K_c_tr[np.ix_(it, it)], ytr_f[it]).predict(K_c_tr[np.ix_(ia, it)])) for it, ia in in_splits])
                    if sc > b_sc:
                        b_sc, b_cfg = sc, (C_val, cw)
            pr_c = CalibratedClassifierCV(SVC(kernel=cosine_similarity, C=b_cfg[0], class_weight=b_cfg[1], random_state=seed), cv=3, method="isotonic").fit(Xtr_f, ytr_f).predict(Xva_f)
            cos_mi.append(round(recall_score(yva_f, pr_c, labels=[2], average="macro") * 100, 2))

            # Periodic MI recall
            bp_sc, bp_cfg = -1.0, None
            for kname, K_p_all in K_per_bank.items():
                K_p_tr = K_p_all[np.ix_(tr_i, tr_i)]
                for C_val in [1.0, 5.0, 10.0, 50.0, 100.0]:
                    sc = np.mean([accuracy_score(ytr_f[ia], SVC(kernel="precomputed", C=C_val, class_weight="balanced", random_state=seed).fit(K_p_tr[np.ix_(it, it)], ytr_f[it]).predict(K_p_tr[np.ix_(ia, it)])) for it, ia in in_splits])
                    if sc > bp_sc:
                        bp_sc, bp_cfg = sc, (kname, C_val)
            pr_p = CalibratedClassifierCV(SVC(kernel=ExpSineSquared(length_scale=bp_cfg[0][0], periodicity=bp_cfg[0][1]), C=bp_cfg[1], class_weight="balanced", random_state=seed), cv=3, method="isotonic").fit(Xtr_f, ytr_f).predict(Xva_f)
            per_mi.append(round(recall_score(yva_f, pr_p, labels=[2], average="macro") * 100, 2))

    v15 = json.loads((ROOT / "results/journal/v15_part1_stats_cv.json").read_text())
    qn_accs = v15["cv_summary"]["QSVC_nested"]["accs"]
    nb_rbf400 = nb_ttest(qn_accs, rbf400_accs)
    print(f"  25-fold 400-cfg RBF SVM: {np.mean(rbf400_accs):.2f} +/- {np.std(rbf400_accs, ddof=1):.2f}%, F1={np.mean(rbf400_f1s):.2f}%, MI={np.mean(rbf400_mi):.1f}%, p_NB={nb_rbf400['p_nb']:.4g}", flush=True)
    print(f"  25-fold MI Recall -> Cosine={np.mean(cos_mi):.1f}%, Periodic={np.mean(per_mi):.1f}%", flush=True)

    # Holm-adjusted factorial NB p-values from crc_experiments.json
    crc = json.loads((OUT / "crc_experiments.json").read_text())
    nb_f = crc["ablation_cv"]["nb_factorial"]
    raw_4 = {
        "0pi_vs_01_linear": nb_f["0pi_lin_vs_01_lin"]["p_nb"],
        "0pi_vs_01_circular": nb_f["0pi_circ_vs_01_circ"]["p_nb"],
        "circ_vs_lin_01": nb_f["01_circ_vs_01_lin"]["p_nb"],
        "circ_vs_lin_0pi": nb_f["0pi_circ_vs_0pi_lin"]["p_nb"],
    }
    holm_4 = holm_adjust(raw_4)
    print(f"  Factorial 4-contrast Holm-adjusted p_NB: {holm_4}", flush=True)

    return {
        "rbf400_calib": calib_400,
        "rbf400_per_class": per_class_400,
        "rbf400_cv25": {
            "mean_acc": round(float(np.mean(rbf400_accs)), 2),
            "std_acc": round(float(np.std(rbf400_accs, ddof=1)), 2),
            "mean_f1": round(float(np.mean(rbf400_f1s) / 100.0), 3),
            "mean_mi": round(float(np.mean(rbf400_mi)), 1),
            "nb_vs_qsvc_nested": nb_rbf400,
        },
        "cosine_cv25_mi_rec": round(float(np.mean(cos_mi)), 1),
        "periodic_cv25_mi_rec": round(float(np.mean(per_mi)), 1),
        "factorial_nb_holm4": holm_4,
    }


def main():
    t0 = time.time()
    only_p2 = "--part2" in sys.argv
    p1 = None if only_p2 else extract_pool1_and_run_pca_64d()
    p2 = run_rbf400_and_cv_alignment()
    out = {"part1_pca_64d": p1, "part2_rbf400_alignment": p2, "elapsed_s": round(time.time() - t0, 1)}
    out_path = OUT / "crc_6page_fixes.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
