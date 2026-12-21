"""
Conference Camera-Ready Copy (CRC) Verification & Missing Reviewer Experiments
============================================================================
Addresses all remaining reviewer requests (Reviewers #6, #7, #8):
1. Equal 400-config CV budget for classical RBF SVM + new classical kernels:
   - Cosine similarity kernel SVM
   - Periodic (ExpSineSquared) kernel SVM (400-config CV search)
   - Holdout accuracy, 95% bootstrap CI, Macro F1, Macro AUC
   - Exact two-sided binomial McNemar + Yates chi2 + Holm-Bonferroni correction
   - 25-fold (5 seeds x 5 folds) CV + Nadeau-Bengio corrected t-tests
2. Unbiased Training 5-fold CV & 25-fold Repeated CV for Circuit Ablation:
   - Scaling (raw, l2_norm, minmax_01, minmax_0pi, minmax_02pi)
   - Topology (linear, pairwise, full, circular, sca)
   - Factorial ([0,1], [0,pi] x linear, circular, full)
   - Depth (reps = 1, 2, 3, 4)
   - Nadeau-Bengio paired tests across key ablation cells
"""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process.kernels import ExpSineSquared
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config

OUT = ROOT / "results" / "conference_crc"
OUT.mkdir(parents=True, exist_ok=True)
SV_CACHE = ROOT / "data" / "sv_cache"

SEEDS = [42, 123, 456, 789, 2024]


def boot_ci_acc(y, pred, B=10000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y)
    correct = (y == pred).astype(np.float32)
    idx = rng.randint(0, n, size=(B, n))
    accs = correct[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def mcnemar_stats(a, b, y):
    ca, cb = (a == y), (b == y)
    b_cnt = int(np.sum(ca & ~cb))
    c_cnt = int(np.sum(~ca & cb))
    n_disc = b_cnt + c_cnt
    chi2 = (abs(b_cnt - c_cnt) - 1.0) ** 2 / max(n_disc, 1)
    p_yates = float(stats.chi2.sf(chi2, 1)) if n_disc > 0 else 1.0
    p_exact = float(stats.binomtest(min(b_cnt, c_cnt), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "b": b_cnt,
        "c": c_cnt,
        "chi2_yates": round(float(chi2), 4),
        "p_yates": p_yates,
        "p_exact": p_exact,
    }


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


def nb_ttest(x, y):
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    k = len(d)
    sd2 = float(np.var(d, ddof=1))
    if sd2 == 0.0:
        return {"diff_mean": round(float(np.mean(d)), 2), "t_nb": 0.0, "p_nb": 1.0,
                "wins": int(np.sum(d > 0)), "ties": int(np.sum(d == 0)), "losses": int(np.sum(d < 0))}
    t_nb = float(np.mean(d) / np.sqrt((1.0 / k + 0.25) * sd2))
    p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=k - 1))
    return {
        "diff_mean": round(float(np.mean(d)), 2),
        "diff_sd": round(float(np.std(d, ddof=1)), 2),
        "t_nb": round(t_nb, 3),
        "p_nb": p_nb,
        "wins": int(np.sum(d > 0)),
        "ties": int(np.sum(d == 0)),
        "losses": int(np.sum(d < 0)),
    }


def get_or_compute_sv_all(tag, X_all_enc, reps, ent_qiskit):
    tr_path = SV_CACHE / f"sv_{tag}_reps{reps}_{ent_qiskit}_train.npz"
    te_path = SV_CACHE / f"sv_{tag}_reps{reps}_{ent_qiskit}_test.npz"
    if tag in ("l2_norm", "minmax_01", "minmax_0pi") and ent_qiskit in ("linear", "circular", "full") and reps in (1, 2, 3):
        sv_tr = np.load(tr_path, allow_pickle=True)["sv"]
        sv_te = np.load(te_path, allow_pickle=True)["sv"]
        return np.vstack([sv_tr, sv_te])

    crc_path = OUT / f"sv_all_{tag}_reps{reps}_{ent_qiskit}.npz"
    if crc_path.exists():
        return np.load(crc_path, allow_pickle=True)["sv_all"]

    print(f"  Computing 928 statevectors for {tag} | {ent_qiskit} | reps={reps}...", flush=True)
    fm = ZZFeatureMap(feature_dimension=9, reps=reps, entanglement=ent_qiskit)
    sv_all = np.array([Statevector(fm.assign_parameters(x)).data for x in X_all_enc])
    np.savez_compressed(crc_path, sv_all=sv_all)
    return sv_all


def build_kernel(sv1, sv2=None):
    if sv2 is None:
        sv2 = sv1
    return (np.abs(sv1 @ sv2.conj().T) ** 2).real.astype(np.float64)


def run_classical_kernels(X_tr, X_te, y_tr, y_te, X_all, y_all):
    print("\n=== PART 1: Classical Kernels (400-config RBF, Cosine, Periodic) ===", flush=True)
    skf_tr = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. 400-config RBF SVM (10 C x 20 gamma x 2 class_weight = 400 configs)
    rbf_grid = {
        "C": [0.1, 0.5, 1, 5, 10, 20, 50, 100, 500, 1000],
        "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0,
                  10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 350.0, 500.0],
        "class_weight": [None, "balanced"],
    }
    gs_rbf = GridSearchCV(
        SVC(kernel="rbf", random_state=42),
        rbf_grid, cv=skf_tr, scoring="accuracy", n_jobs=-1
    ).fit(X_tr, y_tr)
    rbf_uncal = gs_rbf.best_estimator_
    pred_rbf_uncal = rbf_uncal.predict(X_te)
    rbf_cal = CalibratedClassifierCV(
        SVC(kernel="rbf", random_state=42, **gs_rbf.best_params_),
        cv=3, method="isotonic"
    ).fit(X_tr, y_tr)
    pred_rbf_cal = rbf_cal.predict(X_te)
    proba_rbf_cal = rbf_cal.predict_proba(X_te)
    print(f"  400-cfg RBF SVM: best={gs_rbf.best_params_}, cv={gs_rbf.best_score_*100:.2f}%, "
          f"uncal_test={accuracy_score(y_te, pred_rbf_uncal)*100:.2f}%, cal_test={accuracy_score(y_te, pred_rbf_cal)*100:.2f}%", flush=True)

    # 2. Cosine Kernel SVM (tuned over C x class_weight on [0,1] features)
    K_cos_tr = cosine_similarity(X_tr, X_tr)
    K_cos_te = cosine_similarity(X_te, X_tr)
    cos_splits = list(skf_tr.split(X_tr, y_tr))
    best_cos_cv, best_cos_cfg = -1.0, None
    C_cos_vals = [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0]
    for C_val in C_cos_vals:
        for cw in [None, "balanced"]:
            scores = []
            for itr, iva in cos_splits:
                clf = SVC(kernel="precomputed", C=C_val, class_weight=cw, random_state=42)
                clf.fit(K_cos_tr[np.ix_(itr, itr)], y_tr[itr])
                scores.append(accuracy_score(y_tr[iva], clf.predict(K_cos_tr[np.ix_(iva, itr)])))
            sc = float(np.mean(scores))
            if sc > best_cos_cv:
                best_cos_cv = sc
                best_cos_cfg = {"C": C_val, "class_weight": cw}
    cos_clf = SVC(kernel="precomputed", **best_cos_cfg, random_state=42).fit(K_cos_tr, y_tr)
    pred_cos = cos_clf.predict(K_cos_te)
    cos_cal = CalibratedClassifierCV(
        SVC(kernel=cosine_similarity, **best_cos_cfg, random_state=42), cv=3, method="isotonic"
    ).fit(X_tr, y_tr)
    pred_cos_cal = cos_cal.predict(X_te)
    proba_cos_cal = cos_cal.predict_proba(X_te)
    print(f"  Cosine SVM: best={best_cos_cfg}, cv={best_cos_cv*100:.2f}%, "
          f"uncal_test={accuracy_score(y_te, pred_cos)*100:.2f}%, cal_test={accuracy_score(y_te, pred_cos_cal)*100:.2f}%", flush=True)

    # 3. Periodic (ExpSineSquared) Kernel SVM - 400 configs (5 C x 10 length_scale x 4 periodicity x 2 class_weight = 400)
    ls_vals = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    per_vals = [0.5, 1.0, float(np.pi), float(2 * np.pi)]
    C_per_vals = [1.0, 5.0, 10.0, 50.0, 100.0]
    best_per_cv, best_per_cfg = -1.0, None
    best_per_Ktr, best_per_Kte = None, None
    for ls in ls_vals:
        for per in per_vals:
            kern = ExpSineSquared(length_scale=ls, periodicity=per)
            Ktr_p = kern(X_tr, X_tr)
            for C_val in C_per_vals:
                for cw in [None, "balanced"]:
                    scores = []
                    for itr, iva in cos_splits:
                        clf = SVC(kernel="precomputed", C=C_val, class_weight=cw, random_state=42)
                        clf.fit(Ktr_p[np.ix_(itr, itr)], y_tr[itr])
                        scores.append(accuracy_score(y_tr[iva], clf.predict(Ktr_p[np.ix_(iva, itr)])))
                    sc = float(np.mean(scores))
                    if sc > best_per_cv:
                        best_per_cv = sc
                        best_per_cfg = {"length_scale": ls, "periodicity": round(per, 4), "C": C_val, "class_weight": cw}
                        best_per_Ktr = Ktr_p
    kern_win = ExpSineSquared(length_scale=best_per_cfg["length_scale"], periodicity=best_per_cfg["periodicity"])
    best_per_Kte = kern_win(X_te, X_tr)
    per_clf = SVC(kernel="precomputed", C=best_per_cfg["C"], class_weight=best_per_cfg["class_weight"], random_state=42).fit(best_per_Ktr, y_tr)
    pred_per = per_clf.predict(best_per_Kte)
    per_cal = CalibratedClassifierCV(
        SVC(kernel=kern_win, C=best_per_cfg["C"], class_weight=best_per_cfg["class_weight"], random_state=42),
        cv=3, method="isotonic"
    ).fit(X_tr, y_tr)
    pred_per_cal = per_cal.predict(X_te)
    proba_per_cal = per_cal.predict_proba(X_te)
    print(f"  400-cfg Periodic SVM: best={best_per_cfg}, cv={best_per_cv*100:.2f}%, "
          f"uncal_test={accuracy_score(y_te, pred_per)*100:.2f}%, cal_test={accuracy_score(y_te, pred_per_cal)*100:.2f}%", flush=True)

    # 4. Compare all models on Holdout with Exact McNemar & Holm-Bonferroni
    svm_def = joblib.load(ROOT / "backend" / "models" / "svm_model.pkl")
    pred_svm_def = svm_def.predict(X_te)

    rf = RandomForestClassifier(n_estimators=500, max_depth=None, class_weight="balanced", random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    pred_rf = rf.predict(X_te)

    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, verbosity=0, n_jobs=-1).fit(X_tr, y_tr)
    pred_xgb = xgb.predict(X_te)

    lgbm = LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=42, verbose=-1, n_jobs=-1).fit(X_tr, y_tr)
    pred_lgbm = lgbm.predict(X_te)

    sv_tr_nest = np.load(SV_CACHE / "sv_minmax_0pi_reps1_full_train.npz", allow_pickle=True)["sv"]
    sv_te_nest = np.load(SV_CACHE / "sv_minmax_0pi_reps1_full_test.npz", allow_pickle=True)["sv"]
    K_tr_nest = build_kernel(sv_tr_nest)
    K_te_nest = build_kernel(sv_te_nest, sv_tr_nest)
    qsvc_nest = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(K_tr_nest, y_tr)
    pred_qn = qsvc_nest.predict(K_te_nest)

    # Pegasos predictions
    sv_tr_p = np.load(ROOT / "data/sv_train_pegasos.npz", allow_pickle=True)["sv_train"]
    sv_te_p = np.load(ROOT / "data/sv_test_pegasos.npz", allow_pickle=True)["sv_test"]
    K_te_p = build_kernel(sv_te_p, sv_tr_p)
    from src.quantum.train_pegasos import CLASS_PAIRS
    peg_models = {(c1, c2): joblib.load(ROOT / f"backend/models/pegasos_{c1}_{c2}.pkl") for c1, c2 in CLASS_PAIRS}
    pred_peg = []
    for i in range(len(X_te)):
        def _n(c1, c2, _i=i):
            m = peg_models[(c1, c2)]
            return c1 if m.predict(K_te_p[_i, m.train_indices_].reshape(1, -1))[0] == -1 else c2
        p01, p23 = _n(0, 1), _n(2, 3)
        pred_peg.append((_n(0, 2) if p23 == 2 else _n(0, 3)) if p01 == 0 else (_n(1, 2) if p23 == 2 else _n(1, 3)))
    pred_peg = np.array(pred_peg)

    holdout_new = {
        "RBF_SVM_400_uncal": {
            "best_params": gs_rbf.best_params_,
            "cv_acc": round(float(gs_rbf.best_score_ * 100), 2),
            "acc": round(float(accuracy_score(y_te, pred_rbf_uncal) * 100), 2),
            "ci_95": boot_ci_acc(y_te, pred_rbf_uncal),
            "macro_f1": round(float(f1_score(y_te, pred_rbf_uncal, average="macro")), 4),
        },
        "RBF_SVM_400_cal": {
            "best_params": gs_rbf.best_params_,
            "cv_acc": round(float(gs_rbf.best_score_ * 100), 2),
            "acc": round(float(accuracy_score(y_te, pred_rbf_cal) * 100), 2),
            "ci_95": boot_ci_acc(y_te, pred_rbf_cal),
            "macro_f1": round(float(f1_score(y_te, pred_rbf_cal, average="macro")), 4),
            "macro_auc": round(float(roc_auc_score(y_te, proba_rbf_cal, multi_class="ovr", average="macro")), 4),
        },
        "Cosine_SVM_uncal": {
            "best_params": best_cos_cfg,
            "cv_acc": round(float(best_cos_cv * 100), 2),
            "acc": round(float(accuracy_score(y_te, pred_cos) * 100), 2),
            "ci_95": boot_ci_acc(y_te, pred_cos),
            "macro_f1": round(float(f1_score(y_te, pred_cos, average="macro")), 4),
        },
        "Cosine_SVM_cal": {
            "best_params": best_cos_cfg,
            "cv_acc": round(float(best_cos_cv * 100), 2),
            "acc": round(float(accuracy_score(y_te, pred_cos_cal) * 100), 2),
            "ci_95": boot_ci_acc(y_te, pred_cos_cal),
            "macro_f1": round(float(f1_score(y_te, pred_cos_cal, average="macro")), 4),
            "macro_auc": round(float(roc_auc_score(y_te, proba_cos_cal, multi_class="ovr", average="macro")), 4),
        },
        "Periodic_SVM_400_uncal": {
            "best_params": best_per_cfg,
            "cv_acc": round(float(best_per_cv * 100), 2),
            "acc": round(float(accuracy_score(y_te, pred_per) * 100), 2),
            "ci_95": boot_ci_acc(y_te, pred_per),
            "macro_f1": round(float(f1_score(y_te, pred_per, average="macro")), 4),
        },
        "Periodic_SVM_400_cal": {
            "best_params": best_per_cfg,
            "cv_acc": round(float(best_per_cv * 100), 2),
            "acc": round(float(accuracy_score(y_te, pred_per_cal) * 100), 2),
            "ci_95": boot_ci_acc(y_te, pred_per_cal),
            "macro_f1": round(float(f1_score(y_te, pred_per_cal, average="macro")), 4),
            "macro_auc": round(float(roc_auc_score(y_te, proba_per_cal, multi_class="ovr", average="macro")), 4),
        },
    }

    # McNemar vs 7 independent classical baselines + Pegasos
    comparisons = {
        "SVM_default": pred_svm_def,
        "RBF_SVM_400_cal": pred_rbf_cal,
        "RBF_SVM_400_uncal": pred_rbf_uncal,
        "Periodic_SVM_400_cal": pred_per_cal,
        "Periodic_SVM_400_uncal": pred_per,
        "Cosine_SVM_cal": pred_cos_cal,
        "Cosine_SVM_uncal": pred_cos,
        "RF_500": pred_rf,
        "XGBoost": pred_xgb,
        "LightGBM": pred_lgbm,
        "Pegasos_QSVC": pred_peg,
    }
    mcnemars = {name: mcnemar_stats(pred_qn, pr, y_te) for name, pr in comparisons.items()}
    # Holm across the 7 independent classical baselines (cal kernels + trees + default SVM)
    indep_keys = ["SVM_default", "RBF_SVM_400_cal", "Periodic_SVM_400_cal", "Cosine_SVM_cal", "RF_500", "XGBoost", "LightGBM"]
    holm_indep = holm_adjust({k: mcnemars[k]["p_exact"] for k in indep_keys})
    for k, v in holm_indep.items():
        mcnemars[k]["p_holm_7_classical"] = v

    # 25-fold CV for Cosine SVM and Periodic SVM (plus 400-cfg RBF SVM? Let's run Cosine & Periodic + 400-cfg RBF fast)
    print("  Running 25-fold (5x5) CV for Cosine and Periodic SVMs...", flush=True)
    K_cos_all = cosine_similarity(X_all, X_all)
    # Precompute Periodic kernel matrices on X_all for a compact fast inner grid matching CV
    per_grid_small = [(ls, per) for ls in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0] for per in [0.5, 1.0, float(np.pi), float(2 * np.pi)]]
    K_per_bank = {(ls, round(per, 4)): ExpSineSquared(length_scale=ls, periodicity=per)(X_all, X_all) for ls, per in per_grid_small}

    cv_cos_accs, cv_cos_f1s = [], []
    cv_per_accs, cv_per_f1s = [], []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_i, va_i in skf.split(X_all, y_all):
            ytr_f, yva_f = y_all[tr_i], y_all[va_i]
            in_splits = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X_all[tr_i], ytr_f))

            # Cosine inner CV
            b_sc, b_cfg = -1.0, None
            K_c_tr = K_cos_all[np.ix_(tr_i, tr_i)]
            for C_val in [1.0, 10.0, 50.0, 100.0, 500.0]:
                for cw in [None, "balanced"]:
                    sc = np.mean([
                        accuracy_score(ytr_f[ia], SVC(kernel="precomputed", C=C_val, class_weight=cw, random_state=seed).fit(K_c_tr[np.ix_(it, it)], ytr_f[it]).predict(K_c_tr[np.ix_(ia, it)]))
                        for it, ia in in_splits
                    ])
                    if sc > b_sc:
                        b_sc, b_cfg = sc, (C_val, cw)
            p_c = CalibratedClassifierCV(
                SVC(kernel=cosine_similarity, C=b_cfg[0], class_weight=b_cfg[1], random_state=seed), cv=3, method="isotonic"
            ).fit(X_all[tr_i], ytr_f).predict(X_all[va_i])
            cv_cos_accs.append(round(accuracy_score(yva_f, p_c) * 100, 2))
            cv_cos_f1s.append(round(f1_score(yva_f, p_c, average="macro") * 100, 2))

            # Periodic inner CV
            bp_sc, bp_cfg = -1.0, None
            for kname, K_p_all in K_per_bank.items():
                K_p_tr = K_p_all[np.ix_(tr_i, tr_i)]
                for C_val in [1.0, 5.0, 10.0, 50.0, 100.0]:
                    sc = np.mean([
                        accuracy_score(ytr_f[ia], SVC(kernel="precomputed", C=C_val, class_weight="balanced", random_state=seed).fit(K_p_tr[np.ix_(it, it)], ytr_f[it]).predict(K_p_tr[np.ix_(ia, it)]))
                        for it, ia in in_splits
                    ])
                    if sc > bp_sc:
                        bp_sc, bp_cfg = sc, (kname, C_val)
            K_p_win = K_per_bank[bp_cfg[0]]
            kern_cv_win = ExpSineSquared(length_scale=bp_cfg[0][0], periodicity=bp_cfg[0][1])
            p_p = CalibratedClassifierCV(
                SVC(kernel=kern_cv_win, C=bp_cfg[1], class_weight="balanced", random_state=seed), cv=3, method="isotonic"
            ).fit(X_all[tr_i], ytr_f).predict(X_all[va_i])
            cv_per_accs.append(round(accuracy_score(yva_f, p_p) * 100, 2))
            cv_per_f1s.append(round(f1_score(yva_f, p_p, average="macro") * 100, 2))

    v15 = json.loads((ROOT / "results/journal/v15_part1_stats_cv.json").read_text())
    qn_cv_accs = v15["cv_summary"]["QSVC_nested"]["accs"]

    cv_new = {
        "Cosine_SVM": {
            "mean_acc": round(float(np.mean(cv_cos_accs)), 2),
            "std_acc": round(float(np.std(cv_cos_accs, ddof=1)), 2),
            "mean_f1": round(float(np.mean(cv_cos_f1s)), 2),
            "nb_vs_qsvc_nested": nb_ttest(qn_cv_accs, cv_cos_accs),
            "accs": cv_cos_accs,
        },
        "Periodic_SVM": {
            "mean_acc": round(float(np.mean(cv_per_accs)), 2),
            "std_acc": round(float(np.std(cv_per_accs, ddof=1)), 2),
            "mean_f1": round(float(np.mean(cv_per_f1s)), 2),
            "nb_vs_qsvc_nested": nb_ttest(qn_cv_accs, cv_per_accs),
            "accs": cv_per_accs,
        },
    }
    print(f"  25-fold Cosine SVM: {cv_new['Cosine_SVM']['mean_acc']} +/- {cv_new['Cosine_SVM']['std_acc']}% (p_NB={cv_new['Cosine_SVM']['nb_vs_qsvc_nested']['p_nb']:.4g})")
    print(f"  25-fold Periodic SVM: {cv_new['Periodic_SVM']['mean_acc']} +/- {cv_new['Periodic_SVM']['std_acc']}% (p_NB={cv_new['Periodic_SVM']['nb_vs_qsvc_nested']['p_nb']:.4g})")

    return {"holdout": holdout_new, "mcnemars": mcnemars, "cv_25": cv_new}


def run_ablation_cv(X_tr, X_te, y_tr, y_te, X_all, y_all):
    print("\n=== PART 2: Unbiased Training-CV & 25-Fold Repeated-CV Circuit Ablation ===", flush=True)
    scaler = joblib.load(ROOT / "backend" / "models" / "minmax_scaler.pkl")
    X_all_raw = scaler.inverse_transform(X_all)
    X_all_l2 = normalize(X_all, norm="l2")
    X_all_01 = X_all.copy()
    X_all_0pi = X_all * np.pi
    X_all_02pi = X_all * (2.0 * np.pi)

    configs = [
        # Scaling sweep (circular, reps=2)
        ("scale_raw", "raw", X_all_raw, 2, "circular", "circular"),
        ("scale_l2", "l2_norm", X_all_l2, 2, "circular", "circular"),
        ("scale_01", "minmax_01", X_all_01, 2, "circular", "circular"),
        ("scale_0pi", "minmax_0pi", X_all_0pi, 2, "circular", "circular"),
        ("scale_02pi", "minmax_02pi", X_all_02pi, 2, "circular", "circular"),
        # Topology sweep ([0,pi], reps=2)
        ("topo_linear", "minmax_0pi", X_all_0pi, 2, "linear", "linear"),
        ("topo_pairwise", "minmax_0pi", X_all_0pi, 2, "pairwise", "pairwise"),
        ("topo_full", "minmax_0pi", X_all_0pi, 2, "full", "full"),
        ("topo_sca", "minmax_0pi", X_all_0pi, 2, "sca", "sca"),
        # Factorial missing cells ([0,1] x linear/full)
        ("fact_01_linear", "minmax_01", X_all_01, 2, "linear", "linear"),
        ("fact_01_full", "minmax_01", X_all_01, 2, "full", "full"),
        # Depth sweep ([0,pi], circular)
        ("reps_1", "minmax_0pi", X_all_0pi, 1, "circular", "circular"),
        ("reps_3", "minmax_0pi", X_all_0pi, 3, "circular", "circular"),
        ("reps_4", "minmax_0pi", X_all_0pi, 4, "circular", "circular"),
        # Nested winner ([0,pi], full, reps=1)
        ("nested_winner", "minmax_0pi", X_all_0pi, 1, "full", "full"),
    ]

    skf_5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_splits = list(skf_5.split(X_tr, y_tr))

    cv25_splits = []
    for seed in SEEDS:
        for tr_i, va_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X_all, y_all):
            cv25_splits.append((seed, tr_i, va_i))

    ablation_cv = {}
    cv25_accs_map = {}

    for cname, tag, X_enc, reps, ent_label, ent_q in configs:
        sv_all = get_or_compute_sv_all(tag, X_enc, reps, ent_q)
        K_all = build_kernel(sv_all)
        K_tr = K_all[:742, :742]
        K_te_tr = K_all[742:, :742]

        # Test-set accuracy (for cross-checking against existing JSONs)
        clf_te = SVC(kernel="precomputed", C=5.0, random_state=42).fit(K_tr, y_tr)
        acc_test = round(float(accuracy_score(y_te, clf_te.predict(K_te_tr)) * 100), 2)

        # 5-fold CV strictly inside training set (N=742)
        tr_cv_scores = []
        for itr, iva in train_splits:
            clf_in = SVC(kernel="precomputed", C=5.0, random_state=42)
            clf_in.fit(K_tr[np.ix_(itr, itr)], y_tr[itr])
            tr_cv_scores.append(accuracy_score(y_tr[iva], clf_in.predict(K_tr[np.ix_(iva, itr)])) * 100.0)

        # 25-fold repeated CV across all 928 scans
        r25_scores = []
        for seed, tr_i, va_i in cv25_splits:
            clf_25 = SVC(kernel="precomputed", C=5.0, random_state=seed)
            clf_25.fit(K_all[np.ix_(tr_i, tr_i)], y_all[tr_i])
            r25_scores.append(accuracy_score(y_all[va_i], clf_25.predict(K_all[np.ix_(va_i, tr_i)])) * 100.0)

        cv25_accs_map[cname] = r25_scores
        ablation_cv[cname] = {
            "encoding": tag,
            "entanglement": ent_label,
            "reps": reps,
            "C": 5.0,
            "test_acc": acc_test,
            "train_5fold_mean": round(float(np.mean(tr_cv_scores)), 2),
            "train_5fold_std": round(float(np.std(tr_cv_scores, ddof=1)), 2),
            "cv25_mean": round(float(np.mean(r25_scores)), 2),
            "cv25_std": round(float(np.std(r25_scores, ddof=1)), 2),
        }
        print(f"  {cname:<16s} | test={acc_test:5.2f}% | train5CV={ablation_cv[cname]['train_5fold_mean']:5.2f}+-{ablation_cv[cname]['train_5fold_std']:4.2f}% | 25CV={ablation_cv[cname]['cv25_mean']:5.2f}+-{ablation_cv[cname]['cv25_std']:4.2f}%", flush=True)

    # Nadeau-Bengio paired tests on 25-fold CV for factorial cells
    nb_ablation = {
        "0pi_circ_vs_01_circ": nb_ttest(cv25_accs_map["scale_0pi"], cv25_accs_map["scale_01"]),
        "0pi_lin_vs_01_lin": nb_ttest(cv25_accs_map["topo_linear"], cv25_accs_map["fact_01_linear"]),
        "0pi_circ_vs_0pi_lin": nb_ttest(cv25_accs_map["scale_0pi"], cv25_accs_map["topo_linear"]),
        "0pi_circ_vs_0pi_full": nb_ttest(cv25_accs_map["scale_0pi"], cv25_accs_map["topo_full"]),
        "01_circ_vs_01_lin": nb_ttest(cv25_accs_map["scale_01"], cv25_accs_map["fact_01_linear"]),
        "0pi_circ_vs_01_lin": nb_ttest(cv25_accs_map["scale_0pi"], cv25_accs_map["fact_01_linear"]),
    }
    print("\n  Nadeau-Bengio Factorial Comparisons (25-fold CV):")
    for k, v in nb_ablation.items():
        print(f"    {k:<22s}: diff={v['diff_mean']:+.2f} pp, t_nb={v['t_nb']}, p_nb={v['p_nb']:.4g}, wins={v['wins']}/25")

    return {"cells": ablation_cv, "nb_factorial": nb_ablation}


def main():
    t0 = time.time()
    d = np.load(ROOT / "data" / "features_9d.npz")
    X_tr, X_te = d["train_features"], d["test_features"]
    y_tr, y_te = d["y_train"], d["y_test"]
    X_all = np.vstack([X_tr, X_te])
    y_all = np.concatenate([y_tr, y_te])

    p1 = run_classical_kernels(X_tr, X_te, y_tr, y_te, X_all, y_all)
    p2 = run_ablation_cv(X_tr, X_te, y_tr, y_te, X_all, y_all)

    out = {
        "classical_kernels": p1,
        "ablation_cv": p2,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_file = OUT / "crc_experiments.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"\nSaved all CRC experiment results -> {out_file} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
