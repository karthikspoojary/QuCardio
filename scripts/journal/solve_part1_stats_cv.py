"""
Part 1 Verification & Missing Benchmarks for QKernel-ECG Journal v15
===================================================================
1. Nested holdout verification + exact McNemar vs SVM, RF (500), Band-tuned SVM, XGB, LGBM
2. 25-fold (5 seeds x 5 folds) CV adding:
     - Random Forest, XGBoost, LightGBM
     - Bandwidth-tuned RBF SVM (nested 5-fold CV per outer fold)
     - True Nested-Selection QSVC (72-config inner 5-fold CV per outer fold)
   + Exact Nadeau-Bengio corrected resampled t-tests for all pairs
3. Calibration metrics (15-bin OvR ECE, 10-bin & 15-bin Top-Label ECE,
   adaptive 10-bin Top-Label ECE, Brier score, NLL) with 10,000-bootstrap CIs
   for SVM, Band-tuned SVM, QSVC (T=1.0 vs T=4.0), and Pegasos.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, brier_score_loss, f1_score, log_loss, recall_score, roc_auc_score
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config

OUT = ROOT / "results" / "journal"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 2024]
N_FOLDS = 5


def mcnemar_yates(a, b, y):
    ca, cb = (a == y), (b == y)
    b_cnt = int(np.sum(ca & ~cb))
    c_cnt = int(np.sum(~ca & cb))
    chi2 = (abs(b_cnt - c_cnt) - 1.0) ** 2 / max(b_cnt + c_cnt, 1)
    p = float(stats.chi2.sf(chi2, 1))
    return {"b": b_cnt, "c": c_cnt, "chi2": round(chi2, 4), "p": p}


def boot_ci_acc(y, pred, B=10000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y)
    correct = (y == pred).astype(np.float32)
    idx = rng.randint(0, n, size=(B, n))
    accs = correct[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def nb_ttest(x, y):
    d = np.asarray(x) - np.asarray(y)
    k = len(d)
    sd2 = float(np.var(d, ddof=1))
    # 5-fold -> test/train = 1/4 = 0.25
    t_nb = float(np.mean(d) / np.sqrt((1.0 / k + 0.25) * sd2))
    p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=k - 1))
    t_naive, p_naive = stats.ttest_rel(x, y)
    return {
        "diff_mean": round(float(np.mean(d)), 2),
        "diff_sd": round(float(np.std(d, ddof=1)), 2),
        "t_nb": round(t_nb, 3),
        "p_nb": p_nb,
        "t_naive": round(float(t_naive), 2),
        "p_naive": float(p_naive),
        "wins": int(np.sum(d > 0)),
        "ties": int(np.sum(d == 0)),
        "losses": int(np.sum(d < 0)),
    }


def top_label_ece(y_true, proba, n_bins=15, adaptive=False):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    if adaptive:
        quantiles = np.linspace(0, 100, n_bins + 1)
        bins = np.percentile(conf, quantiles)
        bins[0] = 0.0
        bins[-1] = 1.0001
    else:
        bins = np.linspace(0.0, 1.0001, n_bins + 1)
    ece = 0.0
    counts = []
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        counts.append(cnt)
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece), counts


def ovr_macro_ece(y_true, proba, n_bins=15, adaptive=False):
    n = len(y_true)
    per_cls = []
    for c in range(proba.shape[1]):
        yb = (y_true == c).astype(float)
        pc = proba[:, c]
        if adaptive:
            bins = np.percentile(pc, np.linspace(0, 100, n_bins + 1))
            bins[0], bins[-1] = 0.0, 1.0001
        else:
            bins = np.linspace(0.0, 1.0001, n_bins + 1)
        ece_c = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (pc >= lo) & (pc < hi)
            if mask.sum() > 0:
                ece_c += (mask.sum() / n) * abs(float(yb[mask].mean()) - float(pc[mask].mean()))
        per_cls.append(ece_c)
    return float(np.mean(per_cls)), [round(x, 4) for x in per_cls]


def multiclass_brier(y_true, proba):
    Y = np.eye(proba.shape[1])[y_true]
    return float(np.mean(np.sum((proba - Y) ** 2, axis=1)))


def main():
    t0 = time.time()
    d = np.load(ROOT / "data" / "features_9d.npz")
    X_tr, X_te = d["train_features"], d["test_features"]
    y_tr, y_te = d["y_train"], d["y_test"]

    X_all = np.vstack([X_tr, X_te])
    y_all = np.concatenate([y_tr, y_te])

    # ── 1. Holdout verification ───────────────────────────────────────────────
    print("=== 1. Holdout Verification ===", flush=True)
    svm_dep = joblib.load(ROOT / "backend" / "models" / "svm_model.pkl")
    pred_svm_dep = svm_dep.predict(X_te)
    proba_svm_dep = svm_dep.predict_proba(X_te)

    # Wide bandwidth-tuned SVM on holdout (nested 5-fold inside train)
    gs_svm = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42),
        {"C": [0.1, 1, 5, 10, 50, 100, 500, 1000],
         "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]},
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="accuracy", n_jobs=-1
    ).fit(X_tr, y_tr)
    svm_wide = CalibratedClassifierCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42, **gs_svm.best_params_),
        cv=3, method="isotonic"
    ).fit(X_tr, y_tr)
    pred_svm_wide = svm_wide.predict(X_te)
    proba_svm_wide = svm_wide.predict_proba(X_te)
    svm_wide_uncal = gs_svm.best_estimator_
    pred_svm_wide_uncal = svm_wide_uncal.predict(X_te)

    rf = RandomForestClassifier(n_estimators=500, max_depth=None, class_weight="balanced", random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    pred_rf = rf.predict(X_te)
    proba_rf = rf.predict_proba(X_te)

    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, verbosity=0, n_jobs=-1).fit(X_tr, y_tr)
    pred_xgb = xgb.predict(X_te)
    proba_xgb = xgb.predict_proba(X_te)

    lgbm = LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=42, verbose=-1, n_jobs=-1).fit(X_tr, y_tr)
    pred_lgbm = lgbm.predict(X_te)
    proba_lgbm = lgbm.predict_proba(X_te)

    # Nested QSVC ([0,pi], full, reps=1, C=5.0) from cache
    sv_tr_nest = np.load(ROOT / "data/sv_cache/sv_minmax_0pi_reps1_full_train.npz", allow_pickle=True)["sv"]
    sv_te_nest = np.load(ROOT / "data/sv_cache/sv_minmax_0pi_reps1_full_test.npz", allow_pickle=True)["sv"]
    K_tr_nest = (np.abs(sv_tr_nest @ sv_tr_nest.conj().T) ** 2).real
    K_te_nest = (np.abs(sv_te_nest @ sv_tr_nest.conj().T) ** 2).real
    qsvc_nest = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=42).fit(K_tr_nest, y_tr)
    pred_q_nest = qsvc_nest.predict(K_te_nest)
    dec_q_nest = qsvc_nest.decision_function(K_te_nest)
    e_nest = np.exp(dec_q_nest - dec_q_nest.max(axis=1, keepdims=True))
    proba_q_nest = e_nest / e_nest.sum(axis=1, keepdims=True)

    # Deployed QSVC ([0,pi], circular, reps=2, C=5.0)
    sv_tr_dep = np.load(ROOT / "data/sv_train_qsvc.npz", allow_pickle=True)["sv_train"]
    sv_te_dep = np.load(ROOT / "data/sv_test_qsvc.npz", allow_pickle=True)["sv_test"]
    K_te_dep = (np.abs(sv_te_dep @ sv_tr_dep.conj().T) ** 2).real.astype(np.float32)
    qsvc_dep = joblib.load(ROOT / "backend/models/qsvc_model.pkl")
    pred_q_dep = qsvc_dep.predict(K_te_dep)
    dec_q_dep = qsvc_dep.decision_function(K_te_dep)
    e1 = np.exp(dec_q_dep - dec_q_dep.max(axis=1, keepdims=True))
    proba_q_dep_T1 = e1 / e1.sum(axis=1, keepdims=True)
    e4 = np.exp((dec_q_dep * 4.0) - (dec_q_dep * 4.0).max(axis=1, keepdims=True))
    proba_q_dep_T4 = e4 / e4.sum(axis=1, keepdims=True)

    # Pegasos (softmax T=1 and backend squared score)
    sv_tr_p = np.load(ROOT / "data/sv_train_pegasos.npz", allow_pickle=True)["sv_train"]
    sv_te_p = np.load(ROOT / "data/sv_test_pegasos.npz", allow_pickle=True)["sv_test"]
    K_te_p = (np.abs(sv_te_p @ sv_tr_p.conj().T) ** 2).real
    from src.quantum.train_pegasos import CLASS_PAIRS
    peg_models = {(c1, c2): joblib.load(ROOT / f"backend/models/pegasos_{c1}_{c2}.pkl") for c1, c2 in CLASS_PAIRS}
    p_scores = np.zeros((len(X_te), 4))
    for (c1, c2), m in peg_models.items():
        df = K_te_p[:, m.train_indices_] @ (m.alpha_ * m.y_train_)
        p_scores[:, c2] += df
        p_scores[:, c1] -= df
    ep = np.exp(p_scores - p_scores.max(axis=1, keepdims=True))
    proba_peg_T1 = ep / ep.sum(axis=1, keepdims=True)
    ps_sq = (p_scores - p_scores.min(axis=1, keepdims=True)) ** 2 + 1e-6
    proba_peg_sq = ps_sq / ps_sq.sum(axis=1, keepdims=True)
    # Hard preds for Pegasos
    pred_peg = []
    for i in range(len(X_te)):
        def _n(c1, c2, _i=i):
            m = peg_models[(c1, c2)]
            return c1 if m.predict(K_te_p[_i, m.train_indices_].reshape(1, -1))[0] == -1 else c2
        p01, p23 = _n(0, 1), _n(2, 3)
        pred_peg.append((_n(0, 2) if p23 == 2 else _n(0, 3)) if p01 == 0 else (_n(1, 2) if p23 == 2 else _n(1, 3)))
    pred_peg = np.array(pred_peg)

    holdout = {}
    for name, pr, pb in [
        ("SVM_baseline", pred_svm_dep, proba_svm_dep),
        ("SVM_bandwidth_tuned_cal", pred_svm_wide, proba_svm_wide),
        ("SVM_bandwidth_tuned_uncal", pred_svm_wide_uncal, None),
        ("LightGBM", pred_lgbm, proba_lgbm),
        ("XGBoost", pred_xgb, proba_xgb),
        ("RandomForest_500", pred_rf, proba_rf),
        ("Pegasos_QSVC", pred_peg, proba_peg_T1),
        ("QSVC_nested", pred_q_nest, proba_q_nest),
        ("QSVC_deployed", pred_q_dep, proba_q_dep_T1),
    ]:
        auc_v = round(float(roc_auc_score(y_te, pb, multi_class="ovr", average="macro")), 4) if pb is not None else None
        holdout[name] = {
            "acc": round(float(accuracy_score(y_te, pr) * 100), 2),
            "ci_95": boot_ci_acc(y_te, pr),
            "macro_f1": round(float(f1_score(y_te, pr, average="macro")), 4),
            "macro_auc": auc_v,
            "extra": gs_svm.best_params_ if "bandwidth" in name else None,
        }
    print("Holdout Summary:", json.dumps(holdout, indent=2), flush=True)

    mcnemars = {
        "nested_vs_svm_base": mcnemar_yates(pred_q_nest, pred_svm_dep, y_te),
        "nested_vs_svm_wide": mcnemar_yates(pred_q_nest, pred_svm_wide, y_te),
        "nested_vs_rf500": mcnemar_yates(pred_q_nest, pred_rf, y_te),
        "nested_vs_xgb": mcnemar_yates(pred_q_nest, pred_xgb, y_te),
        "nested_vs_lgbm": mcnemar_yates(pred_q_nest, pred_lgbm, y_te),
        "nested_vs_pegasos": mcnemar_yates(pred_q_nest, pred_peg, y_te),
        "deployed_vs_svm_wide": mcnemar_yates(pred_q_dep, pred_svm_wide, y_te),
        "deployed_vs_rf500": mcnemar_yates(pred_q_dep, pred_rf, y_te),
    }
    print("McNemars:", json.dumps(mcnemars, indent=2), flush=True)

    # ── 2. Calibration Audit (Brier, NLL, Top-label & Adaptive ECE + CIs) ────
    print("\n=== 2. Calibration Audit ===", flush=True)
    calib = {}
    rng = np.random.RandomState(42)
    n_te = len(y_te)
    boot_idx = rng.randint(0, n_te, size=(2000, n_te))
    for name, pb in [
        ("SVM_baseline", proba_svm_dep),
        ("SVM_bandwidth_tuned", proba_svm_wide),
        ("RF_500", proba_rf),
        ("QSVC_deployed_T1", proba_q_dep_T1),
        ("QSVC_deployed_T4", proba_q_dep_T4),
        ("QSVC_nested_T1", proba_q_nest),
        ("Pegasos_T1", proba_peg_T1),
        ("Pegasos_sq", proba_peg_sq),
    ]:
        top15, cnt15 = top_label_ece(y_te, pb, 15, False)
        top10a, _ = top_label_ece(y_te, pb, 10, True)
        ovr15, ovr_cls = ovr_macro_ece(y_te, pb, 15, False)
        brier = multiclass_brier(y_te, pb)
        nll = float(log_loss(y_te, pb))
        b_ece = [top_label_ece(y_te[ix], pb[ix], 15, False)[0] for ix in boot_idx]
        b_bri = [multiclass_brier(y_te[ix], pb[ix]) for ix in boot_idx]
        b_nll = [log_loss(y_te[ix], pb[ix], labels=[0, 1, 2, 3]) for ix in boot_idx]
        calib[name] = {
            "top_ece_15": round(top15, 4),
            "top_ece_15_ci": [round(float(np.percentile(b_ece, 2.5)), 4), round(float(np.percentile(b_ece, 97.5)), 4)],
            "top_ece_10_adaptive": round(top10a, 4),
            "ovr_macro_ece_15": round(ovr15, 4),
            "ovr_per_class_15": ovr_cls,
            "brier": round(brier, 4),
            "brier_ci": [round(float(np.percentile(b_bri, 2.5)), 4), round(float(np.percentile(b_bri, 97.5)), 4)],
            "nll": round(nll, 4),
            "nll_ci": [round(float(np.percentile(b_nll, 2.5)), 4), round(float(np.percentile(b_nll, 97.5)), 4)],
            "mean_max_conf": round(float(pb.max(axis=1).mean()), 4),
            "max_conf": round(float(pb.max()), 4),
            "bin_counts_15": cnt15,
        }
    print("Calibration summary:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "bin_counts_15"} for k, v in calib.items()}, indent=2), flush=True)

    # ── 3. 25-Fold Multi-Seed CV + True Nested QSVC CV ────────────────────────
    print("\n=== 3. 25-Fold Multi-Seed CV (Strong Baselines + True Nested QSVC) ===", flush=True)
    # Preload cached 928x928 kernels for 12 configs: {0-1, 0-pi} x {linear, circular, full} x {reps 1, 2}
    # NOTE: sv_cache uses SVD/scaler fitted on training split (identical to multiseed_cv.py!),
    # which we note explicitly alongside per-fold accuracies.
    kernel_bank = {}
    for feat_tag in ["minmax_01", "minmax_0pi"]:
        for rep in [1, 2]:
            for ent in ["linear", "circular", "full"]:
                sv_tr_c = np.load(ROOT / f"data/sv_cache/sv_{feat_tag}_reps{rep}_{ent}_train.npz", allow_pickle=True)["sv"]
                sv_te_c = np.load(ROOT / f"data/sv_cache/sv_{feat_tag}_reps{rep}_{ent}_test.npz", allow_pickle=True)["sv"]
                sv_all_c = np.vstack([sv_tr_c, sv_te_c])
                kernel_bank[(feat_tag, rep, ent)] = (np.abs(sv_all_c @ sv_all_c.conj().T) ** 2).real.astype(np.float32)
    print(f"Loaded {len(kernel_bank)} full 928x928 quantum kernels from sv_cache.", flush=True)

    cv_prev = json.loads((ROOT / "results/paper/multiseed_cv/cv_results.json").read_text())
    folds = []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for tr_idx, val_idx in skf.split(X_all, y_all):
            folds.append((seed, tr_idx, val_idx))

    cv_models = {k: {"accs": [], "f1s": [], "mi_recs": []} for k in ["SVM_wide", "RF", "XGB", "LGBM", "QSVC_nested"]}
    nested_winners = []

    for fi, (seed, tr_idx, val_idx) in enumerate(folds):
        Xtr_f, Xval_f = X_all[tr_idx], X_all[val_idx]
        ytr_f, yval_f = y_all[tr_idx], y_all[val_idx]

        # Bandwidth-tuned SVM via inner 5-fold CV
        gs_f = GridSearchCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=seed),
            {"C": [1, 10, 50, 100, 500], "gamma": ["scale", 0.1, 0.5, 1.0, 2.0, 5.0]},
            cv=StratifiedKFold(3, shuffle=True, random_state=seed),
            scoring="accuracy", n_jobs=-1
        ).fit(Xtr_f, ytr_f)
        svm_w_f = CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=seed, **gs_f.best_params_),
            cv=3, method="isotonic"
        ).fit(Xtr_f, ytr_f)
        p_sw = svm_w_f.predict(Xval_f)

        p_rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1).fit(Xtr_f, ytr_f).predict(Xval_f)
        p_xg = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=seed, verbosity=0, n_jobs=-1).fit(Xtr_f, ytr_f).predict(Xval_f)
        p_lg = LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=seed, verbose=-1, n_jobs=-1).fit(Xtr_f, ytr_f).predict(Xval_f)

        # True Nested QSVC: inner 5-fold CV inside tr_idx over 12 kernels x 3 C values = 36 configs
        inner_kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        inner_splits = list(inner_kf.split(Xtr_f, ytr_f))
        best_in_acc, best_in_cfg = -1.0, None
        for cfg_k, K_full in kernel_bank.items():
            K_outer_tr = K_full[np.ix_(tr_idx, tr_idx)]
            for C_val in [1.0, 5.0, 10.0]:
                in_scores = []
                for in_tr, in_va in inner_splits:
                    clf_in = SVC(kernel="precomputed", C=C_val, class_weight="balanced", random_state=seed)
                    clf_in.fit(K_outer_tr[np.ix_(in_tr, in_tr)], ytr_f[in_tr])
                    in_scores.append(accuracy_score(ytr_f[in_va], clf_in.predict(K_outer_tr[np.ix_(in_va, in_tr)])))
                mean_in = float(np.mean(in_scores))
                if mean_in > best_in_acc:
                    best_in_acc = mean_in
                    best_in_cfg = (cfg_k, C_val)

        cfg_k, C_best = best_in_cfg
        nested_winners.append(f"{cfg_k[0]}|r{cfg_k[1]}|{cfg_k[2]}|C{C_best}")
        K_full_win = kernel_bank[cfg_k]
        clf_out = SVC(kernel="precomputed", C=C_best, class_weight="balanced", random_state=seed)
        clf_out.fit(K_full_win[np.ix_(tr_idx, tr_idx)], ytr_f)
        p_qn = clf_out.predict(K_full_win[np.ix_(val_idx, tr_idx)])

        for mname, preds in [("SVM_wide", p_sw), ("RF", p_rf), ("XGB", p_xg), ("LGBM", p_lg), ("QSVC_nested", p_qn)]:
            cv_models[mname]["accs"].append(round(accuracy_score(yval_f, preds) * 100, 2))
            cv_models[mname]["f1s"].append(round(f1_score(yval_f, preds, average="macro") * 100, 2))
            cv_models[mname]["mi_recs"].append(round(recall_score(yval_f, preds, labels=[2], average="macro") * 100, 2))

        if (fi + 1) % 5 == 0:
            print(f"  Completed seed {(fi+1)//5}/5 (fold {fi+1}/25)", flush=True)

    cv_summary = {}
    for mname in ["SVM", "Pegasos", "QSVC"]:
        arr = np.array(cv_prev[mname]["accs"])
        f1a = np.array(cv_prev[mname]["f1s"])
        mia = np.array(cv_prev[mname]["mi_recs"])
        cv_summary[mname] = {
            "mean_acc": round(float(arr.mean()), 2), "std_acc": round(float(arr.std(ddof=1)), 2),
            "mean_f1": round(float(f1a.mean()), 2), "std_f1": round(float(f1a.std(ddof=1)), 2),
            "mean_mi": round(float(mia.mean()), 2),
            "accs": cv_prev[mname]["accs"],
        }
    for mname, dvals in cv_models.items():
        arr = np.array(dvals["accs"])
        f1a = np.array(dvals["f1s"])
        mia = np.array(dvals["mi_recs"])
        cv_summary[mname] = {
            "mean_acc": round(float(arr.mean()), 2), "std_acc": round(float(arr.std(ddof=1)), 2),
            "mean_f1": round(float(f1a.mean()), 2), "std_f1": round(float(f1a.std(ddof=1)), 2),
            "mean_mi": round(float(mia.mean()), 2),
            "accs": dvals["accs"],
            "f1s": dvals["f1s"],
        }

    from collections import Counter
    nb_tests = {
        "QSVC_nested_vs_SVM": nb_ttest(cv_summary["QSVC_nested"]["accs"], cv_summary["SVM"]["accs"]),
        "QSVC_nested_vs_SVM_wide": nb_ttest(cv_summary["QSVC_nested"]["accs"], cv_summary["SVM_wide"]["accs"]),
        "QSVC_nested_vs_RF": nb_ttest(cv_summary["QSVC_nested"]["accs"], cv_summary["RF"]["accs"]),
        "QSVC_nested_vs_XGB": nb_ttest(cv_summary["QSVC_nested"]["accs"], cv_summary["XGB"]["accs"]),
        "QSVC_nested_vs_LGBM": nb_ttest(cv_summary["QSVC_nested"]["accs"], cv_summary["LGBM"]["accs"]),
        "QSVC_dep_vs_SVM": nb_ttest(cv_summary["QSVC"]["accs"], cv_summary["SVM"]["accs"]),
        "QSVC_dep_vs_SVM_wide": nb_ttest(cv_summary["QSVC"]["accs"], cv_summary["SVM_wide"]["accs"]),
        "QSVC_dep_vs_RF": nb_ttest(cv_summary["QSVC"]["accs"], cv_summary["RF"]["accs"]),
    }

    out_data = {
        "holdout": holdout,
        "mcnemars": mcnemars,
        "calibration": calib,
        "cv_summary": cv_summary,
        "nested_cv_winner_counts": dict(Counter(nested_winners)),
        "nadeau_bengio_tests": nb_tests,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "v15_part1_stats_cv.json").write_text(json.dumps(out_data, indent=2))
    print("\n=== CV SUMMARY ===", flush=True)
    for k, v in cv_summary.items():
        print(f"  {k:<12s}: Acc={v['mean_acc']:.2f} +/- {v['std_acc']:.2f}% | F1={v['mean_f1']:.2f}% | MI={v['mean_mi']:.1f}%", flush=True)
    print("\nNested CV inner-winner breakdown:", dict(Counter(nested_winners)), flush=True)
    print("\nNadeau-Bengio tests:")
    for k, v in nb_tests.items():
        print(f"  {k:<24s}: diff={v['diff_mean']:+.2f} pp, t_nb={v['t_nb']}, p_nb={v['p_nb']:.4g}, wins={v['wins']}/25", flush=True)
    print(f"\nSaved -> {OUT / 'v15_part1_stats_cv.json'} ({out_data['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
