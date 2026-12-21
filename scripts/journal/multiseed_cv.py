"""
Multi-Seed Repeated Stratified CV (All 3 Models) + Learning Curves
===================================================================
Journal addition for QuCardio -- addresses the single-split limitation:
  "All results depend on one 80:20 stratified split."

Method:
  - Runs 5 random seeds x 5-fold stratified CV = 25 evaluations per model for ALL 3 models:
      1. Classical RBF SVM (C=10.0, class_weight='balanced')
      2. QSVC (ZZFeatureMap, circular, reps=2, [0, pi], C=5.0)
      3. Pegasos QSVC (6 binary tuned SGD models + Algorithm 1 tree, linear, reps=2, [0, 1])
  - Uses exact verified cached statevectors (sv_train + sv_test combined)
  - Computes 5-fold learning curve (sample sizes 20%..100%) to diagnose overfitting
  - Reports mean +/- SD and 95% t-CI across all 25 runs

Output:
  results/paper/multiseed_cv/cv_results.json
  results/paper/multiseed_cv/cv_boxplot.png
  results/paper/multiseed_cv/cv_latex.txt
  results/paper/multiseed_cv/learning_curve.json
  results/paper/multiseed_cv/learning_curve.png
"""

import sys
import json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from src.quantum.train_pegasos import PegasosSVMKernel, remap_labels_to_binary, get_binary_indices, CLASS_PAIRS

OUT_DIR = ROOT / 'results' / 'paper' / 'multiseed_cv'
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS   = [42, 123, 456, 789, 2024]
N_FOLDS = 5

# Exact per-pair tuned Pegasos hyperparameters from results/paper/main/pegasos_tuned_results.json
PEGASOS_BEST_PARAMS = {
    (0, 1): (5.0,  3000),
    (0, 2): (10.0, 5000),
    (0, 3): (20.0, 10000),
    (1, 2): (10.0, 2000),
    (1, 3): (10.0, 2000),
    (2, 3): (2.0,  3000),
}


def build_kernel(sv1: np.ndarray, sv2: np.ndarray) -> np.ndarray:
    return (np.abs(np.dot(sv1, sv2.conj().T)) ** 2).real


def eval_pegasos_fold(K_tr: np.ndarray, K_val: np.ndarray,
                      y_tr: np.ndarray, seed: int) -> np.ndarray:
    models = {}
    for c1, c2 in CLASS_PAIRS:
        idx = get_binary_indices(y_tr, c1, c2)
        y_bin = remap_labels_to_binary(y_tr[idx], c1, c2)
        K_sub = K_tr[np.ix_(idx, idx)]
        C_val, tau_val = PEGASOS_BEST_PARAMS[(c1, c2)]
        m = PegasosSVMKernel(C=C_val, num_steps=tau_val, seed=seed)
        m.fit(K_sub, y_bin)
        m.train_indices_ = idx
        models[(c1, c2)] = m

    preds = []
    for i in range(len(K_val)):
        def _node(c1, c2, _i=i):
            m = models[(c1, c2)]
            k_row = K_val[_i, m.train_indices_].reshape(1, -1)
            return c1 if m.predict(k_row)[0] == -1 else c2

        p01 = _node(0, 1)
        p23 = _node(2, 3)
        if p01 == 0:
            preds.append(_node(0, 2) if p23 == 2 else _node(0, 3))
        else:
            preds.append(_node(1, 2) if p23 == 2 else _node(1, 3))
    return np.array(preds)


def run_multiseed_cv():
    print("\n" + "="*65)
    print("MULTI-SEED REPEATED CV (ALL 3 MODELS) -- QuCardio Journal Study")
    print(f"Config: {len(SEEDS)} seeds x {N_FOLDS}-fold = {len(SEEDS)*N_FOLDS} runs per model")
    print("="*65)

    data = np.load(ROOT / 'data' / 'features_9d.npz')
    X_all = np.vstack([data['train_features'], data['test_features']])
    y_all = np.concatenate([data['y_train'], data['y_test']])

    # Verified cached statevectors in identical sample order (742 train + 186 test = 928)
    sv_tr_q = np.load(ROOT / 'data' / 'sv_train_qsvc.npz', allow_pickle=True)['sv_train']
    sv_te_q = np.load(ROOT / 'data' / 'sv_test_qsvc.npz',  allow_pickle=True)['sv_test']
    sv_all_q = np.vstack([sv_tr_q, sv_te_q])

    sv_tr_p = np.load(ROOT / 'data' / 'sv_train_pegasos.npz', allow_pickle=True)['sv_train']
    sv_te_p = np.load(ROOT / 'data' / 'sv_test_pegasos.npz',  allow_pickle=True)['sv_test']
    sv_all_p = np.vstack([sv_tr_p, sv_te_p])

    print("Precomputing full 928x928 quantum kernels...")
    K_all_qsvc = build_kernel(sv_all_q, sv_all_q).astype(np.float32)
    K_all_peg  = build_kernel(sv_all_p, sv_all_p).astype(np.float64)

    all_results = {}
    for model_name in ['SVM', 'QSVC', 'Pegasos']:
        accs, f1s, mi_recs = [], [], []
        for seed in SEEDS:
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            for tr_idx, val_idx in skf.split(X_all, y_all):
                y_tr, y_val = y_all[tr_idx], y_all[val_idx]
                if model_name == 'SVM':
                    clf = SVC(kernel='rbf', C=10.0, gamma='scale', class_weight='balanced', random_state=42)
                    clf.fit(X_all[tr_idx], y_tr)
                    y_pred = clf.predict(X_all[val_idx])
                elif model_name == 'QSVC':
                    K_tr  = K_all_qsvc[np.ix_(tr_idx, tr_idx)]
                    K_val = K_all_qsvc[np.ix_(val_idx, tr_idx)]
                    clf = SVC(kernel='precomputed', C=5.0, random_state=42)
                    clf.fit(K_tr, y_tr)
                    y_pred = clf.predict(K_val)
                else:
                    K_tr  = K_all_peg[np.ix_(tr_idx, tr_idx)]
                    K_val = K_all_peg[np.ix_(val_idx, tr_idx)]
                    y_pred = eval_pegasos_fold(K_tr, K_val, y_tr, seed=seed)

                accs.append(accuracy_score(y_val, y_pred) * 100)
                f1s.append(f1_score(y_val, y_pred, average='macro') * 100)
                mi_recs.append(recall_score(y_val, y_pred, labels=[2], average='macro') * 100)

        n = len(accs)
        ci95 = lambda arr: stats.t.ppf(0.975, df=n-1) * np.std(arr, ddof=1) / np.sqrt(n)
        all_results[model_name] = {
            'accs': [round(float(x), 2) for x in accs],
            'f1s':  [round(float(x), 2) for x in f1s],
            'mi_recs': [round(float(x), 2) for x in mi_recs],
            'mean_acc': round(float(np.mean(accs)), 2),
            'std_acc':  round(float(np.std(accs, ddof=1)), 2),
            'ci_acc':   round(float(ci95(accs)), 2),
            'mean_f1':  round(float(np.mean(f1s)), 2),
            'std_f1':   round(float(np.std(f1s, ddof=1)), 2),
            'ci_f1':    round(float(ci95(f1s)), 2),
            'mean_mi':  round(float(np.mean(mi_recs)), 1),
            'ci_mi':    round(float(ci95(mi_recs)), 1),
        }
        r = all_results[model_name]
        print(f"  {model_name:<8}: Acc = {r['mean_acc']:.2f} +/- {r['std_acc']:.2f}% (95% CI +/-{r['ci_acc']:.2f}) | "
              f"F1 = {r['mean_f1']:.2f} +/- {r['std_f1']:.2f}% | MI-R = {r['mean_mi']:.1f}%")

    # Paired Wilcoxon / t-test across the 25 folds (QSVC vs SVM)
    diff = np.array(all_results['QSVC']['accs']) - np.array(all_results['SVM']['accs'])
    t_stat, p_val = stats.ttest_rel(all_results['QSVC']['accs'], all_results['SVM']['accs'])
    wins_q_vs_svm = int(np.sum(diff > 0))
    all_results['paired_stats'] = {
        'qsvc_vs_svm_mean_diff_pp': round(float(np.mean(diff)), 2),
        'qsvc_vs_svm_wins_out_of_25': wins_q_vs_svm,
        'paired_t_stat': round(float(t_stat), 3),
        'paired_p_value': float(p_val),
    }
    print(f"  Paired QSVC vs SVM: +{np.mean(diff):.2f} pp, wins {wins_q_vs_svm}/25, t={t_stat:.2f}, p={p_val:.2e}")

    (OUT_DIR / 'cv_results.json').write_text(json.dumps(all_results, indent=2))

    # Boxplot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    models = ['SVM', 'Pegasos', 'QSVC']
    colors = {'SVM': '#aec7e8', 'Pegasos': '#ffbb78', 'QSVC': '#1f77b4'}
    for ax, (metric, label) in zip(axes, [('accs', 'Accuracy (%)'), ('f1s', 'Macro-F1 (%)')]):
        data_plot = [all_results[m][metric] for m in models]
        bp = ax.boxplot(data_plot, tick_labels=models, patch_artist=True, notch=False)
        for patch, m in zip(bp['boxes'], models):
            patch.set_facecolor(colors[m])
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f'{label} (5 Seeds x 5-Fold = 25 Runs)', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(75, 100)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'cv_boxplot.png', dpi=200, bbox_inches='tight')
    plt.close()

    # LaTeX table
    lines = [
        r"\begin{table}[!t]",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\caption{Repeated Stratified Cross-Validation Across All Three Models ($5\text{ seeds} \times 5\text{ folds} = 25\text{ runs}$; Mean $\pm$ SD [95\% $t$-CI])}",
        r"\label{tab:multiseed_cv}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} & \textbf{MI Recall (\%)} \\",
        r"\midrule",
    ]
    for m in ['SVM', 'Pegasos', 'QSVC']:
        r = all_results[m]
        lo = r['mean_acc'] - r['ci_acc']
        hi = r['mean_acc'] + r['ci_acc']
        acc_s = f"{r['mean_acc']:.2f} $\\pm$ {r['std_acc']:.2f} [{lo:.2f}--{hi:.2f}]"
        f1_s  = f"{r['mean_f1']:.2f} $\\pm$ {r['std_f1']:.2f}"
        mi_s  = f"{r['mean_mi']:.1f} $\\pm$ {r['ci_mi']:.1f}"
        if m == 'QSVC':
            lines.append(f"\\textbf{{QSVC (Tuned)}} & \\textbf{{{acc_s}}} & \\textbf{{{f1_s}}} & \\textbf{{{mi_s}}} \\\\")
        else:
            lbl = "Classical SVM" if m == 'SVM' else "Pegasos QSVC"
            lines.append(f"{lbl} & {acc_s} & {f1_s} & {mi_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / 'cv_latex.txt').write_text("\n".join(lines))

    # ── Learning Curves (Train vs Validation across dataset fractions) ──
    print("\nComputing 5-fold Learning Curves (20% to 100% training size)...")
    fracs = [0.2, 0.4, 0.6, 0.8, 1.0]
    skf_lc = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lc_data = {'fractions': fracs, 'n_train_samples': [], 'SVM': {'train': [], 'val': []}, 'QSVC': {'train': [], 'val': []}}

    splits = list(skf_lc.split(X_all, y_all))
    for frac in fracs:
        svm_tr_s, svm_va_s, q_tr_s, q_va_s = [], [], [], []
        n_samp_list = []
        for tr_idx, val_idx in splits:
            rng = np.random.RandomState(42)
            n_sub = max(20, int(round(len(tr_idx) * frac)))
            if frac < 1.0:
                # stratified subsample of tr_idx
                sub_idx = []
                for c in range(4):
                    c_idx = tr_idx[y_all[tr_idx] == c]
                    k_c = max(2, int(round(len(c_idx) * frac)))
                    sub_idx.extend(rng.choice(c_idx, size=min(k_c, len(c_idx)), replace=False))
                sub_idx = np.array(sub_idx)
            else:
                sub_idx = tr_idx
            n_samp_list.append(len(sub_idx))

            # SVM
            svm = SVC(kernel='rbf', C=10.0, gamma='scale', class_weight='balanced', random_state=42)
            svm.fit(X_all[sub_idx], y_all[sub_idx])
            svm_tr_s.append(accuracy_score(y_all[sub_idx], svm.predict(X_all[sub_idx])) * 100)
            svm_va_s.append(accuracy_score(y_all[val_idx], svm.predict(X_all[val_idx])) * 100)

            # QSVC
            K_sub_tr = K_all_qsvc[np.ix_(sub_idx, sub_idx)]
            K_sub_va = K_all_qsvc[np.ix_(val_idx, sub_idx)]
            q = SVC(kernel='precomputed', C=5.0, random_state=42)
            q.fit(K_sub_tr, y_all[sub_idx])
            q_tr_s.append(accuracy_score(y_all[sub_idx], q.predict(K_sub_tr)) * 100)
            q_va_s.append(accuracy_score(y_all[val_idx], q.predict(K_sub_va)) * 100)

        lc_data['n_train_samples'].append(int(np.mean(n_samp_list)))
        lc_data['SVM']['train'].append((round(float(np.mean(svm_tr_s)), 2), round(float(np.std(svm_tr_s)), 2)))
        lc_data['SVM']['val'].append((round(float(np.mean(svm_va_s)), 2), round(float(np.std(svm_va_s)), 2)))
        lc_data['QSVC']['train'].append((round(float(np.mean(q_tr_s)), 2), round(float(np.std(q_tr_s)), 2)))
        lc_data['QSVC']['val'].append((round(float(np.mean(q_va_s)), 2), round(float(np.std(q_va_s)), 2)))

    (OUT_DIR / 'learning_curve.json').write_text(json.dumps(lc_data, indent=2))

    xs = lc_data['n_train_samples']
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, color in [('QSVC', '#1f77b4'), ('SVM', '#d62728')]:
        tr_m = np.array([v[0] for v in lc_data[name]['train']])
        tr_s = np.array([v[1] for v in lc_data[name]['train']])
        va_m = np.array([v[0] for v in lc_data[name]['val']])
        va_s = np.array([v[1] for v in lc_data[name]['val']])
        ax.plot(xs, tr_m, '--', color=color, alpha=0.65, label=f'{name} Train')
        ax.plot(xs, va_m, 'o-', color=color, linewidth=2, label=f'{name} 5-Fold CV')
        ax.fill_between(xs, va_m - va_s, va_m + va_s, color=color, alpha=0.12)
    ax.set_xlabel('Training Set Size ($N$ samples)', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('5-Fold Cross-Validation Learning Curves: QSVC vs. Classical SVM', fontsize=10)
    ax.set_ylim(70, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='lower right')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'learning_curve.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Learning curve saved -> {OUT_DIR / 'learning_curve.png'}")


if __name__ == '__main__':
    run_multiseed_cv()
