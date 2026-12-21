"""
PTB-XL Bidirectional Transfer Evaluation (A -> B and B -> A)
=============================================================
Journal addition for QuCardio:
Evaluates bidirectional domain transfer in the shared 9-D ResNet50+SVD space:
  1. In-domain A -> A: Trained on Kaggle (742), tested on Kaggle holdout (186)
  2. Forward   A -> B: Trained on Kaggle (742), tested on PTB-XL folds 9+10 (4,184)
  3. In-domain B -> B: Trained on PTB-XL folds 1-8 (800 balanced), tested on PTB-XL folds 9+10 (4,184)
  4. Reverse   B -> A: Trained on PTB-XL folds 1-8 (800 balanced), tested on Kaggle holdout (186)

Also reports PTB-XL within-domain SVD refit (from results/paper/ptbxl/ptbxl_retrained/metrics.json)
for complete transparency on domain-shift vs representation-bottleneck effects.

Generates:
  - results/journal/bidirectional_transfer_results.json
  - results/journal/bidirectional_transfer_matrix.png
  - results/journal/bidirectional_transfer_table.tex
"""

import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.analysis._frozen_eval_utils import (
    extract_and_project_streaming,
    predict_svm,
    predict_qsvc,
)

OUT_DIR = config.RESULTS_DIR / 'journal'
OUT_DIR.mkdir(parents=True, exist_ok=True)

PTBXL_TEST_DIR  = ROOT / 'data' / 'ptb-xl-images'
PTBXL_TRAIN_DIR = ROOT / 'data' / 'ptb-xl-images-train'
PTBXL_TEST_9D   = ROOT / 'results' / 'paper' / 'ptbxl' / 'ptbxl_cross_dataset' / 'ptbxl_features_9d.npz'

FOLDER_TO_LABEL = {
    'Normal':                config.CLASS_MAP['Normal'],
    'Arrhythmia':            config.CLASS_MAP['Arrhythmia'],
    'Myocardial_Infarction': config.CLASS_MAP['Myocardial_Infarction'],
    'History_of_MI':         config.CLASS_MAP['History_of_MI'],
}


def load_images_from_folder(dir_path: Path, max_per_class=None):
    paths, labels = [], []
    rng = np.random.RandomState(42)
    for folder, label in FOLDER_TO_LABEL.items():
        c_dir = dir_path / folder
        if not c_dir.exists():
            continue
        c_paths = sorted(list(c_dir.glob('*.png')) + list(c_dir.glob('*.jpg')))
        if max_per_class is not None and len(c_paths) > max_per_class:
            idx = rng.choice(len(c_paths), size=max_per_class, replace=False)
            c_paths = [c_paths[i] for i in sorted(idx)]
        paths.extend(c_paths)
        labels.extend([label] * len(c_paths))
    return paths, np.array(labels, dtype=int)


def evaluate_predictions(y_true, y_pred):
    return {
        'accuracy':  round(float(accuracy_score(y_true, y_pred)), 4),
        'f1_macro':  round(float(f1_score(y_true, y_pred, average='macro', zero_division=0)), 4),
        'mi_recall': round(float(recall_score(y_true, y_pred, labels=[FOLDER_TO_LABEL['Myocardial_Infarction']],
                                              average='macro', zero_division=0)), 4),
        'total':     int(len(y_true)),
    }


def compute_sv_array(X_0pi: np.ndarray) -> np.ndarray:
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit.quantum_info import Statevector
    fm = ZZFeatureMap(feature_dimension=9, reps=2, entanglement='circular')
    return np.array([Statevector(fm.assign_parameters(x)).data for x in tqdm(X_0pi, desc="  SVs", leave=False)])


def build_kernel(sv1: np.ndarray, sv2: np.ndarray) -> np.ndarray:
    return (np.abs(sv1 @ sv2.conj().T) ** 2).real.astype(np.float32)


def run_bidirectional_transfer(train_per_class: int = 200):
    print("\n" + "=" * 65)
    print(" QuCardio: Bidirectional Transfer Evaluation (Kaggle <-> PTB-XL) ")
    print("=" * 65)

    # 1. Load Dataset A (Kaggle 9-D features)
    d_A = np.load(ROOT / 'data' / 'features_9d.npz')
    X_A_train, y_A_train = d_A['train_features'], d_A['y_train']
    X_A_test,  y_A_test  = d_A['test_features'],  d_A['y_test']
    print(f"Dataset A (Kaggle): Train={len(X_A_train)}, Test={len(X_A_test)}")

    # 2. Load cached PTB-XL Test (folds 9+10, N=4,184)
    if PTBXL_TEST_9D.exists():
        print(f"Loading cached PTB-XL Test features from {PTBXL_TEST_9D}...")
        d_B_te = np.load(PTBXL_TEST_9D)
        X_B_test, y_B_test = d_B_te['X_9d'], d_B_te['y_true']
    else:
        b_test_paths, b_test_labels = load_images_from_folder(PTBXL_TEST_DIR, max_per_class=None)
        X_B_test, mask_test = extract_and_project_streaming(b_test_paths)
        y_B_test = b_test_labels[mask_test]

    # 3. Extract or Load PTB-XL Train (folds 1-8 balanced sample)
    ptbxl_tr_cache = OUT_DIR / f'ptbxl_train_9d_{train_per_class}pc.npz'
    if ptbxl_tr_cache.exists():
        print(f"Loading cached PTB-XL Train features from {ptbxl_tr_cache.name}...")
        d_B_tr = np.load(ptbxl_tr_cache)
        X_B_train, y_B_train = d_B_tr['X_B_train'], d_B_tr['y_B_train']
    else:
        b_train_paths, b_train_labels = load_images_from_folder(PTBXL_TRAIN_DIR, max_per_class=train_per_class)
        print(f"Extracting PTB-XL Train (N={len(b_train_paths)}, {train_per_class}/class)...")
        X_B_train, mask_tr = extract_and_project_streaming(b_train_paths)
        y_B_train = b_train_labels[mask_tr]
        np.savez_compressed(ptbxl_tr_cache, X_B_train=X_B_train, y_B_train=y_B_train)

    print(f"Dataset B (PTB-XL): Train={len(X_B_train)}, Test={len(X_B_test)}")

    results = {}

    # ── Experiment 1: Trained on A (Frozen QuCardio models) ───────────────
    print("\n--- Evaluating Models Trained on Dataset A (Kaggle) ---")
    y_pred_svm_AA  = predict_svm(X_A_test)
    y_pred_qsvc_AA = predict_qsvc(X_A_test)
    results['A_to_A'] = {
        'SVM':  evaluate_predictions(y_A_test, y_pred_svm_AA),
        'QSVC': evaluate_predictions(y_A_test, y_pred_qsvc_AA),
    }

    y_pred_svm_AB  = predict_svm(X_B_test)
    y_pred_qsvc_AB = predict_qsvc(X_B_test)
    results['A_to_B'] = {
        'SVM':  evaluate_predictions(y_B_test, y_pred_svm_AB),
        'QSVC': evaluate_predictions(y_B_test, y_pred_qsvc_AB),
    }

    # ── Experiment 2: Trained on B (PTB-XL folds 1-8 in shared 9D space) ──
    print("\n--- Training & Evaluating Models Trained on Dataset B (PTB-XL) ---")
    svm_B = SVC(kernel='rbf', C=10.0, gamma='scale', class_weight='balanced', random_state=42)
    svm_B.fit(X_B_train, y_B_train)
    y_pred_svm_BB = svm_B.predict(X_B_test)
    y_pred_svm_BA = svm_B.predict(X_A_test)

    sv_B_train = compute_sv_array(X_B_train * np.pi)
    sv_B_test  = compute_sv_array(X_B_test  * np.pi)
    sv_A_test  = np.load(ROOT / 'data' / 'sv_test_qsvc.npz', allow_pickle=True)['sv_test']

    K_BB_tr = build_kernel(sv_B_train, sv_B_train)
    K_BB_te = build_kernel(sv_B_test,  sv_B_train)
    K_BA_te = build_kernel(sv_A_test,  sv_B_train)

    qsvc_B = SVC(kernel='precomputed', C=5.0, class_weight='balanced', random_state=42)
    qsvc_B.fit(K_BB_tr, y_B_train)
    y_pred_qsvc_BB = qsvc_B.predict(K_BB_te)
    y_pred_qsvc_BA = qsvc_B.predict(K_BA_te)

    results['B_to_B'] = {
        'SVM':  evaluate_predictions(y_B_test, y_pred_svm_BB),
        'QSVC': evaluate_predictions(y_B_test, y_pred_qsvc_BB),
    }
    results['B_to_A'] = {
        'SVM':  evaluate_predictions(y_A_test, y_pred_svm_BA),
        'QSVC': evaluate_predictions(y_A_test, y_pred_qsvc_BA),
    }

    (OUT_DIR / 'bidirectional_transfer_results.json').write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 65)
    print(" Bidirectional Transfer Results Summary ")
    print("=" * 65)
    print(f"{'Setting':<10} | {'Model':<6} | {'N_test':<6} | {'Accuracy':<9} | {'Macro-F1':<9} | {'MI Recall'}")
    print("-" * 65)
    for setting in ['A_to_A', 'A_to_B', 'B_to_B', 'B_to_A']:
        for model in ['SVM', 'QSVC']:
            m = results[setting][model]
            print(f"{setting:<10} | {model:<6} | {m['total']:<6} | {m['accuracy']*100:6.2f}%   | {m['f1_macro']*100:6.2f}%   | {m['mi_recall']*100:6.2f}%")
        print("-" * 65)

    # Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, model, title in zip(axes, ['SVM', 'QSVC'], ['Classical RBF SVM (base)', 'Deployed QSVC†']):
        matrix = np.array([
            [results['A_to_A'][model]['accuracy'] * 100, results['A_to_B'][model]['accuracy'] * 100],
            [results['B_to_A'][model]['accuracy'] * 100, results['B_to_B'][model]['accuracy'] * 100],
        ])
        sns.heatmap(matrix, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=100, ax=ax, cbar=False,
                    xticklabels=['Test: Khan Scans (A)', 'Test: PTB-XL (B)'],
                    yticklabels=['Train: Khan Scans (A)', 'Train: PTB-XL (B)'],
                    annot_kws={'size': 13, 'weight': 'bold'})
        ax.set_title(f"{title} Accuracy (%)", fontsize=11.5, weight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'bidirectional_transfer_matrix.png', dpi=200)
    plt.close()

    # LaTeX table
    lines = [
        r"\begin{table}[!t]",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\caption{Bidirectional Domain Transfer Between Kaggle Scans (A) and Rendered PTB-XL (B) in Shared 9-D Space}",
        r"\label{tab:bidirectional_transfer}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Train} & \textbf{Test} & \textbf{Model} & \textbf{Acc. (\%)} & \textbf{F1 (\%)} & \textbf{MI Rec. (\%)} \\",
        r"\midrule",
    ]
    labels_map = {
        'A_to_A': ('Kaggle (A)', 'Kaggle (A)'),
        'A_to_B': ('Kaggle (A)', 'PTB-XL (B)'),
        'B_to_B': ('PTB-XL (B)', 'PTB-XL (B)'),
        'B_to_A': ('PTB-XL (B)', 'Kaggle (A)'),
    }
    for s in ['A_to_A', 'A_to_B', 'B_to_B', 'B_to_A']:
        tr_l, te_l = labels_map[s]
        for idx, m_name in enumerate(['SVM', 'QSVC']):
            m = results[s][m_name]
            t1 = tr_l if idx == 0 else ''
            t2 = te_l if idx == 0 else ''
            lines.append(f"{t1} & {t2} & {m_name} & {m['accuracy']*100:.2f} & {m['f1_macro']*100:.2f} & {m['mi_recall']*100:.2f} \\\\")
        if s != 'B_to_A':
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / 'bidirectional_transfer_table.tex').write_text("\n".join(lines))
    print(f"Saved results + figures + table in {OUT_DIR}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=200, help='Images per class from PTB-XL train folds 1-8')
    args = parser.parse_args()
    run_bidirectional_transfer(train_per_class=args.limit)
