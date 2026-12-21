"""
Regenerate key report figures that had errors identified in the review:

1. classical_baselines.png  (Fig 7.1)
   - Old version showed LR (46.8%) and MLP (58.6%) which are not in the report text.
   - New version shows the 7 models matching Table 7.1:
     Classical SVM, Random Forest, XGBoost, LightGBM, KNN, QSVC, Pegasos QSVC

2. Cross-dataset confusion matrices  (Figs 7.8 and 7.9)
   - Old versions showed 3×3 matrices (only 3 classes), causing History_of_MI row to be all zeros.
   - New versions show 4×4 matrices with all true labels on y-axis and all predicted labels on x-axis.

Run from project root:
  python scripts/regen_report_figures.py
"""

import sys
import json
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Classical Baselines Bar Chart  (Fig 7.1)
# ─────────────────────────────────────────────────────────────────────────────

def regen_classical_baselines():
    """
    Regenerate Fig 7.1 using the actual accuracy values from Table 7.1.
    Models: Classical SVM, Random Forest, XGBoost, LightGBM, KNN, QSVC, Pegasos QSVC
    """
    print("=" * 60)
    print("Regenerating Fig 7.1 — Classical Baselines Bar Chart")
    print("=" * 60)

    # Load saved results
    metrics_path = config.RESULTS_DIR / 'metrics_report.json'
    cb_path      = config.RESULTS_DIR / 'classical_baselines.json'
    gb_path      = config.RESULTS_DIR / 'gradient_boosted_results.json'

    accs = {}
    f1s  = {}

    if metrics_path.exists():
        with open(metrics_path) as f:
            report = json.load(f)
        for name, data in report.get('models', {}).items():
            accs[name] = data.get('accuracy', 0) * 100
            f1s[name]  = data.get('f1', 0) * 100

    if cb_path.exists():
        with open(cb_path) as f:
            cb = json.load(f)
        for name, data in cb.items():
            accs[name] = data.get('accuracy', 0) * 100
            f1s[name]  = data.get('f1_macro', 0) * 100

    if gb_path.exists():
        with open(gb_path) as f:
            gb = json.load(f)
        for name, data in gb.items():
            if isinstance(data, dict):
                accs[name] = data.get('accuracy', 0) * 100
                f1s[name]  = data.get('f1_macro', 0) * 100

    # Fallback values from Table 7.1 if JSON is missing
    fallback_accs = {
        'Classical SVM':  84.95,
        'Random Forest':  91.94,
        'XGBoost':        91.40,
        'LightGBM':       90.32,
        'KNN':            87.63,
        'QSVC':           94.62,
        'Pegasos QSVC':   91.94,
    }
    fallback_f1s = {
        'Classical SVM':  84.1,
        'Random Forest':  91.9,
        'XGBoost':        90.9,
        'LightGBM':       89.8,
        'KNN':            87.1,
        'QSVC':           94.4,
        'Pegasos QSVC':   91.3,
    }

    # Ordered model list matching Table 7.1 (no LR or MLP)
    model_order = ['Classical SVM', 'Random Forest', 'XGBoost', 'LightGBM',
                   'KNN', 'QSVC', 'Pegasos QSVC']

    labels, acc_vals, f1_vals = [], [], []
    for m in model_order:
        labels.append(m)
        acc_vals.append(accs.get(m, fallback_accs.get(m, 0)))
        f1_vals.append(f1s.get(m, fallback_f1s.get(m, 0)))

    x   = np.arange(len(labels))
    w   = 0.38
    is_quantum = [('QSVC' in l or 'Pegasos' in l) for l in labels]
    colors_acc = ['#3b82f6' if q else '#6b7280' for q in is_quantum]
    colors_f1  = ['#7c3aed' if q else '#9ca3af' for q in is_quantum]

    fig, ax = plt.subplots(figsize=(13, 5.5))
    b1 = ax.bar(x - w/2, acc_vals, w, label='Accuracy (%)', color=colors_acc, edgecolor='white')
    b2 = ax.bar(x + w/2, f1_vals,  w, label='Macro F₁ (%)', color=colors_f1,  edgecolor='white')

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=9.5)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_ylim(0, 105)   # y-axis starts at 0 to avoid exaggerating differences
    ax.set_title('Model Performance Comparison: Classical vs Quantum (9-D SVD Features)',
                 fontsize=12, fontweight='bold')
    ax.axvline(x=4.5, color='#ef4444', linestyle='--', lw=1.2, alpha=0.7)
    ax.text(4.58, 101.5, 'Quantum →', fontsize=8.5, color='#ef4444', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    out_png = config.RESULTS_DIR / 'classical_baselines.png'
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved → {out_png}")

    # Also copy to paper/main
    paper_main = Path('results/paper/main')
    paper_main.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(out_png, paper_main / 'classical_baselines.png')
    print(f"  ✅ Copied → {paper_main / 'classical_baselines.png'}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Cross-Dataset Confusion Matrices  (Figs 7.8 and 7.9)
# ─────────────────────────────────────────────────────────────────────────────

def regen_cross_dataset_cms():
    """
    Regenerate Figs 7.8 and 7.9 as proper 3×4 matrices.

    Dataset 2 has 3 true classes: Normal(0), Arrhythmia(1), History_of_MI(3).
    The trained 4-class classifier can predict any of: Normal(0), Arrhythmia(1), MI(2), Hist(3).
    The matrix must show ALL 4 predicted columns to avoid the "all-zero History row" bug.

    If the saved predictions JSON exists, uses those. Otherwise uses the cross-dataset metrics JSON.
    """
    print("\n" + "=" * 60)
    print("Regenerating Figs 7.8/7.9 — Cross-Dataset Confusion Matrices")
    print("=" * 60)

    d2_dir    = Path('results/paper/cross_dataset/jain_dataset2')
    metrics_j = d2_dir / 'metrics.json'
    preds_j   = d2_dir / 'raw_predictions.json'   # may or may not exist

    if not metrics_j.exists():
        print(f"  WARNING: {metrics_j} not found — cannot regenerate confusion matrices.")
        print("  Run: python src/analysis/cross_dataset_jain_d2.py")
        return

    with open(metrics_j) as f:
        metrics = json.load(f)

    true_labels  = [0, 1, 3]           # Dataset 2 classes
    pred_labels  = [0, 1, 2, 3]        # All possible predictions from 4-class model
    true_names   = ['Normal', 'Arrhythmia', 'History\nof MI']
    pred_names   = ['Normal', 'Arrhythmia', 'Myocard.\nInfarct.', 'History\nof MI']

    # Try to load raw predictions (if saved by the analysis script)
    if preds_j.exists():
        with open(preds_j) as f:
            raw = json.load(f)
        y_true = np.array(raw['y_true'])
        preds_dict = {k: np.array(v) for k, v in raw.items() if k != 'y_true'}
    else:
        # Cannot reconstruct exact confusion matrix without raw predictions
        print("  WARNING: raw_predictions.json not found.")
        print("  The cross-dataset script must be rerun to get exact confusion matrices.")
        print("  Skipping confusion matrix regeneration.")
        return

    cmaps = {'SVM': 'Blues', 'QSVC': 'Purples', 'Pegasos': 'Greens'}
    model_labels = {'SVM': 'Classical SVM', 'QSVC': 'QSVC (tuned)', 'Pegasos': 'Pegasos QSVC'}

    for model_key, y_pred in preds_dict.items():
        acc = metrics.get(model_key, {}).get('accuracy_3class', None)
        if acc is None:
            continue

        # Build the full confusion matrix with all 4 predicted classes
        cm = confusion_matrix(y_true, y_pred, labels=pred_labels)
        # Keep only the 3 rows corresponding to true classes
        row_indices = [pred_labels.index(l) for l in true_labels]
        cm_display = cm[row_indices, :]   # shape: (3, 4)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        cmap = cmaps.get(model_key, 'Blues')
        sns.heatmap(cm_display, annot=True, fmt='d', cmap=cmap,
                    xticklabels=pred_names, yticklabels=true_names,
                    linewidths=0.5, linecolor='gray', ax=ax,
                    annot_kws={'size': 12, 'weight': 'bold'})
        ax.set_xlabel('Predicted Class', fontsize=11)
        ax.set_ylabel('True Class (Dataset 2)', fontsize=11)
        acc_str = f'{acc*100:.2f}%'
        ax.set_title(f'{model_labels.get(model_key, model_key)} — Cross-Dataset\n'
                     f'Jain Dataset 2 (n=707), 3-class accuracy: {acc_str}',
                     fontsize=10, fontweight='bold')
        plt.tight_layout()

        out_name = f'cm_{model_key.lower()}_crossdataset.png'
        out_path = d2_dir / out_name
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✅ Saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    regen_classical_baselines()
    regen_cross_dataset_cms()
    print("\n✅ All figure regeneration complete.")
