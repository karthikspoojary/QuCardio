"""
Regenerate cross-dataset confusion matrices (Figs 7.8 and 7.9) correctly.
This script re-runs inference on Dataset 2 and saves raw predictions,
then plots 3-row × 4-column confusion matrices showing all predicted classes.

Run from project root:
  python scripts/regen_cross_dataset_cms.py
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

from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from src.analysis._frozen_eval_utils import (
    extract_and_project_streaming,
    predict_svm, predict_qsvc, predict_pegasos,
)

DATASET2_ROOT = Path(
    'data/ECG Dataset for Heart Condition Classification/ECG Dataset/ECG Dataset'
)

FOLDER_LABEL_MAP = {
    'Normal Person':      0,
    'Abnormal heartbeat': 1,
    'History of MI':      3,
}

CLASS_NAMES_TRUE = ['Normal', 'Arrhythmia', 'History_of_MI']
LABEL_ORDER_TRUE = [0, 1, 3]
LABEL_ORDER_PRED = [0, 1, 2, 3]
PRED_NAMES       = ['Normal', 'Arrhythmia', 'Myocard.\nInfarct.', 'History\nof MI']

OUT_DIR = Path('results/paper/cross_dataset/jain_dataset2')


def load_dataset2():
    paths, labels = [], []
    for folder in sorted(DATASET2_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        label = None
        for prefix, lbl in FOLDER_LABEL_MAP.items():
            if folder.name.startswith(prefix):
                label = lbl
                break
        if label is None:
            continue
        imgs = (sorted(folder.glob('*.jpg')) + sorted(folder.glob('*.JPG'))
              + sorted(folder.glob('*.png')) + sorted(folder.glob('*.PNG')))
        for p in imgs:
            paths.append(p)
            labels.append(label)
    return paths, np.array(labels)


def plot_cm(y_true, y_pred, model_name, acc, f1, out_path, cmap='Blues'):
    """Plot a proper 3-row × 4-column confusion matrix."""
    # Full confusion matrix over all 4 possible predicted labels
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER_PRED)
    # Keep only rows for true classes present in Dataset 2
    row_idx    = [LABEL_ORDER_PRED.index(l) for l in LABEL_ORDER_TRUE]
    cm_display = cm[row_idx, :]   # shape: (3, 4)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.heatmap(cm_display, annot=True, fmt='d', cmap=cmap,
                xticklabels=PRED_NAMES,
                yticklabels=CLASS_NAMES_TRUE,
                linewidths=0.5, linecolor='gray', ax=ax,
                annot_kws={'size': 12, 'weight': 'bold'})
    ax.set_xlabel('Predicted Class (4-class model output)', fontsize=11)
    ax.set_ylabel('True Class — Dataset 2 (3 classes)', fontsize=11)
    ax.set_title(f'{model_name} — Cross-Dataset Evaluation\n'
                 f'Jain Dataset 2 (n={len(y_true)}), '
                 f'Acc: {acc*100:.2f}%  Macro-F₁: {f1:.3f}',
                 fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved → {out_path}")


def run():
    print("=" * 65)
    print("Regenerating Cross-Dataset CMs — Jain Dataset 2")
    print("=" * 65)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET2_ROOT.exists():
        print(f"ERROR: Dataset 2 not found at {DATASET2_ROOT}")
        return

    paths, y_true = load_dataset2()
    print(f"Loaded {len(paths)} images — class dist: {dict(zip(*np.unique(y_true, return_counts=True)))}")

    print("\nExtracting features (streaming)...")
    X_9d, valid_mask = extract_and_project_streaming(paths, batch_size=16)
    y_true = y_true[valid_mask]
    print(f"  Valid: {len(X_9d)} samples")

    raw_preds = {'y_true': y_true.tolist()}

    # ── SVM ──────────────────────────────────────────────────────────────────
    print("\n── SVM ──")
    y_pred_svm = predict_svm(X_9d)
    acc = accuracy_score(y_true, y_pred_svm)
    f1  = f1_score(y_true, y_pred_svm, average='macro', labels=LABEL_ORDER_TRUE, zero_division=0)
    print(f"  Acc: {acc*100:.2f}%  F1: {f1:.4f}")
    plot_cm(y_true, y_pred_svm, 'Classical SVM', acc, f1,
            OUT_DIR / 'cm_svm.png', cmap='Blues')
    raw_preds['SVM'] = y_pred_svm.tolist()

    # ── QSVC ─────────────────────────────────────────────────────────────────
    print("\n── QSVC ──")
    y_pred_qsvc = predict_qsvc(X_9d)
    acc = accuracy_score(y_true, y_pred_qsvc)
    f1  = f1_score(y_true, y_pred_qsvc, average='macro', labels=LABEL_ORDER_TRUE, zero_division=0)
    print(f"  Acc: {acc*100:.2f}%  F1: {f1:.4f}")
    plot_cm(y_true, y_pred_qsvc, 'QSVC (tuned)', acc, f1,
            OUT_DIR / 'cm_qsvc.png', cmap='Purples')
    raw_preds['QSVC'] = y_pred_qsvc.tolist()

    # ── Pegasos ───────────────────────────────────────────────────────────────
    print("\n── Pegasos ──")
    y_pred_peg = predict_pegasos(X_9d)
    if y_pred_peg is not None:
        acc = accuracy_score(y_true, y_pred_peg)
        f1  = f1_score(y_true, y_pred_peg, average='macro', labels=LABEL_ORDER_TRUE, zero_division=0)
        print(f"  Acc: {acc*100:.2f}%  F1: {f1:.4f}")
        plot_cm(y_true, y_pred_peg, 'Pegasos QSVC', acc, f1,
                OUT_DIR / 'cm_pegasos.png', cmap='Greens')
        raw_preds['Pegasos'] = y_pred_peg.tolist()

    # Save raw predictions for future use
    with open(OUT_DIR / 'raw_predictions.json', 'w') as f:
        json.dump(raw_preds, f)
    print(f"\n  ✅ Raw predictions saved → {OUT_DIR / 'raw_predictions.json'}")
    print("\nDone. Confusion matrices now show 3 true rows × 4 predicted columns.")


if __name__ == '__main__':
    run()
