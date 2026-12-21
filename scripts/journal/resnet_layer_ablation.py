"""
ResNet50 Layer Ablation Study
==============================
Journal addition for QuCardio — addresses the stated limitation:
  "The pool1_pool tap follows Prabhu et al. and was not independently ablated."

Tests 4 layers:
  1. pool1_pool       — shallow (3x3 max pool after first 7x7 conv)   [paper default]
  2. conv3_block4_out — mid-depth block output
  3. conv4_block6_out — deep block output
  4. avg_pool         — global average pool (2048-D), standard transfer-learning tap

For each layer:
  - Extracts features (batch size 8, memory-safe)
  - Applies TruncatedSVD -> 9 components (fitted on train only)
  - Applies MinMaxScaler -> [0, pi]
  - Computes statevectors via ZZFeatureMap (reps=2, circular, 9-qubit)
  - Trains SVC(kernel='precomputed', C=5.0)
  - Reports: accuracy, macro-F1, MI recall, feature_dim_before_SVD

Output:
  results/paper/layer_ablation/layer_ablation_results.json
  results/paper/layer_ablation/layer_ablation_bar.png
  results/paper/layer_ablation/layer_ablation_latex.txt

Run from project root:
  python scripts/journal/resnet_layer_ablation.py
"""

import sys, gc, time, json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config

from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score, classification_report
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model

from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

# ── Config ───────────────────────────────────────────────────────────────────
OUT_DIR = ROOT / 'results' / 'paper' / 'layer_ablation'
OUT_DIR.mkdir(parents=True, exist_ok=True)

LAYERS = [
    # (latex_name,             keras_layer_name,      batch_size)
    ("pool1\\_pool",          "pool1_pool",           8),
    ("conv3\\_block4\\_out",  "conv3_block4_out",     8),
    ("conv4\\_block6\\_out",  "conv4_block6_out",     4),  # large tensor — smaller batch
    ("avg\\_pool",            "avg_pool",             16),
]

REPS        = 2
ENTANGLE    = 'circular'
N_SVD       = 9
C_PARAM     = 5.0
SEED        = 42
CLASS_NAMES = config.CLASS_NAMES


# ── Helper: extract features from a given layer ───────────────────────────────
def _build_extractor(layer_name: str):
    base = ResNet50(weights='imagenet', include_top=False)
    if layer_name == 'avg_pool':
        out = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    else:
        try:
            out = base.get_layer(layer_name).output
        except ValueError:
            raise ValueError(f"Layer '{layer_name}' not found in ResNet50.")
    model = Model(inputs=base.input, outputs=out)
    return model


def extract_layer(X: np.ndarray, layer_name: str, batch_size: int = 8) -> np.ndarray:
    """Extract and flatten features from one ResNet50 layer."""
    model = _build_extractor(layer_name)
    n = len(X)
    # determine feature dim from one sample
    dummy = np.zeros((1, 340, 340, 3), dtype=np.float32)
    sample_out = model.predict_on_batch(dummy)
    feat_dim = int(np.prod(sample_out.shape[1:]))
    print(f"  Layer '{layer_name}': output shape {sample_out.shape[1:]}  ->  {feat_dim} dims")

    features = np.empty((n, feat_dim), dtype=np.float32)
    for i in tqdm(range(0, n, batch_size), desc=f"  Extract {layer_name}"):
        end = min(i + batch_size, n)
        batch = X[i:end]
        batch_rgb = np.repeat(batch[..., np.newaxis], 3, axis=-1).astype(np.float32)
        batch_prep = preprocess_input(batch_rgb)
        out = model.predict_on_batch(batch_prep)
        features[i:end] = out.reshape(out.shape[0], -1)
        del batch, batch_rgb, batch_prep, out
    del model
    gc.collect()
    tf.keras.backend.clear_session()
    return features


# ── Helper: statevector kernel ────────────────────────────────────────────────
def compute_statevectors(X: np.ndarray, feature_map) -> np.ndarray:
    svs = []
    for x in tqdm(X, desc="  Statevectors", leave=False):
        bound = feature_map.assign_parameters(x)
        sv = Statevector(bound)
        svs.append(sv.data)
    return np.array(svs)


def build_kernel(sv1: np.ndarray, sv2: np.ndarray) -> np.ndarray:
    return np.abs(np.dot(sv1, sv2.conj().T)) ** 2


# ── Main experiment ───────────────────────────────────────────────────────────
def run_layer_ablation():
    print("\n" + "="*60)
    print("ResNet50 LAYER ABLATION -- QuCardio Journal Study")
    print("="*60)

    from src.features.extract_resnet_features import load_dataset
    print("\nLoading images from data/processed_340 ...")
    X, y, _ = load_dataset(str(ROOT / 'data' / 'processed_340'), image_size=(340, 340))
    print(f"  Loaded {len(X)} images across {len(np.unique(y))} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}")

    feature_map = ZZFeatureMap(
        feature_dimension=N_SVD,
        reps=REPS,
        entanglement=ENTANGLE
    )

    results = []

    for paper_name, keras_name, bs in LAYERS:
        print(f"\n{'--'*30}")
        print(f"Layer: {keras_name}")
        t0 = time.time()

        F_train = extract_layer(X_train, keras_name, batch_size=bs)
        F_test  = extract_layer(X_test,  keras_name, batch_size=bs)
        feat_dim = F_train.shape[1]

        print(f"  SVD {feat_dim} -> {N_SVD} ...")
        svd = TruncatedSVD(n_components=N_SVD, random_state=SEED)
        F_train_r = svd.fit_transform(F_train)
        F_test_r  = svd.transform(F_test)
        expl_var  = svd.explained_variance_ratio_.sum()
        del F_train, F_test; gc.collect()

        scaler = MinMaxScaler()
        F_train_s = scaler.fit_transform(F_train_r) * np.pi
        F_test_s  = scaler.transform(F_test_r)      * np.pi

        print("  Computing statevectors ...")
        sv_train = compute_statevectors(F_train_s, feature_map)
        sv_test  = compute_statevectors(F_test_s,  feature_map)

        K_train = build_kernel(sv_train, sv_train).astype(np.float32)
        K_test  = build_kernel(sv_test,  sv_train).astype(np.float32)

        clf = SVC(kernel='precomputed', C=C_PARAM, random_state=SEED)
        clf.fit(K_train, y_train)
        y_pred = clf.predict(K_test)

        acc    = accuracy_score(y_test, y_pred) * 100
        f1     = f1_score(y_test, y_pred, average='macro') * 100
        mi_rec = recall_score(y_test, y_pred, labels=[2], average='macro') * 100
        elapsed = time.time() - t0

        print(f"  Acc={acc:.2f}%  F1={f1:.2f}%  MI-Recall={mi_rec:.1f}%  "
              f"ExplVar={expl_var:.1%}  Time={elapsed/60:.1f}min")
        print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

        results.append({
            'layer_paper': paper_name,
            'layer_keras': keras_name,
            'feat_dim_raw': feat_dim,
            'expl_var_pct': round(float(expl_var)*100, 1),
            'accuracy': round(float(acc), 2),
            'macro_f1': round(float(f1), 2),
            'MI_recall': round(float(mi_rec), 1),
            'time_min': round(elapsed/60, 1),
        })

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out_json = OUT_DIR / 'layer_ablation_results.json'
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults -> {out_json}")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    labels = [r['layer_keras'] for r in results]
    accs   = [r['accuracy']    for r in results]
    f1s    = [r['macro_f1']    for r in results]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w/2, accs, w, label='Accuracy (%)',
                color=['#1f77b4' if l == 'pool1_pool' else '#aec7e8' for l in labels],
                edgecolor='k', linewidth=0.5)
    b2 = ax.bar(x + w/2, f1s, w, label='Macro-F1 (%)',
                color=['#ff7f0e' if l == 'pool1_pool' else '#ffbb78' for l in labels],
                edgecolor='k', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=10)
    ax.set_ylabel('Score (%)', fontsize=11)
    ax.set_title('QSVC Performance by ResNet50 Extraction Layer\n'
                 '(ZZFeatureMap, 9-qubit, circular, reps=2, C=5.0)', fontsize=10)
    ax.set_ylim(60, 100)
    ax.legend(fontsize=9)
    ax.bar_label(b1, fmt='%.1f', fontsize=8, padding=2)
    ax.bar_label(b2, fmt='%.1f', fontsize=8, padding=2)
    ax.axhline(y=84.95, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    ax.text(len(labels)-0.5, 85.6, 'Classical SVM (84.95%)', fontsize=8, color='gray')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out_bar = OUT_DIR / 'layer_ablation_bar.png'
    plt.savefig(out_bar, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Bar chart -> {out_bar}")

    # ── LaTeX table ───────────────────────────────────────────────────────────
    latex_lines = [
        r"\begin{table}[!t]",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\caption{QSVC Accuracy by ResNet50 Extraction Layer",
        r"         (ZZFeatureMap, circular, reps=2, $C=5.0$;",
        r"          all layers apply TruncatedSVD to 9 components",
        r"          and MinMax$\,[0,\pi]$ scaling.)}",
        r"\label{tab:layer_ablation}",
        r"\centering",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrcccc}",
        r"\toprule",
        r"\textbf{Layer} & \textbf{Dims} & \textbf{Expl.\ var.} "
        r"& \textbf{Acc.} & \textbf{Macro-F1} & \textbf{MI Recall} \\",
        r"\midrule",
    ]
    for r in results:
        bold = r['layer_keras'] == 'pool1_pool'
        star = r' $\star$' if bold else ''
        name = r['layer_paper'] + star
        if bold:
            row = (f"\\textbf{{{name}}} & {r['feat_dim_raw']:,} & "
                   f"{r['expl_var_pct']:.1f}\\% & "
                   f"\\textbf{{{r['accuracy']:.2f}\\%}} & "
                   f"{r['macro_f1']:.2f}\\% & "
                   f"{r['MI_recall']:.1f}\\% \\\\")
        else:
            row = (f"{name} & {r['feat_dim_raw']:,} & "
                   f"{r['expl_var_pct']:.1f}\\% & "
                   f"{r['accuracy']:.2f}\\% & "
                   f"{r['macro_f1']:.2f}\\% & "
                   f"{r['MI_recall']:.1f}\\% \\\\")
        latex_lines.append(row)
    latex_lines += [
        r"\bottomrule",
        r"\multicolumn{6}{l}{\footnotesize $\star$ Paper default; follows \cite{ref7}.}",
        r"\end{tabular}",
        r"\end{table}",
    ]
    latex = "\n".join(latex_lines)
    out_tex = OUT_DIR / 'layer_ablation_latex.txt'
    out_tex.write_text(latex)
    print(f"LaTeX table -> {out_tex}")
    print("\n" + "="*60)
    print("LAYER ABLATION COMPLETE")
    print("="*60)
    print("\n" + latex)
    return results


if __name__ == '__main__':
    run_layer_ablation()
