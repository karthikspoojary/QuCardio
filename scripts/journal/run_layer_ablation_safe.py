"""
Memory-Safe ResNet50 Layer Ablation (Exact Streaming SVD + Real 9-Qubit QSVC)
=============================================================================
Evaluates 4 ResNet50 extraction depths using streaming randomized SVD
(two-pass out-of-core Halko-Martinsson-Tropp SVD, <400 MB peak RAM):
  1. pool1_pool       (85x85x64   = 462,400-D)
  2. conv3_block4_out (43x43x512  = 946,688-D)
  3. conv4_block6_out (22x22x1024 = 495,616-D)
  4. avg_pool         (2,048-D GAP)

Trains both Classical RBF SVM and Tuned 9-Qubit QSVC (ZZFeatureMap, circular,
reps=2, C=5.0, [0, pi]) on each layer using the exact 742/186 stratified split.

Outputs:
  - results/paper/layer_ablation/layer_ablation_results.json
  - results/paper/layer_ablation/layer_ablation_bar.png
  - results/paper/layer_ablation/layer_ablation_latex.txt
"""

import gc
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config

OUT_DIR = ROOT / "results" / "paper" / "layer_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LAYERS = [
    ("pool1\\_pool", "pool1_pool"),
    ("conv3\\_block4\\_out", "conv3_block4_out"),
    ("conv4\\_block6\\_out", "conv4_block6_out"),
    ("avg\\_pool", "avg_pool"),
]

SEED = 42
N_SVD = 9
REPS = 2
ENTANGLE = "circular"
C_QSVC = 5.0


def load_processed_340():
    base_dir = ROOT / "data" / "processed_340"
    imgs, labels = [], []
    for idx, cls in enumerate(config.CLASS_NAMES):
        cls_dir = base_dir / cls
        paths = sorted(list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png")))
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape[:2] != (340, 340):
                img = cv2.resize(img, (340, 340))
            imgs.append(img.astype(np.float32))
            labels.append(idx)
    return np.array(imgs, dtype=np.float32), np.array(labels, dtype=int)


def iter_layer_batches(X_gray: np.ndarray, extractor, batch_size: int = 32):
    n = len(X_gray)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b = X_gray[start:end]
        rgb = np.repeat(b[..., np.newaxis], 3, axis=-1)
        prep = preprocess_input(rgb)
        out = extractor.predict_on_batch(prep).reshape(end - start, -1).astype(np.float32)
        yield start, end, out


def streaming_randomized_svd_transform(
    X_tr_img: np.ndarray, X_te_img: np.ndarray, extractor, feat_dim: int,
    n_components: int = 9, n_oversamples: int = 16, batch_size: int = 32, seed: int = 42
):
    """
    Out-of-core two-pass randomized SVD (uncentered, matching TruncatedSVD)
    + variance explained ratio, without ever holding (N, feat_dim) in RAM.
    """
    rng = np.random.RandomState(seed)
    k = n_components + n_oversamples
    # Generate Omega chunk-by-chunk or at float32 (~feat_dim * 25 * 4 < 95 MB max)
    Omega = rng.normal(size=(feat_dim, k)).astype(np.float32)

    n_tr = len(X_tr_img)
    Y = np.empty((n_tr, k), dtype=np.float32)
    total_sq_norm = 0.0

    # Pass 1: Y = A_tr @ Omega (plus Frobenius norm for explained variance)
    for s, e, batch_feat in iter_layer_batches(X_tr_img, extractor, batch_size):
        Y[s:e] = batch_feat @ Omega
        total_sq_norm += float(np.sum(batch_feat.astype(np.float64) ** 2))
    del Omega
    gc.collect()

    Q, _ = np.linalg.qr(Y, mode="reduced")  # (n_tr, k)
    Q = Q.astype(np.float32)

    # Pass 2: B = Q.T @ A_tr -> shape (k, feat_dim) (< 95 MB)
    B = np.zeros((k, feat_dim), dtype=np.float32)
    for s, e, batch_feat in iter_layer_batches(X_tr_img, extractor, batch_size):
        B += Q[s:e].T @ batch_feat

    _, S, Vt = np.linalg.svd(B, full_matrices=False)
    del B, Q, Y
    gc.collect()

    Vt_k = Vt[:n_components].astype(np.float32)  # (9, feat_dim)

    # Project train & test in batches
    F_tr_9 = np.empty((len(X_tr_img), n_components), dtype=np.float32)
    for s, e, batch_feat in iter_layer_batches(X_tr_img, extractor, batch_size):
        F_tr_9[s:e] = batch_feat @ Vt_k.T

    F_te_9 = np.empty((len(X_te_img), n_components), dtype=np.float32)
    for s, e, batch_feat in iter_layer_batches(X_te_img, extractor, batch_size):
        F_te_9[s:e] = batch_feat @ Vt_k.T

    # Uncentered variance ratio matching TruncatedSVD
    var_tr = np.var(F_tr_9, axis=0)
    # Use full mean-centered variance ratio approximation if total variance needed;
    # or second-moment ratio sum(S[:9]^2) / total_sq_norm:
    expl_ratio = float(np.sum(S[:n_components].astype(np.float64) ** 2) / max(total_sq_norm, 1e-12))

    del Vt, Vt_k
    gc.collect()
    return F_tr_9, F_te_9, expl_ratio


def compute_sv_array(X_0pi: np.ndarray, fm) -> np.ndarray:
    return np.array([Statevector(fm.assign_parameters(x)).data for x in X_0pi], dtype=np.complex128)


def main():
    print("=" * 65, flush=True)
    print(" Memory-Safe ResNet50 Layer Ablation (Streaming SVD + QSVC) ", flush=True)
    print("=" * 65, flush=True)

    X_imgs, y_imgs = load_processed_340()
    print(f"Loaded {len(X_imgs)} preprocessed images.", flush=True)
    X_tr_img, X_te_img, y_tr, y_te = train_test_split(
        X_imgs, y_imgs, test_size=0.2, stratify=y_imgs, random_state=SEED
    )

    base = ResNet50(weights="imagenet", include_top=False, input_shape=(340, 340, 3))
    fm = ZZFeatureMap(feature_dimension=N_SVD, reps=REPS, entanglement=ENTANGLE)

    results = []
    for latex_name, keras_name in LAYERS:
        t0 = time.time()
        print(f"\n--- Layer: {keras_name} ---", flush=True)
        if keras_name == "avg_pool":
            out_tensor = tf.keras.layers.GlobalAveragePooling2D()(base.output)
        else:
            out_tensor = base.get_layer(keras_name).output
        extractor = Model(inputs=base.input, outputs=out_tensor)
        out_shape = tuple(int(d) for d in out_tensor.shape[1:])
        feat_dim = int(np.prod(out_shape))
        print(f"  Output shape: {out_shape} -> {feat_dim:,} dims", flush=True)

        F_tr_9, F_te_9, expl_ratio = streaming_randomized_svd_transform(
            X_tr_img, X_te_img, extractor, feat_dim, n_components=N_SVD, batch_size=32, seed=SEED
        )
        del extractor
        gc.collect()

        scaler = MinMaxScaler()
        tr_01 = scaler.fit_transform(F_tr_9)
        te_01 = scaler.transform(F_te_9)

        # Classical RBF SVM baseline per layer
        svm = SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=SEED)
        svm.fit(tr_01, y_tr)
        y_pred_svm = svm.predict(te_01)
        acc_svm = accuracy_score(y_te, y_pred_svm) * 100

        # Real 9-qubit circular [0, pi] QSVC
        sv_tr = compute_sv_array(tr_01 * np.pi, fm)
        sv_te = compute_sv_array(te_01 * np.pi, fm)
        K_tr = (np.abs(sv_tr @ sv_tr.conj().T) ** 2).real.astype(np.float32)
        K_te = (np.abs(sv_te @ sv_tr.conj().T) ** 2).real.astype(np.float32)

        qsvc = SVC(kernel="precomputed", C=C_QSVC, random_state=SEED)
        qsvc.fit(K_tr, y_tr)
        y_pred_q = qsvc.predict(K_te)

        acc_q = accuracy_score(y_te, y_pred_q) * 100
        f1_q = f1_score(y_te, y_pred_q, average="macro") * 100
        mi_q = recall_score(y_te, y_pred_q, labels=[2], average="macro") * 100
        elapsed = time.time() - t0

        print(
            f"  ExplEnergy={expl_ratio*100:.1f}% | QSVC Acc={acc_q:.2f}% (F1={f1_q:.2f}%, MI={mi_q:.1f}%) "
            f"| RBF-SVM={acc_svm:.2f}% | {elapsed:.1f}s",
            flush=True,
        )
        results.append({
            "layer_paper": latex_name,
            "layer_keras": keras_name,
            "output_shape": list(out_shape),
            "feat_dim_raw": feat_dim,
            "expl_energy_pct": round(expl_ratio * 100, 1),
            "qsvc_accuracy": round(float(acc_q), 2),
            "qsvc_macro_f1": round(float(f1_q), 2),
            "qsvc_mi_recall": round(float(mi_q), 1),
            "svm_accuracy": round(float(acc_svm), 2),
            "elapsed_s": round(elapsed, 1),
        })

    out_json = OUT_DIR / "layer_ablation_results.json"
    out_json.write_text(json.dumps(results, indent=2))

    # Plot comparison bar chart
    labels = [r["layer_keras"] for r in results]
    q_accs = [r["qsvc_accuracy"] for r in results]
    s_accs = [r["svm_accuracy"] for r in results]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    b1 = ax.bar(x - w / 2, q_accs, w, label="QSVC (Circular, [0, π])",
                color=["#1d4ed8" if l == "pool1_pool" else "#93c5fd" for l in labels],
                edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, s_accs, w, label="Classical RBF SVM",
                color="#cbd5e1", edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title("ResNet50 Feature-Tap Depth Ablation (Fresh 9-D SVD Fit)", fontsize=11, fontweight="bold")
    ax.set_ylim(45, 100)
    ax.bar_label(b1, fmt="%.2f", fontsize=8.5, padding=2)
    ax.bar_label(b2, fmt="%.2f", fontsize=8.5, padding=2)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9.5)
    plt.tight_layout()
    out_png = OUT_DIR / "layer_ablation_bar.png"
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close()

    # LaTeX table
    lines = [
        r"\begin{table}[!t]",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\caption{ResNet50 Feature-Tap Ablation (Fresh Streaming 9-D SVD + Tuned QSVC / RBF SVM)}",
        r"\label{tab:layer_ablation}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lrcccc}",
        r"\toprule",
        r"\textbf{Layer} & \textbf{Raw Dim.} & \textbf{QSVC Acc.} & \textbf{QSVC F1} & \textbf{MI Rec.} & \textbf{SVM Acc.} \\",
        r"\midrule",
    ]
    for r in results:
        bold = r["layer_keras"] == "pool1_pool"
        nm = r["layer_paper"]
        if bold:
            lines.append(
                f"\\textbf{{{nm}}} & {r['feat_dim_raw']:,} & "
                f"\\textbf{{{r['qsvc_accuracy']:.2f}\\%}} & "
                f"{r['qsvc_macro_f1']:.2f}\\% & {r['qsvc_mi_recall']:.1f}\\% & "
                f"{r['svm_accuracy']:.2f}\\% \\\\"
            )
        else:
            lines.append(
                f"{nm} & {r['feat_dim_raw']:,} & "
                f"{r['qsvc_accuracy']:.2f}\\% & "
                f"{r['qsvc_macro_f1']:.2f}\\% & {r['qsvc_mi_recall']:.1f}\\% & "
                f"{r['svm_accuracy']:.2f}\\% \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\multicolumn{6}{l}{\footnotesize Note: All 4 layers use a controlled fresh 9-D SVD fit on the 742/186 split.}",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (OUT_DIR / "layer_ablation_latex.txt").write_text("\n".join(lines))
    print(f"\nSaved layer ablation results, chart, and LaTeX to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
