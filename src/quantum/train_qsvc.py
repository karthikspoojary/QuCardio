import argparse
import os
import sys
import time
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
import config

from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector


def scale_features(X: np.ndarray, variant: str) -> np.ndarray:
    """Apply input encoding range matching the ablation grid."""
    if variant == "minmax_0pi":
        return X * np.pi
    if variant == "minmax_02pi":
        return X * (2.0 * np.pi)
    if variant == "minmax_01":
        return X
    if variant == "l2_norm":
        return normalize(X, norm="l2")
    raise ValueError(f"Unsupported feature variant: {variant}")


def compute_statevectors(X, feature_map):
    """
    Compute one quantum statevector per sample.
    This is the fast approach: N circuits (not N×N circuits).
    """
    statevectors = []
    for i, x in enumerate(tqdm(X, desc="Computing statevectors")):
        bound = feature_map.assign_parameters(x)
        sv = Statevector(bound)
        statevectors.append(sv.data)
    return np.array(statevectors)  # shape (N, 2^n_qubits)


def build_kernel_from_statevectors(sv1, sv2):
    """
    Compute kernel matrix K[i,j] = |<psi_i | psi_j>|^2 via matrix multiplication.
    This replaces N×N separate circuit simulations with a single matrix multiply.
    sv1: (M, D) complex array
    sv2: (N, D) complex array
    Returns: (M, N) real kernel matrix
    """
    return np.abs(np.dot(sv1, sv2.conj().T)) ** 2


def train_qsvc(
    feature_variant: str = "minmax_0pi",
    entanglement: str = "circular",
    reps: int = config.REPS,
    C: float = config.C_PARAM,
    class_weight: str | None = None,
):
    """Train a precomputed-kernel QSVC.

    Defaults reproduce the deployed circuit ([0, pi], circular, r=2, C=5).
    Pass entanglement='full', reps=1, class_weight='balanced' for the
    train-selected circuit (93.01% holdout), or feature_variant='minmax_01',
    entanglement='linear' for the un-tuned baseline (89.78% holdout).
    """
    print("=" * 60)
    print(
        f"QUANTUM SUPPORT VECTOR CLASSIFIER ({feature_variant}, {entanglement}, "
        f"r={reps}, C={C}, cw={class_weight})"
    )
    print("=" * 60)

    features_path = config.FEATURES_DIR / "features_9d.npz"
    if not features_path.exists():
        print(f"Error: {features_path} not found. Run reduce_dimensions.py first.")
        return

    print("Loading 9D features...")
    data = np.load(features_path)
    X_train = scale_features(data["train_features"], feature_variant)
    X_test = scale_features(data["test_features"], feature_variant)
    y_train = data["y_train"]
    y_test = data["y_test"]

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")

    cache_dir = config.FEATURES_DIR / "sv_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    feature_map = ZZFeatureMap(
        feature_dimension=config.FEATURE_DIMENSION,
        reps=reps,
        entanglement=entanglement,
    )

    tr_cache = cache_dir / f"sv_{feature_variant}_reps{reps}_{entanglement}_train.npz"
    te_cache = cache_dir / f"sv_{feature_variant}_reps{reps}_{entanglement}_test.npz"

    if tr_cache.exists():
        print(f"Loading cached statevectors from {tr_cache} ...")
        sv_train = np.load(tr_cache, allow_pickle=True)["sv"]
    else:
        print("Computing training statevectors ...")
        sv_train = compute_statevectors(X_train, feature_map)
        np.savez_compressed(tr_cache, sv=sv_train)

    if te_cache.exists():
        print(f"Loading cached statevectors from {te_cache} ...")
        sv_test = np.load(te_cache, allow_pickle=True)["sv"]
    else:
        print("Computing test statevectors ...")
        sv_test = compute_statevectors(X_test, feature_map)
        np.savez_compressed(te_cache, sv=sv_test)

    K_train = build_kernel_from_statevectors(sv_train, sv_train).astype(np.float32)
    K_test = build_kernel_from_statevectors(sv_test, sv_train).astype(np.float32)

    if feature_variant == "minmax_0pi" and entanglement == "circular" and reps == 2:
        np.savez_compressed(config.FEATURES_DIR / "sv_train_qsvc.npz", sv_train=sv_train)
        np.savez_compressed(config.FEATURES_DIR / "sv_test_qsvc.npz", sv_test=sv_test)

    print("\nTraining QSVC (precomputed kernel)...")
    qsvc = SVC(
        kernel="precomputed",
        C=C,
        class_weight=class_weight,
        random_state=config.RANDOM_SEED,
    )
    start = time.time()
    qsvc.fit(K_train, y_train)
    train_time = time.time() - start
    print(f"QSVC fit completed in {train_time:.2f} seconds.")

    # 7. Evaluate
    print("\nEvaluating QSVC...")
    y_pred = qsvc.predict(K_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ QSVC Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=config.CLASS_NAMES))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES)
    plt.title(f'Quantum SVC\nAccuracy: {acc*100:.1f}%')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = config.RESULTS_DIR / 'confusion_matrix_qsvc.png'
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")

    # Save Model + results
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / 'qsvc_model.pkl'
    joblib.dump(qsvc, model_path)
    print(f"Model saved to {model_path}")

    results = {
        "model": "QSVC (ZZFeatureMap, Statevector kernel)",
        "accuracy": float(acc),
        "feature_variant": feature_variant,
        "feature_dimension": config.FEATURE_DIMENSION,
        "reps": reps,
        "entanglement": entanglement,
        "C": C,
        "class_weight": str(class_weight),
        "train_time_seconds": train_time,
    }
    results_path = config.RESULTS_DIR / "qsvc_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train QSVC with ZZFeatureMap statevector kernel.")
    parser.add_argument("--feature-variant", default="minmax_0pi",
                        choices=["minmax_0pi", "minmax_02pi", "minmax_01", "l2_norm"])
    parser.add_argument("--entanglement", default="circular",
                        choices=["linear", "pairwise", "circular", "sca", "full"])
    parser.add_argument("--reps", type=int, default=config.REPS)
    parser.add_argument("--C", type=float, default=config.C_PARAM)
    parser.add_argument("--class-weight", default="none", choices=["none", "balanced"])
    args = parser.parse_args()
    train_qsvc(
        feature_variant=args.feature_variant,
        entanglement=args.entanglement,
        reps=args.reps,
        C=args.C,
        class_weight=None if args.class_weight == "none" else "balanced",
    )
