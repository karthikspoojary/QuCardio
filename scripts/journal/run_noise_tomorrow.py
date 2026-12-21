"""
Resumable Qiskit Aer Density-Matrix Noise Model Simulation (Run-Tomorrow Version)
================================================================================
Identical physics and settings to noise_model_simulation.py, but:
  1. Unbuffered line-by-line progress output (run with `python -u`).
  2. Saves incremental checkpoint JSON after EVERY noise condition completes
     into results/paper/noise_model/noise_checkpoint.json so zero work is lost
     if interrupted; re-running automatically skips completed conditions.
  3. Supports `--quick` (uses 250 stratified training samples + full 186 test samples,
     ~3x faster) or default full run (all 742 train + 186 test = 928 samples).

Outputs:
  - results/paper/noise_model/noise_accuracy.json
  - results/paper/noise_model/noise_degradation.png
  - results/paper/noise_model/noise_latex.txt
"""

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import transpile
from qiskit.circuit.library import ZZFeatureMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "paper" / "noise_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_FILE = OUT_DIR / "noise_checkpoint.json"

NOISE_LEVELS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
NISQ_CONFIGS = [
    ("NISQ Moderate (T1=150us, T2=100us, p2q=0.005)", 150.0, 100.0, 0.005, 0.0005),
    ("NISQ Typical  (T1=100us, T2=80us,  p2q=0.010)", 100.0,  80.0, 0.010, 0.0010),
    ("NISQ High     (T1=50us,  T2=30us,  p2q=0.020)",  50.0,  30.0, 0.020, 0.0020),
]

N_QUBITS = 9
REPS = 2
ENTANGLE = "circular"
C_PARAM = 5.0
SEED = 42


def simulate_density_matrices(
    X_q: np.ndarray, fm_base, noise_model: NoiseModel, mmap_path: Path, batch_size: int = 32
):
    sim = AerSimulator(method="density_matrix", noise_model=noise_model)
    qc_t = transpile(fm_base, sim, optimization_level=1)
    qc_t.save_density_matrix()

    n = len(X_q)
    dim = 2 ** N_QUBITS
    rhos = np.memmap(mmap_path, dtype=np.complex64, mode="w+", shape=(n, dim * dim))
    purity_sum = 0.0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        circuits = [qc_t.assign_parameters(x) for x in X_q[start:end]]
        res = sim.run(circuits).result()
        for k in range(end - start):
            rho = res.data(k)["density_matrix"].data.astype(np.complex64).reshape(-1)
            rhos[start + k] = rho
            purity_sum += float(np.sum(rho.real ** 2 + rho.imag ** 2))
        rhos.flush()
        print(f"    batch {end}/{n} done", flush=True)
    del res, qc_t, sim
    gc.collect()
    return rhos, purity_sum / n


def compute_hs_kernel(rhos_a: np.ndarray, rhos_b: np.ndarray, chunk: int = 64, symmetric: bool = False) -> np.ndarray:
    na, nb = len(rhos_a), len(rhos_b)
    K = np.empty((na, nb), dtype=np.float32)
    for i in range(0, na, chunk):
        i1 = min(i + chunk, na)
        a_blk = np.asarray(rhos_a[i:i1], dtype=np.complex64)
        j_start = i if symmetric else 0
        for j in range(j_start, nb, chunk):
            j1 = min(j + chunk, nb)
            b_blk = np.asarray(rhos_b[j:j1], dtype=np.complex64)
            blk = np.real(a_blk @ b_blk.conj().T).astype(np.float32)
            K[i:i1, j:j1] = blk
            if symmetric and j != i:
                K[j:j1, i:i1] = blk.T
    return np.clip(K, 0.0, 1.0)


def build_depolarizing_noise(p2q: float) -> NoiseModel:
    nm = NoiseModel()
    p1q = p2q / 5.0
    nm.add_all_qubit_quantum_error(depolarizing_error(p1q, 1), ["rz", "sx", "x", "u", "h", "p"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2q, 2), ["cx"])
    return nm


def build_thermal_nisq_noise(t1_us: float, t2_us: float, p2q: float, p1q: float) -> NoiseModel:
    nm = NoiseModel()
    t1, t2 = t1_us * 1e3, t2_us * 1e3
    e1 = thermal_relaxation_error(t1, t2, 50.0).compose(depolarizing_error(p1q, 1))
    e2_t = thermal_relaxation_error(t1, t2, 300.0).tensor(thermal_relaxation_error(t1, t2, 300.0))
    e2 = e2_t.compose(depolarizing_error(p2q, 2))
    nm.add_all_qubit_quantum_error(e1, ["rz", "sx", "x", "u", "h", "p"])
    nm.add_all_qubit_quantum_error(e2, ["cx"])
    return nm


def eval_condition(label: str, p2q: float, noise_model, X_tr, X_te, y_tr, y_te, fm, sv_tr, sv_te):
    t0 = time.time()
    print(f"\n[{label}] Starting p2q={p2q} ...", flush=True)
    if noise_model is None:
        K_train = (np.abs(sv_tr @ sv_tr.conj().T) ** 2).astype(np.float32)
        K_test = (np.abs(sv_te @ sv_tr.conj().T) ** 2).astype(np.float32)
        mean_purity = 1.0
    else:
        with tempfile.TemporaryDirectory(prefix="qc_noise_") as tmpdir:
            tr_path = Path(tmpdir) / "rhos_tr.dat"
            te_path = Path(tmpdir) / "rhos_te.dat"
            rhos_tr, _ = simulate_density_matrices(X_tr, fm, noise_model, tr_path)
            rhos_te, mean_purity = simulate_density_matrices(X_te, fm, noise_model, te_path)
            print("    computing HS kernel ...", flush=True)
            K_train = compute_hs_kernel(rhos_tr, rhos_tr, symmetric=True)
            K_test = compute_hs_kernel(rhos_te, rhos_tr, symmetric=False)
            del rhos_tr, rhos_te
            gc.collect()

    clf = SVC(kernel="precomputed", C=C_PARAM, random_state=SEED)
    clf.fit(K_train, y_tr)
    y_pred = clf.predict(K_test)
    acc = accuracy_score(y_te, y_pred) * 100
    f1 = f1_score(y_te, y_pred, average="macro") * 100
    mi_rec = recall_score(y_te, y_pred, labels=[2], average="macro") * 100
    elapsed = time.time() - t0
    print(
        f"[{label}] DONE | Purity={mean_purity:.4f} | Acc={acc:.2f}% | F1={f1:.2f}% | MI={mi_rec:.1f}% ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "label": label,
        "p_2q": p2q,
        "p_1q": round(p2q / 5.0, 5),
        "mean_purity": round(mean_purity, 4),
        "accuracy": round(float(acc), 2),
        "macro_f1": round(float(f1), 2),
        "MI_recall": round(float(mi_rec), 1),
        "elapsed_s": round(elapsed, 1),
    }


def save_outputs(depol_res, nisq_res):
    final = {"depolarizing": depol_res, "nisq_profiles": nisq_res}
    (OUT_DIR / "noise_accuracy.json").write_text(json.dumps(final, indent=2))

    # Plot degradation curve
    if depol_res:
        ps = [r["p_2q"] for r in depol_res]
        accs = [r["accuracy"] for r in depol_res]
        purities = [r["mean_purity"] * 100 for r in depol_res]

        fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
        ax1.plot(ps, accs, "o-", color="#1d4ed8", lw=2.2, ms=6, label="QSVC Accuracy (%)")
        ax1.axhline(84.95, color="#dc2626", ls="--", lw=1.4, label="Classical SVM (84.95%)")
        ax1.axhline(25.00, color="gray", ls=":", lw=1.2, label="Random Chance (25.0%)")
        ax1.set_xlabel("Two-Qubit CX Depolarizing Error Rate ($p_{2q}$)", fontsize=10.5)
        ax1.set_ylabel("Test Accuracy (%)", fontsize=10.5, color="#1d4ed8")
        ax1.set_ylim(20, 100)
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(ps, purities, "s--", color="#059669", lw=1.5, ms=5, alpha=0.8, label="State Purity Tr($\\rho^2$) (%)")
        ax2.set_ylabel("Mean State Purity (%)", fontsize=10.5, color="#059669")
        ax2.set_ylim(0, 105)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.5)
        plt.title("QSVC Resilience Under Qiskit Aer Density-Matrix Noise", fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "noise_degradation.png", dpi=220, bbox_inches="tight")
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Subsample N_train=250 (~3x faster)")
    parser.add_argument("--reset", action="store_true", help="Ignore existing checkpoint")
    args = parser.parse_args()

    data = np.load(ROOT / "data" / "features_9d.npz")
    X_tr = data["train_features"] * np.pi
    X_te = data["test_features"] * np.pi
    y_tr = data["y_train"]
    y_te = data["y_test"]
    sv_tr = np.load(ROOT / "data" / "sv_train_qsvc.npz", allow_pickle=True)["sv_train"]
    sv_te = np.load(ROOT / "data" / "sv_test_qsvc.npz", allow_pickle=True)["sv_test"]

    if args.quick:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=250, random_state=SEED)
        idx, _ = next(sss.split(X_tr, y_tr))
        X_tr, y_tr, sv_tr = X_tr[idx], y_tr[idx], sv_tr[idx]
        print(f"[QUICK MODE] Using {len(X_tr)} train samples + {len(X_te)} test samples", flush=True)

    fm = ZZFeatureMap(feature_dimension=N_QUBITS, reps=REPS, entanglement=ENTANGLE)

    ckpt = {} if (args.reset or not CKPT_FILE.exists()) else json.loads(CKPT_FILE.read_text())
    depol_map = {r["label"]: r for r in ckpt.get("depolarizing", [])}
    nisq_map = {r["label"]: r for r in ckpt.get("nisq_profiles", [])}

    for p in NOISE_LEVELS:
        lbl = f"depol_{p}"
        if lbl in depol_map:
            print(f"[{lbl}] Loaded from checkpoint: Acc={depol_map[lbl]['accuracy']}%", flush=True)
            continue
        nm = None if p == 0.0 else build_depolarizing_noise(p)
        depol_map[lbl] = eval_condition(lbl, p, nm, X_tr, X_te, y_tr, y_te, fm, sv_tr, sv_te)
        CKPT_FILE.write_text(json.dumps({
            "depolarizing": list(depol_map.values()),
            "nisq_profiles": list(nisq_map.values()),
        }, indent=2))

    for name, t1, t2, p2q, p1q in NISQ_CONFIGS:
        if name in nisq_map:
            print(f"[{name}] Loaded from checkpoint: Acc={nisq_map[name]['accuracy']}%", flush=True)
            continue
        nm = build_thermal_nisq_noise(t1, t2, p2q, p1q)
        res = eval_condition(name, p2q, nm, X_tr, X_te, y_tr, y_te, fm, sv_tr, sv_te)
        res["t1_us"] = t1
        res["t2_us"] = t2
        nisq_map[name] = res
        CKPT_FILE.write_text(json.dumps({
            "depolarizing": list(depol_map.values()),
            "nisq_profiles": list(nisq_map.values()),
        }, indent=2))

    save_outputs(list(depol_map.values()), list(nisq_map.values()))
    print("\nALL NOISE CONDITIONS COMPLETE! Saved to results/paper/noise_model/", flush=True)


if __name__ == "__main__":
    main()
