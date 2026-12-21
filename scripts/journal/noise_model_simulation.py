"""
Qiskit Aer Density-Matrix Noise Model Simulation
================================================
Journal addition for QuCardio -- addresses the stated limitation:
  "All quantum results come from noiseless statevector simulation,
   which is an upper bound on NISQ-device performance at nine qubits."

Method:
  - Uses Qiskit AerSimulator(method='density_matrix') with real Qiskit Aer NoiseModel
  - Sweeps 2-qubit CX depolarizing error p in {0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05}
    with proportional 1-qubit gate error p_1q = p / 5
  - Also evaluates two realistic superconducting NISQ T1/T2 thermal relaxation profiles
    (IBM Eagle-class: T1=150us, T2=100us, p2q=0.005; Legacy NISQ: T1=50us, T2=30us, p2q=0.015)
  - Computes noisy fidelity kernel K[i,j] = Tr(rho_i @ rho_j) in memory-safe chunks
  - Evaluates QSVC (ZZFeatureMap, 9-qubit, circular, reps=2, C=5.0)
  - Reports accuracy, macro-F1, MI recall, and mean state purity Tr(rho^2)

Output:
  results/paper/noise_model/noise_accuracy.json
  results/paper/noise_model/noise_degradation.png
  results/paper/noise_model/noise_latex.txt
"""

import sys
import time
import json
import gc
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score
from qiskit import transpile
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error

OUT_DIR = ROOT / 'results' / 'paper' / 'noise_model'
OUT_DIR.mkdir(parents=True, exist_ok=True)

NOISE_LEVELS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
N_QUBITS     = 9
REPS         = 2
ENTANGLE     = 'circular'
C_PARAM      = 5.0
SEED         = 42


def simulate_density_matrices(X_q: np.ndarray, fm_base, noise_model: NoiseModel,
                              batch_size: int = 128) -> np.ndarray:
    """
    Simulate noisy 9-qubit density matrices via Qiskit Aer density_matrix simulator.
    Returns flattened complex64 matrix of shape (N, 512*512) -> wait: 4**9 = 262,144.
    For 928 samples, (928, 262144) complex64 is ~1.95 GB; return complex64 safely.
    """
    sim = AerSimulator(method='density_matrix', noise_model=noise_model)
    qc_t = transpile(fm_base, sim, optimization_level=1)
    qc_t.save_density_matrix()

    n = len(X_q)
    dim = 2 ** N_QUBITS
    rhos = np.empty((n, dim * dim), dtype=np.complex64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        circuits = [qc_t.assign_parameters(x) for x in X_q[start:end]]
        res = sim.run(circuits).result()
        for k in range(end - start):
            rho = res.data(k)['density_matrix'].data
            rhos[start + k] = rho.astype(np.complex64).reshape(-1)
    return rhos


def compute_hs_kernel(rhos_a: np.ndarray, rhos_b: np.ndarray, chunk: int = 128) -> np.ndarray:
    """
    Compute Hilbert-Schmidt kernel K[i,j] = Tr(rho_a[i] @ rho_b[j]) = sum(rho_a[i] * rho_b[j].conj())
    since Hermitian density matrices satisfy Tr(A B) = sum_{u,v} A_{u,v} B_{v,u} = sum(A * B.conj()).
    """
    na, nb = len(rhos_a), len(rhos_b)
    K = np.empty((na, nb), dtype=np.float32)
    b_conj_T = rhos_b.conj().T
    for i in range(0, na, chunk):
        end = min(i + chunk, na)
        K[i:end] = np.real(rhos_a[i:end] @ b_conj_T).astype(np.float32)
    return np.clip(K, 0.0, 1.0)


def eval_noise_condition(label: str, p2q: float, noise_model: NoiseModel | None,
                         X_train_q: np.ndarray, X_test_q: np.ndarray,
                         y_train: np.ndarray, y_test: np.ndarray,
                         fm_base, sv_train_clean: np.ndarray, sv_test_clean: np.ndarray) -> dict:
    t0 = time.time()
    if noise_model is None:
        K_train = (np.abs(sv_train_clean @ sv_train_clean.conj().T) ** 2).astype(np.float32)
        K_test  = (np.abs(sv_test_clean  @ sv_train_clean.conj().T) ** 2).astype(np.float32)
        mean_purity = 1.0
    else:
        rhos_tr = simulate_density_matrices(X_train_q, fm_base, noise_model)
        rhos_te = simulate_density_matrices(X_test_q,  fm_base, noise_model)
        # Purity Tr(rho^2) = sum(|rho|^2)
        mean_purity = float(np.mean(np.sum(np.abs(rhos_te) ** 2, axis=1)))
        K_train = compute_hs_kernel(rhos_tr, rhos_tr)
        K_test  = compute_hs_kernel(rhos_te, rhos_tr)
        del rhos_tr, rhos_te
        gc.collect()

    clf = SVC(kernel='precomputed', C=C_PARAM, random_state=SEED)
    clf.fit(K_train, y_train)
    y_pred = clf.predict(K_test)

    acc    = accuracy_score(y_test, y_pred) * 100
    f1     = f1_score(y_test, y_pred, average='macro') * 100
    mi_rec = recall_score(y_test, y_pred, labels=[2], average='macro') * 100
    elapsed = time.time() - t0
    print(f"  [{label}] p2q={p2q:.3f} | Purity={mean_purity:.4f} | Acc={acc:.2f}% | F1={f1:.2f}% | MI={mi_rec:.1f}% ({elapsed:.1f}s)")
    return {
        'label': label,
        'p_2q': p2q,
        'p_1q': round(p2q / 5.0, 5),
        'mean_purity': round(mean_purity, 4),
        'accuracy': round(float(acc), 2),
        'macro_f1': round(float(f1), 2),
        'MI_recall': round(float(mi_rec), 1),
        'elapsed_s': round(elapsed, 1),
    }


def build_depolarizing_noise(p2q: float) -> NoiseModel:
    nm = NoiseModel()
    p1q = p2q / 5.0
    nm.add_all_qubit_quantum_error(depolarizing_error(p1q, 1), ['rz', 'sx', 'x', 'u', 'h', 'p'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2q, 2), ['cx'])
    return nm


def build_thermal_nisq_noise(t1_us: float, t2_us: float, p2q: float, p1q: float) -> NoiseModel:
    """Combine T1/T2 thermal relaxation (t_1q=50ns, t_2q=300ns) with gate depolarizing errors."""
    nm = NoiseModel()
    t1, t2 = t1_us * 1e3, t2_us * 1e3  # ns
    e1 = thermal_relaxation_error(t1, t2, 50.0).compose(depolarizing_error(p1q, 1))
    e2_t = thermal_relaxation_error(t1, t2, 300.0).tensor(thermal_relaxation_error(t1, t2, 300.0))
    e2 = e2_t.compose(depolarizing_error(p2q, 2))
    nm.add_all_qubit_quantum_error(e1, ['rz', 'sx', 'x', 'u', 'h', 'p'])
    nm.add_all_qubit_quantum_error(e2, ['cx'])
    return nm


def run_noise_simulation():
    print("\n" + "="*65)
    print("QISKIT AER DENSITY-MATRIX NOISE SIMULATION -- QuCardio Journal")
    print("="*65)

    data = np.load(ROOT / 'data' / 'features_9d.npz')
    X_train_q = data['train_features'] * np.pi
    X_test_q  = data['test_features']  * np.pi
    y_train   = data['y_train']
    y_test    = data['y_test']

    fm = ZZFeatureMap(feature_dimension=N_QUBITS, reps=REPS, entanglement=ENTANGLE)

    sv_train_clean = np.load(ROOT / 'data' / 'sv_train_qsvc.npz', allow_pickle=True)['sv_train']
    sv_test_clean  = np.load(ROOT / 'data' / 'sv_test_qsvc.npz',  allow_pickle=True)['sv_test']

    # Report transpiled gate counts
    sim_tmp = AerSimulator(method='density_matrix')
    qc_tmp = transpile(fm, sim_tmp, optimization_level=1)
    ops_count = dict(qc_tmp.count_ops())
    print(f"Transpiled ZZFeatureMap (reps={REPS}, {ENTANGLE}): depth={qc_tmp.depth()}, ops={ops_count}")

    depolarizing_results = []
    for p in NOISE_LEVELS:
        nm = None if p == 0.0 else build_depolarizing_noise(p)
        res = eval_noise_condition(f"depol_{p}", p, nm, X_train_q, X_test_q, y_train, y_test,
                                   fm, sv_train_clean, sv_test_clean)
        depolarizing_results.append(res)

    # Realistic NISQ hardware profiles (T1/T2 + gate errors)
    print("\nEvaluating realistic IBM-like NISQ T1/T2 profiles...")
    nisq_profiles = []
    nisq_configs = [
        ("NISQ Moderate (T1=150us, T2=100us, p2q=0.005)", 150.0, 100.0, 0.005, 0.0005),
        ("NISQ Typical  (T1=100us, T2=80us,  p2q=0.010)", 100.0,  80.0, 0.010, 0.0010),
        ("NISQ High     (T1=50us,  T2=30us,  p2q=0.020)",  50.0,  30.0, 0.020, 0.0020),
    ]
    for name, t1, t2, p2q, p1q in nisq_configs:
        nm = build_thermal_nisq_noise(t1, t2, p2q, p1q)
        res = eval_noise_condition(name, p2q, nm, X_train_q, X_test_q, y_train, y_test,
                                   fm, sv_train_clean, sv_test_clean)
        res['t1_us'] = t1
        res['t2_us'] = t2
        nisq_profiles.append(res)

    output = {
        'transpiled_depth': int(qc_tmp.depth()),
        'transpiled_ops': {str(k): int(v) for k, v in ops_count.items()},
        'depolarizing_sweep': depolarizing_results,
        'nisq_thermal_profiles': nisq_profiles,
    }
    out_json = OUT_DIR / 'noise_accuracy.json'
    out_json.write_text(json.dumps(output, indent=2))
    print(f"\nSaved JSON -> {out_json}")

    # Plot
    ps   = [r['p_2q']     for r in depolarizing_results]
    accs = [r['accuracy'] for r in depolarizing_results]
    f1s  = [r['macro_f1'] for r in depolarizing_results]
    purities = [r['mean_purity'] * 100 for r in depolarizing_results]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ps, accs, 'o-', color='#1f77b4', linewidth=2, markersize=6, label='QSVC Accuracy (%)')
    ax.plot(ps, f1s,  's--', color='#ff7f0e', linewidth=2, markersize=6, label='QSVC Macro-F1 (%)')
    ax.axhline(y=84.95, color='gray', linestyle=':', linewidth=1.5, label='Classical RBF SVM (84.95%)')

    for nr in nisq_profiles:
        ax.scatter([nr['p_2q']], [nr['accuracy']], marker='D', s=75, zorder=5,
                   label=f"{nr['label'].split('(')[0].strip()}: {nr['accuracy']:.2f}%")

    ax.set_xlabel('Two-Qubit Gate Depolarizing Error Rate $p_{2q}$', fontsize=11)
    ax.set_ylabel('Test Score (%)', fontsize=11)
    ax.set_title('QSVC Performance under Qiskit Aer Density-Matrix Noise Simulation\n'
                 f'(ZZFeatureMap, circular, reps={REPS}, depth={qc_tmp.depth()})', fontsize=10)
    ax.set_ylim(20, 100)
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out_fig = OUT_DIR / 'noise_degradation.png'
    plt.savefig(out_fig, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved Figure -> {out_fig}")

    # LaTeX table
    lines = [
        r"\begin{table}[!t]",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\caption{QSVC Performance under Qiskit Aer Density-Matrix Noise Simulation ($n=9$ Qubits)}",
        r"\label{tab:noise}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Noise Condition} & \textbf{Mean Purity} & \textbf{Acc. (\%)} & \textbf{Macro-F1 (\%)} & \textbf{MI Recall (\%)} \\",
        r"\midrule",
    ]
    for r in depolarizing_results:
        lbl = "Noiseless ($p_{2q}=0$)" if r['p_2q'] == 0 else f"Depol. ($p_{{2q}}={r['p_2q']}$)"
        lines.append(f"{lbl} & {r['mean_purity']:.4f} & {r['accuracy']:.2f} & {r['macro_f1']:.2f} & {r['MI_recall']:.1f} \\\\")
    lines.append(r"\midrule")
    for r in nisq_profiles:
        short = f"T1={int(r['t1_us'])}$\\mu$s, T2={int(r['t2_us'])}$\\mu$s, $p_{{2q}}={r['p_2q']}$"
        lines.append(f"{short} & {r['mean_purity']:.4f} & {r['accuracy']:.2f} & {r['macro_f1']:.2f} & {r['MI_recall']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_tex = OUT_DIR / 'noise_latex.txt'
    out_tex.write_text("\n".join(lines))
    print(f"Saved LaTeX -> {out_tex}")


if __name__ == '__main__':
    run_noise_simulation()
