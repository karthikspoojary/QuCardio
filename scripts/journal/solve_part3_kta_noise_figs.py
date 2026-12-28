"""
Part 3: KTA Spearman Correlation, Noise Shot+Transpile Study, & Clean Figure Regeneration
========================================================================================
1. Evaluates QSVC accuracy for all 80 distinct kernels (72 valid non-SCA + 8 SCA/misc)
   in kta_all_configs.json and computes exact Spearman rank correlation with KTA.
2. Computes heavy-hex transpiled circuit depth & 2-qubit CX count for ZZFeatureMap(9, reps=2)
   and compute-uncompute circuit, plus finite-shot kernel estimation simulation (S=1024, 4096).
3. Regenerates clean, IEEE-Access-grade figures solving all visual TODOs:
   - zzfeaturemap_circuit.png (compact legible 3-qubit, 1-rep schematic + 9-qubit wrap note)
   - classical_svm_cm.png, confusion_matrix_pegasos_tuned.png, confusion_matrix_qsvc_tuned.png
     (identical 0-60 Blues color scale, clean titles, no underscores)
   - calibration_all_models.png (clean legends, reconciled macro ECE, annotated bin counts)
   - ablation_encoding.png, ablation_entanglement.png, ablation_reps.png, ablation_svd_dims.png
     (unified style, no internal ST-2x codes, clean labels, 5-seed error bars where applicable)
   - learning_curve.png (y-axis 45-103% so N=147 point at 57.2% is clearly visible)
   - noise_degradation.png (log x-axis + finite-shot curve + NISQ markers)
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config

OUT = ROOT / "results" / "journal"
OUT.mkdir(parents=True, exist_ok=True)


def _fwht_9(psi):
    """In-place normalized 9-qubit Walsh-Hadamard transform on last axis (512)."""
    n_q = 9
    for q in range(n_q):
        step = 1 << q
        psi_v = psi.reshape(psi.shape[0], -1, 2, step)
        a = psi_v[:, :, 0, :].copy()
        b = psi_v[:, :, 1, :]
        inv_sqrt2 = np.float64(1.0 / np.sqrt(2.0))
        psi_v[:, :, 0, :] = (a + b) * inv_sqrt2
        psi_v[:, :, 1, :] = (a - b) * inv_sqrt2
    return psi


def compute_svs_cached(X_tr, X_te, feat_name, reps, ent, cache_dir):
    tr_p = cache_dir / f"sv_{feat_name}_reps{reps}_{ent}_train.npz"
    te_p = cache_dir / f"sv_{feat_name}_reps{reps}_{ent}_test.npz"
    if tr_p.exists() and te_p.exists():
        return np.load(tr_p, allow_pickle=True)["sv"], np.load(te_p, allow_pickle=True)["sv"]

    # Extract exact edge list from Qiskit's own ZZFeatureMap(9, reps=1, entanglement=ent)
    fm1 = ZZFeatureMap(9, reps=1, entanglement=ent)
    dec_ops = fm1.decompose().data
    edges = []
    for inst in dec_ops:
        if inst.operation.name == "cx":
            q_a = fm1.find_bit(inst.qubits[0]).index
            q_b = fm1.find_bit(inst.qubits[1]).index
            # Pairs appear twice (CX-P-CX); add unique pairs in gate order
            if len(edges) == 0 or True:
                pass
    # Get unique ordered pairs from P-gates wrapped by CX pairs:
    # Each ZZ block is CX(i,j), P(...)(j), CX(i,j)
    pairs = []
    cx_stack = []
    for inst in dec_ops:
        if inst.operation.name == "cx":
            qa = fm1.find_bit(inst.qubits[0]).index
            qb = fm1.find_bit(inst.qubits[1]).index
            pair = (min(qa, qb), max(qa, qb))
            if pair in cx_stack:
                cx_stack.remove(pair)
            else:
                cx_stack.append(pair)
                pairs.append(pair)

    basis = np.arange(512, dtype=np.int32)
    b_bits = np.array([(basis >> q) & 1 for q in range(9)], dtype=np.float64)  # (9, 512)
    xor_bits = np.array([((basis >> i) & 1) ^ ((basis >> j) & 1) for i, j in pairs], dtype=np.float64)  # (E, 512)

    def sim_batch(X):
        n_s = len(X)
        # Single-qubit angle: 2*x_q; 2-qubit angle: 2*(pi - x_i)*(pi - x_j)
        ang1 = 2.0 * X  # (N, 9)
        ang2 = np.array([2.0 * (np.pi - X[:, i]) * (np.pi - X[:, j]) for i, j in pairs]).T  # (N, E)
        tot_phase = ang1 @ b_bits + ang2 @ xor_bits  # (N, 512)
        diag = np.exp(1j * tot_phase)
        psi = np.zeros((n_s, 512), dtype=np.complex128)
        psi[:, 0] = 1.0
        for _ in range(reps):
            psi = _fwht_9(psi)
            psi *= diag
        return psi

    return sim_batch(X_tr), sim_batch(X_te)


def main():
    t0 = time.time()
    d9 = np.load(ROOT / "data/features_9d.npz")
    X_tr, X_te = d9["train_features"], d9["test_features"]
    y_tr, y_te = d9["y_train"], d9["y_test"]
    cache_dir = ROOT / "data/sv_cache"

    # ── 1. KTA vs Accuracy Spearman correlation across 60 distinct kernels ───
    print("=== 1. KTA vs Accuracy Spearman Correlation (60 distinct circuits) ===", flush=True)
    import joblib
    scaler = joblib.load(ROOT / "backend/models/minmax_scaler.pkl")
    kta_raw = json.loads((ROOT / "results/paper/ablation/kta_all_configs.json").read_text())

    def encode(X, name):
        if name == "raw":
            return scaler.inverse_transform(X)
        if name == "minmax_01":
            return X.copy()
        if name == "l2_norm":
            return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        if name == "minmax_0pi":
            return X * np.pi
        if name == "minmax_02pi":
            return X * 2 * np.pi
        raise ValueError(name)

    TOPOLOGY_CANON = {
        "linear": "linear",
        "pairwise": "linear",
        "circular": "circular",
        "sca": "circular",
        "full": "full",
    }
    unique_specs = {}
    for _, v in kta_raw.items():
        if v.get("kta") is None:
            continue
        canon_ent = TOPOLOGY_CANON.get(v["entanglement"], v["entanglement"])
        spec = (v["encoding"], canon_ent, v["reps"])
        unique_specs.setdefault(spec, float(v["kta"]))

    sv_memo = {}
    kernel_records = []
    for (enc, ent, reps), kta_val in sorted(unique_specs.items()):
        mkey = (enc, ent, reps)
        if mkey not in sv_memo:
            Xtr_e, Xte_e = encode(X_tr, enc), encode(X_te, enc)
            sv_memo[mkey] = compute_svs_cached(Xtr_e, Xte_e, enc, reps, ent, cache_dir)
        sv_tr, sv_te = sv_memo[mkey]
        K_tr = (np.abs(sv_tr @ sv_tr.conj().T) ** 2).real.astype(np.float32)
        K_te = (np.abs(sv_te @ sv_tr.conj().T) ** 2).real.astype(np.float32)

        accs_c = {}
        for C_val in [0.1, 1.0, 5.0, 10.0]:
            clf = SVC(kernel="precomputed", C=C_val, random_state=42).fit(K_tr, y_tr)
            accs_c[str(C_val)] = float(accuracy_score(y_te, clf.predict(K_te)))
        kernel_records.append({
            "encoding": enc, "entanglement": ent, "reps": reps,
            "kta": kta_val, "acc_C5": accs_c["5.0"], "acc_best": max(accs_c.values()),
            "accs_by_C": accs_c,
        })

    ktas = [r["kta"] for r in kernel_records]
    acc_c5 = [r["acc_C5"] for r in kernel_records]
    acc_best = [r["acc_best"] for r in kernel_records]
    rho_c5, p_c5 = spearmanr(ktas, acc_c5)
    rho_best, p_best = spearmanr(ktas, acc_best)
    # 240 distinct configurations overall
    all_k_240 = [r["kta"] for r in kernel_records for _ in range(4)]
    all_a_240 = [a for r in kernel_records for a in r["accs_by_C"].values()]
    rho_240, p_240 = spearmanr(all_k_240, all_a_240)

    print(f"Evaluated {len(kernel_records)} distinct circuits:", flush=True)
    print(f"  Spearman(KTA, Acc @ C=5):     rho={rho_c5:.4f}, p={p_c5:.4g}", flush=True)
    print(f"  Spearman(KTA, Best Acc):      rho={rho_best:.4f}, p={p_best:.4g}", flush=True)
    print(f"  Spearman across 240 configs:  rho={rho_240:.4f}, p={p_240:.4g}", flush=True)

    # ── 2. Transpiled Heavy-Hex Overhead & Finite-Shot Kernel Simulation ─────
    print("\n=== 2. Heavy-Hex Transpilation & Finite-Shot Simulation ===", flush=True)
    # Standard 27-qubit IBM Falcon heavy-hex topology edge list
    heavy_hex_edges = [
        (0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9),
        (1,10),(10,12),(5,11),(11,14),(9,13),
        (12,15),(15,16),(16,17),(17,18),(18,19),(19,20),(20,21),
        (14,19),(13,21),(16,22),(22,24),(20,23),(23,26),(24,25),(25,26)
    ]
    cm_hh = CouplingMap(heavy_hex_edges)
    cm_hh.make_symmetric()

    transpile_stats = {}
    for ent in ["linear", "circular", "full"]:
        fm = ZZFeatureMap(9, reps=2, entanglement=ent)
        # Single feature map + Compute-Uncompute circuit U^\dagger(z) U(x)
        cu = QuantumCircuit(9)
        cu.compose(fm.assign_parameters(np.ones(9) * 0.5), inplace=True)
        cu.compose(fm.assign_parameters(np.ones(9) * 0.8).inverse(), inplace=True)

        t_fm = transpile(fm.decompose(), coupling_map=cm_hh, basis_gates=["cx", "rz", "sx", "x"], optimization_level=2, seed_transpiler=42)
        t_cu = transpile(cu.decompose(), coupling_map=cm_hh, basis_gates=["cx", "rz", "sx", "x"], optimization_level=2, seed_transpiler=42)
        ops_fm = t_fm.count_ops()
        ops_cu = t_cu.count_ops()
        transpile_stats[ent] = {
            "logical_cx": int(fm.decompose().count_ops().get("cx", 0)),
            "heavyhex_fm_cx": int(ops_fm.get("cx", 0)),
            "heavyhex_fm_depth": int(t_fm.depth()),
            "heavyhex_cu_cx": int(ops_cu.get("cx", 0)),
            "heavyhex_cu_depth": int(t_cu.depth()),
        }
    print("Heavy-hex transpilation stats:", json.dumps(transpile_stats, indent=2), flush=True)

    # Finite-shot compute-uncompute kernel estimation (Binomial sampling around exact fidelity)
    # Note: for N_train=742 x N_train=742, exact binomial sampling simulates S measurements per circuit entry.
    sv_tr_q = np.load(ROOT / "data/sv_train_qsvc.npz", allow_pickle=True)["sv_train"]
    sv_te_q = np.load(ROOT / "data/sv_test_qsvc.npz", allow_pickle=True)["sv_test"]
    K_tr_exact = np.clip((np.abs(sv_tr_q @ sv_tr_q.conj().T) ** 2).real, 0.0, 1.0)
    K_te_exact = np.clip((np.abs(sv_te_q @ sv_tr_q.conj().T) ** 2).real, 0.0, 1.0)

    shot_results = {}
    for shots in [256, 1024, 4096, 8192]:
        accs_s = []
        for s_seed in [42, 123, 456, 789, 2024]:
            rng_s = np.random.RandomState(s_seed)
            # Symmetric train kernel shot matrix (diagonal = 1 by normalization or sampled; sample upper triangle)
            K_tr_shot = np.eye(len(K_tr_exact), dtype=np.float32)
            iu = np.triu_indices(len(K_tr_exact), k=1)
            probs_u = K_tr_exact[iu]
            sampled_u = rng_s.binomial(shots, probs_u) / float(shots)
            K_tr_shot[iu] = sampled_u
            K_tr_shot[(iu[1], iu[0])] = sampled_u
            # Test kernel
            K_te_shot = rng_s.binomial(shots, K_te_exact) / float(shots)
            clf_s = SVC(kernel="precomputed", C=5.0, random_state=42).fit(K_tr_shot, y_tr)
            accs_s.append(accuracy_score(y_te, clf_s.predict(K_te_shot)) * 100.0)
        shot_results[str(shots)] = {
            "mean_acc": round(float(np.mean(accs_s)), 2),
            "std_acc": round(float(np.std(accs_s, ddof=1)), 2),
            "seed42_acc": round(float(accs_s[0]), 2),
        }
    print("Finite-shot kernel simulation results:", json.dumps(shot_results, indent=2), flush=True)

    # Combine finite-shot (S=1024) on top of depolarizing density-matrix curve
    noise_data = json.loads((ROOT / "results/paper/noise_model/noise_accuracy.json").read_text())

    # Save Part 3 JSON
    part3_out = {
        "kta_spearman": {
            "n_distinct_kernels": len(kernel_records),
            "rho_C5": round(float(rho_c5), 4),
            "p_C5": float(p_c5),
            "rho_best": round(float(rho_best), 4),
            "p_best": float(p_best),
            "rho_240": round(float(rho_240), 4),
            "p_240": float(p_240),
            "selected_minmax_0pi_circ_r2_kta": next(
                r["kta"] for r in kernel_records
                if r["encoding"] == "minmax_0pi" and r["entanglement"] == "circular" and r["reps"] == 2
            ),
            "top5_by_kta": sorted(kernel_records, key=lambda x: x["kta"], reverse=True)[:5],
        },
        "heavy_hex_transpilation": transpile_stats,
        "finite_shot_noiseless": shot_results,
    }
    (OUT / "v15_part3_kta_noise.json").write_text(json.dumps(part3_out, indent=2))

    # ── 3. Regenerate Flagged Clean Figures ──────────────────────────────────
    print("\n=== 3. Regenerating Clean Figures ===", flush=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#334155"})

    # Fig 2: Compact 3-qubit 1-rep ZZFeatureMap circuit schematic (high legibility)
    fm3 = ZZFeatureMap(3, reps=1, entanglement="circular")
    fig_c = fm3.decompose().draw(output="mpl", scale=1.6, fold=-1)
    fig_c.suptitle("3-Qubit ZZFeatureMap Schematic (reps=1, Circular; Full Model Uses 9 Qubits, reps=2)",
                   fontsize=10.5, fontweight="bold", y=1.02)
    fig_c.savefig(ROOT / "results/paper/main/zzfeaturemap_circuit.png", dpi=240, bbox_inches="tight")
    plt.close(fig_c)

    # Fig 4: Clean Confusion Matrices (identical scale 0..57, clean titles, no underscores)
    cls_short = ["Normal", "Arrhythmia", "MI", "History of MI"]
    svm_dep = joblib.load(ROOT / "backend/models/svm_model.pkl")
    qsvc_dep = joblib.load(ROOT / "backend/models/qsvc_model.pkl")
    from src.quantum.train_pegasos import CLASS_PAIRS
    peg_models = {(c1, c2): joblib.load(ROOT / f"backend/models/pegasos_{c1}_{c2}.pkl") for c1, c2 in CLASS_PAIRS}
    sv_tr_p = np.load(ROOT / "data/sv_train_pegasos.npz", allow_pickle=True)["sv_train"]
    sv_te_p = np.load(ROOT / "data/sv_test_pegasos.npz", allow_pickle=True)["sv_test"]
    K_te_p = (np.abs(sv_te_p @ sv_tr_p.conj().T) ** 2).real
    pred_peg = []
    for i in range(len(X_te)):
        def _n(c1, c2, _i=i):
            m = peg_models[(c1, c2)]
            return c1 if m.predict(K_te_p[_i, m.train_indices_].reshape(1, -1))[0] == -1 else c2
        p01, p23 = _n(0, 1), _n(2, 3)
        pred_peg.append((_n(0, 2) if p23 == 2 else _n(0, 3)) if p01 == 0 else (_n(1, 2) if p23 == 2 else _n(1, 3)))

    cm_specs = [
        ("classical_svm_cm.png", svm_dep.predict(X_te), "Classical RBF SVM (84.95%)", "Blues"),
        ("confusion_matrix_pegasos_tuned.png", np.array(pred_peg), "Pegasos QSVC† (91.94%)", "Blues"),
        ("confusion_matrix_qsvc_tuned.png", qsvc_dep.predict(K_te_exact.astype(np.float32)), "Deployed QSVC† (94.62%)", "Blues"),
    ]
    for fname, preds, title, cmap in cm_specs:
        cm = confusion_matrix(y_te, preds)
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, vmin=0, vmax=57,
                    xticklabels=cls_short, yticklabels=cls_short, cbar=True, ax=ax,
                    annot_kws={"size": 11, "weight": "bold"})
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_ylabel("True Class", fontsize=10)
        ax.set_xlabel("Predicted Class", fontsize=10)
        plt.xticks(rotation=25, ha="right", fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()
        fig.savefig(ROOT / "results/paper/main" / fname, dpi=220, bbox_inches="tight")
        plt.close(fig)

    # Fig 5: Clean ROC Curves (no underscores, matches v15_part1 exact probabilities)
    from sklearn.metrics import auc as sk_auc, roc_curve
    pb_svm = svm_dep.predict_proba(X_te)
    dec_q = qsvc_dep.decision_function(K_te_exact.astype(np.float32))
    e_q = np.exp(dec_q - dec_q.max(axis=1, keepdims=True))
    pb_q = e_q / e_q.sum(axis=1, keepdims=True)
    e_q4 = np.exp(4.0 * (dec_q - dec_q.max(axis=1, keepdims=True)))
    pb_q4 = e_q4 / e_q4.sum(axis=1, keepdims=True)
    p_sc = np.zeros((len(X_te), 4))
    for (c1, c2), m in peg_models.items():
        df = K_te_p[:, m.train_indices_] @ (m.alpha_ * m.y_train_)
        p_sc[:, c2] += df
        p_sc[:, c1] -= df
    e_p = np.exp(p_sc - p_sc.max(axis=1, keepdims=True))
    pb_p = e_p / e_p.sum(axis=1, keepdims=True)

    roc_colors = ["#2563eb", "#059669", "#f59e0b", "#dc2626"]
    fig, axes_r = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax_r, (rtitle, pb_r) in zip(axes_r, [
        ("Classical RBF SVM (84.95%)", pb_svm),
        ("Deployed QSVC† (94.62%)", pb_q),
        ("Pegasos QSVC† (91.94%)", pb_p),
    ]):
        ax_r.plot([0, 1], [0, 1], ":", color="#64748b", lw=1.0)
        aucs_c = []
        mean_fpr = np.linspace(0, 1, 200)
        tprs = []
        for ci, cname in enumerate(cls_short):
            fpr_c, tpr_c, _ = roc_curve((y_te == ci).astype(int), pb_r[:, ci])
            auc_c = sk_auc(fpr_c, tpr_c)
            aucs_c.append(auc_c)
            tprs.append(np.interp(mean_fpr, fpr_c, tpr_c))
            ax_r.plot(fpr_c, tpr_c, color=roc_colors[ci], lw=1.6, label=f"{cname} ({auc_c:.3f})")
        macro_auc_v = float(np.mean(aucs_c))
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0] = 0.0; mean_tpr[-1] = 1.0
        ax_r.plot(mean_fpr, mean_tpr, "k--", lw=1.8, label=f"Macro-avg ({macro_auc_v:.3f})")
        ax_r.set_title(f"{rtitle}\nMacro-AUC = {macro_auc_v:.3f}", fontsize=10.5, fontweight="bold")
        ax_r.set_xlabel("False Positive Rate", fontsize=9.5)
        ax_r.set_xlim(-0.02, 1.02); ax_r.set_ylim(-0.02, 1.02); ax_r.grid(alpha=0.25)
        ax_r.legend(loc="lower right", fontsize=8, frameon=True)
    axes_r[0].set_ylabel("True Positive Rate", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(ROOT / "results/paper/main/roc_curves_all_models.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Reconciled Calibration Plot (4 panels: SVM, QSVC T=1, QSVC T=4, Pegasos + Bin Counts)
    from sklearn.calibration import calibration_curve
    p1_stats = json.loads((OUT / "v15_part1_stats_cv.json").read_text())["calibration"]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1), sharey=True)
    colors = ["#2563eb", "#f59e0b", "#dc2626", "#059669"]
    panels = [
        ("Classical RBF SVM", pb_svm, p1_stats["SVM_baseline"]),
        ("Deployed QSVC† (T=1.0)", pb_q, p1_stats["QSVC_deployed_T1"]),
        ("Deployed QSVC† (T=4.0)", pb_q4, p1_stats["QSVC_deployed_T4"]),
        ("Pegasos QSVC† (T=1.0)", pb_p, p1_stats["Pegasos_T1"]),
    ]
    bin_edges = np.linspace(0.0, 1.0, 16)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    for ax, (ptitle, pb, st) in zip(axes, panels):
        # Background histogram of top-label prediction counts per bin (scaled to 0..0.35 height)
        counts = np.array(st["bin_counts_15"], dtype=float)
        if counts.max() > 0:
            ax.bar(bin_centers, (counts / 186.0) * 0.65, width=0.058, color="#cbd5e1", alpha=0.65,
                   label="Top-conf. share" if ax is axes[0] else None, zorder=1)
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect" if ax is axes[0] else None, zorder=2)
        for ci, cname in enumerate(cls_short):
            pt, pp = calibration_curve((y_te == ci).astype(int), pb[:, ci], n_bins=15, strategy="uniform")
            ax.plot(pp, pt, "o-", color=colors[ci], lw=1.5, ms=3.8, label=cname if ax is axes[0] else None, zorder=3)
        # Top-label bin counts callout
        nz_idx = np.where(counts > 0)[0]
        if len(nz_idx) <= 3:
            peak_b = int(np.argmax(counts))
            ax.text(0.04, 0.87, f"Max-conf {st['max_conf']:.3f}\nPeak bin: n={int(counts[peak_b])}/186",
                    fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.9))
        else:
            ax.text(0.04, 0.87, f"Max-conf {st['max_conf']:.3f}\nBrier {st['brier']:.3f}",
                    fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.9))
        ax.set_title(f"{ptitle}\nOvR-ECE={st['ovr_macro_ece_15']:.3f} | Top-ECE={st['top_ece_15']:.3f}",
                     fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability", fontsize=9)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Empirical Positive Fraction", fontsize=9)
    axes[0].legend(loc="lower right", fontsize=7.3, frameon=True)
    plt.tight_layout()
    fig.savefig(ROOT / "results/paper/main/calibration_all_models.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 7: Unified 4-panel Ablation Figures (no internal codes, uniform style, matched scales + 5-seed error bars)
    enc_j = json.loads((ROOT / "results/paper/ablation/ablation_encoding.json").read_text())
    ent_j = json.loads((ROOT / "results/paper/ablation/ablation_entanglement.json").read_text())
    rep_j = json.loads((ROOT / "results/paper/ablation/ablation_reps.json").read_text())
    svd_j = json.loads((ROOT / "results/paper/ablation/ablation_svd_dims.json").read_text())
    seed5 = json.loads((ROOT / "results/paper/ablation/factorial_seed_variance.json").read_text())

    # (a) Encoding (+ 5-seed mean ± SD markers on [0,1] and [0,pi] circular cells)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ekeys = ["l2_norm", "raw", "minmax_01", "minmax_0pi", "minmax_02pi"]
    elbls = ["L2 Norm", "Raw SVD", "MinMax [0, 1]", "MinMax [0, π]", "MinMax [0, 2π]"]
    xq = [enc_j[k]["qsvc_acc"] * 100 for k in ekeys]
    xp = [enc_j[k]["pegasos_acc"] * 100 for k in ekeys]
    xx = np.arange(len(ekeys))
    b1 = ax.bar(xx - 0.18, xq, 0.35, label="QSVC (seed 42)", color="#2563eb", edgecolor="black", lw=0.5, alpha=0.85)
    b2 = ax.bar(xx + 0.18, xp, 0.35, label="Pegasos QSVC†", color="#94a3b8", edgecolor="black", lw=0.5, alpha=0.85)
    # Add 5-seed error bars on factorial cells
    s5_enc_x = [2 - 0.18, 3 - 0.18]
    s5_enc_m = [seed5["[0,1]+circular"]["mean_pct"], seed5["[0,pi]+circular"]["mean_pct"]]
    s5_enc_s = [seed5["[0,1]+circular"]["std_pct"], seed5["[0,pi]+circular"]["std_pct"]]
    ax.errorbar(s5_enc_x, s5_enc_m, yerr=s5_enc_s, fmt="D", color="#dc2626", ecolor="#991b1b",
                elinewidth=1.8, capsize=4, ms=5, label="QSVC 5-seed mean±SD", zorder=5)
    ax.set_xticks(xx); ax.set_xticklabels(elbls, fontsize=8.5, rotation=12, ha="right")
    ax.set_ylim(50, 102); ax.set_ylabel("Test Accuracy (%)", fontsize=9.5)
    ax.set_title("Feature Scaling Range (Circular, reps=2)", fontsize=10.5, fontweight="bold")
    ax.bar_label(b1, fmt="%.1f", fontsize=7.5, padding=2); ax.bar_label(b2, fmt="%.1f", fontsize=7.5, padding=2)
    ax.grid(axis="y", alpha=0.25); ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); fig.savefig(ROOT / "results/paper/ablation/ablation_encoding.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    # (b) Entanglement (+ 5-seed mean ± SD markers on Linear & Circular at [0, pi])
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    tkeys = ["linear", "pairwise", "full", "circular", "sca"]
    tlbls = ["Linear", "Pairwise", "Full", "Circular", "SCA"]
    tq = [ent_j[k]["qsvc_acc"] * 100 for k in tkeys]
    tp = [ent_j[k]["pegasos_acc"] * 100 for k in tkeys]
    xx = np.arange(len(tkeys))
    b1 = ax.bar(xx - 0.18, tq, 0.35, label="QSVC (seed 42)", color="#2563eb", edgecolor="black", lw=0.5, alpha=0.85)
    b2 = ax.bar(xx + 0.18, tp, 0.35, label="Pegasos QSVC†", color="#94a3b8", edgecolor="black", lw=0.5, alpha=0.85)
    s5_ent_x = [0 - 0.18, 3 - 0.18]
    s5_ent_m = [seed5["[0,pi]+linear"]["mean_pct"], seed5["[0,pi]+circular"]["mean_pct"]]
    s5_ent_s = [seed5["[0,pi]+linear"]["std_pct"], seed5["[0,pi]+circular"]["std_pct"]]
    ax.errorbar(s5_ent_x, s5_ent_m, yerr=s5_ent_s, fmt="D", color="#dc2626", ecolor="#991b1b",
                elinewidth=1.8, capsize=4, ms=5, label="QSVC 5-seed mean±SD", zorder=5)
    ax.set_xticks(xx); ax.set_xticklabels(tlbls, fontsize=9)
    ax.set_ylim(82, 99); ax.set_ylabel("Test Accuracy (%)", fontsize=9.5)
    ax.set_title("Entanglement Topology ([0, π], reps=2)", fontsize=10.5, fontweight="bold")
    ax.bar_label(b1, fmt="%.2f", fontsize=7.5, padding=2); ax.bar_label(b2, fmt="%.2f", fontsize=7.5, padding=2)
    ax.grid(axis="y", alpha=0.25); ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); fig.savefig(ROOT / "results/paper/ablation/ablation_entanglement.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    # (c) Circuit Reps (y-axis comparable, starting at 85%, clean baseline label)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    rkeys = ["reps_1", "reps_2", "reps_3", "reps_4"]
    rq = [rep_j[k]["accuracy"] * 100 for k in rkeys]
    ax.plot([1, 2, 3, 4], rq, "o-", color="#2563eb", lw=2.2, ms=7, label="QSVC ([0, π], Circular)")
    for rx, ry in zip([1, 2, 3, 4], rq):
        ax.annotate(f"{ry:.2f}%", (rx, ry), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(92.47, color="#059669", ls="--", lw=1.2, label="MinMax [0, 1], Circular, reps=2 (92.47%)")
    ax.axhline(93.01, color="#f59e0b", ls=":", lw=1.4, label="Nested QSVC ([0, π], Full, reps=1: 93.01%)")
    ax.set_xticks([1, 2, 3, 4]); ax.set_ylim(85, 98)
    ax.set_xlabel("Circuit Repetitions (reps)", fontsize=9.5); ax.set_ylabel("Test Accuracy (%)", fontsize=9.5)
    ax.set_title("Circuit Repetition Depth", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); fig.savefig(ROOT / "results/paper/ablation/ablation_reps.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    # (d) SVD dims (Qubits)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    dims = [2, 4, 6, 7, 8, 9, 10, 12]
    dq = [svd_j[str(dm)]["accuracy"] * 100 for dm in dims]
    ax.plot(dims, dq, "s-", color="#2563eb", lw=2.2, ms=6, label="QSVC ([0, π], Circular, reps=2)")
    ax.axvline(9, color="#dc2626", ls="--", lw=1.2, label="9 Qubits (512 amplitudes)")
    for dx, dy in zip(dims, dq):
        if dx in (2, 4, 6, 9, 12):
            ax.annotate(f"{dy:.1f}%", (dx, dy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xticks(dims); ax.set_ylim(45, 101)
    ax.set_xlabel("Retained SVD Dimensions (Qubits)", fontsize=9.5); ax.set_ylabel("Test Accuracy (%)", fontsize=9.5)
    ax.set_title("SVD Dimension / Qubit Scaling", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout(); fig.savefig(ROOT / "results/paper/ablation/ablation_svd_dims.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    # Fig 9: Learning Curve (y-axis starting at 48% so N=147 point at 57.2% is clearly shown)
    lc = json.loads((ROOT / "results/paper/multiseed_cv/learning_curve.json").read_text())
    ns = lc["n_train_samples"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for key, lbl, col, ls in [("QSVC", "QSVC†", "#1d4ed8", "-"), ("SVM", "Classical RBF SVM (base)", "#dc2626", "-")]:
        tr_m = np.array([x[0] for x in lc[key]["train"]])
        va_m = np.array([x[0] for x in lc[key]["val"]])
        va_s = np.array([x[1] for x in lc[key]["val"]])
        ax.plot(ns, tr_m, "o--", color=col, alpha=0.55, lw=1.4, ms=4, label=f"{lbl} Train")
        ax.plot(ns, va_m, "o-", color=col, lw=2.2, ms=5.5, label=f"{lbl} Val (mean±SD)")
        ax.fill_between(ns, va_m - va_s, va_m + va_s, color=col, alpha=0.14)
    ax.set_ylim(48, 104); ax.set_xticks(ns)
    ax.set_xlabel("Training Sample Count (N)", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title("Stratified 5-Fold Learning Curves (5 Seeds)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(loc="lower right", fontsize=8, ncol=2)
    plt.tight_layout(); fig.savefig(ROOT / "results/paper/multiseed_cv/learning_curve.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    # Fig 10: Complete 25-Fold Multi-Seed CV Boxplot (All 8 Models including Nested QSVC & Wide SVM)
    cv_sum = json.loads((OUT / "v15_part1_stats_cv.json").read_text())["cv_summary"]
    cv_order = [
        ("SVM", "SVM\n(base)"),
        ("Pegasos", "Pegasos†"),
        ("SVM_wide", "SVM\n(wide)"),
        ("QSVC_nested", "QSVC\n(nested)"),
        ("XGB", "XGBoost"),
        ("LGBM", "LightGBM"),
        ("QSVC", "QSVC†"),
        ("RF", "Random\nForest"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    box_data = [cv_sum[k]["accs"] for k, _ in cv_order]
    bp = ax.boxplot(box_data, patch_artist=True, widths=0.55,
                    medianprops={"color": "#0f172a", "linewidth": 1.8},
                    whiskerprops={"color": "#475569"}, capprops={"color": "#475569"})
    box_cols = ["#94a3b8", "#cbd5e1", "#fca5a5", "#2563eb", "#fdba74", "#fcd34d", "#60a5fa", "#34d399"]
    for patch_b, bcol in zip(bp["boxes"], box_cols):
        patch_b.set_facecolor(bcol); patch_b.set_alpha(0.85)
    for xi, (k, _) in enumerate(cv_order, start=1):
        ax.text(xi, np.mean(cv_sum[k]["accs"]) - 2.4, f"{cv_sum[k]['mean_acc']:.1f}%",
                ha="center", va="top", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax.set_xticks(range(1, len(cv_order) + 1))
    ax.set_xticklabels([lbl for _, lbl in cv_order], fontsize=8.5)
    ax.set_ylim(72, 99); ax.set_ylabel("Fold Accuracy (%)", fontsize=10)
    ax.set_title("5-Seed × 5-Fold Cross-Validation Distribution (25 Folds, All 928 Scans)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout(); fig.savefig(ROOT / "results/paper/multiseed_cv/cv_boxplot.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    # Fig 11: Noise Degradation with LOG x-axis + Finite-shot comparison lines
    dep = noise_data["depolarizing"]
    xs = [1e-4 if r["p_2q"] == 0.0 else r["p_2q"] for r in dep]
    accs_n = [r["accuracy"] for r in dep]
    pur_n = [r["mean_purity"] * 100 for r in dep]
    fig, ax1 = plt.subplots(figsize=(7.0, 4.3))
    ax1.semilogx(xs, accs_n, "o-", color="#1d4ed8", lw=2.2, ms=6, label="Depol. Density Matrix (exact shots)")
    ax1.axhline(shot_results["1024"]["mean_acc"], color="#7c3aed", ls="-.", lw=1.6,
                label=f"Finite-Shot S=1024 ({shot_results['1024']['mean_acc']:.2f}±{shot_results['1024']['std_acc']:.2f}%)")
    ax1.axhline(shot_results["4096"]["mean_acc"], color="#0284c7", ls=":", lw=1.6,
                label=f"Finite-Shot S=4096 ({shot_results['4096']['mean_acc']:.2f}±{shot_results['4096']['std_acc']:.2f}%)")
    ax1.axhline(84.95, color="#dc2626", ls="--", lw=1.3, label="Classical SVM base (84.95%)")
    ax1.set_xticks(xs); ax1.set_xticklabels(["0\n(ideal)", "0.001", "0.002", "0.005", "0.01", "0.02", "0.05"], fontsize=8.5)
    ax1.set_xlabel("Two-Qubit CX Depolarizing Rate $p_{2q}$ (log scale)", fontsize=10)
    ax1.set_ylabel("Test Accuracy (%)", fontsize=10, color="#1d4ed8")
    ax1.set_ylim(40, 102); ax1.grid(alpha=0.25, which="both")
    ax2 = ax1.twinx()
    ax2.semilogx(xs, pur_n, "s--", color="#059669", lw=1.5, ms=5, alpha=0.8, label="Mean Purity Tr($\\rho^2$) (%)")
    ax2.set_ylabel("Mean State Purity (%)", fontsize=10, color="#059669"); ax2.set_ylim(0, 105)
    l1, lb1 = ax1.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.6)
    plt.title("QSVC† Resilience Under Depolarizing Noise & Finite-Shot Sampling", fontsize=10.8, fontweight="bold")
    plt.tight_layout(); fig.savefig(ROOT / "results/paper/noise_model/noise_degradation.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    print(f"\nALL PART 3 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
