"""
Regenerate updated Fig. 9 (cv_boxplot), Fig. 10 (noise_degradation with C-rescaling),
and Fig. 12 (occlusion_4class with 2%-step fine Del-AUC + 5-seed Random baseline).
"""
import json, os, sys, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

from pathlib import Path
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_prep
from tensorflow.keras.models import Model

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.preprocessing.preprocess_inference import preprocess_for_inference

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#334155"})


def update_cv_boxplot():
    v15 = json.loads((ROOT / "results/journal/v15_part1_stats_cv.json").read_text())
    v16 = json.loads((ROOT / "results/journal/v16_verification_fixes.json").read_text())
    cv_sum = v15["cv_summary"]
    cv_sum["SVM_wide_ext"] = v16["part1_ext_svm_and_temp"]["cv_25_ext_svm"]

    cv_order = [
        ("SVM", "SVM\n(base)"),
        ("Pegasos", "Pegasos†"),
        ("SVM_wide_ext", "SVM\n(ext. wide)"),
        ("QSVC_nested", "QSVC\n(nested)"),
        ("XGB", "XGBoost"),
        ("LGBM", "LightGBM"),
        ("QSVC", "QSVC†"),
        ("RF", "Random\nForest"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    data_box = [cv_sum[k]["accs"] for k, _ in cv_order]
    bp = ax.boxplot(data_box, patch_artist=True, widths=0.56, medianprops={"color": "#0f172a", "lw": 1.6})
    pal = ["#94a3b8", "#cbd5e1", "#fecaca", "#2563eb", "#fdba74", "#fde047", "#60a5fa", "#86efac"]
    for patch, c in zip(bp["boxes"], pal):
        patch.set_facecolor(c); patch.set_alpha(0.85)
    for xi, (k, _) in enumerate(cv_order, start=1):
        ax.text(xi, 73.2, f"mean {cv_sum[k]['mean_acc']:.1f}%",
                ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0f172a")
    ax.set_xticks(range(1, len(cv_order) + 1))
    ax.set_xticklabels([lbl for _, lbl in cv_order], fontsize=8.3)
    ax.set_ylim(71.5, 99)
    ax.set_ylabel("Fold Accuracy (%)", fontsize=10)
    ax.set_title("5-Seed × 5-Fold Cross-Validation Distribution (25 Folds, All 928 Scans)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(ROOT / "results/paper/multiseed_cv/cv_boxplot.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Updated cv_boxplot.png")


def update_noise_plot():
    noise_data = json.loads((ROOT / "results/paper/noise_model/noise_accuracy.json").read_text())
    v16 = json.loads((ROOT / "results/journal/v16_verification_fixes.json").read_text())
    p3 = json.loads((ROOT / "results/journal/v15_part3_kta_noise.json").read_text())
    shots = p3["finite_shot_noiseless"]

    dep = noise_data["depolarizing"]
    xs = [3e-4 if r["p_2q"] == 0.0 else r["p_2q"] for r in dep]
    accs_n = [r["accuracy"] for r in dep]
    pur_n = [r["mean_purity"] * 100 for r in dep]

    fig, ax1 = plt.subplots(figsize=(7.0, 4.4))
    ax1.semilogx(xs, accs_n, "o-", color="#1d4ed8", lw=2.2, ms=6, label="Depol. Density Matrix (fixed C=5.0)")
    # Add C-rescaled point at p_2q=0.02 and 0.05
    c_res_x = [0.02, 0.05]
    c_res_y = [v16["part5_noise_c_rescaling"]["depol_0.02"]["C_scaled_acc"],
               v16["part5_noise_c_rescaling"]["depol_0.05"]["C_scaled_acc"]]
    ax1.plot(c_res_x, c_res_y, "D", color="#ea580c", ms=7.5, zorder=6, label="Depol. Rescaled Margin (C=5/purity)")
    ax1.annotate("91.94% (C=140.8)", xy=(0.05, 91.94), xytext=(0.013, 77.5),
                 arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.1),
                 fontsize=7.6, fontweight="bold", color="#c2410c",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fed7aa", alpha=0.92))

    s1024 = shots["1024"]["mean_acc"]
    s4096 = shots["4096"]["mean_acc"]
    ax1.axhline(s1024, color="#7c3aed", ls="-.", lw=1.2, label=f"Finite-Shot S=1024 ({s1024:.2f}±{shots['1024']['std_acc']:.2f}%)")
    ax1.axhline(s4096, color="#0284c7", ls=":", lw=1.3, label=f"Finite-Shot S=4096 ({s4096:.2f}±{shots['4096']['std_acc']:.2f}%)")
    ax1.axhline(84.95, color="#dc2626", ls="--", lw=1.15, label="Classical SVM base (84.95%)")

    ax1.set_xlabel("Two-Qubit CX Depolarizing Rate $p_{2q}$ (log scale)", fontsize=9.8)
    ax1.set_ylabel("Test Accuracy (%)", fontsize=9.8, color="#1d4ed8")
    ax1.set_ylim(40, 102); ax1.grid(alpha=0.25, which="both")

    ax2 = ax1.twinx()
    ax2.semilogx(xs, pur_n, "s--", color="#059669", lw=1.5, ms=5, alpha=0.8, label="Mean Purity Tr($\\rho^2$) (%)")
    ax2.set_ylabel("Mean State Purity (%)", fontsize=9.8, color="#059669")
    ax2.set_ylim(0, 105)

    # Set clean log ticks AFTER twinx
    ax1.xaxis.set_major_locator(FixedLocator([3e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2]))
    ax1.xaxis.set_major_formatter(FixedFormatter(["0\n(ideal)", "0.001", "0.002", "0.005", "0.01", "0.02", "0.05"]))
    ax1.minorticks_off()

    l1, lb1 = ax1.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.3, framealpha=0.94)
    plt.title("QSVC† Resilience Under Depolarizing Noise, C-Rescaling, & Finite Shots", fontsize=10.3, fontweight="bold")
    plt.tight_layout()
    fig.savefig(ROOT / "results/paper/noise_model/noise_degradation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Updated noise_degradation.png")


def update_occlusion_fig():
    v16 = json.loads((ROOT / "results/journal/v16_verification_fixes.json").read_text())
    occ_stats = {r["class"]: r for r in v16["part2_3_hidim_bright_occ"]["occlusion_fine"]}
    meta = json.loads((ROOT / "results/journal/gradcam_samples_meta.json").read_text())
    cls_display = ["Normal", "Arrhythmia", "Myocardial Infarction", "History of MI"]

    base_res = ResNet50(weights="imagenet", include_top=False, input_shape=(340, 340, 3))
    resnet_pool1 = Model(inputs=base_res.input, outputs=base_res.get_layer("pool1_pool").output)
    resnet_conv5 = Model(inputs=base_res.input, outputs=base_res.get_layer("conv5_block3_out").output)
    svd_dep = joblib.load(ROOT / "backend/models/svd_reducer.pkl")
    sc_dep = joblib.load(ROOT / "backend/models/minmax_scaler.pkl")
    qsvc_dep = joblib.load(ROOT / "backend/models/qsvc_model.pkl")
    sv_tr_q = np.load(ROOT / "data/sv_train_qsvc.npz", allow_pickle=True)["sv_train"]
    fm_dep = ZZFeatureMap(9, reps=2, entanglement="circular")

    def qsvc_probs(gray_batch, target_cls):
        arr = np.asarray(gray_batch, dtype=np.float32)[..., None]
        feats = resnet_pool1.predict(resnet_prep(np.repeat(arr, 3, axis=-1)), batch_size=32, verbose=0).reshape(len(arr), -1)
        x9 = sc_dep.transform(svd_dep.transform(feats))
        svs = np.array([Statevector(fm_dep.assign_parameters(x * np.pi)).data for x in x9])
        dec = qsvc_dep.decision_function((np.abs(svs @ sv_tr_q.conj().T) ** 2).real.astype(np.float32))
        e = np.exp(dec - dec.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, target_cls]

    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.2))
    patch = 34
    steps = list(range(0, 340 - patch + 1, patch))

    for col_i, item in enumerate(meta):
        cls_name, fname = item["true_class"], item["filename"]
        cls_idx = config.CLASS_NAMES.index(cls_name)
        proc = preprocess_for_inference(ROOT / "data/raw" / cls_name / fname)
        base_prob = float(qsvc_probs([proc], cls_idx)[0])

        occ_imgs, coords = [], []
        for y in steps:
            for x in steps:
                im_m = proc.copy()
                im_m[y:y+patch, x:x+patch] = 0.0
                occ_imgs.append(im_m); coords.append((y, x))
        drops = base_prob - qsvc_probs(occ_imgs, cls_idx)
        grid_occ = np.zeros((10, 10), dtype=np.float32)
        for (y, x), dv in zip(coords, drops):
            grid_occ[y // patch, x // patch] = max(0.0, float(dv))
        occ_map = cv2.resize(grid_occ, (340, 340), interpolation=cv2.INTER_CUBIC)
        occ_norm = (occ_map - occ_map.min()) / max(occ_map.max() - occ_map.min(), 1e-8)

        c5_act = resnet_conv5.predict(resnet_prep(np.repeat(proc[None, ..., None], 3, axis=-1)), verbose=0)[0]
        c5_map = cv2.resize(np.linalg.norm(c5_act, axis=-1), (340, 340), interpolation=cv2.INTER_CUBIC)
        c5_norm = (c5_map - c5_map.min()) / max(c5_map.max() - c5_map.min(), 1e-8)

        base_rgb = cv2.cvtColor(proc.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        blend_occ = (0.52 * base_rgb + 0.48 * cv2.cvtColor(cv2.applyColorMap((occ_norm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)).astype(np.uint8)
        blend_c5 = (0.52 * base_rgb + 0.48 * cv2.cvtColor(cv2.applyColorMap((c5_norm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)).astype(np.uint8)

        st = occ_stats[cls_display[col_i]]
        axes[0, col_i].imshow(proc, cmap="gray")
        axes[0, col_i].set_title(cls_display[col_i], fontsize=10.5, fontweight="bold")
        axes[1, col_i].imshow(blend_occ)
        axes[1, col_i].set_title(f"QSVC Occ. (AUC={st['auc_2pct_occ']:.3f}; Rand={st['auc_2pct_rand_mean']:.3f})", fontsize=8.8)
        axes[2, col_i].imshow(blend_c5)
        axes[2, col_i].set_title(f"conv5 Act. (AUC={st['auc_2pct_c5']:.3f})", fontsize=8.8)
        for r in range(3):
            axes[r, col_i].axis("off")

    fig.suptitle("Model-Faithful QSVC Occlusion Attribution vs. ResNet50 conv5_block3_out (2%-Step Del-AUC)",
                 fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(ROOT / "results/journal/occlusion_4class.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Updated occlusion_4class.png")


if __name__ == "__main__":
    update_cv_boxplot()
    update_noise_plot()
    update_occlusion_fig()
