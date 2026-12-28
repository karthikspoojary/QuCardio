"""
Generate high-legibility, large-font, compact figures for the 6-page 2027 AISEE CRC:
1. fig_cv_boxplot_crc.jpg   (1x1 wide, all 10 models from Table V)
2. fig_ablation_crc.jpg     (1x4 wide, Holdout† + 25-Fold CV markers)
3. fig_layer_noise_crc.jpg  (1x2 wide, ResNet50 Layer Ablation + Aer Noise/Purity Rescaling)
Also caches rbf400 25-fold CV per-fold accuracies into results/conference_crc/rbf400_cv25_accs.json.
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
plt_rc = matplotlib.rcParams
plt_rc["pdf.fonttype"] = 42
plt_rc["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT_JSON = ROOT / "results" / "conference_crc"
FIG_DIR = ROOT / "Doc" / "Conference_CRC" / "conference_crc_bundle" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 456, 789, 2024]


def _draw_box(ax, x, y, w, h, title, subtitle="", dashed=False, lw=1.1, fc="#ffffff", ec="#0f172a"):
    ls = "--" if dashed else "-"
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        linewidth=lw, linestyle=ls, edgecolor=ec, facecolor=fc, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=7.9, fontweight="bold", color="#0f172a", zorder=4)
        ax.text(x + w / 2, y + h * 0.25, subtitle, ha="center", va="center",
                fontsize=6.8, color="#334155", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=7.9, fontweight="bold", color="#0f172a", zorder=4)


def _arrow(ax, x0, y0, x1, y1, dashed=False, lw=1.05, col="#0f172a"):
    ls = "--" if dashed else "-"
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0),
                zorder=5)


def make_fig1_crc():
    fig, ax = plt.subplots(figsize=(7.6, 2.08), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    g_outer = FancyBboxPatch((0.010, 0.145), 0.352, 0.795, boxstyle="round,pad=0.003,rounding_size=0.010",
                             lw=1.1, ec="#0f172a", fc="#f8fafc", zorder=1)
    ax.add_patch(g_outer)
    ax.text(0.013, 0.962, "Upstream Gating & Preprocessing", fontsize=8.6, fontweight="bold", color="#0f172a")

    c_outer = FancyBboxPatch((0.402, 0.175), 0.588, 0.765, boxstyle="round,pad=0.003,rounding_size=0.010",
                             lw=1.1, ec="#0f172a", fc="#f8fafc", zorder=1)
    ax.add_patch(c_outer)
    ax.text(0.405, 0.962, "Classification Engine", fontsize=8.6, fontweight="bold", color="#0f172a")

    bx, bw, bh = 0.019, 0.268, 0.102
    _draw_box(ax, bx, 0.822, bw, 0.082, "Image Upload")
    _draw_box(ax, bx, 0.665, bw, bh, "Heuristic Validator", "11 spatial & FFT checks")
    _draw_box(ax, bx, 0.505, bw, bh, "Gate 1 · MobileNetV2", "score ≥ 0.30 (raw)")
    _draw_box(ax, bx, 0.345, bw, bh, "Preprocess (340×340)", "t=200, 1×50 open, JPEG")
    _draw_box(ax, bx, 0.180, bw, bh, "Gate 2 · Periodicity/Axis", "per ≥ 0.10, axis ≤ 0.80")

    cx = bx + bw / 2
    _arrow(ax, cx, 0.818, cx, 0.770)
    _arrow(ax, cx, 0.661, cx, 0.610)
    _arrow(ax, cx, 0.501, cx, 0.450)
    _arrow(ax, cx, 0.341, cx, 0.285)

    for ry in (0.715, 0.555, 0.238):
        _arrow(ax, bx + bw + 0.003, ry, 0.354, ry, dashed=True)
        ax.text(bx + bw + 0.006, ry + 0.014, "reject\n422", fontsize=6.4, style="italic", color="#475569")

    ax.plot([bx + bw + 0.003, 0.380, 0.380], [0.200, 0.200, 0.865], color="#0f172a", lw=1.1, zorder=2)
    _arrow(ax, 0.380, 0.865, 0.418, 0.865)
    ax.text(0.326, 0.158, "pass · 340²", fontsize=6.6, style="italic", ha="center", color="#334155")

    _draw_box(ax, 0.422, 0.812, 0.515, 0.100, "ResNet50 (pool1_pool · 462,400-D)", "Frozen ImageNet weights")
    _draw_box(ax, 0.422, 0.662, 0.515, 0.095, "Truncated SVD (9 components)", "Fitted on 742 train scans → 9-D")
    _draw_box(ax, 0.422, 0.512, 0.515, 0.095, "Gate 3 · Mahalanobis Distance (d > 4.59)",
              "feature-space OOD flag · non-blocking", dashed=True, fc="#ffffff")
    _draw_box(ax, 0.422, 0.362, 0.515, 0.095, "MinMaxScaler → [0, 1]", "Fitted on training split only")

    _arrow(ax, 0.679, 0.808, 0.679, 0.761)
    ax.text(0.690, 0.778, "462,400-D", fontsize=6.8, style="italic", color="#334155")
    _arrow(ax, 0.679, 0.658, 0.679, 0.611)
    ax.text(0.690, 0.629, "9-D", fontsize=6.8, style="italic", color="#334155")
    _arrow(ax, 0.679, 0.508, 0.679, 0.461)

    _draw_box(ax, 0.412, 0.190, 0.168, 0.100, "RBF SVM", "Classical · [0, 1]")
    _draw_box(ax, 0.594, 0.190, 0.180, 0.100, "Pegasos QSVC†", "Linear · [0, 1] · DAG")
    _draw_box(ax, 0.788, 0.190, 0.186, 0.100, "QSVC (dep.†)", "Circular · [0, π] · T=4")

    ax.plot([0.679, 0.679], [0.358, 0.326], color="#0f172a", lw=1.05)
    ax.plot([0.496, 0.881], [0.326, 0.326], color="#0f172a", lw=1.05)
    _arrow(ax, 0.496, 0.326, 0.496, 0.294)
    _arrow(ax, 0.684, 0.326, 0.684, 0.294)
    _arrow(ax, 0.881, 0.326, 0.881, 0.294)
    ax.text(0.448, 0.304, "[0, 1]", fontsize=6.8, style="italic", color="#1e293b")
    ax.text(0.636, 0.304, "[0, 1]", fontsize=6.8, style="italic", color="#1e293b")
    ax.text(0.892, 0.304, "× π → [0, π]", fontsize=6.8, style="italic", fontweight="bold", color="#1e293b")

    _draw_box(ax, 0.485, 0.018, 0.405, 0.098, "Diagnostic Output", "class · confidence · OOD flag · explanation")
    ax.plot([0.496, 0.496], [0.186, 0.150], color="#0f172a", lw=1.05)
    ax.plot([0.684, 0.684], [0.186, 0.150], color="#0f172a", lw=1.05)
    ax.plot([0.881, 0.881], [0.186, 0.150], color="#0f172a", lw=1.05)
    ax.plot([0.496, 0.881], [0.150, 0.150], color="#0f172a", lw=1.05)
    _arrow(ax, 0.688, 0.150, 0.688, 0.120)
    ax.text(0.702, 0.128, "prediction", fontsize=6.8, style="italic", color="#334155")

    ax.plot([0.940, 0.980, 0.980], [0.560, 0.560, 0.067], color="#0f172a", ls="--", lw=1.05, zorder=2)
    _arrow(ax, 0.980, 0.067, 0.895, 0.067, dashed=True)
    ax.text(0.938, 0.084, "OOD flag", fontsize=6.6, style="italic", ha="center", color="#334155")

    _draw_box(ax, 0.019, 0.072, 0.055, 0.048, "", dashed=True, lw=1.0)
    ax.text(0.086, 0.096, "Non-blocking check (flags only)", fontsize=7.2, va="center", color="#334155")
    _arrow(ax, 0.019, 0.026, 0.074, 0.026, dashed=True)
    ax.text(0.086, 0.026, "Reject path / OOD flag", fontsize=7.2, va="center", color="#334155")

    fig.tight_layout(pad=0.2)
    tmp_png = OUT_JSON / "fig1_architecture_crc.png"
    fig.savefig(tmp_png, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_architecture_072.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    save_clean_jpg(tmp_png, FIG_DIR / "fig1_architecture.jpg", max_w=2000)
    print("Saved fig1_architecture_072.pdf and fig1_architecture.jpg", flush=True)


def save_clean_jpg(png_path: Path, jpg_path: Path, max_w: int = 1800):
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_w:
            new_h = int(round(rgb.height * (max_w / rgb.width)))
            rgb = rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
        rgb.save(jpg_path, format="JPEG", quality=93, subsampling=0, optimize=True)


def get_rbf400_cv25_accs():
    cache = OUT_JSON / "rbf400_cv25_accs.json"
    if cache.exists():
        return json.loads(cache.read_text())["accs"]
    print("Computing 25-fold 400-cfg RBF SVM accuracies for boxplot...", flush=True)
    d = np.load(ROOT / "data" / "features_9d.npz")
    X_all = np.vstack([d["train_features"], d["test_features"]])
    y_all = np.concatenate([d["y_train"], d["y_test"]])
    rbf_grid = {
        "C": [0.1, 0.5, 1, 5, 10, 20, 50, 100, 500, 1000],
        "gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0,
                  10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 350.0, 500.0],
        "class_weight": [None, "balanced"],
    }
    accs = []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_i, va_i in skf.split(X_all, y_all):
            Xtr_f, ytr_f = X_all[tr_i], y_all[tr_i]
            Xva_f, yva_f = X_all[va_i], y_all[va_i]
            in_splits = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr_f, ytr_f))
            gs = GridSearchCV(SVC(kernel="rbf", random_state=seed), rbf_grid, cv=in_splits, scoring="accuracy", n_jobs=-1).fit(Xtr_f, ytr_f)
            pr = CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed, **gs.best_params_), cv=3, method="isotonic").fit(Xtr_f, ytr_f).predict(Xva_f)
            accs.append(round(accuracy_score(yva_f, pr) * 100, 2))
    cache.write_text(json.dumps({"accs": accs, "mean": round(float(np.mean(accs)), 2)}, indent=2))
    return accs


def make_cv_boxplot(rbf400_accs):
    v15 = json.loads((ROOT / "results/journal/v15_part1_stats_cv.json").read_text())["cv_summary"]
    crc = json.loads((OUT_JSON / "crc_experiments.json").read_text())["classical_kernels"]["cv_25"]

    models = [
        ("Cosine\nSVM", crc["Cosine_SVM"]["accs"], "#94a3b8"),
        ("RBF SVM\n(def.)", v15["SVM"]["accs"], "#94a3b8"),
        ("Pegasos\nQSVC†", v15["Pegasos"]["accs"], "#cbd5e1"),
        ("Periodic\nSVM", crc["Periodic_SVM"]["accs"], "#fda4af"),
        ("RBF SVM\n(400-cfg)", rbf400_accs, "#fb7185"),
        ("QSVC\n(train-sel.)", v15["QSVC_nested"]["accs"], "#2563eb"),
        ("XGBoost", v15["XGB"]["accs"], "#fdba74"),
        ("LightGBM", v15["LGBM"]["accs"], "#fde047"),
        ("QSVC\n(dep.†)", v15["QSVC"]["accs"], "#60a5fa"),
        ("Random\nForest", v15["RF"]["accs"], "#6ee7b7"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 1.55), dpi=300)
    bp = ax.boxplot([m[1] for m in models], patch_artist=True, widths=0.56,
                    medianprops=dict(color="#0f172a", linewidth=1.4),
                    whiskerprops=dict(color="#334155", linewidth=1.0),
                    capprops=dict(color="#334155", linewidth=1.0),
                    flierprops=dict(marker="o", markersize=3.0, markeredgecolor="#334155"))
    for patch, (_, _, color) in zip(bp["boxes"], models):
        patch.set_facecolor(color)
        patch.set_edgecolor("#1e293b")
        patch.set_linewidth(0.9)

    ax.set_xticks(range(1, len(models) + 1))
    ax.set_xticklabels([m[0] for m in models], fontsize=7.6, fontweight="bold")
    ax.set_ylabel("Fold Acc. (%)", fontsize=8.0, fontweight="bold")
    ax.set_title("5-Seed × 5-Fold Cross-Validation Distribution Across All 10 Models (25 Folds, 928 Scans)",
                 fontsize=8.6, fontweight="bold", pad=4)
    ax.set_ylim(44, 100)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.tick_params(axis="y", labelsize=7.6)

    for i, (_, accs, _) in enumerate(models, start=1):
        ax.text(i, 46.2, f"{np.mean(accs):.1f}%", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color="#0f172a")

    fig.tight_layout(pad=0.25)
    tmp_png = OUT_JSON / "fig_cv_boxplot_crc.png"
    fig.savefig(tmp_png, dpi=300)
    plt.close(fig)
    save_clean_jpg(tmp_png, FIG_DIR / "fig_cv_boxplot_crc.jpg")
    print("Saved fig_cv_boxplot_crc.jpg", flush=True)


def make_ablation_panel():
    crc_ab = json.loads((OUT_JSON / "crc_experiments.json").read_text())["ablation_cv"]["cells"]
    rep_j = json.loads((ROOT / "results/paper/ablation/ablation_reps.json").read_text())
    dim_j = json.loads((ROOT / "results/paper/ablation/ablation_svd_dims.json").read_text())

    fig, axes = plt.subplots(
        1, 4, figsize=(10.8, 1.50), dpi=300,
        gridspec_kw={"width_ratios": [1.35, 1.05, 1.0, 1.15]},
    )
    plt.rcParams.update({"font.size": 8.2, "pdf.fonttype": 42, "ps.fonttype": 42})

    # (a) Scaling
    ax = axes[0]
    labels_s = ["L2", "Raw", "[0,1]", "[0,π]", "[0,2π]"]
    hold_s = [68.28, 91.94, 92.47, 94.62, 94.09]
    cv25_s = [70.97, crc_ab["scale_raw"]["cv25_mean"], crc_ab["scale_01"]["cv25_mean"],
              crc_ab["scale_0pi"]["cv25_mean"], crc_ab["scale_02pi"]["cv25_mean"]]
    x = np.arange(len(labels_s))
    w = 0.38
    ax.bar(x - w/2, hold_s, w, label="Holdout†", color="#2563eb", edgecolor="#1e293b", linewidth=0.7)
    ax.bar(x + w/2, cv25_s, w, label="25-CV mean", color="#93c5fd", edgecolor="#1e293b", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_s, fontsize=8.0, fontweight="bold")
    ax.set_ylim(60, 100)
    ax.set_ylabel("Accuracy (%)", fontsize=8.8, fontweight="bold")
    ax.set_title("(a) Scaling (circ., r=2)", fontsize=8.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # (b) Topology (3 distinct equivalence classes: Lin.=Pair., Full, Circ.=SCA)
    ax = axes[1]
    labels_t = ["Lin.=Pair.", "Full", "Circ.=SCA"]
    hold_t = [93.01, 92.47, 94.62]
    cv25_t = [crc_ab["topo_linear"]["cv25_mean"], crc_ab["topo_full"]["cv25_mean"],
              crc_ab["scale_0pi"]["cv25_mean"]]
    x = np.arange(len(labels_t))
    ax.bar(x - w/2, hold_t, w, label="Holdout†", color="#2563eb", edgecolor="#1e293b", linewidth=0.7)
    ax.bar(x + w/2, cv25_t, w, label="25-CV mean", color="#93c5fd", edgecolor="#1e293b", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_t, fontsize=8.0, fontweight="bold")
    ax.set_ylim(85, 97)
    ax.set_title("(b) Topology ([0,π], r=2)", fontsize=8.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower right")

    # (c) Depth
    ax = axes[2]
    reps = [1, 2, 3, 4]
    hold_r = [rep_j[f"reps_{r}"]["accuracy"] * 100 for r in reps]
    cv25_r = [crc_ab["reps_1"]["cv25_mean"], crc_ab["scale_0pi"]["cv25_mean"],
              crc_ab["reps_3"]["cv25_mean"], crc_ab["reps_4"]["cv25_mean"]]
    ax.plot(reps, hold_r, "o-", color="#2563eb", lw=1.8, ms=5.0, label="Holdout†")
    ax.plot(reps, cv25_r, "s--", color="#0ea5e9", lw=1.6, ms=4.5, label="25-CV mean")
    ax.set_xticks(reps)
    ax.set_xticklabels([f"r={r}" for r in reps], fontsize=8.2, fontweight="bold")
    ax.set_ylim(88, 97)
    ax.set_title("(c) Depth ([0,π], circ.)", fontsize=8.8, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower right")

    # (d) Qubits
    ax = axes[3]
    qs = [2, 4, 6, 7, 8, 9, 10, 12]
    accs_q = [dim_j[str(q)]["accuracy"] * 100 for q in qs]
    ax.plot(qs, accs_q, "o-", color="#2563eb", lw=1.8, ms=4.8, label="Holdout†")
    ax.axvline(9, color="#dc2626", linestyle="--", lw=1.2, label="n=9 (512-D)")
    ax.set_xticks([2, 4, 6, 8, 9, 10, 12])
    ax.set_xticklabels([str(q) for q in [2, 4, 6, 8, 9, 10, 12]], fontsize=7.8, fontweight="bold")
    ax.set_ylim(45, 100)
    ax.set_title("(d) Qubits (Holdout†)", fontsize=8.8, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower right")

    for a in axes:
        a.tick_params(axis="y", labelsize=8.0)

    fig.tight_layout(pad=0.35)
    tmp_png = OUT_JSON / "fig_ablation_crc.png"
    fig.savefig(tmp_png, dpi=300)
    fig.savefig(FIG_DIR / "fig_ablation_crc.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_ablation_crc.pdf")
    plt.close(fig)
    save_clean_jpg(tmp_png, FIG_DIR / "fig_ablation_crc.jpg")
    print("Saved fig_ablation_crc.{jpg,png,pdf}", flush=True)


def make_layer_noise_panel():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    lay = json.loads((ROOT / "results/paper/layer_ablation/layer_ablation_results.json").read_text())
    noi = json.loads((ROOT / "results/paper/noise_model/noise_accuracy.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 1.50), dpi=300)

    # (a) Layer Ablation
    lnames = ["pool1_pool", "conv3_b4", "conv4_b6", "avg_pool"]
    q_acc = [r["qsvc_accuracy"] for r in lay]
    s_acc = [r["svm_accuracy"] for r in lay]
    x = np.arange(len(lnames))
    w = 0.36
    b1 = ax1.bar(x - w/2, q_acc, w, label="QSVC (dep.†, [0,π])", color="#2563eb", edgecolor="#1e293b")
    b2 = ax1.bar(x + w/2, s_acc, w, label="RBF SVM (fixed γ, C=10)", color="#cbd5e1", edgecolor="#1e293b")
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.6, f"{bar.get_height():.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.6, f"{bar.get_height():.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lnames, fontsize=8.2, fontweight="bold")
    ax1.set_ylim(42, 105)
    ax1.set_ylabel("Holdout Acc. (%)", fontsize=8.4, fontweight="bold")
    ax1.set_title("(a) ResNet50 Tap Depth (Randomized 9-D SVD)", fontsize=8.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=7.2, loc="lower left", framealpha=0.95)
    ax1.tick_params(axis="y", labelsize=8.0)

    # (b) Noise + Purity Rescaling
    dep = noi["depolarizing"]
    x_pts = np.arange(len(dep))
    x_lbl = ["0\n(ideal)", "0.001", "0.002", "0.005", "0.01", "0.02", "0.05"]
    accs = [d["accuracy"] for d in dep]
    purs = [d["mean_purity"] * 100.0 for d in dep]

    ax2.plot(x_pts, accs, "o-", color="#2563eb", lw=1.7, ms=4.8, label="Depol. (fixed C=5)")
    ax2.plot([5, 6], [95.16, 91.94], "D", color="#ea580c", ms=5.8, zorder=5, label="Rescaled C=5/purity")
    ax2.axhline(94.30, color="#0284c7", linestyle=":", lw=1.3, label="4,096 shots (94.3%)")
    ax2.axhline(84.95, color="#dc2626", linestyle="--", lw=1.2, label="RBF SVM (fixed, 84.95%)")
    ax2.annotate("91.94%\n(C=140.8)", xy=(6, 91.94), xytext=(5.15, 72),
                 arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.2),
                 ha="center", fontsize=7.2, fontweight="bold", color="#c2410c",
                 bbox=dict(boxstyle="round,pad=0.16", fc="#fff7ed", ec="#fb923c"))
    ax2.set_xticks(x_pts)
    ax2.set_xticklabels(x_lbl, fontsize=7.6, fontweight="bold")
    ax2.set_xlabel(r"Two-Qubit CX Depolarizing Error Rate ($p_{2q}$)", fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Holdout Acc. (%)", fontsize=8.4, fontweight="bold", color="#1d4ed8")
    ax2.set_ylim(38, 105)
    ax2.set_title("(b) QSVC (dep.†) Noise, Purity Rescaling, & Shots", fontsize=8.6, fontweight="bold")
    ax2.grid(alpha=0.3)
    ax2.tick_params(axis="y", labelsize=8.0)

    ax2r = ax2.twinx()
    ax2r.plot(x_pts, purs, "s--", color="#059669", lw=1.4, ms=4.2, label=r"State purity $\mathrm{Tr}(\rho^2)$")
    ax2r.set_ylabel("Mean Purity (%)", fontsize=8.0, fontweight="bold", color="#059669")
    ax2r.set_ylim(0, 110)
    ax2r.tick_params(axis="y", labelsize=7.8)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=6.0, loc="lower left", framealpha=0.94, ncol=1, borderpad=0.25, labelspacing=0.2)

    fig.tight_layout(pad=0.35, w_pad=1.6)
    tmp_png = OUT_JSON / "fig_layer_noise_crc.png"
    fig.savefig(tmp_png, dpi=300)
    fig.savefig(FIG_DIR / "fig_layer_noise_crc.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_layer_noise_crc.pdf")
    plt.close(fig)
    save_clean_jpg(tmp_png, FIG_DIR / "fig_layer_noise_crc.jpg")
    print("Saved fig_layer_noise_crc.{jpg,png,pdf}", flush=True)


def main():
    make_fig1_crc()
    rbf400_accs = get_rbf400_cv25_accs()
    make_cv_boxplot(rbf400_accs)
    make_ablation_panel()
    make_layer_noise_panel()
    print("All 6-page CRC figures generated cleanly.")


if __name__ == "__main__":
    main()
