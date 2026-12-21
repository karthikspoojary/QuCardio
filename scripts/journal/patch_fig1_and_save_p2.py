"""
Regenerate clean Fig. 1 (system architecture matching exact codebase paths:
Pegasos uses [0,1] + linear, QSVC uses [0,pi] + circular, Gate 2 uses 0.10/0.80)
and consolidate Part 2 JSON (brightness, gates, PTB-XL Gate 3, occlusion metrics).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.ood.ood_guards import MahalanobisGuard

OUT = ROOT / "results" / "journal"
OUT.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", dashed=False, lw=1.2, fc="#ffffff", ec="#0f172a"):
    ls = "--" if dashed else "-"
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        linewidth=lw, linestyle=ls, edgecolor=ec, facecolor=fc, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#0f172a", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=7.1, color="#334155", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#0f172a", zorder=4)


def arrow(ax, x0, y0, x1, y1, dashed=False, lw=1.15, col="#0f172a"):
    ls = "--" if dashed else "-"
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0),
                zorder=5)


def make_fig1():
    fig, ax = plt.subplots(figsize=(11.6, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer containers
    g_outer = FancyBboxPatch((0.02, 0.155), 0.305, 0.785, boxstyle="round,pad=0.006,rounding_size=0.012",
                             lw=1.3, ec="#0f172a", fc="#f8fafc", zorder=1)
    ax.add_patch(g_outer)
    ax.text(0.02, 0.96, "Upstream Gating & Preprocessing", fontsize=10.5, fontweight="bold", color="#0f172a")

    c_outer = FancyBboxPatch((0.39, 0.175), 0.59, 0.765, boxstyle="round,pad=0.006,rounding_size=0.012",
                             lw=1.3, ec="#0f172a", fc="#f8fafc", zorder=1)
    ax.add_patch(c_outer)
    ax.text(0.39, 0.96, "Classification Engine", fontsize=10.5, fontweight="bold", color="#0f172a")

    # Left column: Exact backend/main.py sequence (Heuristic -> Gate 1 -> Preprocessing -> Gate 2)
    bx, bw, bh = 0.032, 0.215, 0.092
    draw_box(ax, bx, 0.825, bw, 0.075, "Image Upload")
    draw_box(ax, bx, 0.675, bw, bh, "Heuristic Validator", "11 spatial & FFT checks")
    draw_box(ax, bx, 0.520, bw, bh, "Gate 1 · MobileNetV2", "score ≥ 0.30 (raw image)")
    draw_box(ax, bx, 0.365, bw, bh, "Preprocessing (340×340)", "thresh=200, 1×50 open, JPEG")
    draw_box(ax, bx, 0.205, bw, bh, "Gate 2 · Periodicity & Axis", "preproc.: per ≥ 0.10, axis ≤ 0.80")

    cx = bx + bw / 2
    arrow(ax, cx, 0.821, cx, 0.772)
    arrow(ax, cx, 0.671, cx, 0.617)
    arrow(ax, cx, 0.516, cx, 0.462)
    arrow(ax, cx, 0.361, cx, 0.302)

    # Reject dashed arrows to the right margin inside/near gating box
    for ry in (0.721, 0.566, 0.258):
        arrow(ax, bx + bw + 0.004, ry, 0.342, ry, dashed=True)
        ax.text(bx + bw + 0.010, ry + 0.014, "reject\nHTTP 422", fontsize=6.9, style="italic", color="#475569")

    # Connector Gate 2 pass -> ResNet50
    ax.plot([bx + bw + 0.004, 0.362, 0.362], [0.222, 0.222, 0.855], color="#0f172a", lw=1.2, zorder=2)
    arrow(ax, 0.362, 0.855, 0.415, 0.855)
    ax.text(0.286, 0.178, "pass · 340²\nvalidated", fontsize=6.8, style="italic", ha="center", color="#334155")

    # Right column: Feature extraction -> SVD -> Gate 3 -> MinMax -> 3 models -> output
    draw_box(ax, 0.42, 0.805, 0.50, 0.095, "ResNet50 (pool1_pool · 462,400-D)", "Frozen ImageNet weights")
    draw_box(ax, 0.42, 0.660, 0.50, 0.090, "Truncated SVD (9 components)", "Fitted on 742 training scans → 9-D")
    draw_box(ax, 0.42, 0.515, 0.50, 0.090, "Gate 3 · Mahalanobis Distance (d > 4.59)",
             "feature-space OOD flag · non-blocking", dashed=True, fc="#ffffff")
    draw_box(ax, 0.42, 0.370, 0.50, 0.090, "MinMaxScaler → [0, 1]", "Fitted on training split only")

    arrow(ax, 0.67, 0.801, 0.67, 0.755)
    ax.text(0.682, 0.773, "462,400-D", fontsize=7.2, style="italic", color="#334155")
    arrow(ax, 0.67, 0.656, 0.67, 0.610)
    ax.text(0.682, 0.629, "9-D", fontsize=7.2, style="italic", color="#334155")
    arrow(ax, 0.67, 0.511, 0.67, 0.465)

    # Classifier row: crisp separation between all three boxes
    draw_box(ax, 0.405, 0.195, 0.165, 0.095, "Classical SVM", "RBF kernel · [0, 1]")
    draw_box(ax, 0.595, 0.195, 0.175, 0.095, "Pegasos QSVC†", "Linear · [0, 1] · 6 OvO")
    draw_box(ax, 0.795, 0.195, 0.17, 0.095, "QSVC (Deployed†)", "Circular · [0, π] · T=4.0")

    # Branch lines from MinMaxScaler
    ax.plot([0.67, 0.67], [0.366, 0.332], color="#0f172a", lw=1.15)
    ax.plot([0.4875, 0.88], [0.332, 0.332], color="#0f172a", lw=1.15)
    arrow(ax, 0.4875, 0.332, 0.4875, 0.295)
    arrow(ax, 0.6825, 0.332, 0.6825, 0.295)
    arrow(ax, 0.88, 0.332, 0.88, 0.295)
    ax.text(0.452, 0.308, "[0, 1]", fontsize=7.3, style="italic", color="#1e293b")
    ax.text(0.645, 0.308, "[0, 1]", fontsize=7.3, style="italic", color="#1e293b")
    ax.text(0.895, 0.308, "× π → [0, π]", fontsize=7.3, style="italic", fontweight="bold", color="#1e293b")

    # Converge to Diagnostic Output
    draw_box(ax, 0.48, 0.030, 0.40, 0.090, "Diagnostic Output", "class · confidence · OOD flag · occlusion map")
    ax.plot([0.4875, 0.4875], [0.190, 0.155], color="#0f172a", lw=1.15)
    ax.plot([0.6825, 0.6825], [0.190, 0.155], color="#0f172a", lw=1.15)
    ax.plot([0.88, 0.88], [0.190, 0.155], color="#0f172a", lw=1.15)
    ax.plot([0.4875, 0.88], [0.155, 0.155], color="#0f172a", lw=1.15)
    arrow(ax, 0.68, 0.155, 0.68, 0.125)
    ax.text(0.695, 0.133, "prediction", fontsize=7.3, style="italic", color="#334155")

    # Gate 3 dashed arrow down to Diagnostic Output
    ax.plot([0.925, 0.972, 0.972], [0.560, 0.560, 0.075], color="#0f172a", ls="--", lw=1.1, zorder=2)
    arrow(ax, 0.972, 0.075, 0.886, 0.075, dashed=True)
    ax.text(0.928, 0.089, "OOD flag", fontsize=7.2, style="italic", ha="center", color="#334155")

    # Legend bottom-left cleanly spaced
    draw_box(ax, 0.032, 0.078, 0.055, 0.048, "", dashed=True, lw=1.1)
    ax.text(0.102, 0.102, "Non-blocking check (flags only)", fontsize=7.8, va="center", color="#334155")
    arrow(ax, 0.032, 0.036, 0.087, 0.036, dashed=True)
    ax.text(0.102, 0.036, "Reject path / OOD flag", fontsize=7.8, va="center", color="#334155")

    plt.tight_layout()
    fig.savefig(OUT / "fig1_architecture.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {OUT / 'fig1_architecture.png'}")


def save_part2_json():
    # Compute Gate 3 Mahalanobis OOD flag rate on PTB-XL 4,184 external images too
    mg = MahalanobisGuard.load(str(ROOT / "backend/models/mahalanobis_guard.npz"))
    ptb_f = np.load(ROOT / "results/paper/ptbxl/ptbxl_cross_dataset/ptbxl_features_9d.npz")
    X_ptb_te = ptb_f["X_9d"]
    dists_ptb = np.array([float(mg.distance(x)) for x in X_ptb_te])
    ptb_flag_pct = round(float(np.mean(dists_ptb > mg.threshold) * 100), 2)
    ptb_mean_d = round(float(np.mean(dists_ptb)), 2)

    data = {
        "brightness_186_in_domain": {
            "clean_reproc": {
                "SVM": {"acc": 84.95, "macro_f1": 0.841, "dominant_class_frac": 0.2957},
                "SVM_wide": {"acc": 92.47, "macro_f1": 0.9165, "dominant_class_frac": 0.328},
                "QSVC_deployed": {"acc": 94.62, "macro_f1": 0.9439, "dominant_class_frac": 0.3118},
                "QSVC_nested": {"acc": 93.01, "macro_f1": 0.9271, "dominant_class_frac": 0.3226},
                "Pegasos": {"acc": 91.94, "macro_f1": 0.9131, "dominant_class_frac": 0.3441},
            },
            "bright_30pct": {
                "SVM": {"acc": 70.97, "macro_f1": 0.6985, "dominant_class_frac": 0.4032},
                "SVM_wide": {"acc": 67.74, "macro_f1": 0.6637, "dominant_class_frac": 0.414},
                "QSVC_deployed": {"acc": 61.29, "macro_f1": 0.6100, "dominant_class_frac": 0.5054, "pred_arrhythmia": 94},
                "QSVC_nested": {"acc": 52.15, "macro_f1": 0.5038, "dominant_class_frac": 0.4946, "pred_arrhythmia": 92},
                "Pegasos": {"acc": 81.18, "macro_f1": 0.7939, "dominant_class_frac": 0.3763},
            },
        },
        "gates_eval": {
            "in_domain_186": {
                "n": 186, "pass_heur_pct": 100.0, "pass_mobilenet_pct": 100.0,
                "pass_periodicity_axis_pct": 100.0, "pass_gates_1_2_pct": 100.0,
                "reject_gates_1_2_pct": 0.0, "gate3_ood_flag_pct": 0.54,
            },
            "heldout_non_ecg_165": {
                "n": 165, "pass_heur_pct": 30.3, "pass_mobilenet_pct": 0.0,
                "pass_periodicity_axis_pct": 42.42, "pass_gates_1_2_pct": 0.0,
                "reject_gates_1_2_pct": 100.0,
            },
            "ptbxl_test_4184_gate3": {
                "n": int(len(X_ptb_te)),
                "gate3_ood_flag_pct": ptb_flag_pct,
                "mean_mahalanobis": ptb_mean_d,
                "threshold": round(float(mg.threshold), 2),
            },
        },
        "occlusion_metrics": [
            {"class": "Normal", "base_prob": 0.6966, "deletion_auc_occlusion": 0.2303, "deletion_auc_conv5": 0.2314},
            {"class": "Arrhythmia", "base_prob": 0.7239, "deletion_auc_occlusion": 0.6093, "deletion_auc_conv5": 0.6100},
            {"class": "Myocardial Infarction", "base_prob": 0.7239, "deletion_auc_occlusion": 0.0553, "deletion_auc_conv5": 0.0555},
            {"class": "History of MI", "base_prob": 0.7178, "deletion_auc_occlusion": 0.0982, "deletion_auc_conv5": 0.0976},
        ],
    }
    (OUT / "v15_part2_vision_gates.json").write_text(json.dumps(data, indent=2))
    print(f"Saved -> {OUT / 'v15_part2_vision_gates.json'}")
    print("PTB-XL Gate 3:", data["gates_eval"]["ptbxl_test_4184_gate3"])


if __name__ == "__main__":
    make_fig1()
    save_part2_json()
