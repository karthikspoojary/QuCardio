"""
Verify all figures referenced in QKernelECG_Journal_v20.tex and package
an Overleaf-fast, pdflatex-ready bundle (paper_bundle/ + QuCardio_Overleaf_Bundle.zip).
Converts high-resolution PNG figures into compact 4:4:4 JPEGs (zero chroma subsampling,
max width 1800 px) so Overleaf compiles well inside the 20 s free timeout.
"""

import re
import shutil
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
TEX_SRC = ROOT / "Doc" / "Journal" / "QKernelECG_Journal_v20.tex"
BUNDLE_DIR = ROOT / "Doc" / "Journal" / "paper_bundle"
FIG_DIR = BUNDLE_DIR / "figures"
ZIP_OUT = ROOT / "Doc" / "Journal" / "QuCardio_Overleaf_Bundle.zip"

# Target bundle .jpg filename -> source PNG path relative to ROOT
FIGURE_MAP = {
    "fig1_architecture.jpg": "results/journal/fig1_architecture.png",
    "zzfeaturemap_circuit.jpg": "results/paper/main/zzfeaturemap_circuit.png",
    "classical_svm_cm.jpg": "results/paper/main/classical_svm_cm.png",
    "confusion_matrix_qsvc_tuned.jpg": "results/paper/main/confusion_matrix_qsvc_tuned.png",
    "confusion_matrix_pegasos_tuned.jpg": "results/paper/main/confusion_matrix_pegasos_tuned.png",
    "roc_curves_all_models.jpg": "results/paper/main/roc_curves_all_models.png",
    "calibration_all_models.jpg": "results/paper/main/calibration_all_models.png",
    "ablation_encoding.jpg": "results/paper/ablation/ablation_encoding.png",
    "ablation_entanglement.jpg": "results/paper/ablation/ablation_entanglement.png",
    "ablation_reps.jpg": "results/paper/ablation/ablation_reps.png",
    "ablation_svd_dims.jpg": "results/paper/ablation/ablation_svd_dims.png",
    "layer_ablation_bar.jpg": "results/paper/layer_ablation/layer_ablation_bar.png",
    "learning_curve.jpg": "results/paper/multiseed_cv/learning_curve.png",
    "cv_boxplot.jpg": "results/paper/multiseed_cv/cv_boxplot.png",
    "noise_degradation.jpg": "results/paper/noise_model/noise_degradation.png",
    "bidirectional_transfer_matrix.jpg": "results/journal/bidirectional_transfer_matrix.png",
    "occlusion_4class.jpg": "results/journal/occlusion_4class.png",
}


def convert_to_clean_jpeg(src: Path, dst: Path, max_w: int = 1800) -> None:
    with Image.open(src) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        if rgb.width > max_w:
            new_h = int(round(rgb.height * (max_w / rgb.width)))
            rgb = rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
        rgb.save(dst, format="JPEG", quality=92, subsampling=0, optimize=True)


def main():
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    copied = []
    missing = []
    for dst_name, rel_src in FIGURE_MAP.items():
        src = ROOT / rel_src
        if src.exists():
            convert_to_clean_jpeg(src, FIG_DIR / dst_name)
            copied.append(dst_name)
        else:
            missing.append((dst_name, rel_src))

    shutil.copy2(TEX_SRC, BUNDLE_DIR / "main.tex")
    readme = ROOT / "scripts" / "journal" / "README_COMPILE.md"
    if readme.exists():
        shutil.copy2(readme, BUNDLE_DIR / "README_COMPILE.md")

    active_lines = [
        ln for ln in TEX_SRC.read_text().splitlines()
        if not ln.lstrip().startswith("%")
    ]
    referenced = re.findall(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", "\n".join(active_lines)
    )
    broken = [
        r for r in referenced
        if not (FIG_DIR / Path(r).name).exists() and not (BUNDLE_DIR / r).exists()
    ]

    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(BUNDLE_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(BUNDLE_DIR))

    total_fig_kb = sum((FIG_DIR / f).stat().st_size for f in copied) / 1024
    print(f"Converted {len(copied)} figures into {FIG_DIR} ({total_fig_kb:.1f} KB total)")
    if missing:
        print(f"MISSING source figures: {missing}")
    print(f"Referenced in TeX: {len(referenced)} figures")
    if broken:
        print(f"WARNING -- broken image references in TeX: {broken}")
    else:
        print("OK -- ALL referenced images exist in paper_bundle/figures/")
    print(f"Zip archive ready: {ZIP_OUT} ({ZIP_OUT.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
