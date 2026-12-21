"""
Patch noise model results + noise_degradation.png into QuCardio_Paper_v12.tex
and rebuild the Overleaf bundle once noise simulation finishes.

Usage:
  ./venv/bin/python scripts/journal/patch_noise_into_paper.py
"""
import json
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
NOISE_JSON = ROOT / "results" / "paper" / "noise_model" / "noise_accuracy.json"
NOISE_PNG  = ROOT / "results" / "paper" / "noise_model" / "noise_degradation.png"
PAPER_TEX  = ROOT / "Doc" / "Conference_CRC" / "drafts" / "QuCardio_Paper_v12.tex"


def main():
    if not NOISE_JSON.exists():
        print(f"ERROR: {NOISE_JSON} not found yet. Wait for noise simulation to complete.")
        sys.exit(1)

    data = json.loads(NOISE_JSON.read_text())
    tex  = PAPER_TEX.read_text()

    depol = data.get("depolarizing", [])
    nisq  = data.get("nisq_profiles", [])
    rows = []
    for r in depol:
        purity = "1.0000" if r["mean_purity"] >= 1.0 else f"{r['mean_purity']:.4f}"
        label = "Noiseless baseline" if r["p_2q"] == 0.0 else f"Depolarizing ($p_{{2q}}={r['p_2q']}$)"
        rows.append(f"{label} & {r['p_2q']:.3f} & {purity} & {r['accuracy']:.2f}\\% \\\\")
    for r in nisq:
        name = r["label"].split("(")[0].strip()
        t1 = int(r["t1_us"]) if r.get("t1_us") is not None else "?"
        t2 = int(r["t2_us"]) if r.get("t2_us") is not None else "?"
        purity = f"{r['mean_purity']:.4f}"
        rows.append(
            f"{name} ($T_1{{=}}{t1}\\,\\mu$s, $T_2{{=}}{t2}\\,\\mu$s) & "
            f"{r['p_2q']:.3f} & {purity} & {r['accuracy']:.2f}\\% \\\\"
        )

    rows_block = "%%NOISE_ROWS_START%%\n" + "\n".join(rows) + "\n%%NOISE_ROWS_END%%"
    tex = re.sub(
        r"%%NOISE_ROWS_START%%.*?%%NOISE_ROWS_END%%",
        lambda _m: rows_block,
        tex,
        flags=re.DOTALL,
    )

    if NOISE_PNG.exists():
        fig_block = "\n".join([
            "%%NOISE_FIG_START%%",
            r"\begin{figure}[!t]",
            r"\centering",
            r"\includegraphics[width=\linewidth]{noise_degradation.png}",
            r"\caption{QSVC accuracy and mean quantum state purity $\mathrm{Tr}(\rho^2)$ under Qiskit Aer density-matrix noise sweeps.}",
            r"\label{fig:noise}",
            r"\end{figure}",
            "%%NOISE_FIG_END%%",
        ])
        tex = re.sub(
            r"%%NOISE_FIG_START%%.*?%%NOISE_FIG_END%%",
            lambda _m: fig_block,
            tex,
            flags=re.DOTALL,
        )

    PAPER_TEX.write_text(tex)
    print(f"Updated {PAPER_TEX}")

    # Rebuild bundle zip cleanly
    subprocess.run([sys.executable, str(ROOT / "scripts/journal/build_overleaf_bundle.py")], check=True)


if __name__ == "__main__":
    main()
