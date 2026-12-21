# How to Compile QuCardio Paper to PDF (Local & Overleaf)

## Option 1: Compile Locally on Ubuntu / Debian Linux
Install TeX Live with IEEEtran & required packages (one-time setup):
```bash
sudo apt update
sudo apt install -y texlive-latex-base texlive-latex-extra texlive-publishers texlive-fonts-recommended
```

Then compile `main.tex` inside `paper_bundle/` (run `pdflatex` twice for cross-references):
```bash
cd /home/karthik/projects/QuCardio/paper_bundle
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
Output PDF will be created at `paper_bundle/main.pdf`.

## Option 2: Compile on Overleaf (Zero Installation)
1. Upload `QuCardio_Overleaf_Bundle.zip` via **New Project -> Upload Project**.
2. Click **Recompile**. Overleaf automatically selects `main.tex` and loads all 17 figures from `figures/`.

## Updating After Noise Simulation Finishes
When `scripts/journal/run_noise_tomorrow.py` finishes generating `results/paper/noise_model/noise_accuracy.json` and `noise_degradation.png`:
```bash
cd /home/karthik/projects/QuCardio
./venv/bin/python scripts/journal/patch_noise_into_paper.py
```
This automatically fills Table XII, enables Fig. `noise_degradation.png`, and rebuilds `paper_bundle/` + `QuCardio_Overleaf_Bundle.zip`.
