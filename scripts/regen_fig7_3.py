"""
Regenerate Fig 7.3 (Topology Ablation) with ALL 5 topologies and both models.
Values from Table 7.4 / Table 7.5 and the ST-2C experimental run.

The old figure incorrectly only showed 2 topologies (Circular vs Linear).
This corrected figure shows: linear, full, circular, sca, pairwise
for both QSVC and Pegasos QSVC.

Run from project root:
  python scripts/regen_fig7_3.py
"""

import sys
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run():
    print("Regenerating Fig 7.3: Entanglement Topology Ablation (all 5 topologies)")

    # Values from Tables 7.4/7.5 (QSVC) and ST-2C experimental run (Pegasos)
    # Table 7.5 QSVC values:
    #   Linear: 93.01%, Pairwise: 93.01%, Full: 92.47%,
    #   Circular (selected): 94.62%, SCA: 94.62%
    # Pegasos values from the layerwise ablation run output:
    #   linear: 89.78%, full: 88.2%, circular: 91.94%, sca: 90.9%, pairwise: 88.2%

    topologies = ['Linear', 'Full', 'Circular\n(Selected)', 'SCA', 'Pairwise']

    qsvc_accs    = [93.01, 92.47, 94.62, 94.62, 93.01]
    pegasos_accs = [89.78, 88.20, 91.94, 90.90, 88.20]

    x = np.arange(len(topologies))
    w = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.5))

    b1 = ax.bar(x - w/2, qsvc_accs,    w, label='QSVC',         color='#3b82f6', edgecolor='white', zorder=3)
    b2 = ax.bar(x + w/2, pegasos_accs, w, label='Pegasos QSVC', color='#7c3aed', edgecolor='white', zorder=3)

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f'{bar.get_height():.1f}%', ha='center', va='bottom',
                fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(topologies, fontsize=10, fontweight='bold')
    ax.set_ylabel('Test Accuracy (%)', fontsize=11, fontweight='bold')
    ax.set_ylim(84, 100)
    ax.set_title('Entanglement Topology Ablation\n'
                 '(ZZFeatureMap, 9 qubits, reps=2, MinMax $[0, \\pi]$)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()

    # Save to results/paper/main (where the report picks it up)
    out_dir = Path('results/paper/main')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'topology_ablation.png'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved -> {out_path}")
    print("  Copy this file to your Overleaf project as image_7.3.png")


if __name__ == '__main__':
    run()
