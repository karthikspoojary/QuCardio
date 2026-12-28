"""
KTA sweep across all 400 nominal ablation configurations (5 scalings x 5 entanglement labels x 4 depths x 4 C).

Under Qiskit 1.2.4 (n=9), pairwise==linear and sca==circular, leaving 3 canonical topologies
and 5 x 3 x 4 = 60 distinct circuits (raw features are recovered by inverting minmax_scaler.pkl).
We compute each distinct training/test kernel once, record centered KTA on the 742 training scans
plus Spearman correlation with C=5 holdout accuracy across all 60 distinct circuits, and populate
all 400 nominal entries in results/paper/ablation/kta_all_configs.json.

Saves: results/paper/ablation/kta_all_configs.json
"""
import os
import sys, json
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

sys.path.append('.')
import config
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

OUT = Path('results/paper/ablation/kta_all_configs.json')

# ── Load data & scaler ─────────────────────────────────────────────────────────
d       = np.load(config.FEATURES_DIR / 'features_9d.npz')
X_01    = d['train_features']   # (742, 9) MinMax [0,1]
X_te_01 = d['test_features']    # (186, 9) MinMax [0,1]
y_train = d['y_train']
y_test  = d['y_test']
N       = len(y_train)
scaler  = joblib.load(config.MODELS_DIR / 'minmax_scaler.pkl')

# ── Target kernel matrix Y (centered multiclass) ──────────────────────────────
n_cls = 4
Y_raw = np.where(y_train[:, None] == y_train[None, :], 1.0, -1.0/(n_cls-1))
H     = np.eye(N) - np.ones((N,N))/N
Y_c   = H @ Y_raw @ H

def kta(K: np.ndarray, Y_c: np.ndarray) -> float:
    K_c = H @ K @ H
    num = np.trace(K_c.T @ Y_c)
    den = np.sqrt(np.trace(K_c.T @ K_c) * np.trace(Y_c.T @ Y_c)) + 1e-12
    return float(num / den)

# ── Encoding transforms ────────────────────────────────────────────────────────
def encode(X_mm, name):
    if name == 'raw':
        return scaler.inverse_transform(X_mm)
    if name == 'l2_norm':
        norms = np.linalg.norm(X_mm, axis=1, keepdims=True) + 1e-9
        return X_mm / norms
    if name == 'minmax_01':
        return X_mm.copy()
    if name == 'minmax_0pi':
        return X_mm * np.pi
    if name == 'minmax_02pi':
        return X_mm * 2 * np.pi
    raise ValueError(f"Unknown encoding {name}")

ENCODINGS      = ['raw', 'l2_norm', 'minmax_01', 'minmax_0pi', 'minmax_02pi']
ENTANGLEMENTS  = ['linear', 'full', 'circular', 'pairwise', 'sca']
TOPOLOGY_CANON = {'linear': 'linear', 'pairwise': 'linear', 'circular': 'circular', 'sca': 'circular', 'full': 'full'}
REPS_LIST      = [1, 2, 3, 4]
C_VALUES       = [0.1, 1.0, 5.0, 10.0]

ENT_MAP = {
    'linear':   'linear',
    'full':     'full',
    'circular': 'circular',
    'pairwise': 'pairwise',
    'sca':      'sca',
}

def _eval_one(canon_key):
    enc_name, canon_ent, reps = canon_key
    X_enc = encode(X_01, enc_name)
    X_te_enc = encode(X_te_01, enc_name)
    fm = ZZFeatureMap(feature_dimension=9, reps=reps, entanglement=ENT_MAP[canon_ent])
    svs_tr = np.array([Statevector(fm.assign_parameters(x)).data for x in X_enc])
    svs_te = np.array([Statevector(fm.assign_parameters(x)).data for x in X_te_enc])
    K_tr = (np.abs(np.dot(svs_tr, svs_tr.conj().T)) ** 2).real
    K_te = (np.abs(np.dot(svs_te, svs_tr.conj().T)) ** 2).real
    score = kta(K_tr, Y_c)
    acc_c5 = float(accuracy_score(y_test, SVC(kernel='precomputed', C=5.0, random_state=42).fit(K_tr, y_train).predict(K_te)) * 100.0)
    return canon_key, {'kta': score, 'acc_c5': acc_c5}

if __name__ == '__main__':
    distinct_keys = [(e, t, r) for e in ENCODINGS for t in ['linear', 'circular', 'full'] for r in REPS_LIST]
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        distinct_records = dict(ex.map(_eval_one, distinct_keys))

    results = {}
    for enc_name in ENCODINGS:
        for ent_name in ENTANGLEMENTS:
            canon_ent = TOPOLOGY_CANON[ent_name]
            for reps in REPS_LIST:
                score = distinct_records[(enc_name, canon_ent, reps)]['kta']
                for C in C_VALUES:
                    cfg_key = f"{enc_name}|{ent_name}|reps{reps}|C{C}"
                    results[cfg_key] = {
                        'encoding':           enc_name,
                        'entanglement':       ent_name,
                        'canonical_topology': canon_ent,
                        'reps':               reps,
                        'C':                  C,
                        'kta':                round(score, 8),
                    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))

    ktas = [v['kta'] for v in distinct_records.values()]
    accs = [v['acc_c5'] for v in distinct_records.values()]
    rho, p_val = spearmanr(ktas, accs)
    print(f"KTA sweep complete — {len(results)} nominal configs ({len(distinct_records)} distinct circuits)")
    print(f"Distinct-circuit KTA range: {min(ktas):.4f} to {max(ktas):.4f} | Spearman(C=5): rho={rho:.4f}, p={p_val:.4f}")
    print(f"Saved -> {OUT}")
