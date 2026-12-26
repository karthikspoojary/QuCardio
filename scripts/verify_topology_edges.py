"""
Verify Qiskit 1.2.4 ZZFeatureMap(n=9) duplicate entanglement edge sets and statevector equivalence.

Confirms Section III-C:
  - linear   == pairwise (8 edges)
  - circular == sca      (9 edges)
  - full                 (36 edges)
resulting in 3 distinct topologies, 60 distinct circuits (5 x 3 x 4), and 240 distinct configurations.
"""

import numpy as np
import qiskit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector


def unique_edges(entanglement: str, n_qubits: int = 9, reps: int = 2) -> list[tuple[int, int]]:
    fm = ZZFeatureMap(feature_dimension=n_qubits, reps=reps, entanglement=entanglement).decompose()
    edges = {
        tuple(sorted((fm.find_bit(inst.qubits[0]).index, fm.find_bit(inst.qubits[1]).index)))
        for inst in fm.data
        if inst.operation.name == "cx"
    }
    return sorted(edges)


def main() -> None:
    print(f"Qiskit version: {qiskit.__version__}")
    for ent in ["linear", "pairwise", "circular", "sca", "full"]:
        edges = unique_edges(ent)
        print(f"  {ent:<8s}: {len(edges):2d} edges -> {edges}")

    assert unique_edges("linear") == unique_edges("pairwise")
    assert unique_edges("circular") == unique_edges("sca")

    rng = np.random.default_rng(42)
    X = rng.uniform(0.0, np.pi, size=(10, 9))
    for a, b in [("linear", "pairwise"), ("circular", "sca")]:
        for reps in [1, 2, 3, 4]:
            fm_a = ZZFeatureMap(9, reps=reps, entanglement=a)
            fm_b = ZZFeatureMap(9, reps=reps, entanglement=b)
            diffs = [
                np.linalg.norm(
                    Statevector(fm_a.assign_parameters(x)).data
                    - Statevector(fm_b.assign_parameters(x)).data
                )
                for x in X
            ]
            print(f"  max ||sv({a}) - sv({b})||_2 (reps={reps}): {max(diffs):.3e}")


if __name__ == "__main__":
    main()
