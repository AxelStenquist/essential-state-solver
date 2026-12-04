
from pathlib import Path
from time import perf_counter

import numpy as np

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    reduced_density_matrix,
    negativity,
    logarithmic_negativity,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

pairs = [
    ("Ion-Electron", (0, 1)),
    ("Ion-Photon", (0, 2)),
]

for stage in ["pulse_end", "final"]:

    state = load_wavefunction(
        results / f"helium_wavefunction_{stage}"
    )

    A = construct_ionized_state(state)

    print(f"\n--- {stage} ---")

    for name, pair in pairs:

        start = perf_counter()

        dims = tuple(
            A.shape[axis] for axis in pair
        )

        rho = reduced_density_matrix(A, pair)

        N = negativity(rho, dims)

        E_N = np.log2(1.0 + 2.0 * N)

        elapsed = perf_counter() - start

        print(f"\n{name}:")

        print("  Subsystem dimensions:", dims)

        print("  Density matrix shape:", rho.shape)

        print(
            f"  Matrix memory: "
            f"{rho.nbytes / 1e6:.3f} MB"
        )

        print(f"  Negativity: {N:.12f}")

        print(
            f"  Logarithmic negativity: "
            f"{E_N:.12f}"
        )

        print(
            f"  Computation time: "
            f"{elapsed:.3f} s"
        )

