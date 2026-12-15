
from pathlib import Path

import numpy as np

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    reduced_density_matrix,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

np.set_printoptions(
    precision=8,
    suppress=True,
)

for stage in ["pulse_end", "final"]:

    state = load_wavefunction(
        results / f"helium_wavefunction_{stage}"
    )

    A = construct_ionized_state(state)

    print(f"\n--- {stage} ---")

    print("Tensor shape:", A.shape)
    print("Tensor norm:", np.sum(np.abs(A)**2))

    for axis, name in enumerate(
        ["Ion", "Electron", "Photon"]
    ):

        rho = reduced_density_matrix(A, axis)

        trace = np.trace(rho)

        hermiticity_error = np.max(
            np.abs(rho - rho.conj().T)
        )

        eigenvalues = np.linalg.eigvalsh(rho)

        print(f"\n{name} reduced density matrix:")

        print("  Shape:", rho.shape)
        print("  Trace:", trace)

        print(
            "  Hermiticity error:",
            hermiticity_error,
        )

        print(
            "  Minimum eigenvalue:",
            eigenvalues.min(),
        )

        print(
            "  Five largest eigenvalues:",
            eigenvalues[::-1][:5],
        )

        if axis == 0:

            print("\nIonic density matrix:")
            print(rho)
