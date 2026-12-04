
from pathlib import Path

import numpy as np

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    reduced_density_matrix,
    von_neumann_entropy,
    purity,
    schmidt_entropy,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

entropies = {}

for stage in ["pulse_end", "final"]:

    state = load_wavefunction(
        results / f"helium_wavefunction_{stage}"
    )

    A = construct_ionized_state(state)

    entropies[stage] = {}

    print(f"\n--- {stage} ---")

    for axis, name in enumerate(
        ["Ion", "Electron", "Photon"]
    ):

        rho = reduced_density_matrix(A, axis)

        S = von_neumann_entropy(rho)
        P = purity(rho)

        S_schmidt = schmidt_entropy(A, axis)

        entropies[stage][name] = S

        print(f"\n{name}:")

        print(f"  Entropy: {S:.12f} bits")
        print(f"  Purity: {P:.12f}")

        print(
            f"  Schmidt entropy: "
            f"{S_schmidt:.12f} bits"
        )

        print(
            f"  Entropy consistency error: "
            f"{abs(S - S_schmidt):.3e}"
        )


print("\n--- Entropy changes ---")

for name in ["Ion", "Electron", "Photon"]:

    difference = (
        entropies["final"][name]
        - entropies["pulse_end"][name]
    )

    print(f"{name}: {difference:+.12f} bits")
