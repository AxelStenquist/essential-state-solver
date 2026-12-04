
from pathlib import Path

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    schmidt_coefficients,
)

import numpy as np

root = Path(__file__).resolve().parents[1]
convergence = root / "results" / "convergence"

simulations = [
    (1.2, "Ne201_Np905"),
    (2.4, "Ne201_Np1167_Wp2p4"),
    (4.8, "Ne201_Np1691_Wp4p8"),
]

print(
    f"{'Bandwidth / Omega0':>20}"
    f"{'Entropy':>18}"
    f"{'Log. negativity':>18}"
    f"{'Change EN':>18}"
)

previous = None

for bandwidth, directory in simulations:

    state = load_wavefunction(
        convergence
        / directory
        / "helium_wavefunction_pulse_end"
    )

    A = construct_ionized_state(state)

    s = schmidt_coefficients(A, axis=1)

    probabilities = s**2
    positive = probabilities[probabilities > 0]

    S = -np.sum(positive * np.log2(positive))
    EN = 2.0 * np.log2(np.sum(s))

    change = (
        EN - previous
        if previous is not None
        else 0.0
    )

    print(
        f"{bandwidth:20.1f}"
        f"{S:18.10f}"
        f"{EN:18.10f}"
        f"{change:+18.6e}"
    )

    previous = EN
