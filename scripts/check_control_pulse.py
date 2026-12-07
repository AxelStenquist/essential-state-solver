
from pathlib import Path

import numpy as np

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    bipartition_entanglement,
)

from classical_correlations import classical_correlations

root = Path(__file__).resolve().parents[1]

results = (
    root / "results" / "two_pulse"
    / "rotation_only" / "f_1.000000"
)

before = load_wavefunction(
    results / "helium_wavefunction_control_start"
)

after = load_wavefunction(
    results / "helium_wavefunction_pulse_end"
)

A = construct_ionized_state(before)
B = construct_ionized_state(after)


# Ideal instantaneous rotation

U = np.array([
    [1.0, -1.0],
    [1.0,  1.0],
]) / np.sqrt(2.0)

B_ideal = np.einsum("ab,bij->aij", U, A)


# Ground-state population must be preserved

Pg_before = abs(before["g"])**2
Pg_after = abs(after["g"])**2

np.testing.assert_allclose(
    Pg_before, Pg_after,
    atol=1e-14,
    rtol=0.0,
)

print("Neutral population conservation: PASSED")


# Quantum entanglement

S_before = bipartition_entanglement(A)["entropy"]

S_after = bipartition_entanglement(B)["entropy"]

S_ideal = bipartition_entanglement(
    B_ideal
)["entropy"]


# Classical correlations

C_before = classical_correlations(
    A
)["mutual_information"]

C_after = classical_correlations(
    B
)["mutual_information"]

C_ideal = classical_correlations(
    B_ideal
)["mutual_information"]


names = ["I|egamma", "e|Igamma", "gamma|eI"]

print("\nQuantum entanglement entropy:")

print(
    f"{'Bipartition':>15}"
    f"{'Before':>15}"
    f"{'Ideal':>15}"
    f"{'Numerical':>15}"
)

for i, name in enumerate(names):

    print(
        f"{name:>15}"
        f"{S_before[i]:15.8f}"
        f"{S_ideal[i]:15.8f}"
        f"{S_after[i]:15.8f}"
    )

print("\nClassical mutual information:")

print(
    f"{'Bipartition':>15}"
    f"{'Before':>15}"
    f"{'Ideal':>15}"
    f"{'Numerical':>15}"
)

for i, name in enumerate(names):

    print(
        f"{name:>15}"
        f"{C_before[i]:15.8f}"
        f"{C_ideal[i]:15.8f}"
        f"{C_after[i]:15.8f}"
    )

print("\nDifference from ideal rotation:")

print(
    "Maximum entropy difference: "
    f"{np.max(np.abs(S_after - S_ideal)):.8e}"
)

print(
    "Maximum classical correlation difference: "
    f"{np.max(np.abs(C_after - C_ideal)):.8e}"
)
