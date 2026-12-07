
import numpy as np

from classical_correlations import (
    classical_correlations,
)

from entanglement import bipartition_entanglement


def check_state(name, A, expected):

    result = classical_correlations(A)

    np.testing.assert_allclose(
        result["mutual_information"],
        expected,
        atol=1e-12,
        rtol=0.0,
    )

    print(f"{name}: PASSED")


# Test 1: Product state

A = np.zeros((2, 2, 2), dtype=complex)

A[0, 0, 0] = 1.0

check_state(
    "Product state", A,
    [0.0, 0.0, 0.0],
)


# Test 2: Electron-ion Bell state

A = np.zeros((2, 2, 2), dtype=complex)

A[0, 0, 0] = 1.0 / np.sqrt(2)
A[1, 1, 0] = 1.0 / np.sqrt(2)

check_state(
    "Bell state", A,
    [1.0, 1.0, 0.0],
)


# Test 3: Symmetric W state

A = np.zeros((2, 2, 2), dtype=complex)

A[0, 1, 0] = 1.0 / np.sqrt(3)
A[1, 0, 0] = 1.0 / np.sqrt(3)
A[0, 0, 1] = 1.0 / np.sqrt(3)

S = bipartition_entanglement(A)["entropy"]

check_state(
    "W state", A, S,
)


# Test 4: Entanglement hidden in phases

A = np.zeros((2, 2, 2), dtype=complex)

A[0, 0, 0] =  0.5
A[0, 1, 0] =  0.5
A[1, 0, 0] =  0.5
A[1, 1, 0] = -0.5

check_state(
    "Phase-encoded Bell state", A,
    [0.0, 0.0, 0.0],
)

S = bipartition_entanglement(A)["entropy"]

np.testing.assert_allclose(
    S,
    [1.0, 1.0, 0.0],
    atol=1e-12,
    rtol=0.0,
)

print("Phase-encoded entanglement: PASSED")

print("\nAll classical correlation tests PASSED")
