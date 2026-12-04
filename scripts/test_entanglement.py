
import numpy as np

from entanglement import (
    reduced_density_matrix,
    von_neumann_entropy,
    purity,
    schmidt_coefficients,
    schmidt_entropy,
    partial_transpose,
    negativity,
    logarithmic_negativity,
    local_eigenbasis,
    project_subsystem,
    compressed_negativity_bounds,
    schmidt_logarithmic_negativity,
    bipartition_entanglement,
)

def check(actual, expected):

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-12,
        rtol=0.0,
    )


# -------------------------------------------------
# Test 1: Product state |000>
# -------------------------------------------------

A = np.zeros((2, 2, 2), dtype=complex)

A[0, 0, 0] = 1.0

expected = np.array([
    [1, 0],
    [0, 0],
])

for subsystem in range(3):

    rho = reduced_density_matrix(A, subsystem)

    check(rho, expected)

print("Product state test PASSED")


# -------------------------------------------------
# Test 2: Bell state (|00> + |11>) / sqrt(2)
# -------------------------------------------------

A = np.zeros((2, 2), dtype=complex)

A[0, 0] = 1.0 / np.sqrt(2.0)
A[1, 1] = 1.0 / np.sqrt(2.0)

expected = np.eye(2) / 2.0

check(reduced_density_matrix(A, 0), expected)
check(reduced_density_matrix(A, 1), expected)

print("Bell state test PASSED")


# -------------------------------------------------
# Test 3: GHZ state (|000> + |111>) / sqrt(2)
# -------------------------------------------------

A = np.zeros((2, 2, 2), dtype=complex)

A[0, 0, 0] = 1.0 / np.sqrt(2.0)
A[1, 1, 1] = 1.0 / np.sqrt(2.0)

# Single-subsystem reduced density matrices
for subsystem in range(3):

    rho = reduced_density_matrix(A, subsystem)

    check(rho, np.eye(2) / 2.0)

# Two-subsystem reduced density matrix
expected = np.diag([0.5, 0.0, 0.0, 0.5])

check(
    reduced_density_matrix(A, (0, 1)),
    expected,
)

print("GHZ state test PASSED")


# -------------------------------------------------
# Test 4: Complex coherence
# -------------------------------------------------

# (|0> + i|1>) / sqrt(2) tensor |0>

A = np.zeros((2, 2), dtype=complex)

A[0, 0] = 1.0 / np.sqrt(2.0)
A[1, 0] = 1j / np.sqrt(2.0)

expected = 0.5 * np.array([
    [1.0, -1j],
    [1j, 1.0],
])

check(
    reduced_density_matrix(A, 0),
    expected,
)

print("Complex coherence test PASSED")

print("\nAll reduced density matrix tests PASSED")



# -------------------------------------------------
# Test 5: Entropy and purity of a product state
# -------------------------------------------------

A = np.zeros((2, 2, 2), dtype=complex)
A[0, 0, 0] = 1.0

for axis in range(3):

    rho = reduced_density_matrix(A, axis)

    check(von_neumann_entropy(rho), 0.0)
    check(purity(rho), 1.0)
    check(schmidt_entropy(A, axis), 0.0)

print("Product state entropy test PASSED")


# -------------------------------------------------
# Test 6: Bell state
# -------------------------------------------------

A = np.eye(2, dtype=complex) / np.sqrt(2.0)

for axis in range(2):

    rho = reduced_density_matrix(A, axis)

    check(von_neumann_entropy(rho), 1.0)
    check(purity(rho), 0.5)

    check(
        schmidt_coefficients(A, axis),
        [1.0 / np.sqrt(2.0)] * 2,
    )

    check(schmidt_entropy(A, axis), 1.0)

print("Bell state entropy test PASSED")


# -------------------------------------------------
# Test 7: GHZ state
# -------------------------------------------------

A = np.zeros((2, 2, 2), dtype=complex)

A[0, 0, 0] = 1.0 / np.sqrt(2.0)
A[1, 1, 1] = 1.0 / np.sqrt(2.0)

for axis in range(3):

    rho = reduced_density_matrix(A, axis)

    check(von_neumann_entropy(rho), 1.0)
    check(purity(rho), 0.5)
    check(schmidt_entropy(A, axis), 1.0)

print("GHZ state entropy test PASSED")


# -------------------------------------------------
# Test 8: W state
# -------------------------------------------------

A = np.zeros((2, 2, 2), dtype=complex)

A[1, 0, 0] = 1.0 / np.sqrt(3.0)
A[0, 1, 0] = 1.0 / np.sqrt(3.0)
A[0, 0, 1] = 1.0 / np.sqrt(3.0)

expected_entropy = (
    -(2.0 / 3.0) * np.log2(2.0 / 3.0)
    -(1.0 / 3.0) * np.log2(1.0 / 3.0)
)

for axis in range(3):

    rho = reduced_density_matrix(A, axis)

    check(
        von_neumann_entropy(rho),
        expected_entropy,
    )

    check(purity(rho), 5.0 / 9.0)

    check(
        schmidt_entropy(A, axis),
        expected_entropy,
    )

print("W state entropy test PASSED")


# -------------------------------------------------
# Test 9: Arbitrary complex tripartite state
# -------------------------------------------------

rng = np.random.default_rng(42)

A = (
    rng.normal(size=(2, 5, 7))
    + 1j * rng.normal(size=(2, 5, 7))
)

A /= np.linalg.norm(A)

for axis in range(3):

    rho = reduced_density_matrix(A, axis)

    S_rho = von_neumann_entropy(rho)
    S_schmidt = schmidt_entropy(A, axis)

    check(S_rho, S_schmidt)

print("Complex Schmidt decomposition test PASSED")

print("\nAll entanglement tests PASSED")


# -------------------------------------------------
# Test 10: Product state
# -------------------------------------------------

psi = np.array([1, 0, 0, 0], dtype=complex)

rho = np.outer(psi, psi.conj())

check(negativity(rho, (2, 2)), 0.0)

check(
    logarithmic_negativity(rho, (2, 2)),
    0.0,
)

print("Product state negativity test PASSED")


# -------------------------------------------------
# Test 11: Bell state
# -------------------------------------------------

psi = np.array(
    [1, 0, 0, 1],
    dtype=complex,
) / np.sqrt(2.0)

rho = np.outer(psi, psi.conj())

rho_pt = partial_transpose(rho, (2, 2))

expected = 0.5 * np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
])

check(rho_pt, expected)

check(
    np.linalg.eigvalsh(rho_pt),
    [-0.5, 0.5, 0.5, 0.5],
)

check(negativity(rho, (2, 2)), 0.5)

check(
    logarithmic_negativity(rho, (2, 2)),
    1.0,
)

print("Bell state negativity test PASSED")


# -------------------------------------------------
# Test 12: Reduced GHZ state
# -------------------------------------------------

A = np.zeros((2, 2, 2), dtype=complex)

A[0, 0, 0] = 1.0 / np.sqrt(2.0)
A[1, 1, 1] = 1.0 / np.sqrt(2.0)

for pair in [(0, 1), (0, 2), (1, 2)]:

    rho = reduced_density_matrix(A, pair)

    check(
        logarithmic_negativity(rho, (2, 2)),
        0.0,
    )

print("GHZ state negativity test PASSED")


# -------------------------------------------------
# Test 13: Reduced W state
# -------------------------------------------------

A = np.zeros((2, 2, 2), dtype=complex)

A[1, 0, 0] = 1.0 / np.sqrt(3.0)
A[0, 1, 0] = 1.0 / np.sqrt(3.0)
A[0, 0, 1] = 1.0 / np.sqrt(3.0)

expected_N = (np.sqrt(5.0) - 1.0) / 6.0

expected_log_N = np.log2(
    1.0 + 2.0 * expected_N
)

for pair in [(0, 1), (0, 2), (1, 2)]:

    rho = reduced_density_matrix(A, pair)

    check(
        negativity(rho, (2, 2)),
        expected_N,
    )

    check(
        logarithmic_negativity(rho, (2, 2)),
        expected_log_N,
    )

print("W state negativity test PASSED")


# -------------------------------------------------
# Test 14: Unequal subsystem dimensions
# and complex amplitudes
# -------------------------------------------------

A = np.zeros((2, 3), dtype=complex)

A[0, 0] = 1.0 / np.sqrt(2.0)
A[1, 2] = 1j / np.sqrt(2.0)

psi = A.flatten()

rho = np.outer(psi, psi.conj())

for subsystem in (0, 1):

    rho_pt = partial_transpose(
        rho, (2, 3), subsystem
    )

    # Applying the partial transpose twice
    # should recover the original matrix.
    check(
        partial_transpose(
            rho_pt, (2, 3), subsystem
        ),
        rho,
    )

    check(
        logarithmic_negativity(
            rho, (2, 3), subsystem
        ),
        1.0,
    )

print("Complex unequal-dimension test PASSED")

print("\nAll entanglement tests PASSED")


# -------------------------------------------------
# Test 15: Complete local basis transformation
# -------------------------------------------------

rng = np.random.default_rng(42)

A = (
    rng.normal(size=(2, 3, 4))
    + 1j * rng.normal(size=(2, 3, 4))
)

A /= np.linalg.norm(A)

rho = reduced_density_matrix(A, (1, 2))

E_reference = logarithmic_negativity(
    rho, (3, 4)
)

_, Ue = local_eigenbasis(A, 1)
_, Ul = local_eigenbasis(A, 2)

B = project_subsystem(A, Ue, 1)
B = project_subsystem(B, Ul, 2)

# Complete basis transformation preserves norm
check(np.sum(np.abs(B)**2), 1.0)

rho_transformed = reduced_density_matrix(
    B, (1, 2)
)

E_transformed = logarithmic_negativity(
    rho_transformed, (3, 4)
)

# Entanglement is invariant under local unitaries
check(E_transformed, E_reference)

# Transform back to the original basis
B = project_subsystem(B, Ul.conj().T, 2)
B = project_subsystem(B, Ue.conj().T, 1)

check(B, A)

print("Local basis transformation test PASSED")


# -------------------------------------------------
# Test 16: Truncated local basis
# -------------------------------------------------

eigenvalues, Ue = local_eigenbasis(A, 1)

# Retain the two largest electron modes
B = project_subsystem(A, Ue[:, :2], 1)

retained = np.sum(np.abs(B)**2)

# Population should equal the sum of retained
# eigenvalues of the reduced electron density matrix
check(retained, np.sum(eigenvalues[:2]))

B /= np.sqrt(retained)

rho_small = reduced_density_matrix(B, (1, 2))

N_small = negativity(rho_small, (2, 4))

lower_bound = np.log2(
    1.0 + 2.0 * retained * N_small
)

assert lower_bound <= E_reference + 1e-12

print("Truncated local basis test PASSED")

print("\nAll entanglement tests PASSED")


# -------------------------------------------------
# Test 17: Electron-photon negativity bounds
# -------------------------------------------------

rng = np.random.default_rng(42)

A = (
    rng.normal(size=(2, 5, 7))
    + 1j * rng.normal(size=(2, 5, 7))
)

A /= np.linalg.norm(A)

# Exact result without compression
rho = reduced_density_matrix(A, (1, 2))

E_reference = logarithmic_negativity(
    rho, (5, 7)
)

_, Ue = local_eigenbasis(A, 1)
_, Ul = local_eigenbasis(A, 2)

for re, rl in [(2, 2), (3, 4), (4, 6), (5, 7)]:

    bounds = compressed_negativity_bounds(
        A,
        Ue[:, :re],
        Ul[:, :rl],
    )

    assert bounds["lower"] <= E_reference + 1e-12
    assert bounds["upper"] >= E_reference - 1e-12

    check(
        bounds["retained"] + bounds["discarded"],
        1.0,
    )

# Full basis: both bounds recover the exact result
check(bounds["lower"], E_reference)
check(bounds["upper"], E_reference)

print("Negativity truncation bounds test PASSED")

print("\nAll entanglement tests PASSED")


# -------------------------------------------------
# Test 18: Pure-state logarithmic negativity
# -------------------------------------------------

from entanglement import schmidt_logarithmic_negativity

rng = np.random.default_rng(42)

A = (
    rng.normal(size=(3, 5))
    + 1j * rng.normal(size=(3, 5))
)

A /= np.linalg.norm(A)

psi = A.flatten()

rho = np.outer(psi, psi.conj())

E_reference = logarithmic_negativity(
    rho, (3, 5)
)

for axis in range(2):

    E_schmidt = schmidt_logarithmic_negativity(
        A, axis
    )

    check(E_schmidt, E_reference)

print("Pure-state logarithmic negativity test PASSED")

print("\nAll entanglement tests PASSED")
