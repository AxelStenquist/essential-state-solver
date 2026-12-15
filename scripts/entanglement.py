
import numpy as np


def construct_ionized_state(state):
    """
    Construct the normalized ion-electron-photon
    coefficient tensor.

    Axis 0: ion
    Axis 1: electron
    Axis 2: photon (including vacuum)

    Input amplitudes already contain the
    continuum quadrature weights.
    """

    alpha = state["alpha"]
    beta = state["beta"]
    gamma = state["gamma"]
    delta = state["delta"]

    Ne, Np = gamma.shape

    A = np.zeros(
        (2, Ne, Np + 1),
        dtype=complex,
    )

    # Zero-photon channels
    A[0, :, 0] = alpha
    A[1, :, 0] = beta

    # One-photon channels
    A[0, :, 1:] = gamma
    A[1, :, 1:] = delta

    # Normalize the retained ionized state
    population = np.sum(np.abs(A)**2)

    if not np.isfinite(population) or population <= 0:
        raise ValueError("Invalid ionized population")

    A /= np.sqrt(population)

    return A



def reduced_density_matrix(A, keep):
    """
    Calculate a reduced density matrix directly
    from a pure-state coefficient tensor.

    Parameters
    ----------
    A : ndarray
        Normalized coefficient tensor.

    keep : int or tuple of ints
        Subsystem axes to retain.

    Returns
    -------
    rho : ndarray
        Reduced density matrix.
    """

    if isinstance(keep, (int, np.integer)):
        keep = (keep,)
    else:
        keep = tuple(keep)

    if (
        not keep
        or len(set(keep)) != len(keep)
        or any(i < 0 or i >= A.ndim for i in keep)
    ):
        raise ValueError("Invalid subsystem indices")

    # Identify the subsystems to trace out
    trace_out = tuple(
        i for i in range(A.ndim)
        if i not in keep
    )

    # Move the retained subsystems to the front
    order = keep + trace_out

    A_ordered = np.transpose(A, order)

    # Combined Hilbert-space dimensions
    dim_keep = int(np.prod(
        [A.shape[i] for i in keep]
    ))

    dim_trace = int(np.prod(
        [A.shape[i] for i in trace_out]
    ))

    # Reshape the tensor into a matrix
    M = A_ordered.reshape(
        dim_keep,
        dim_trace,
    )

    # Perform the partial trace
    rho = M @ M.conj().T

    return rho



def density_eigenvalues(rho, tolerance=1e-12):
    """
    Return the eigenvalues of a normalized
    density matrix, removing numerical roundoff.
    """

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError("Density matrix must be square")

    if not np.all(np.isfinite(rho)):
        raise ValueError("Non-finite density matrix")

    if not np.allclose(
        rho, rho.conj().T,
        atol=tolerance, rtol=0.0
    ):
        raise ValueError("Density matrix is not Hermitian")

    if abs(np.trace(rho) - 1.0) > tolerance:
        raise ValueError("Density matrix is not normalized")

    eigenvalues = np.linalg.eigvalsh(rho)

    if eigenvalues.min() < -tolerance:
        raise ValueError(
            "Density matrix is not positive semidefinite"
        )

    # Remove small negative roundoff errors
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    eigenvalues /= eigenvalues.sum()

    return eigenvalues


def von_neumann_entropy(rho):
    """
    Von Neumann entropy in bits.
    """

    eigenvalues = density_eigenvalues(rho)

    # Avoid evaluating log2(0)
    positive = eigenvalues[eigenvalues > 0.0]

    return -np.sum(
        positive * np.log2(positive)
    )


def purity(rho):
    """
    Calculate Tr(rho^2).
    """

    return float(np.vdot(rho, rho).real)



def schmidt_coefficients(A, axis):
    """
    Calculate Schmidt coefficients for one
    subsystem versus all remaining subsystems.
    """

    if axis < 0 or axis >= A.ndim:
        raise ValueError("Invalid subsystem axis")

    # Move the selected subsystem to the front
    A_ordered = np.moveaxis(A, axis, 0)

    # Combine the remaining subsystem indices
    M = A_ordered.reshape(
        A.shape[axis], -1
    )

    # Calculate singular values only
    singular_values = np.linalg.svd(
        M,
        compute_uv=False,
    )

    return singular_values


def schmidt_entropy(A, axis):
    """
    Entanglement entropy obtained directly
    from the pure-state coefficient tensor.
    """

    coefficients = schmidt_coefficients(A, axis)

    eigenvalues = coefficients**2

    positive = eigenvalues[eigenvalues > 0.0]

    return -np.sum(
        positive * np.log2(positive)
    )


def partial_transpose(rho, dims, subsystem=1):
    """
    Partial transpose of a bipartite density matrix.

    Parameters
    ----------
    rho : ndarray
        Bipartite density matrix.

    dims : tuple of ints
        Hilbert-space dimensions (dA, dB).

    subsystem : int
        Subsystem to transpose:
        0 for A, 1 for B.
    """

    dA, dB = dims

    if dA <= 0 or dB <= 0:
        raise ValueError("Invalid subsystem dimensions")

    if rho.shape != (dA * dB, dA * dB):
        raise ValueError(
            "Density matrix dimensions do not match"
        )

    if subsystem not in (0, 1):
        raise ValueError("Invalid subsystem")

    # Separate the combined indices
    rho_tensor = rho.reshape(dA, dB, dA, dB)

    # Transpose one subsystem
    if subsystem == 0:

        rho_pt = np.swapaxes(rho_tensor, 0, 2)

    else:

        rho_pt = np.swapaxes(rho_tensor, 1, 3)

    # Restore the matrix representation
    return rho_pt.reshape(dA * dB, dA * dB)


def negativity(rho, dims, subsystem=1):
    """
    Calculate the negativity of a normalized
    bipartite density matrix.
    """

    if not np.all(np.isfinite(rho)):
        raise ValueError("Non-finite density matrix")

    if not np.allclose(
        rho, rho.conj().T,
        atol=1e-12, rtol=0.0
    ):
        raise ValueError("Density matrix is not Hermitian")

    if abs(np.trace(rho) - 1.0) > 1e-12:
        raise ValueError("Density matrix is not normalized")

    rho_pt = partial_transpose(
        rho, dims, subsystem
    )

    eigenvalues = np.linalg.eigvalsh(rho_pt)

    negative = eigenvalues[eigenvalues < 0.0]

    return float(-np.sum(negative))


def logarithmic_negativity(rho, dims, subsystem=1):
    """
    Calculate the logarithmic negativity
    using a base-2 logarithm.
    """

    N = negativity(rho, dims, subsystem)

    return np.log2(1.0 + 2.0 * N)


def local_eigenbasis(A, axis):
    """
    Calculate the eigenbasis of a local reduced
    density matrix, ordered by decreasing population.
    """

    rho = reduced_density_matrix(A, axis)

    eigenvalues, eigenvectors = np.linalg.eigh(rho)

    # Reverse the order: largest eigenvalues first
    return eigenvalues[::-1], eigenvectors[:, ::-1]


def project_subsystem(A, basis, axis):
    """
    Project one subsystem of a coefficient tensor
    onto a new, possibly truncated, orthonormal basis.

    The columns of basis contain the new basis vectors.
    """

    if basis.ndim != 2:
        raise ValueError("Basis must be a matrix")

    if basis.shape[0] != A.shape[axis]:
        raise ValueError("Incompatible basis dimensions")

    projected = np.tensordot(
        basis.conj().T,
        A,
        axes=(1, axis),
    )

    # Restore the original subsystem ordering
    return np.moveaxis(projected, 0, axis)



def compressed_negativity_bounds(A, Ue, Ul):
    """
    Calculate compressed electron-photon logarithmic
    negativity and lower and upper truncation bounds.

    A has axes (ion, electron, photon).
    Ue and Ul contain retained orthonormal basis vectors.

    A must be normalized.
    """

    # Project into the reduced local Hilbert spaces
    B = project_subsystem(A, Ue, 1)
    B = project_subsystem(B, Ul, 2)

    retained = float(np.sum(np.abs(B)**2))

    if retained <= 0.0:
        raise ValueError("No retained population")

    re = Ue.shape[1]
    rl = Ul.shape[1]

    # Normalize only for the negativity calculation
    B_normalized = B / np.sqrt(retained)

    rho = reduced_density_matrix(
        B_normalized, (1, 2)
    )

    N = negativity(rho, (re, rl))

    E_N = np.log2(1.0 + 2.0 * N)

    lower = np.log2(
        1.0 + 2.0 * retained * N
    )

    # Bound the error in the partial transpose
    D = 0.0
    residual_population = 0.0

    max_rank = min(A.shape[1], A.shape[2])

    for i in range(A.shape[0]):

        # Reconstruct the retained coefficient matrix
        Y = Ue @ B[i] @ Ul.T

        # Discarded coefficient matrix
        R = A[i] - Y

        # Nuclear norm of the retained matrix
        norm_Y = np.sum(
            np.linalg.svd(
                B[i],
                compute_uv=False,
            )
        )

        # Frobenius norm of the residual
        norm_R_frobenius = np.linalg.norm(R)

        residual_population += norm_R_frobenius**2

        # Upper bound on its nuclear norm
        norm_R = (
            np.sqrt(max_rank)
            * norm_R_frobenius
        )

        D += (
            2.0 * norm_Y * norm_R
            + norm_R**2
        )

    upper = np.log2(
        retained * (1.0 + 2.0 * N) + D
    )

    return {
        "log_negativity": E_N,
        "lower": lower,
        "upper": upper,
        "retained": retained,
        "discarded": residual_population,
    }


def schmidt_logarithmic_negativity(A, axis):
    """
    Logarithmic negativity of a pure state
    across a one-versus-rest bipartition.

    The coefficient tensor A must be normalized.
    """

    coefficients = schmidt_coefficients(A, axis)

    return 2.0 * np.log2(
        np.sum(coefficients)
    )



def bipartition_entanglement(A):
    """
    Calculate all one-versus-rest entanglements
    and the corresponding GME indicators.
    """

    if A.ndim != 3:
        raise ValueError("Expected a tripartite state")

    entropies = np.zeros(3)
    log_negativities = np.zeros(3)

    for axis in range(3):

        s = schmidt_coefficients(A, axis)

        # Schmidt probabilities
        probabilities = s**2

        positive = probabilities[
            probabilities > 0.0
        ]

        entropies[axis] = -np.sum(
            positive * np.log2(positive)
        )

        log_negativities[axis] = (
            2.0 * np.log2(np.sum(s))
        )

    return {
        "entropy": entropies,
        "log_negativity": log_negativities,
        "GME_entropy": np.min(entropies),
        "GME_log_negativity": np.min(
            log_negativities
        ),
    }
