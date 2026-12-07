
import numpy as np


def shannon_entropy(P):
    """
    Shannon entropy of a normalized
    discrete probability distribution.
    """

    P = np.asarray(P, dtype=float)

    if not np.all(np.isfinite(P)):
        raise ValueError("Nonfinite probabilities")

    if np.any(P < 0):
        raise ValueError("Negative probabilities")

    if not np.isclose(
        np.sum(P), 1.0,
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError("Probabilities not normalized")

    positive = P[P > 0]

    return -np.sum(
        positive * np.log2(positive)
    )


def mutual_information(P, axis):
    """
    Classical mutual information between one
    subsystem and all remaining subsystems.
    """

    P = np.asarray(P, dtype=float)

    # Move the selected subsystem to the first axis
    M = np.moveaxis(P, axis, 0)

    # Combine the remaining subsystems
    M = M.reshape(M.shape[0], -1)

    P_A = np.sum(M, axis=1)
    P_B = np.sum(M, axis=0)

    C = (
        shannon_entropy(P_A)
        + shannon_entropy(P_B)
        - shannon_entropy(M)
    )

    return max(0.0, float(C))


def photon_number_probabilities(A):
    """
    Measurement probabilities for the ion,
    electron energy and photon number.

    Input:
        A[ion, electron, photon_mode]

    Output:
        P[ion, electron, photon_number]
    """

    Ni, Ne, Nl = A.shape

    P = np.zeros((Ni, Ne, 2))

    # Vacuum contribution
    P[:, :, 0] = np.abs(A[:, :, 0])**2

    # One-photon contribution
    P[:, :, 1] = np.sum(
        np.abs(A[:, :, 1:])**2,
        axis=2,
    )

    return P


def classical_correlations(A):
    """
    Classical mutual information across
    the three one-versus-rest bipartitions.
    """

    P = photon_number_probabilities(A)

    C = np.array([
        mutual_information(P, axis)
        for axis in range(3)
    ])

    return {
        "mutual_information": C,
        "C_min": np.min(C),
    }
