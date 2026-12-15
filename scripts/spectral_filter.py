
import numpy as np


def filter_photon_spectrum(state, cutoff):
    """
    Retain photon modes satisfying

        abs(eps_l) <= cutoff

    The vacuum sector is retained.
    The returned state is not normalized.
    """

    if cutoff < 0:
        raise ValueError("Cutoff must be non-negative")

    eps_l = state["eps_l"]

    mask = np.abs(eps_l) <= cutoff

    filtered = state.copy()

    filtered["eps_l"] = eps_l[mask]
    filtered["wp"] = state["wp"][mask]

    filtered["gamma"] = state["gamma"][:, mask]
    filtered["delta"] = state["delta"][:, mask]

    return filtered

