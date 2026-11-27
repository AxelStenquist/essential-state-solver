
from pathlib import Path

import numpy as np


def load_wavefunction(prefix):

    prefix = Path(prefix)

    ground = np.genfromtxt(
        str(prefix) + "_ground.csv",
        delimiter=",",
        names=True,
    )

    zero = np.genfromtxt(
        str(prefix) + "_zero_photon.csv",
        delimiter=",",
        names=True,
    )

    one = np.genfromtxt(
        str(prefix) + "_one_photon.csv",
        delimiter=",",
        names=True,
    )

    # Energy grids and integration weights
    eps = zero["electron_energy"]
    we = zero["electron_weight"]

    eps_l = np.unique(one["photon_energy"])

    Ne = len(eps)
    Np = len(eps_l)

    wp = one["photon_weight"].reshape(Ne, Np)[0]

    # Reconstruct complex amplitudes
    g = complex(
        ground["g_real"],
        ground["g_imag"],
    )

    alpha = (
        zero["alpha_real"]
        + 1j * zero["alpha_imag"]
    )

    beta = (
        zero["beta_real"]
        + 1j * zero["beta_imag"]
    )

    gamma = (
        one["gamma_real"]
        + 1j * one["gamma_imag"]
    ).reshape(Ne, Np)

    delta = (
        one["delta_real"]
        + 1j * one["delta_imag"]
    ).reshape(Ne, Np)

    return {
        "g": g,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "delta": delta,
        "eps": eps,
        "eps_l": eps_l,
        "we": we,
        "wp": wp,
    }


def calculate_populations(state):

    populations = {}

    for channel in [
        "g", "alpha", "beta", "gamma", "delta"
    ]:

        populations[channel] = np.sum(
            np.abs(state[channel])**2
        )

    populations["total"] = sum(
        populations.values()
    )

    return populations
