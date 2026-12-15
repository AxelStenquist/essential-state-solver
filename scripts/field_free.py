
import numpy as np


def propagate_field_free(state, T, kappa, decay_delta=True):
    """
    Analytical field-free propagation of the
    electron-ion-photon wavefunction.

    Parameters
    ----------
    state : dict
        Weighted wavefunction at the pulse end.

    T : float
        Elapsed time in atomic units.

    kappa : float
        Spontaneous decay rate in atomic units.

    Returns
    -------
    final : dict
        Propagated weighted wavefunction.
    """

    if T < 0:
        raise ValueError("Propagation time must be positive")

    if kappa <= 0:
        raise ValueError("Decay rate must be positive")

    eps = state["eps"]
    eps_l = state["eps_l"]
    wp = state["wp"]

    alpha = state["alpha"]
    beta = state["beta"]
    gamma = state["gamma"]
    delta = state["delta"]

    Vsp = np.sqrt(kappa / (2.0 * np.pi))

    # Free electron and photon evolution
    phase_e = np.exp(-1j * eps * T)
    phase_l = np.exp(-1j * eps_l * T)

    phase_el = (
        phase_e[:, None]
        * phase_l[None, :]
    )

    # Excited-state decay
    decay = np.exp(-kappa * T / 2.0)

    # Analytical spontaneous-emission integral
    z = kappa / 2.0 - 1j * eps_l

    F = -np.expm1(-z * T) / z

    # Quadrature-weighted spontaneous coupling
    coupling = Vsp * np.sqrt(wp)

    # Create a new state without modifying the input
    final = state.copy()

    final["alpha"] = alpha * phase_e

    final["beta"] = beta * phase_e * decay

    final["gamma"] = phase_el * (
        gamma
        - 1j
        * beta[:, None]
        * (coupling * F)[None, :]
    )
    
    delta_decay = decay if decay_delta else 1.0

    final["delta"] = (
        delta * phase_el * delta_decay
    )

    return final


def asymptotic_field_free(state, kappa):
    """
    Return the asymptotic field-free wavefunction,
    with local free-evolution phases removed.

    Includes decay of the delta channel into
    the omitted two-photon sector.
    """

    if kappa <= 0:
        raise ValueError("Decay rate must be positive")

    Vsp = np.sqrt(kappa / (2.0 * np.pi))

    eps_l = state["eps_l"]
    wp = state["wp"]

    z = kappa / 2.0 - 1j * eps_l

    # Quadrature-weighted asymptotic photon amplitude
    f = -1j * Vsp * np.sqrt(wp) / z

    final = state.copy()

    final["alpha"] = state["alpha"].copy()

    final["beta"] = np.zeros_like(
        state["beta"]
    )

    final["gamma"] = (
        state["gamma"]
        + state["beta"][:, None] * f[None, :]
    )

    final["delta"] = np.zeros_like(
        state["delta"]
    )

    return final
