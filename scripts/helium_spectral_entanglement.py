
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import load_wavefunction
from field_free import propagate_field_free
from spectral_filter import filter_photon_spectrum

from entanglement import (
    construct_ionized_state,
    schmidt_coefficients,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

kappa = 7.313498162835e-7
Omega0 = 7.034192392422e-3

initial = load_wavefunction(
    results
    / "convergence"
    / "Ne201_Np1691_Wp4p8"
    / "helium_wavefunction_pulse_end"
)

# Maximum available photon detuning
max_cutoff = np.max(
    np.abs(initial["eps_l"])
) / Omega0

# Logarithmically spaced spectral cutoffs
cutoffs = np.unique(
    np.concatenate([
        np.geomspace(
            5.0 * kappa / Omega0,
            max_cutoff,
            30,
        ),
        [0.1, 0.5, 1.2, 2.4, max_cutoff],
    ])
)


def photon_population(state):

    return (
        np.linalg.norm(state["gamma"])**2
        + np.linalg.norm(state["delta"])**2
    )


def electron_entanglement(state):

    A = construct_ionized_state(state)

    s = schmidt_coefficients(A, axis=1)

    probabilities = s**2

    positive = probabilities[probabilities > 0]

    S = -np.sum(
        positive * np.log2(positive)
    )

    EN = 2.0 * np.log2(np.sum(s))

    return S, EN, probabilities


fig, axs = plt.subplots(
    2, 2, figsize=(12, 9)
)

all_rows = []

start = perf_counter()

for u, label in [
    (0.0, "Pulse end"),
    (5.0, "Five lifetimes"),
]:

    state = propagate_field_free(
        initial,
        u / kappa,
        kappa,
    )

    P_photon = photon_population(state)

    S_full, EN_full, lambda_full = (
        electron_entanglement(state)
    )

    entropies = []
    negativities = []
    removed_populations = []

    print(f"\n--- {label} ---")

    print(
        f"{'Cutoff/Omega0':>15}"
        f"{'Entropy':>15}"
        f"{'Log. neg.':>15}"
        f"{'Removed (%)':>15}"
    )

    for c in cutoffs:

        # Small tolerance includes boundary points
        cutoff = (c + 1e-12) * Omega0

        filtered = filter_photon_spectrum(
            state, cutoff
        )

        S, EN, probabilities = (
            electron_entanglement(filtered)
        )

        removed = 1.0 - (
            photon_population(filtered)
            / P_photon
        )

        removed = np.clip(removed, 0.0, 1.0)

        entropies.append(S)
        negativities.append(EN)
        removed_populations.append(100 * removed)

        all_rows.append([
            u, c, S, EN, removed
        ])

        print(
            f"{c:15.6f}"
            f"{S:15.9f}"
            f"{EN:15.9f}"
            f"{100 * removed:15.8f}"
        )

    # Verify that retaining all modes
    # reproduces the unfiltered state
    np.testing.assert_allclose(
        [entropies[-1], negativities[-1]],
        [S_full, EN_full],
        atol=1e-12,
        rtol=0.0,
    )

    axs[0, 0].plot(
        cutoffs, entropies,
        label=label,
    )

    axs[0, 1].plot(
        cutoffs, negativities,
        label=label,
    )

    axs[1, 0].plot(
        cutoffs, removed_populations,
        label=label,
    )

    # Compare Schmidt spectra at long times
    if u == 5.0:

        central = filter_photon_spectrum(
            state,
            0.1 * Omega0,
        )

        S_c, EN_c, lambda_c = (
            electron_entanglement(central)
        )

        print("\nCentral fluorescence comparison:")
        print(f"Full entropy:       {S_full:.10f}")
        print(f"Filtered entropy:   {S_c:.10f}")
        print(f"Full log. neg.:     {EN_full:.10f}")
        print(f"Filtered log. neg.: {EN_c:.10f}")

        for probabilities, name, style in [
            (lambda_full, "Full spectrum", "-"),
            (lambda_c, "Central peak", "--"),
        ]:

            # Omit tiny numerical modes from plot only
            indices = np.arange(
                1, len(probabilities) + 1
            )

            visible = probabilities > 1e-18

            axs[1, 1].semilogy(
                indices[visible],
                probabilities[visible],
                style,
                label=name,
            )


# Figure formatting

axs[0, 0].set_ylabel(
    r"$S_{e|I\gamma}$"
)

axs[0, 1].set_ylabel(
    r"$E_N(e|I\gamma)$"
)

axs[1, 0].set_ylabel(
    "Removed photon population (%)"
)

axs[1, 1].set_ylabel(
    r"Schmidt probability $\lambda_n$"
)

for ax in [
    axs[0, 0],
    axs[0, 1],
    axs[1, 0],
]:

    ax.set_xscale("log")

    ax.set_xlabel(
        r"Photon cutoff $\epsilon_c/\Omega_0$"
    )

    ax.axvline(
        0.1,
        color="gray",
        linestyle=":",
    )

axs[1, 1].set_xlabel("Schmidt mode n")

for ax in axs.flat:

    ax.legend()
    ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    results / "helium_spectral_entanglement.png",
    dpi=300,
)

plt.close(fig)

np.savetxt(
    results / "helium_spectral_entanglement.csv",
    np.asarray(all_rows),
    delimiter=",",
    header="kappa_T,cutoff_Omega0,S_E,EN_E,removed_fraction",
    comments="",
)

print("\nFull-spectrum consistency tests PASSED")

print(
    f"Computation time: "
    f"{perf_counter() - start:.3f} s"
)
