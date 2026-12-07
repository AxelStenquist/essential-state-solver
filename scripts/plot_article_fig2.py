
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import load_wavefunction
from field_free import asymptotic_field_free
from spectral_filter import filter_photon_spectrum

from entanglement import (
    construct_ionized_state,
    schmidt_coefficients,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

kappa = 7.313498162835e-7
Omega0 = 7.034192392422e-3
AUenergy = 27.211386245988

initial = load_wavefunction(
    results
    / "convergence"
    / "Ne201_Np1691_Wp4p8"
    / "helium_wavefunction_pulse_end"
)

state = asymptotic_field_free(initial, kappa)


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


# -------------------------------------------------
# Fluorescence spectrum
# -------------------------------------------------

eps_l = state["eps_l"]
wp = state["wp"]

photon_population = np.sum(
    np.abs(state["gamma"])**2
    + np.abs(state["delta"])**2,
    axis=0,
)

P_photon = np.sum(photon_population)

P_ionized = (
    np.linalg.norm(state["alpha"])**2
    + np.linalg.norm(state["beta"])**2
    + P_photon
)

# Convert weighted populations to spectral density
spectrum = photon_population / wp / AUenergy

energy = eps_l * AUenergy


# -------------------------------------------------
# Full-spectrum entanglement
# -------------------------------------------------

S_full, EN_full, lambda_full = (
    electron_entanglement(state)
)

print("Asymptotic electron-photon state:")
print(f"Entropy:              {S_full:.10f}")
print(f"Log. negativity:      {EN_full:.10f}")
print(f"Photon population:    {P_photon:.10e}")
print(f"Ionized population:   {P_ionized:.10e}")


# -------------------------------------------------
# Investigate different spectral cutoffs
# -------------------------------------------------

cutoffs = [
    0.001,
    0.005,
    0.01,
    0.03,
    0.1,
    0.5,
    1.0,
]

print(
    f"\n{'Cutoff/Omega0':>15}"
    f"{'Entropy':>15}"
    f"{'Log. neg.':>15}"
    f"{'Photon loss %':>16}"
    f"{'Ionized loss %':>16}"
)

for c in cutoffs:

    filtered = filter_photon_spectrum(
        state, c * Omega0
    )

    S, EN, probabilities = (
        electron_entanglement(filtered)
    )

    removed = np.sum(
        photon_population[
            np.abs(eps_l) > c * Omega0
        ]
    )

    print(
        f"{c:15.6f}"
        f"{S:15.9f}"
        f"{EN:15.9f}"
        f"{100 * removed / P_photon:16.8f}"
        f"{100 * removed / P_ionized:16.8f}"
    )


# -------------------------------------------------
# Select a central-peak cutoff
# -------------------------------------------------

central_cutoff = 0.01 * Omega0

central = filter_photon_spectrum(
    state, central_cutoff
)

S_c, EN_c, lambda_c = (
    electron_entanglement(central)
)

print("\nEffect of removing outer fluorescence:")
print(f"Entropy reduction:    {S_full - S_c:.10e}")
print(f"Log. neg. reduction:  {EN_full - EN_c:.10e}")

print(
    "Higher-mode population (full):     "
    f"{np.sum(lambda_full[2:]):.10e}"
)

print(
    "Higher-mode population (filtered): "
    f"{np.sum(lambda_c[2:]):.10e}"
)


# -------------------------------------------------
# Reproduce Fig. 2 of the article
# -------------------------------------------------

fig, axs = plt.subplots(
    3, 1,
    figsize=(7, 8),
)


# -------------------------------------------------
# Panel a: Central fluorescence peak
# -------------------------------------------------

mask = np.abs(energy) <= 1e-4

axs[0].plot(
    energy[mask],
    spectrum[mask],
    color="black",
    linewidth=1.2,
)

axs[0].set_xlim(-1e-4, 1e-4)
axs[0].set_ylabel("Fluorescence (1/eV)")

axs[0].ticklabel_format(
    axis="x",
    style="sci",
    scilimits=(-4, -4),
)


# -------------------------------------------------
# Panel b: Broad fluorescence spectrum
# -------------------------------------------------

axs[1].plot(
    energy,
    spectrum,
    color="black",
    linewidth=1.2,
)

axs[1].set_xlim(-0.25, 0.25)

# Restrict the vertical axis to reveal
# the weak fluorescence sidepeaks.

axs[1].set_ylim(0, 5e-4)

axs[1].set_xlabel("Relative energy (eV)")
axs[1].set_ylabel("Fluorescence (1/eV)")


# -------------------------------------------------
# Panel c: Schmidt probabilities
# -------------------------------------------------

for probabilities, label, style in [
    (lambda_full, "Full spectrum", "b-"),
    (lambda_c, "Central peak only", "r--"),
]:

    indices = np.arange(
        1, len(probabilities) + 1
    )

    visible = (
        (probabilities > 1e-18)
        & (indices <= 30)
    )

    axs[2].semilogy(
        indices[visible],
        probabilities[visible],
        style,
        marker="o",
        markersize=3,
        linewidth=1.2,
        label=label,
    )

axs[2].set_xlim(0.5, 30.5)
axs[2].set_ylim(1e-12, 1.5)
axs[2].set_xticks([1, 5, 10, 15, 20, 25, 30])

axs[2].set_xlabel(r"Schmidt mode index $k$")
axs[2].set_ylabel(r"Schmidt probability $\lambda_k$")

axs[2].legend(frameon=False)


# -------------------------------------------------
# Formatting
# -------------------------------------------------

for i, ax in enumerate(axs):

    ax.text(
        0.03, 0.92,
        f"({chr(97 + i)})",
        transform=ax.transAxes,
        fontsize=13,
        va="top",
    )

axs[0].set_ylim(bottom=0)

fig.align_ylabels(axs)
fig.tight_layout()

output = results / "article"
output.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output / "Fig2_numerical.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    output / "Fig2_numerical.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("Numerical reproduction of Fig. 2 saved")
