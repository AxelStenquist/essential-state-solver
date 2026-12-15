
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    bipartition_entanglement,
)

from classical_correlations import (
    classical_correlations,
    photon_number_probabilities,
)

root = Path(__file__).resolve().parents[1]
results = root / "results" / "article"

AUenergy_eV = 27.211386245988

state = load_wavefunction(
    results / "44fs_single_pulse"
    / "helium_wavefunction_pulse_end"
)

A = construct_ionized_state(state)


# -------------------------------------------------
# Apply an ideal ionic rotation
# -------------------------------------------------

theta = np.pi / 2
phi = np.pi / 2

c = np.cos(theta / 2)
s = np.sin(theta / 2)

U = np.array([
    [c, -1j * np.exp(-1j * phi) * s],
    [-1j * np.exp(1j * phi) * s, c],
])

B = np.einsum("ab,bij->aij", U, A)


# -------------------------------------------------
# Compare quantum and classical correlations
# -------------------------------------------------

before = bipartition_entanglement(A)
after = bipartition_entanglement(B)

S_before = before["entropy"]
S_after = after["entropy"]

C_before = classical_correlations(A)
C_after = classical_correlations(B)

np.testing.assert_allclose(
    S_before, S_after,
    atol=1e-12,
    rtol=0.0,
)

np.testing.assert_allclose(
    before["log_negativity"],
    after["log_negativity"],
    atol=1e-12,
    rtol=0.0,
)

print("Local unitary invariance: PASSED")

print(
    f"\n{'Bipartition':>15}"
    f"{'Entropy':>15}"
    f"{'C before':>15}"
    f"{'C after':>15}"
)

for i, name in enumerate([
    "I|egamma",
    "e|Igamma",
    "gamma|eI",
]):

    print(
        f"{name:>15}"
        f"{S_before[i]:15.8f}"
        f"{C_before['mutual_information'][i]:15.8f}"
        f"{C_after['mutual_information'][i]:15.8f}"
    )

print(f"\nC_min before: {C_before['C_min']:.10f}")
print(f"C_min after:  {C_after['C_min']:.10f}")


# -------------------------------------------------
# Photoelectron spectra
# -------------------------------------------------

energy = state["eps"] * AUenergy_eV

weights = state["we"] * AUenergy_eV

P_before = photon_number_probabilities(A)
P_after = photon_number_probabilities(B)

spectra_before = np.sum(P_before, axis=2) / weights
spectra_after = np.sum(P_after, axis=2) / weights

# The electron's total spectrum must be unchanged
# by a purely local ionic rotation.

np.testing.assert_allclose(
    np.sum(spectra_before, axis=0),
    np.sum(spectra_after, axis=0),
    atol=1e-12,
    rtol=1e-12,
)

print("Total photoelectron spectrum invariant: PASSED")


# -------------------------------------------------
# Plot the spectra
# -------------------------------------------------

fig, axs = plt.subplots(
    1, 2,
    figsize=(10, 4),
    sharex=True,
    sharey=True,
)

for ax, spectra, title in [
    (axs[0], spectra_before, "Before rotation"),
    (axs[1], spectra_after, "After rotation"),
]:

    ax.plot(
        energy, spectra[0],
        "b-", label=r"$|a\rangle$",
    )

    ax.plot(
        energy, spectra[1],
        "r--", label=r"$|b\rangle$",
    )

    ax.plot(
        energy,
        np.sum(spectra, axis=0),
        color="gray",
        linestyle=":",
        label="Total",
    )

    ax.set_title(title)
    ax.set_xlabel("Relative electron energy (eV)")
    ax.set_xlim(-0.25, 0.25)
    ax.legend()

axs[0].set_ylabel(
    "Conditional photoelectron spectrum (1/eV)"
)

fig.tight_layout()

fig.savefig(
    results / "ideal_ionic_rotation.png",
    dpi=300,
)

plt.close(fig)

print("\nIdeal rotation figure saved")
