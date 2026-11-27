
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results" / "grid_comparison"

grids = [
    ("uniform_coarse", "Uniform (61)"),
    ("uniform_fine", "Uniform (801)"),
    ("nonuniform", "Nonuniform (153)"),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for filename, label in grids:

    early = np.genfromtxt(
        results / f"{filename}_early.csv",
        delimiter=",",
        names=True,
    )

    late = np.genfromtxt(
        results / f"{filename}.csv",
        delimiter=",",
        names=True,
    )

    energy = late["photon_energy"]

    # Pulse-end spectrum
    axes[0, 0].plot(
        early["photon_energy"],
        early["Stotal"],
        label=label,
    )

    # Final fluorescence spectrum
    axes[0, 1].plot(
        energy,
        late["Stotal"],
        label=label,
    )

    # Zoom around central resonance
    axes[1, 0].plot(
        energy,
        late["Stotal"],
        ".-",
        markersize=3,
        label=label,
    )

    # Local energy spacing
    midpoint = 0.5 * (energy[1:] + energy[:-1])

    axes[1, 1].semilogy(
        midpoint,
        np.diff(energy),
        label=label,
    )

    # Integrated fluorescence populations
    P_early = np.trapezoid(
        early["Stotal"],
        early["photon_energy"],
    )

    P_late = np.trapezoid(
        late["Stotal"],
        energy,
    )

    print(label)
    print(f"  Pulse-end population: {P_early:.12e}")
    print(f"  Final population:     {P_late:.12e}")


# Figure formatting
axes[0, 0].set_title("End of laser pulse")
axes[0, 1].set_title("Final fluorescence spectrum")
axes[1, 0].set_title("Central resonance")
axes[1, 1].set_title("Photon grid resolution")

axes[1, 0].set_xlim(-0.25, 0.25)

for ax in axes.flat:
    ax.set_xlabel("Photon energy detuning (a.u.)")
    ax.grid(alpha=0.3)
    ax.legend()

for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
    ax.set_ylabel(r"$dP/d\epsilon_\ell$")

axes[1, 1].set_ylabel(r"$\Delta\epsilon_\ell$ (a.u.)")

fig.tight_layout()

fig.savefig(
    results / "photon_grid_comparison.png",
    dpi=300,
)

plt.close(fig)


# Quantitative comparison against the fine uniform grid
for suffix, time_label in [
    ("_early", "End of laser pulse"),
    ("", "Final time"),
]:

    reference = np.genfromtxt(
        results / f"uniform_fine{suffix}.csv",
        delimiter=",",
        names=True,
    )

    energy_ref = reference["photon_energy"]
    spectrum_ref = reference["Stotal"]

    print(f"\n--- {time_label} ---")

    for filename in ["uniform_coarse", "nonuniform"]:

        data = np.genfromtxt(
            results / f"{filename}{suffix}.csv",
            delimiter=",",
            names=True,
        )

        # Interpolate onto the fine reference grid
        spectrum_interp = np.interp(
            energy_ref,
            data["photon_energy"],
            data["Stotal"],
        )

        difference = spectrum_interp - spectrum_ref

        max_error = np.max(np.abs(difference))

        relative_L1_error = (
            np.trapezoid(np.abs(difference), energy_ref)
            / np.trapezoid(spectrum_ref, energy_ref)
        )

        print(f"\n{filename}")
        print(f"  Maximum spectral error: {max_error:.6e}")
        print(f"  Relative L1 error: {relative_L1_error:.6e}")
        print(f"  Relative L1 error (%): {100 * relative_L1_error:.4f}")
