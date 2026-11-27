
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

# Physical parameters
kappa = 0.01

# Load spectra
early = np.genfromtxt(
    results / "fluorescence_pulse_end.csv",
    delimiter=",",
    names=True,
)

late = np.genfromtxt(
    results / "fluorescence_final.csv",
    delimiter=",",
    names=True,
)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Reusable plotting function
def plot_spectrum(ax, data, markers=False):

    style = ".-" if markers else "-"

    ax.plot(
        data["photon_energy"],
        data["Sgamma"],
        style,
        label=r"$\gamma$",
        markersize=3,
    )

    ax.plot(
        data["photon_energy"],
        data["Sdelta"],
        style,
        label=r"$\delta$",
        markersize=3,
    )

    ax.plot(
        data["photon_energy"],
        data["Stotal"],
        "--",
        label="Total",
    )

    ax.set_xlabel(
        r"Photon energy detuning (a.u.)"
    )

    ax.set_ylabel(r"$dP/d\epsilon_\ell$")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)


# Panel 1: End of laser pulse
plot_spectrum(axes[0], early)

axes[0].set_title("End of laser pulse")
axes[0].set_xlim(-1.0, 1.0)
axes[0].legend()


# Panel 2: Final fluorescence spectrum
plot_spectrum(axes[1], late)

axes[1].set_title("After spontaneous decay")
axes[1].set_xlim(-1.0, 1.0)
axes[1].legend()


# Panel 3: Central resonance
plot_spectrum(axes[2], late, markers=True)

axes[2].set_title("Central resonance")
axes[2].set_xlim(-5 * kappa, 5 * kappa)

# Lorentzian reference, scaled to numerical peak
energy = np.linspace(
    -5 * kappa,
    5 * kappa,
    2001,
)

peak = np.max(late["Stotal"])

lorentzian = peak * (
    (kappa / 2)**2
    / (energy**2 + (kappa / 2)**2)
)

axes[2].plot(
    energy,
    lorentzian,
    ":",
    color="black",
    label="Lorentzian reference",
)

# Natural linewidth boundaries
for sign in [-1, 1]:

    axes[2].axvline(
        sign * kappa / 2,
        color="gray",
        linestyle=":",
        alpha=0.5,
    )

axes[2].legend()

fig.tight_layout()

fig.savefig(
    results / "fluorescence_time_comparison.png",
    dpi=300,
)

plt.close(fig)


# Numerical checks
P_early = np.trapezoid(
    early["Stotal"],
    early["photon_energy"],
)

P_late = np.trapezoid(
    late["Stotal"],
    late["photon_energy"],
)

print(f"Fluorescence population at pulse end: {P_early:.12e}")
print(f"Fluorescence population at final time: {P_late:.12e}")
print(f"Population increase: {P_late - P_early:.12e}")
