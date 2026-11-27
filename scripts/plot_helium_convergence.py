
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results" / "helium_convergence"

# Physical parameters
I0 = 1.246759e13
E0 = np.sqrt(I0 / 3.51e16)

z_ba = 0.37323
Omega0 = z_ba * E0

fig, axs = plt.subplots(2, 3, figsize=(15, 8))

styles = ["o-", "s-", "-"]


# -------------------------------------------------
# Electron grid convergence
# -------------------------------------------------

for Ne, style in zip([101, 201, 401], styles):

    folder = results / f"Ne_{Ne}"

    pes = np.genfromtxt(
        folder / "helium_photoelectron_pulse_end.csv",
        delimiter=",",
        names=True,
    )

    eps = pes["electron_energy"]

    for ax, channel in zip(
        axs[0, :2],
        ["alpha", "beta"],
    ):

        ax.plot(
            eps / Omega0,
            pes[f"S{channel}"],
            style,
            markersize=3,
            label=rf"$N_e={Ne}$",
        )

    axs[0, 2].plot(
        eps / Omega0,
        pes["Sgamma"] + pes["Sdelta"],
        style,
        markersize=3,
        label=rf"$N_e={Ne}$",
    )


# -------------------------------------------------
# Photon grid convergence
# -------------------------------------------------

for Np, style in zip([25, 51, 101], styles):

    folder = results / f"Np_{Np}"

    flu = np.genfromtxt(
        folder / "helium_fluorescence_pulse_end.csv",
        delimiter=",",
        names=True,
    )

    eps_l = flu["photon_energy"]

    for ax, channel in zip(
        axs[1, :2],
        ["gamma", "delta"],
    ):

        ax.plot(
            eps_l / Omega0,
            flu[f"S{channel}"],
            style,
            markersize=3,
            label=rf"$N_\ell={Np}$",
        )

    axs[1, 2].plot(
        eps_l / Omega0,
        flu["Stotal"],
        style,
        markersize=3,
        label=rf"$N_\ell={Np}$",
    )


# -------------------------------------------------
# Figure formatting
# -------------------------------------------------

axs[0, 0].set_title(r"Photoelectron: $\alpha$")
axs[0, 1].set_title(r"Photoelectron: $\beta$")
axs[0, 2].set_title(r"Photoelectron: $\gamma+\delta$")

axs[1, 0].set_title(r"Fluorescence: $\gamma$")
axs[1, 1].set_title(r"Fluorescence: $\delta$")
axs[1, 2].set_title("Total fluorescence")

for ax in axs[0, :]:

    ax.set_xlabel(r"$\epsilon/\Omega_0$")
    ax.set_ylabel(r"$dP/d\epsilon$")
    ax.set_xlim(-1, 1)

for ax in axs[1, :]:

    ax.set_xlabel(r"$\epsilon_\ell/\Omega_0$")
    ax.set_ylabel(r"$dP/d\epsilon_\ell$")
    ax.set_xlim(-1.2, 1.2)

for ax in axs.flat:

    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_ylim(bottom=0)

fig.tight_layout()

fig.savefig(
    results / "spectral_convergence.png",
    dpi=300,
)

plt.close(fig)
