
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import LogNorm

root = Path(__file__).resolve().parents[1]
results = root / "results"

# Physical parameters
Omega0 = 7.034192392422e-3
kappa = 7.313498162835e-7


def load_joint(filename):

    data = np.genfromtxt(
        results / filename,
        delimiter=",",
        names=True,
    )

    eps = np.unique(data["electron_energy"])
    eps_l = np.unique(data["photon_energy"])

    Ne = len(eps)
    Np = len(eps_l)

    spectra = {}

    for channel in ["gamma", "delta", "total"]:

        spectra[channel] = data[
            f"S{channel}"
        ].reshape(Ne, Np)

    return eps, eps_l, spectra


early = load_joint("helium_joint_pulse_end.csv")
late = load_joint("helium_joint_final.csv")

fig, axs = plt.subplots(2, 3, figsize=(15, 9))

channels = ["gamma", "delta", "total"]

titles = [
    r"$|\gamma|^2$",
    r"$|\delta|^2$",
    r"$|\gamma|^2+|\delta|^2$",
]

for row, (eps, eps_l, spectra) in enumerate(
    [early, late]
):

    for col, channel in enumerate(channels):

        S = spectra[channel]

        ax = axs[row, col]

        vmax = S.max()
        vmin = vmax * 1e-5

        im = ax.pcolormesh(
            eps / Omega0,
            eps_l / Omega0,
            np.ma.masked_less_equal(S.T, 0.0),
            shading="auto",
            cmap="hot",
            norm=LogNorm(vmin=vmin, vmax=vmax),
            rasterized=True,
        )

        fig.colorbar(
            im,
            ax=ax,
            label=r"$d^2P/(d\epsilon\,d\epsilon_\ell)$",
        )

        stage = (
            "Pulse end" if row == 0
            else "After decay"
        )

        ax.set_title(f"{stage}: {titles[col]}")

        ax.set_xlabel(r"$\epsilon/\Omega_0$")
        ax.set_ylabel(r"$\epsilon_\ell/\Omega_0$")

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1.2, 1.2)

fig.tight_layout()

fig.savefig(
    results / "helium_joint_spectra.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Integrated population checks
# -------------------------------------------------

for label, (eps, eps_l, spectra) in [
    ("Pulse end", early),
    ("Final", late),
]:

    print(f"\n{label}:")

    for channel in channels:

        S = spectra[channel]

        # Integrate over photon energy
        S_electron = np.trapezoid(
            S,
            eps_l,
            axis=1,
        )

        # Integrate over electron energy
        population = np.trapezoid(
            S_electron,
            eps,
        )

        print(
            f"  {channel}: {population:.12e}"
        )


# -------------------------------------------------
# Central fluorescence resonance
# -------------------------------------------------

eps, eps_l, spectra = late

# Restrict the comparison to the central resonance
mask_e = np.abs(eps / Omega0) <= 1.0
mask_l = np.abs(eps_l / kappa) <= 5.0

x = eps[mask_e] / Omega0
y = eps_l[mask_l] / kappa

# Numerical joint spectrum
S_num = kappa * spectra["gamma"][
    np.ix_(mask_e, mask_l)
]

# Load the pulse-end beta spectrum
pes = np.genfromtxt(
    results / "helium_photoelectron_pulse_end.csv",
    delimiter=",",
    names=True,
)

Sbeta = np.interp(
    eps[mask_e],
    pes["electron_energy"],
    pes["Sbeta"],
)

# Analytical finite-time photon spectrum
u = 5.0

F = (
    1.0
    + np.exp(-u)
    - 2.0 * np.exp(-u / 2.0) * np.cos(y * u)
) / (2.0 * np.pi * (y**2 + 0.25))

# Factorized joint spectrum
S_exact = np.outer(Sbeta, F)

# Difference
difference = S_num - S_exact

# Normalize the error to the analytical peak
peak = S_exact.max()
relative_difference = difference / peak

fig, axs = plt.subplots(1, 3, figsize=(15, 5))

# Use the same color scale for the first two panels
vmax = max(S_num.max(), S_exact.max())

for ax, S, title in [
    (axs[0], S_num, "Numerical joint spectrum"),
    (axs[1], S_exact, "Factorized analytical spectrum"),
]:

    im = ax.pcolormesh(
        x,
        y,
        S.T,
        shading="auto",
        cmap="hot",
        vmin=0.0,
        vmax=vmax,
    )

    fig.colorbar(
        im,
        ax=ax,
        label=r"$\kappa|\gamma|^2$",
    )

    ax.set_title(title)


# Difference between numerical and analytical spectra
error_max = max(
    np.max(np.abs(relative_difference)),
    1e-16,
)

im = axs[2].pcolormesh(
    x,
    y,
    relative_difference.T,
    shading="auto",
    cmap="RdBu_r",
    vmin=-error_max,
    vmax=error_max,
)

fig.colorbar(
    im,
    ax=axs[2],
    label="Peak-scaled difference",
)

axs[2].set_title("Numerical - analytical")

for ax in axs:

    ax.set_xlabel(r"$\epsilon/\Omega_0$")
    ax.set_ylabel(r"$\epsilon_\ell/\kappa$")

fig.tight_layout()

fig.savefig(
    results / "helium_joint_resonance.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Quantitative comparison
# -------------------------------------------------

print("\nFactorized joint spectrum comparison:")

print(
    f"  Maximum absolute difference: "
    f"{np.max(np.abs(difference)):.12e}"
)

print(
    f"  Maximum peak-scaled difference: "
    f"{error_max:.12e}"
)

print(
    f"  Maximum peak-scaled difference (%): "
    f"{100 * error_max:.6f}"
)

