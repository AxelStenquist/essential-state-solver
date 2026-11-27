
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

root = Path(__file__).resolve().parents[1]
results = root / "results"

# Physical parameters
AUtime = 24.188843265857
AUenergy = 27.211386245988

fwhm_fs = 44.0
tau = fwhm_fs * 1000.0 / AUtime

I0 = 1.246759e13
E0 = np.sqrt(I0 / 3.51e16)

z_ba = 0.37323
Omega0 = z_ba * E0

# Load populations
pop = np.genfromtxt(
    results / "helium_populations.csv",
    delimiter=",",
    names=True,
)

# Load photoelectron spectra
pes = np.genfromtxt(
    results / "helium_photoelectron_pulse_end.csv",
    delimiter=",",
    names=True,
)

# Load fluorescence spectra
flu = np.genfromtxt(
    results / "helium_fluorescence_pulse_end.csv",
    delimiter=",",
    names=True,
)

flu_time = np.genfromtxt(
    results / "helium_fluorescence_time.csv",
    delimiter=",",
    names=True,
)

# Unique observation times and photon energies
t_flu = np.unique(flu_time["t"])
eps_l_flu = np.unique(flu_time["photon_energy"])

Nt = len(t_flu)
Np = len(eps_l_flu)

unique_times, counts = np.unique(
    flu_time["t"],
    return_counts=True,
)

for time, count in zip(unique_times, counts):

    if count != Np:
        print(
            f"Time: {time:.10f}, "
            f"Number of rows: {count}, "
            f"Expected: {Np}"
        )

# Reconstruct the two-dimensional spectra
Sgamma_time = flu_time["Sgamma"].reshape(Nt, Np)
Sdelta_time = flu_time["Sdelta"].reshape(Nt, Np)

# Time and energy arrays
t = pop["t"] if "t" in pop.dtype.names else pop["time"]

eps = pes["electron_energy"]
eps_l = flu["photon_energy"]

# Laser envelope
envelope = np.exp(-np.log(4.0) * t**2 / tau**2)

# Total population
Ptotal = (
    pop["Pg"]
    + pop["Pa"]
    + pop["Pb"]
    + pop["Pgamma"]
    + pop["Pdelta"]
)

# Consistent channel colors
colors = {
    "alpha": "tab:blue",
    "beta": "tab:orange",
    "gamma": "tab:green",
    "delta": "tab:red",
}

fig, axs = plt.subplots(3, 3, figsize=(15, 10))


# -------------------------------------------------
# Panel 1: Population error
# -------------------------------------------------

axs[0, 0].plot(
    t,
    1.0 - Ptotal,
    "-.",
    label="Error",
)

axs[0, 0].axhline(
    0.0, color="black", linewidth=0.7
)

axs[0, 0].set_title("Population error")
axs[0, 0].set_ylabel("Error")


# -------------------------------------------------
# Panel 2: Ionic populations
# -------------------------------------------------

axs[0, 1].plot(
    t, 1.0 - pop["Pg"], label=r"$1-P_g$",
    color="black",
)

for channel, column in [
    ("alpha", "Pa"),
    ("beta", "Pb"),
    ("gamma", "Pgamma"),
    ("delta", "Pdelta"),
]:

    axs[0, 1].plot(
        t,
        pop[column],
        label=rf"$\{channel}$",
        color=colors[channel],
    )

axs[0, 1].set_title("Ionic populations")
axs[0, 1].set_ylabel("Population")


# -------------------------------------------------
# Panel 3: Photoelectron spectra
# -------------------------------------------------

for channel in ["alpha", "beta", "gamma", "delta"]:

    axs[0, 2].plot(
        eps,
        pes[f"S{channel}"],
        label=rf"$\{channel}$",
        color=colors[channel],
    )

axs[0, 2].set_title("Photoelectron spectra")
axs[0, 2].set_ylabel(r"$dP/d\epsilon$")


# -------------------------------------------------
# Panel 4: Laser envelope
# -------------------------------------------------

axs[1, 0].plot(
    t,
    envelope,
    label=r"$\Lambda(t)$",
)

axs[1, 0].set_title("Laser envelope")
axs[1, 0].set_ylabel("Envelope")


# -------------------------------------------------
# Panel 5: Fluorescence populations
# -------------------------------------------------

axs[1, 1].plot(
    t,
    pop["Pgamma"],
    label=r"$\gamma$",
    color=colors["gamma"],
)

axs[1, 1].plot(
    t,
    pop["Pdelta"],
    label=r"$\delta$",
    color=colors["delta"],
)

axs[1, 1].set_title("Fluorescence populations")
axs[1, 1].set_ylabel("Population")


# -------------------------------------------------
# Panel 6: Photoelectron spectra with one photon
# -------------------------------------------------

for channel in ["gamma", "delta"]:

    axs[1, 2].plot(
        eps,
        pes[f"S{channel}"],
        label=rf"$\{channel}$",
        color=colors[channel],
    )

axs[1, 2].set_title("Photoelectrons with fluorescence")
axs[1, 2].set_ylabel(r"$dP/d\epsilon$")


# -------------------------------------------------
# Panels 7 and 8: Reserved for time-resolved spectra
# -------------------------------------------------


# -------------------------------------------------
# Panel 7: Time-resolved gamma fluorescence
# -------------------------------------------------

im_gamma = axs[2, 0].pcolormesh(
    eps_l_flu,
    t_flu,
    np.ma.masked_less_equal(Sgamma_time, 0.0),
    shading="auto",
    cmap="hot",
    norm=LogNorm(
        vmin=1e-3,
        vmax=Sgamma_time.max(),
    ),
    rasterized=True,
)

fig.colorbar(
    im_gamma,
    ax=axs[2, 0],
)

axs[2, 0].set_title(r"Time-resolved fluorescence: $\gamma$")
axs[2, 0].set_xlabel("Photon detuning (a.u.)")
axs[2, 0].set_ylabel("Time (a.u.)")


# -------------------------------------------------
# Panel 8: Time-resolved delta fluorescence
# -------------------------------------------------

im_delta = axs[2, 1].pcolormesh(
    eps_l_flu,
    t_flu,
    np.ma.masked_less_equal(Sdelta_time, 0.0),
    shading="auto",
    cmap="hot",
    norm=LogNorm(
        vmin=1e-3,
        vmax=Sdelta_time.max(),
    ),
    rasterized=True,
)

fig.colorbar(
    im_delta,
    ax=axs[2, 1],
)

axs[2, 1].set_title(r"Time-resolved fluorescence: $\delta$")
axs[2, 1].set_xlabel("Photon detuning (a.u.)")
axs[2, 1].set_ylabel("Time (a.u.)")

# -------------------------------------------------
# Panel 9: Fluorescence spectra
# -------------------------------------------------

for channel in ["gamma", "delta"]:

    axs[2, 2].plot(
        eps_l,
        flu[f"S{channel}"],
        label=rf"$\{channel}$",
        color=colors[channel],
    )

axs[2, 2].set_title("Fluorescence spectra")
axs[2, 2].set_ylabel(r"$dP/d\epsilon_\ell$")


# -------------------------------------------------
# Figure formatting
# -------------------------------------------------

for i in range(3):
    for j in range(3):

        if i == 2 and j in [0, 1]:
            continue

        axs[i, j].grid(alpha=0.3)
        axs[i, j].legend()

axs[0, 2].set_xlabel("Electron detuning (a.u.)")
axs[1, 2].set_xlabel("Electron detuning (a.u.)")
axs[2, 2].set_xlabel("Photon detuning (a.u.)")

axs[0, 2].set_xlim(-Omega0, Omega0)
axs[1, 2].set_xlim(-Omega0, Omega0)

for ax in axs.flat:

    if ax.axison:
        ax.grid(alpha=0.3)
        ax.legend()

from matplotlib.ticker import MaxNLocator

for ax in axs[2, :2]:

    ax.grid(False)

    legend = ax.get_legend()

    if legend is not None:
        legend.remove()

for ax in axs[2, :]:
    ax.xaxis.set_major_locator(MaxNLocator(5))

fig.tight_layout()

fig.savefig(
    results / "helium_simulation.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Numerical checks
# -------------------------------------------------

print("Integrated photoelectron spectra:")

for channel, column in [
    ("alpha", "Pa"),
    ("beta", "Pb"),
    ("gamma", "Pgamma"),
    ("delta", "Pdelta"),
]:

    population = np.trapezoid(
        pes[f"S{channel}"], eps
    )

    error = abs(population - pop[column][-1])

    print(
        f"  {channel}: {population:.12e}"
        f"  Error: {error:.3e}"
    )

# ==================================================================

print("\nIntegrated fluorescence spectra:")

for channel, column in [
    ("gamma", "Pgamma"),
    ("delta", "Pdelta"),
]:

    population = np.trapezoid(
        flu[f"S{channel}"], eps_l
    )

    error = abs(population - pop[column][-1])

    print(
        f"  {channel}: {population:.12e}"
        f"  Error: {error:.3e}"
    )


print("\nPopulation conservation:")

print(
    f"  Maximum deviation: "
    f"{np.max(np.abs(Ptotal - 1.0)):.12e}"
)

print(
    f"  Final deviation: "
    f"{Ptotal[-1] - 1.0:.12e}"
)


print("\nPhysical parameters:")

print(f"  Peak Rabi frequency: {Omega0:.8e} a.u.")
print(f"  Peak Rabi energy: {Omega0 * AUenergy:.6f} eV")
print(f"  Pulse duration: {fwhm_fs:.2f} fs")

print("\nTime-resolved fluorescence checks:")

for channel, S_time, column in [
    ("gamma", Sgamma_time, "Pgamma"),
    ("delta", Sdelta_time, "Pdelta"),
]:

    # Integrate over photon energy at every time
    P_from_spectrum = np.trapezoid(
        S_time,
        eps_l_flu,
        axis=1,
    )

    # Interpolate the saved populations
    # onto the fluorescence observation times
    P_reference = np.interp(
        t_flu,
        t,
        pop[column],
    )

    max_error = np.max(
        np.abs(P_from_spectrum - P_reference)
    )

    print(f"  {channel}:")
    print(f"    Maximum population error: {max_error:.6e}")