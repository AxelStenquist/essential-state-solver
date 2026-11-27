
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

# Physical parameters
AUtime = 24.188843265857
au_to_ps = AUtime * 1e-6

kappa = 7.313498162835e-7
Omega0 = 7.034192392422e-3

tau = 44.0 * 1000.0 / AUtime
t_pulse_end = 2.0 * tau

# -------------------------------------------------
# Load data
# -------------------------------------------------

def load_csv(filename):

    return np.genfromtxt(
        results / filename,
        delimiter=",",
        names=True,
    )


pop = load_csv("helium_populations.csv")

pes_early = load_csv(
    "helium_photoelectron_pulse_end.csv"
)

pes_late = load_csv(
    "helium_photoelectron_final.csv"
)

flu_early = load_csv(
    "helium_fluorescence_pulse_end.csv"
)

flu_late = load_csv(
    "helium_fluorescence_final.csv"
)

t = pop["t"] if "t" in pop.dtype.names else pop["time"]

Ptotal = (
    pop["Pg"]
    + pop["Pa"]
    + pop["Pb"]
    + pop["Pgamma"]
    + pop["Pdelta"]
)

# Identify pulse-end index
pulse_end_index = np.argmin(
    np.abs(t - t_pulse_end)
)

# Separate the two propagation stages
early = slice(0, pulse_end_index + 1)
late = slice(pulse_end_index, None)

t_early = t[early]
T = t[late] - t[pulse_end_index]

# Time in spontaneous lifetimes
scaled_time = kappa * T

channels = [
    ("Pa", "alpha", "tab:blue"),
    ("Pb", "beta", "tab:orange"),
    ("Pgamma", "gamma", "tab:green"),
    ("Pdelta", "delta", "tab:red"),
]

fig, axs = plt.subplots(2, 3, figsize=(16, 9))


# -------------------------------------------------
# Panel 1: Laser-driven populations
# -------------------------------------------------

axs[0, 0].plot(
    t_early * AUtime / 1000,
    1.0 - pop["Pg"][early],
    color="black",
    label=r"$1-P_g$",
)

for column, channel, color in channels:

    axs[0, 0].plot(
        t_early * AUtime / 1000,
        pop[column][early],
        color=color,
        label=rf"$\{channel}$",
    )

axs[0, 0].set_title("Laser-driven dynamics")
axs[0, 0].set_xlabel("Time (fs)")
axs[0, 0].set_ylabel("Population")


# -------------------------------------------------
# Panel 2: Spontaneous decay
# -------------------------------------------------

for column, channel, color in channels:

    axs[0, 1].plot(
        T * au_to_ps,
        pop[column][late],
        color=color,
        label=rf"$\{channel}$",
    )

# Analytical beta decay
Pb0 = pop["Pb"][pulse_end_index]

axs[0, 1].plot(
    T * au_to_ps,
    Pb0 * np.exp(-scaled_time),
    "k--",
    label="Analytical decay",
)

axs[0, 1].set_title("Spontaneous emission")
axs[0, 1].set_xlabel("Post-pulse time (ps)")
axs[0, 1].set_ylabel("Population")


# -------------------------------------------------
# Panel 3: Population conservation
# -------------------------------------------------

# Loss into omitted two-photon states
# during field-free propagation
Pdelta0 = pop["Pdelta"][pulse_end_index]

delta_loss = Pdelta0 * (
    -np.expm1(-scaled_time)
)

Pcorrected = Ptotal[late] + delta_loss

axs[0, 2].plot(
    T * au_to_ps,
    Ptotal[late] - 1.0,
    label="Raw population",
)

axs[0, 2].plot(
    T * au_to_ps,
    Pcorrected - 1.0,
    "--",
    label="Post-pulse loss corrected",
)

axs[0, 2].axhline(
    0.0,
    color="black",
    linewidth=0.8,
)

axs[0, 2].set_title("Population conservation")
axs[0, 2].set_xlabel("Post-pulse time (ps)")
axs[0, 2].set_ylabel(r"$P_{\mathrm{total}}-1$")


# -------------------------------------------------
# Panel 4: Photoelectron spectra
# -------------------------------------------------

for column, channel, color in channels:

    # Final spectra: solid lines
    axs[1, 0].plot(
        pes_late["electron_energy"] / Omega0,
        pes_late[f"S{channel}"],
        "-",
        color=color,
        linewidth=2.0,
        label=rf"$\{channel}$",
        zorder=2,
    )

    # Pulse-end spectra: dashed lines
    axs[1, 0].plot(
        pes_early["electron_energy"] / Omega0,
        pes_early[f"S{channel}"],
        "--",
        color=color,
        linewidth=1.5,
        zorder=3,
    )
    
axs[1, 0].set_xlim(-1, 1)

axs[1, 0].set_title(
    "Photoelectrons: pulse end (dashed), final (solid)"
)

axs[1, 0].set_xlabel(r"$\epsilon/\Omega_0$")
axs[1, 0].set_ylabel(r"$dP/d\epsilon$")


# -------------------------------------------------
# Panel 5: Full fluorescence spectrum
# -------------------------------------------------

for data, label in [
    (flu_early, "Pulse end"),
    (flu_late, "After decay"),
]:

    energy = data["photon_energy"]
    spectrum = data["Stotal"]

    mask = spectrum > 0.0

    axs[1, 1].semilogy(
        energy[mask] / Omega0,
        spectrum[mask],
        label=label,
    )

axs[1, 1].set_title("Fluorescence spectrum")
axs[1, 1].set_xlabel(r"$\epsilon_\ell/\Omega_0$")
axs[1, 1].set_ylabel(r"$dP/d\epsilon_\ell$")


# -------------------------------------------------
# Panel 6: Central fluorescence resonance
# -------------------------------------------------

x_num = flu_late["photon_energy"] / kappa
S_num = kappa * flu_late["Stotal"]

axs[1, 2].plot(
    x_num,
    S_num,
    ".-",
    markersize=3,
    label="C++",
)

# Analytical finite-time spontaneous emission
x = np.linspace(-5, 5, 2001)

tau_decay = scaled_time[-1]

S_exact = (
    Pb0 / (2.0 * np.pi)
    * (
        1.0
        + np.exp(-tau_decay)
        - 2.0 * np.exp(-tau_decay / 2.0)
        * np.cos(x * tau_decay)
    )
    / (x**2 + 0.25)
)

axs[1, 2].plot(
    x,
    S_exact,
    "k--",
    label="Analytical weak-decay limit",
)

axs[1, 2].set_xlim(-5, 5)

axs[1, 2].set_title("Central fluorescence resonance")
axs[1, 2].set_xlabel(r"$\epsilon_\ell/\kappa$")
axs[1, 2].set_ylabel(r"$\kappa\,dP/d\epsilon_\ell$")


# -------------------------------------------------
# Formatting
# -------------------------------------------------

for ax in axs.flat:

    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

fig.tight_layout()

fig.savefig(
    results / "helium_longtime.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Numerical checks
# -------------------------------------------------

print("Post-pulse duration:")
print(f"  {T[-1] * au_to_ps:.6f} ps")
print(f"  {scaled_time[-1]:.6f} lifetimes")

print("\nPulse-end populations:")

for column, channel, color in channels:

    print(
        f"  {channel}: "
        f"{pop[column][pulse_end_index]:.12e}"
    )

print("\nFinal populations:")

for column, channel, color in channels:

    print(
        f"  {channel}: "
        f"{pop[column][-1]:.12e}"
    )

print("\nAnalytical beta decay:")

Pb_exact = Pb0 * np.exp(-scaled_time)

print(
    "  Maximum error: "
    f"{np.max(np.abs(pop['Pb'][late] - Pb_exact)):.6e}"
)

print("\nTotal photoelectron yield:")

for data, label in [
    (pes_early, "Pulse end"),
    (pes_late, "Final"),
]:

    population = np.trapezoid(
        data["Stotal"],
        data["electron_energy"],
    )

    print(f"  {label}: {population:.12e}")

print("\nIntegrated fluorescence:")

for data, label in [
    (flu_early, "Pulse end"),
    (flu_late, "Final"),
]:

    population = np.trapezoid(
        data["Stotal"],
        data["photon_energy"],
    )

    print(f"  {label}: {population:.12e}")
