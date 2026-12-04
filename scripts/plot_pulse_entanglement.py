
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

data = np.genfromtxt(
    results / "helium_pulse_entanglement.csv",
    delimiter=",",
    names=True,
)

t = data["time_fs"]

tau = 44.0

# Normalized laser electric field envelope
field = np.exp(
    -np.log(4.0) * (t / tau)**2
)

# Normalized intensity envelope
intensity = field**2

fig, axs = plt.subplots(
    4, 1,
    figsize=(9, 12),
    sharex=True,
)


# -------------------------------------------------
# Panel a: Laser intensity
# -------------------------------------------------

axs[0].plot(
    t,
    intensity,
    color="black",
)

axs[0].fill_between(
    t,
    0,
    intensity,
    color="gray",
    alpha=0.2,
)

axs[0].set_ylabel(r"$I(t)/I_0$")


# -------------------------------------------------
# Panel b: Populations
# -------------------------------------------------

axs[1].plot(
    t, data["Pa"],
    "b-",
    label=r"$P_\alpha$",
)

axs[1].plot(
    t, data["Pb"],
    "r--",
    label=r"$P_\beta$",
)

axs[1].plot(
    t, data["Pgamma"],
    "g-.",
    label=r"$P_\gamma$",
)

axs[1].plot(
    t, data["Pdelta"],
    "m:",
    label=r"$P_\delta$",
)

axs[1].plot(
    t, data["Pionized"],
    color="gray",
    linestyle="--",
    label=r"$P_{\mathrm{ionized}}$",
)

axs[1].set_ylabel("Population")


# -------------------------------------------------
# Panel c: Von Neumann entropy
# -------------------------------------------------

axs[2].plot(
    t, data["S_I"],
    "r--",
    label=r"$I|e\gamma$",
)

axs[2].plot(
    t, data["S_E"],
    "b-",
    label=r"$e|I\gamma$",
)

axs[2].plot(
    t, data["S_L"],
    "k-.",
    label=r"$\gamma|eI$",
)

axs[2].fill_between(
    t, 0, data["GME_S"],
    color="gray",
    alpha=0.3,
    label="GME",
)

axs[2].set_ylabel(r"$S_{\mathrm{vN}}$")


# -------------------------------------------------
# Panel d: Logarithmic negativity
# -------------------------------------------------

axs[3].plot(
    t, data["EN_I"],
    "r--",
    label=r"$I|e\gamma$",
)

axs[3].plot(
    t, data["EN_E"],
    "b-",
    label=r"$e|I\gamma$",
)

axs[3].plot(
    t, data["EN_L"],
    "k-.",
    label=r"$\gamma|eI$",
)

axs[3].fill_between(
    t, 0, data["GME_EN"],
    color="gray",
    alpha=0.3,
    label="GME",
)

axs[3].axhline(
    1.0,
    color="gray",
    linestyle=":",
    linewidth=0.8,
)

axs[3].set_ylabel(r"$E_N$")
axs[3].set_xlabel("Time (fs)")


# -------------------------------------------------
# Formatting
# -------------------------------------------------

for i, ax in enumerate(axs):

    ax.axvline(
        0.0,
        color="gray",
        linestyle=":",
        linewidth=0.8,
    )

    ax.grid(alpha=0.2)
    ax.set_ylim(bottom=0)

    ax.text(
        0.02,
        0.92,
        f"({chr(97 + i)})",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )

    if i > 0:
        ax.legend(loc="best")

axs[0].set_xlim(t[0], t[-1])

fig.tight_layout()

fig.savefig(
    results / "helium_pulse_entanglement.png",
    dpi=300,
)

plt.close(fig)

print("Pulse entanglement figure saved")
