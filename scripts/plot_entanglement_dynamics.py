
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

data = np.genfromtxt(
    results / "helium_entanglement_dynamics.csv",
    delimiter=",",
    names=True,
)

t = data["time_ps"]

fig, axs = plt.subplots(
    3, 1,
    figsize=(9, 12),
    sharex=True,
)

# Consistent subsystem colors
color_e = "blue"
color_i = "red"
color_l = "black"


# -------------------------------------------------
# Panel a: Populations
# -------------------------------------------------

ax = axs[0]

ax.plot(t, data["Pa"], label=r"$P_\alpha$")
ax.plot(t, data["Pb"], "--", label=r"$P_\beta$")
ax.plot(t, data["Pgamma"], "-.", label=r"$P_\gamma$")
ax.plot(t, data["Pdelta"], ":", label=r"$P_\delta$")

ax.plot(
    t,
    1.0 - data["Pg"],
    color="purple",
    label=r"$1-P_g$",
)

ax.set_ylabel("Population")
ax.set_title("a) Population dynamics")
ax.legend(ncol=3)


# -------------------------------------------------
# Panel b: Von Neumann entropy
# -------------------------------------------------

ax = axs[1]

ax.fill_between(
    t,
    0,
    data["GME_S"],
    color="gray",
    alpha=0.25,
    label="GME",
)

ax.plot(
    t, data["S_E"],
    color=color_e,
    label=r"$e|I\gamma$",
)

ax.plot(
    t, data["S_I"],
    "--",
    color=color_i,
    label=r"$I|e\gamma$",
)

ax.plot(
    t, data["S_L"],
    "-.",
    color=color_l,
    label=r"$\gamma|eI$",
)

ax.set_ylabel(r"Entanglement $S_{\mathrm{vN}}$")
ax.set_title("b) Von Neumann entropy")
ax.legend(ncol=4)


# -------------------------------------------------
# Panel c: Logarithmic negativity
# -------------------------------------------------

ax = axs[2]

ax.fill_between(
    t,
    0,
    data["GME_EN"],
    color="gray",
    alpha=0.25,
    label="GME",
)

# Pure bipartitions
ax.plot(
    t, data["EN_E"],
    color=color_e,
    label=r"$e|I\gamma$",
)

ax.plot(
    t, data["EN_I"],
    "--",
    color=color_i,
    label=r"$I|e\gamma$",
)

ax.plot(
    t, data["EN_L"],
    "-.",
    color=color_l,
    label=r"$\gamma|eI$",
)

# Mixed pairwise states
ax.plot(
    t, data["EN_IE"],
    color="blueviolet",
    linestyle=":",
    label=r"$e|I$",
)

ax.plot(
    t, data["EN_EL"],
    color="magenta",
    linestyle=":",
    label=r"$e|\gamma$",
)

ax.plot(
    t, data["EN_IL"],
    color="saddlebrown",
    linestyle=":",
    label=r"$I|\gamma$",
)

ax.set_ylabel(r"Entanglement $E_N$")
ax.set_title("c) Logarithmic negativity")
ax.legend(ncol=4)

axs[-1].set_xlabel("Post-pulse time (ps)")


# -------------------------------------------------
# Analytical half-decay time
# -------------------------------------------------

kappa = 7.313498162835e-7
AUtime_ps = 2.4188843265857e-5

t_half = np.log(2.0) / kappa * AUtime_ps

for ax in axs:

    ax.axvline(
        t_half,
        color="gray",
        linestyle="--",
        linewidth=0.8,
    )

    ax.set_xlim(t.min(), t.max())
    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    results / "helium_entanglement_dynamics.png",
    dpi=300,
)

plt.close(fig)
