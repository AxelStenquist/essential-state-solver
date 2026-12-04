
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

pure = np.genfromtxt(
    results / "helium_pulse_entanglement.csv",
    delimiter=",",
    names=True,
)

pairwise = np.genfromtxt(
    results / "helium_pulse_pairwise.csv",
    delimiter=",",
    names=True,
)

# Verify that both calculations use the
# same observation-time grid.

np.testing.assert_allclose(
    pure["time_fs"],
    pairwise["time_fs"],
    atol=1e-10,
    rtol=0.0,
)

t = pure["time_fs"]

fig, axs = plt.subplots(
    3, 1,
    figsize=(9, 10),
    sharex=True,
)

# -------------------------------------------------
# Panel a: Pure-state bipartitions
# -------------------------------------------------

axs[0].plot(
    t, pure["EN_I"],
    "r--",
    label=r"$I|e\gamma$",
)

axs[0].plot(
    t, pure["EN_E"],
    "b-",
    label=r"$e|I\gamma$",
)

axs[0].plot(
    t, pure["EN_L"],
    "k-.",
    label=r"$\gamma|eI$",
)

axs[0].fill_between(
    t, 0, pure["GME_EN"],
    color="gray",
    alpha=0.25,
    label="GME",
)

axs[0].set_ylabel(r"$E_N$")
axs[0].set_title("Pure-state bipartitions")


# -------------------------------------------------
# Panel b: Pairwise entanglement
# -------------------------------------------------

axs[1].plot(
    t, pairwise["EN_IE"],
    "b-",
    label=r"$e|I$",
)

axs[1].plot(
    t, pairwise["EN_IL"],
    "r--",
    label=r"$I|\gamma$",
)

axs[1].plot(
    t, pairwise["EN_EL"],
    "k-.",
    label=r"$e|\gamma$",
)

axs[1].fill_between(
    t,
    pairwise["EN_EL"],
    pairwise["EN_EL_upper"],
    color="black",
    alpha=0.2,
    label="Compression bounds",
)

axs[1].set_ylabel(r"$E_N$")
axs[1].set_title("Pairwise entanglement")


# -------------------------------------------------
# Panel c: Weak photon correlations
# -------------------------------------------------

axs[2].plot(
    t, pairwise["EN_IL"],
    "r--",
    label=r"$I|\gamma$",
)

axs[2].plot(
    t, pairwise["EN_EL"],
    "k-.",
    label=r"$e|\gamma$",
)

axs[2].fill_between(
    t,
    pairwise["EN_EL"],
    pairwise["EN_EL_upper"],
    color="black",
    alpha=0.2,
)

axs[2].set_ylabel(r"$E_N$")
axs[2].set_xlabel("Time (fs)")
axs[2].set_title("Photon pairwise entanglement")


# -------------------------------------------------
# Formatting
# -------------------------------------------------

for ax in axs:

    ax.axvline(
        0.0,
        color="gray",
        linestyle=":",
        linewidth=0.8,
    )

    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    ax.set_ylim(bottom=0)

axs[0].set_xlim(t[0], t[-1])

fig.tight_layout()

fig.savefig(
    results / "helium_pulse_pairwise.png",
    dpi=300,
)

plt.close(fig)

print("Pairwise entanglement figure saved")
