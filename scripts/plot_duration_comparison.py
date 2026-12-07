
from pathlib import Path
from math import erf

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results" / "article"

scan = np.genfromtxt(
    results / "duration_scan" / "duration_entanglement.csv",
    delimiter=",",
    names=True,
)

pulse = np.genfromtxt(
    results / "44fs_single_pulse"
    / "helium_pulse_entanglement.csv",
    delimiter=",",
    names=True,
)

pairwise = np.genfromtxt(
    results / "44fs_single_pulse"
    / "helium_pulse_pairwise.csv",
    delimiter=",",
    names=True,
)

np.testing.assert_allclose(
    pulse["time_fs"],
    pairwise["time_fs"],
    atol=1e-10,
    rtol=0.0,
)

# -------------------------------------------------
# Calculate accumulated pulse area
# -------------------------------------------------

tau = 44.0

a = np.sqrt(np.log(4.0)) / tau

t = pulse["time_fs"]

integrated_field = np.array([
    erf(a * ti) - erf(a * t[0])
    for ti in t
])

area_pulse = (
    6.131251823305
    * integrated_field
    / integrated_field[-1]
)

area_scan = scan["area_pi"]

# -------------------------------------------------
# Plot comparison
# -------------------------------------------------

fig, axs = plt.subplots(
    4, 2,
    figsize=(12, 12),
    sharex=True,
    sharey="row",
)

panels = [
    (
        [
            ("Pa", "b-", r"$P_\alpha$"),
            ("Pb", "r--", r"$P_\beta$"),
            ("Pgamma", "g-.", r"$P_\gamma$"),
            ("Pdelta", "m:", r"$P_\delta$"),
        ],
        "Population",
    ),
    (
        [
            ("S_I", "r--", r"$I|e\gamma$"),
            ("S_E", "b-", r"$e|I\gamma$"),
            ("S_L", "k-.", r"$\gamma|eI$"),
        ],
        r"$S_{\mathrm{vN}}$",
    ),
    (
        [
            ("EN_I", "r--", r"$I|e\gamma$"),
            ("EN_E", "b-", r"$e|I\gamma$"),
            ("EN_L", "k-.", r"$\gamma|eI$"),
        ],
        r"$E_N$ (bipartition)",
    ),
    (
        [
            ("EN_IE", "b-", r"$e|I$"),
            ("EN_IL", "r--", r"$I|\gamma$"),
            ("EN_EL", "k-.", r"$e|\gamma$"),
        ],
        r"$E_N$ (pairwise)",
    ),
]

for i, (quantities, ylabel) in enumerate(panels):

    left_data = pairwise if i == 3 else pulse

    for name, style, label in quantities:

        axs[i, 0].plot(
            area_pulse,
            left_data[name],
            style,
            label=label,
        )

        axs[i, 1].plot(
            area_scan,
            scan[name],
            style,
            marker="o",
            markersize=3,
            label=label,
        )

    axs[i, 0].set_ylabel(ylabel)

    axs[i, 1].legend(loc="best")


# GME shading

for row, name in [
    (1, "GME_S"),
    (2, "GME_EN"),
]:

    axs[row, 0].fill_between(
        area_pulse, 0, pulse[name],
        color="gray",
        alpha=0.25,
    )

    axs[row, 1].fill_between(
        area_scan, 0, scan[name],
        color="gray",
        alpha=0.25,
    )


# Electron-photon compression bounds

axs[3, 0].fill_between(
    area_pulse,
    pairwise["EN_EL"],
    pairwise["EN_EL_upper"],
    color="black",
    alpha=0.2,
)

axs[3, 1].fill_between(
    area_scan,
    scan["EN_EL"],
    scan["EN_EL_upper"],
    color="black",
    alpha=0.2,
)


# Formatting

axs[0, 0].set_title("Single-pulse evolution")
axs[0, 1].set_title("Pulse-duration scan")

axs[3, 0].set_xlabel(
    r"Accumulated pulse area $\Theta(t)/\pi$"
)

axs[3, 1].set_xlabel(
    r"Total pulse area $\Theta(\tau)/\pi$"
)

for ax in axs.flat:

    ax.grid(alpha=0.2)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 6.2)

    for area in range(1, 7):

        ax.axvline(
            area,
            color="gray",
            linestyle=":",
            linewidth=0.6,
        )

fig.tight_layout()

fig.savefig(
    results / "pulse_duration_comparison.png",
    dpi=300,
)

plt.close(fig)

print("Pulse-duration comparison saved")


# -------------------------------------------------
# Compare the two 44 fs endpoints
# -------------------------------------------------

print("\n44 fs endpoint comparison:")

for name in [
    "Pa", "Pb",
    "S_I", "S_E", "S_L",
    "EN_I", "EN_E", "EN_L",
]:

    difference = scan[name][-1] - pulse[name][-1]

    print(f"{name:>10}: {difference:+.6e}")
