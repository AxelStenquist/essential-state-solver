
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"


# -------------------------------------------------
# Load data
# -------------------------------------------------

pulse = np.genfromtxt(
    results / "helium_pulse_entanglement.csv",
    delimiter=",",
    names=True,
)

pairwise = np.genfromtxt(
    results / "helium_pulse_pairwise.csv",
    delimiter=",",
    names=True,
)

fluorescence = np.genfromtxt(
    results / "helium_entanglement_dynamics.csv",
    delimiter=",",
    names=True,
)

t_fs = pulse["time_fs"]
t_ps = fluorescence["time_ps"]


# -------------------------------------------------
# Validate continuity
# -------------------------------------------------

np.testing.assert_allclose(
    pulse["time_fs"],
    pairwise["time_fs"],
    atol=1e-10,
    rtol=0.0,
)

np.testing.assert_allclose(
    t_ps[0],
    0.0,
    atol=1e-12,
)

print("Continuity at the pulse end:")

for name in [
    "Pa", "Pb", "Pgamma", "Pdelta",
    "S_I", "S_E", "S_L",
    "EN_I", "EN_E", "EN_L",
    "GME_S", "GME_EN",
]:

    before = pulse[name][-1]
    after = fluorescence[name][0]

    error = abs(before - after)

    print(f"{name:>10}: {error:.6e}")

    np.testing.assert_allclose(
        before,
        after,
        atol=1e-10,
        rtol=0.0,
    )


for name in ["EN_IE", "EN_IL"]:

    before = pairwise[name][-1]
    after = fluorescence[name][0]

    error = abs(before - after)

    print(f"{name:>10}: {error:.6e}")

    np.testing.assert_allclose(
        before,
        after,
        atol=1e-10,
        rtol=0.0,
    )


# Electron-photon negativity is represented
# by compression bounds rather than exact values.

lower_pulse = pairwise["EN_EL"][-1]
upper_pulse = pairwise["EN_EL_upper"][-1]

lower_post = fluorescence["EN_EL"] [0]
upper_post = fluorescence["EN_EL_upper"][0]

# Check that the two intervals overlap.
assert (
    max(lower_pulse, lower_post)
    <= min(upper_pulse, upper_post) + 1e-10
)

print("\nAll pulse-end continuity checks PASSED")


# -------------------------------------------------
# Create the figure
# -------------------------------------------------

fig, axs = plt.subplots(
    4, 2,
    figsize=(12, 12),
    sharex="col",
    sharey="row",
    gridspec_kw={
        "width_ratios": [1, 1.6],
        "wspace": 0.06,
        "hspace": 0.12,
    },
)


# -------------------------------------------------
# Row 1: Populations
# -------------------------------------------------

population_styles = [
    ("Pa", "b-", r"$P_\alpha$"),
    ("Pb", "r--", r"$P_\beta$"),
    ("Pgamma", "g-.", r"$P_\gamma$"),
    ("Pdelta", "m:", r"$P_\delta$"),
]

for name, style, label in population_styles:

    axs[0, 0].plot(
        t_fs, pulse[name], style,
        label=label,
    )

    axs[0, 1].plot(
        t_ps, fluorescence[name], style,
        label=label,
    )

axs[0, 0].set_ylabel("Population")


# -------------------------------------------------
# Row 2: Von Neumann entropy
# -------------------------------------------------

entropy_styles = [
    ("S_I", "r--", r"$I|e\gamma$"),
    ("S_E", "b-", r"$e|I\gamma$"),
    ("S_L", "k-.", r"$\gamma|eI$"),
]

for name, style, label in entropy_styles:

    axs[1, 0].plot(
        t_fs, pulse[name], style,
        label=label,
    )

    axs[1, 1].plot(
        t_ps, fluorescence[name], style,
        label=label,
    )

axs[1, 0].fill_between(
    t_fs, 0, pulse["GME_S"],
    color="gray",
    alpha=0.25,
    label="GME",
)

axs[1, 1].fill_between(
    t_ps, 0, fluorescence["GME_S"],
    color="gray",
    alpha=0.25,
    label="GME",
)

axs[1, 0].set_ylabel(r"$S_{\mathrm{vN}}$")


# -------------------------------------------------
# Row 3: Pure-state logarithmic negativity
# -------------------------------------------------

negativity_styles = [
    ("EN_I", "r--", r"$I|e\gamma$"),
    ("EN_E", "b-", r"$e|I\gamma$"),
    ("EN_L", "k-.", r"$\gamma|eI$"),
]

for name, style, label in negativity_styles:

    axs[2, 0].plot(
        t_fs, pulse[name], style,
        label=label,
    )

    axs[2, 1].plot(
        t_ps, fluorescence[name], style,
        label=label,
    )

axs[2, 0].fill_between(
    t_fs, 0, pulse["GME_EN"],
    color="gray",
    alpha=0.25,
    label="GME",
)

axs[2, 1].fill_between(
    t_ps, 0, fluorescence["GME_EN"],
    color="gray",
    alpha=0.25,
    label="GME",
)

axs[2, 0].set_ylabel(r"$E_N$ (bipartition)")


# -------------------------------------------------
# Row 4: Pairwise logarithmic negativity
# -------------------------------------------------

pairwise_styles = [
    ("EN_IE", "b-", r"$e|I$"),
    ("EN_IL", "r--", r"$I|\gamma$"),
    ("EN_EL", "k-.", r"$e|\gamma$"),
]

for name, style, label in pairwise_styles:

    axs[3, 0].plot(
        t_fs, pairwise[name], style,
        label=label,
    )

    axs[3, 1].plot(
        t_ps, fluorescence[name], style,
        label=label,
    )

axs[3, 0].fill_between(
    t_fs,
    pairwise["EN_EL"],
    pairwise["EN_EL_upper"],
    color="black",
    alpha=0.2,
)

axs[3, 1].fill_between(
    t_ps,
    fluorescence["EN_EL"],
    fluorescence["EN_EL_upper"],
    color="black",
    alpha=0.2,
)

axs[3, 0].set_ylabel(r"$E_N$ (pairwise)")


# -------------------------------------------------
# Locate the two GME maxima
# -------------------------------------------------

idx_S = np.nanargmax(fluorescence["GME_S"])
idx_EN = np.nanargmax(fluorescence["GME_EN"])

t_GME_S = t_ps[idx_S]
t_GME_EN = t_ps[idx_EN]

axs[1, 1].axvline(
    t_GME_S,
    color="gray",
    linestyle="--",
    linewidth=1,
)

axs[2, 1].axvline(
    t_GME_EN,
    color="gray",
    linestyle="--",
    linewidth=1,
)

print("\nMaximum GME entropy:")
print(f"Value: {fluorescence['GME_S'][idx_S]:.10f}")
print(f"Time:  {t_GME_S:.8f} ps")

print("\nMaximum GME logarithmic negativity:")
print(f"Value: {fluorescence['GME_EN'][idx_EN]:.10f}")
print(f"Time:  {t_GME_EN:.8f} ps")

print(
    f"\nDifference in peak times: "
    f"{t_GME_S - t_GME_EN:.8f} ps"
)


# -------------------------------------------------
# Formatting
# -------------------------------------------------

axs[0, 0].set_title("Laser interaction")
axs[0, 1].set_title("Spontaneous emission")

for i in range(4):

    axs[i, 0].set_xlim(t_fs[0], t_fs[-1])
    axs[i, 1].set_xlim(0, t_ps[-1])

    axs[i, 0].axvline(
        0,
        color="gray",
        linestyle=":",
        linewidth=0.8,
    )

    axs[i, 1].legend(loc="best")

    for j in range(2):

        axs[i, j].grid(alpha=0.2)
        axs[i, j].set_ylim(bottom=0)

    axs[i, 0].text(
        0.04, 0.94,
        f"({chr(97 + i)})",
        transform=axs[i, 0].transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )

axs[3, 0].set_xlabel("Time (fs)")
axs[3, 1].set_xlabel("Post-pulse time (ps)")

fig.align_ylabels(axs[:, 0])

fig.savefig(
    results / "helium_complete_entanglement.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    results / "helium_complete_entanglement.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("\nComplete entanglement figures saved")
