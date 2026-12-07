
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results" / "article"

scan = np.genfromtxt(
    results / "duration_scan"
    / "duration_entanglement.csv",
    delimiter=",",
    names=True,
)

post = np.genfromtxt(
    results / "44fs_single_pulse"
    / "helium_entanglement_dynamics.csv",
    delimiter=",",
    names=True,
)

early = np.genfromtxt(
    results / "44fs_single_pulse"
    / "helium_entanglement_early.csv",
    delimiter=",",
    names=True,
)

# Combine the existing and new observations
post = np.concatenate([post, early])

# Sort according to post-pulse time
post = np.sort(post, order="time_ps")

# Check that we have no duplicate observations
assert np.all(np.diff(post["time_ps"]) > 0)

print(f"Pulse-duration observations: {len(scan)}")
print(f"Post-pulse observations: {len(post)}")

# -------------------------------------------------
# Combine the two time scales
# -------------------------------------------------

tau_max = scan["duration_fs"][-1]
t_transition = tau_max * 1e-15

t_scan = scan["duration_fs"] * 1e-15

t_post = (
    t_transition
    + post["time_ps"] * 1e-12
)

np.testing.assert_allclose(
    tau_max, 44.0,
)

np.testing.assert_allclose(
    post["time_ps"][0], 0.0,
)

t = np.concatenate([
    t_scan,
    t_post[1:],
])

assert np.all(np.diff(t) > 0)


def combine(name):
    """
    Combine an observable from the duration scan
    and the spontaneous-emission dynamics.

    Skip the duplicate pulse-end observation.
    """

    return np.concatenate([
        scan[name],
        post[name][1:],
    ])


# -------------------------------------------------
# Verify continuity at tau_max
# -------------------------------------------------

for name in [
    "Pg", "Pa", "Pb", "Pgamma", "Pdelta",
    "S_I", "S_E", "S_L",
    "EN_I", "EN_E", "EN_L",
    "GME_S", "GME_EN",
    "EN_IE", "EN_IL",
]:

    np.testing.assert_allclose(
        scan[name][-1],
        post[name][0],
        atol=1e-6,
        rtol=0.0,
    )

print("Pulse-end continuity checks PASSED")

print(
    "EL endpoint difference (lower bounds): "
    f"{abs(scan['EN_EL'][-1] - post['EN_EL'][0]):.6e}"
)


# -------------------------------------------------
# Figure settings
# -------------------------------------------------

fig, axs = plt.subplots(
    3, 1,
    figsize=(7, 9),
    sharex=True,
)


# -------------------------------------------------
# Panel b: Populations
# -------------------------------------------------

population_styles = [
    ("Pa", "blue", "-", r"$P_\alpha$"),
    ("Pb", "red", "--", r"$P_\beta$"),
    ("Pgamma", "black", "-.", r"$P_\gamma$"),
    ("Pdelta", "gray", ":", r"$P_\delta$"),
]

for name, color, style, label in population_styles:

    axs[0].plot(
        t, combine(name),
        color=color,
        linestyle=style,
        label=label,
    )

axs[0].plot(
    t, 1.0 - combine("Pg"),
    color="purple",
    label=r"$1-P_g$",
)

axs[0].set_ylabel("Population")


# -------------------------------------------------
# Panel c: Von Neumann entropy
# -------------------------------------------------

bipartition_styles = [
    ("E", "blue", "-", r"$e|I\gamma$"),
    ("I", "red", "--", r"$I|e\gamma$"),
    ("L", "black", "-.", r"$\gamma|eI$"),
]

for suffix, color, style, label in bipartition_styles:

    axs[1].plot(
        t, combine(f"S_{suffix}"),
        color=color,
        linestyle=style,
        label=label,
    )

axs[1].fill_between(
    t, 0, combine("GME_S"),
    color="gray",
    alpha=0.3,
    label="GME",
)

axs[1].set_ylabel(r"$S_{\mathrm{vN}}$")


# -------------------------------------------------
# Panel d: Logarithmic negativity
# -------------------------------------------------

for suffix, color, style, label in bipartition_styles:

    axs[2].plot(
        t, combine(f"EN_{suffix}"),
        color=color,
        linestyle=style,
        label=label,
    )

pairwise_styles = [
    ("EN_IE", "mediumpurple", "-", r"$e|I$"),
    ("EN_EL", "magenta", "--", r"$e|\gamma$"),
    ("EN_IL", "dimgray", "--", r"$I|\gamma$"),
]

for name, color, style, label in pairwise_styles:

    axs[2].plot(
        t, combine(name),
        color=color,
        linestyle=style,
        label=label,
        linewidth=1.2,
    )

axs[2].fill_between(
    t, 0, combine("GME_EN"),
    color="gray",
    alpha=0.3,
    label="GME",
)

axs[2].set_ylabel(r"$E_N$")
axs[2].set_xlabel("Time (s)")


# -------------------------------------------------
# Mark the GME maxima
# -------------------------------------------------

idx_S = np.argmax(post["GME_S"])
idx_EN = np.argmax(post["GME_EN"])

axs[1].axvline(
    t_post[idx_S],
    color="gray",
    linestyle="--",
    linewidth=1,
)

axs[2].axvline(
    t_post[idx_EN],
    color="gray",
    linestyle="--",
    linewidth=1,
)


# -------------------------------------------------
# Formatting
# -------------------------------------------------

for i, ax in enumerate(axs):

    ax.set_xscale("log")

    ax.axvline(
        t_transition,
        color="black",
        linewidth=1,
    )

    ax.text(
        t_transition * 1.15,
        0.05,
        r"$\tau_{\max}$",
        transform=ax.get_xaxis_transform(),
        fontsize=10,
    )

    ax.text(
        0.03, 0.95,
        f"({chr(98 + i)})",
        transform=ax.transAxes,
        fontsize=13,
        va="top",
    )

    ax.set_ylim(bottom=0)

    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=10,
    )

axs[-1].set_xlim(t[0], t[-1])

fig.align_ylabels(axs)
fig.tight_layout()

fig.savefig(
    results / "Fig1_numerical.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    results / "Fig1_numerical.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("Numerical reproduction of Fig. 1 saved")
