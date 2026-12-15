
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from article_style import (MM, WIDTH_MM, BLUE, RED, BLACK, GRAY, PURPLE,
    POPULATION_STYLES, IONIZATION_LABEL, BIPARTITION_STYLES,
    panel_label, save)
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter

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
    figsize=(WIDTH_MM * MM, 115 * MM),
    sharex=True,
)


# -------------------------------------------------
# Panel b: Populations
# -------------------------------------------------

population_styles = POPULATION_STYLES

for name, color, style, label in population_styles:

    axs[0].plot(
        t, combine(name),
        color=color,
        linestyle=style,
        label=label,
    )

axs[0].plot(
    t, 1.0 - combine("Pg"),
    color=PURPLE,
    label=IONIZATION_LABEL,
)

axs[0].set_ylabel("Population")


# -------------------------------------------------
# Panel c: Von Neumann entropy
# -------------------------------------------------

bipartition_styles = BIPARTITION_STYLES

for suffix, color, style, label in bipartition_styles:

    axs[1].plot(
        t, combine(f"S_{suffix}"),
        color=color,
        linestyle=style,
        label=label,
    )

axs[1].fill_between(
    t, 0, combine("GME_S"),
    color=GRAY,
    alpha=0.40,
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
    ("EN_IE", "#9671ce", "-", r"$e|I$"),
    ("EN_EL", "#b52e9e", "--", r"$e|\gamma$"),
    ("EN_IL", "#666666", "--", r"$I|\gamma$"),
]

for name, color, style, label in pairwise_styles:

    axs[2].plot(
        t, combine(name),
        color=color,
        linestyle=style,
        label=label,
        linewidth=1.05,
    )

axs[2].fill_between(
    t, 0, combine("GME_EN"),
    color=GRAY,
    alpha=0.40,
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

# Fixed printed width; reserve a right-hand column for the legends.
fig.subplots_adjust(left=.18, right=.76, bottom=.10, top=.95, hspace=.20)
for i, ax in enumerate(axs):
    ax.set_xscale("log")
    ax.axvline(t_transition, color=BLACK, linewidth=.75)
    # ax.text(t_transition * 1.15, .055, r"$\tau_{\max}$",
    #         transform=ax.get_xaxis_transform(), fontsize=7)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    panel_label(fig, ax, chr(98 + i))

# One-column legends at the right, aligned vertically with each panel.
for i, ax in enumerate(axs):
    handles, labels = ax.get_legend_handles_labels()
    if i == 0:
        order = [4, 0, 1, 2, 3]
        handles = [handles[j] for j in order]
        labels = [labels[j] for j in order]
    ax.legend(handles, labels, loc="center left",
              bbox_to_anchor=(1.03, .5), ncol=1,
              frameon=False, handlelength=1.5, handletextpad=.45,
              labelspacing=.45, borderaxespad=0)
axs[-1].set_xlim(t[0], t[-1])
axs[-1].xaxis.set_major_locator(LogLocator(base=10, numticks=8))
axs[-1].xaxis.set_minor_formatter(NullFormatter())
fig.align_ylabels(axs)
save(fig, results, "Fig1_numerical")
