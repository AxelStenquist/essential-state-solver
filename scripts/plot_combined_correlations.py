from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

root = Path(__file__).resolve().parents[1]
results = root / "results" / "two_pulse"

cases = [
    (
        results / "with_ionization" / "f_1.000000",
        1.0,
    ),
    (
        results / "convergence" / "Ne401"
        / "results" / "two_pulse"
        / "with_ionization" / "f_0.100000",
        0.01,
    ),
]

styles = [
    ("E", "blue", r"$e|I\gamma$"),
    ("I", "red", r"$I|e\gamma$"),
    ("L", "black", r"$\gamma|eI$"),
]

fig, axs = plt.subplots(
    2, 1,
    figsize=(10, 7),
    sharex=True,
    sharey=True,
)

for i, (directory, intensity) in enumerate(cases):

    ax = axs[i]

    data = np.genfromtxt(
        directory / "control_correlation_dynamics.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )

    # Continuous time measured from the first pulse center
    t = data["time_fs"] / 1000.0

    assert np.all(np.diff(t) > 0)

    # Quantum and classical correlations
    for label, color, name in styles:

        ax.plot(
            t, data[f"S_{label}"],
            color=color,
            linestyle="-",
            linewidth=1.6,
        )

        ax.plot(
            t, data[f"C_{label}"],
            color=color,
            linestyle="--",
            linewidth=1.6,
        )

    # Shade the difference between quantum GME
    # and the minimum classical mutual information
    ax.fill_between(
        t,
        data["C_min"],
        data["GME_S"],
        color="gray",
        alpha=0.25,
    )

    # Pulse parameters
    tau1 = 44.0

    laser = data[data["stage"] == "laser"]

    control_start = 2.0 * tau1 + 10.0
    control_end = laser["time_fs"][-1]

    tau2 = (control_end - control_start) / 4.0
    center2 = (control_start + control_end) / 2.0

    # # First pulse FWHM
    # ax.axvspan(
    #     -tau1 / 2000.0,
    #     tau1 / 2000.0,
    #     color="blue",
    #     alpha=0.07,
    # )

    # # Second pulse FWHM
    # ax.axvspan(
    #     (center2 - tau2/2) / 1000.0,
    #     (center2 + tau2/2) / 1000.0,
    #     color="orange",
    #     alpha=0.12,
    # )

    # Gaussian electric field envelopes
    f = np.sqrt(intensity)

    # Dense time grids for smooth Gaussian curves
    t1 = np.linspace(-2*tau1, 2*tau1, 1000)

    t2 = np.linspace(
        control_start,
        control_end,
        1000,
    )

    # Electric field envelopes normalized to E01
    E1 = np.exp(
        -np.log(4) * (t1 / tau1)**2
    )

    E2 = f * np.exp(
        -np.log(4) * ((t2 - center2) / tau2)**2
    )

    # Common visual scaling for both pulses
    pulse_height = 1.0

    # First pulse
    ax.fill_between(
        t1 / 1000.0,
        0,
        pulse_height * E1,
        color="blue",
        alpha=0.10,
        zorder=0,
    )

    # Second pulse
    ax.fill_between(
        t2 / 1000.0,
        0,
        pulse_height * E2,
        color="orange",
        alpha=0.25,
        zorder=0,
    )

    # Maximum sampled quantum GME
    post = data[data["stage"] == "fluorescence"]

    best = post[np.argmax(post["GME_S"])]

    t_GME = best["time_fs"] / 1000.0

    ax.axvline(
        t_GME,
        color="gray",
        linestyle=":",
        linewidth=1.2,
    )

    ax.set_title(
        rf"$I_2/I_1 = {intensity:g}$, "
        rf"$\tau_2 = {tau2:.2f}$ fs"
    )

    ax.set_ylabel("Correlation (bits)")

    ax.set_ylim(0, 1.06)

    ax.text(
        0.02, 0.94,
        f"({chr(97+i)})",
        transform=ax.transAxes,
        fontsize=13,
        va="top",
    )

    ax.set_xscale(
        "symlog",
        linthresh=0.3,
        linscale=1.5,
    )

# Common time axis
axs[-1].set_xlim(-0.088, 166)

axs[-1].set_xticks(
    [-0.05, 0, 0.1, 0.2, 0.3, 1, 10, 100],
    ["-0.05", "0", "0.1", "0.2", "0.3", "1", "10", "100"],
)

axs[-1].set_xlabel(
    "Time relative to first pulse center (ps)"
)

# Legend: colors identify bipartitions,
# line styles identify correlation measures

handles = [
    Line2D(
        [0], [0],
        color=color,
        label=name,
    )
    for _, color, name in styles
]

handles += [
    Line2D(
        [0], [0],
        color="gray",
        linestyle="-",
        label=r"$S_{\mathrm{vN}}$",
    ),
    Line2D(
        [0], [0],
        color="gray",
        linestyle="--",
        label=r"$C$",
    ),
    Patch(
        facecolor="gray",
        alpha=0.25,
        label=r"$S_{\mathrm{GME}}-C_{\min}$",
    ),
]

handles += [
    Patch(
        facecolor="blue",
        alpha=0.10,
        label=r"$E_1(t)/E_{01}$",
    ),
    Patch(
        facecolor="orange",
        alpha=0.25,
        label=r"$E_2(t)/E_{01}$",
    ),
]

fig.legend(
    handles=handles,
    loc="upper center",
    ncol=4,
    frameon=False,
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

output = root / "results" / "article"
output.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output / "combined_correlation_dynamics.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    output / "combined_correlation_dynamics.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("Combined correlation figure saved")