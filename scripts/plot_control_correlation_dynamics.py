from pathlib import Path
import argparse

import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()

parser.add_argument("directory", type=Path)

args = parser.parse_args()
directory = args.directory

data = np.genfromtxt(
    directory / "control_correlation_dynamics.csv",
    delimiter=",",
    names=True,
    dtype=None,
    encoding="utf-8",
)

laser = data[data["stage"] == "laser"]
post = data[data["stage"] == "fluorescence"]

# Include the final laser snapshot at T = 0
post = np.concatenate([laser[-1:], post])

# Find the sampled maxima
best = post[np.argmax(post["GME_S"])]
best_classical = post[np.argmax(post["C_min"])]

t_GME = best["post_time_ps"]
t_Cmax = best_classical["post_time_ps"]

# Pulse parameters in fs
tau1 = 44.0
center1 = 0.0

control_start = 2.0 * tau1 + 10.0
control_end = laser["time_fs"][-1]

tau2 = (control_end - control_start) / 4.0
center2 = (control_start + control_end) / 2.0

f = 3.591290710041 / tau2

print(f"Control duration: {tau2:.6f} fs")
print(f"Relative intensity: {100*f**2:.6f}%")

# -------------------------------------------------
# Create figure
# -------------------------------------------------

fig, axs = plt.subplots(
    2, 2,
    figsize=(12, 7),
    sharex="col",
    sharey=True,
)

styles = [
    ("E", "blue", "-", r"$e|I\gamma$"),
    ("I", "red", "--", r"$I|e\gamma$"),
    ("L", "black", "-.", r"$\gamma|eI$"),
]

for j, subset in enumerate([laser, post]):

    if j == 0:
        t = subset["time_fs"]
    else:
        t = subset["post_time_ps"]

    # Quantum entanglement
    for label, color, style, name in styles:

        axs[0, j].plot(
            t, subset[f"S_{label}"],
            color=color,
            linestyle=style,
            label=name,
        )

    axs[0, j].fill_between(
        t, 0, subset["GME_S"],
        color="gray",
        alpha=0.3,
        label=r"$S_{\mathrm{GME}}$",
    )

    # Classical correlations
    for label, color, style, name in styles:

        axs[1, j].plot(
            t, subset[f"C_{label}"],
            color=color,
            linestyle=style,
            label=name,
        )

    axs[1, j].fill_between(
        t, 0, subset["C_min"],
        color="gray",
        alpha=0.3,
        label=r"$C_{\min}$",
    )


# -------------------------------------------------
# Indicate laser pulses
# -------------------------------------------------

for ax in axs[:, 0]:

    # Intensity FWHM of first pulse
    ax.axvspan(
        center1 - tau1 / 2,
        center1 + tau1 / 2,
        color="blue",
        alpha=0.07,
    )

    # Intensity FWHM of control pulse
    ax.axvspan(
        center2 - tau2 / 2,
        center2 + tau2 / 2,
        color="orange",
        alpha=0.12,
    )

    ax.set_xlim(
        laser["time_fs"][0],
        control_end,
    )


# -------------------------------------------------
# Spontaneous-emission timescale
# -------------------------------------------------

for ax in axs[:, 1]:

    ax.set_xscale("symlog", linthresh=0.1)

    ax.set_xlim(
        0, post["post_time_ps"][-1]
    )

    ax.set_xticks(
        [0, 0.1, 1, 10, 100],
        ["0", "0.1", "1", "10", "100"],
    )

    ax.axvline(
        t_GME,
        color="gray",
        linestyle="--",
        linewidth=1.2,
    )

# Maximum classical correlation
axs[1, 1].axvline(
    t_Cmax,
    color="gray",
    linestyle=":",
    linewidth=1.2,
)


# -------------------------------------------------
# Formatting
# -------------------------------------------------

axs[0, 0].set_title("Laser interaction")
axs[0, 1].set_title("Spontaneous emission")

axs[0, 0].set_ylabel(r"Entanglement $S_{\mathrm{vN}}$")
axs[1, 0].set_ylabel(r"Classical correlation $C$")

axs[1, 0].set_xlabel("Time (fs)")
axs[1, 1].set_xlabel("Time after control pulse (ps)")

for i, ax in enumerate(axs.flat):

    ax.set_ylim(0, 1.06)

    ax.text(
        0.03, 0.95,
        f"({chr(97+i)})",
        transform=ax.transAxes,
        fontsize=13,
        va="top",
    )

for ax in axs[:, 1]:

    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
    )

fig.suptitle(
    rf"$I_2/I_1 = {f**2:.3g}$, "
    rf"$\tau_2 = {tau2:.2f}$ fs, "
    r"$\Theta_2 = \pi/2$",
)

fig.tight_layout()

fig.savefig(
    directory / "control_correlation_dynamics.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    directory / "control_correlation_dynamics.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("Correlation dynamics figure saved")