
from pathlib import Path
from time import perf_counter
import csv

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import (
    load_wavefunction,
    calculate_populations,
)

from field_free import propagate_field_free

from entanglement import (
    construct_ionized_state,
    bipartition_entanglement,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"
output = results / "article"

kappa = 7.313498162835e-7
AUtime_ps = 2.4188843265857e-5

lifetime_ps = AUtime_ps / kappa

tau_max = 13.22

S_W = (
    -1.0 / 3.0 * np.log2(1.0 / 3.0)
    -2.0 / 3.0 * np.log2(2.0 / 3.0)
)

start = perf_counter()

rows = []


# -------------------------------------------------
# Calculate populations and entanglement
# -------------------------------------------------

def calculate_observables(state, time_s):

    pop = calculate_populations(state)

    A = construct_ionized_state(state)

    measures = bipartition_entanglement(A)

    S = measures["entropy"]
    EN = measures["log_negativity"]

    return {
        "time_s": time_s,

        "Pg": pop["g"],
        "Pa": pop["alpha"],
        "Pb": pop["beta"],
        "Pgamma": pop["gamma"],
        "Pdelta": pop["delta"],
        "Ptotal": pop["total"],

        "S_I": S[0],
        "S_E": S[1],
        "S_L": S[2],

        "EN_I": EN[0],
        "EN_E": EN[1],
        "EN_L": EN[2],

        "GME_S": measures["GME_entropy"],
        "GME_EN": measures["GME_log_negativity"],
    }


# -------------------------------------------------
# Laser stage: reuse Fig. 1 simulations
# -------------------------------------------------

print("Laser stage:")

for tau in [
    4, 5, 6, 7, 8, 9,
    10, 11, 12, 12.5
]:

    directory = (
        results / "article"
        / "duration_scan"
        / f"{tau:g}fs"
    )

    state = load_wavefunction(
        directory / "helium_wavefunction_pulse_end"
    )

    row = calculate_observables(
        state, tau * 1e-15
    )

    rows.append(row)

    print(
        f"tau = {tau:6.2f} fs  "
        f"S_E = {row['S_E']:.8f}"
    )


# -------------------------------------------------
# Laser stage: reuse W-state optimization
# -------------------------------------------------

for tau in [12.7, 13.0, 13.1, 13.22]:

    directory = (
        results / "W_state"
        / f"{tau:g}fs"
    )

    state = load_wavefunction(
        directory / "helium_wavefunction_pulse_end"
    )

    row = calculate_observables(
        state, tau * 1e-15
    )

    rows.append(row)

    print(
        f"tau = {tau:6.2f} fs  "
        f"S_E = {row['S_E']:.8f}"
    )


# -------------------------------------------------
# Load the optimized pulse-end wavefunction
# -------------------------------------------------

initial = load_wavefunction(
    results / "W_state"
    / f"{tau_max:g}fs"
    / "helium_wavefunction_pulse_end"
)

tau_max_ps = tau_max * 1e-3

# Early logarithmically spaced observations
plotted_times = np.geomspace(
    tau_max_ps,
    tau_max_ps + lifetime_ps / 8.0,
    17,
)

early_times = (
    plotted_times[1:-1] - tau_max_ps
) / lifetime_ps

# Combine early, regular and refined observations
times = np.unique(
    np.concatenate([
        early_times,
        np.linspace(0.0, 5.0, 41),
        np.linspace(0.4, 1.0, 61),
        [np.log(2.0)],
    ])
)


# -------------------------------------------------
# Spontaneous-emission stage
# -------------------------------------------------

print("\nSpontaneous-emission stage:")

post_rows = []

for u in times:

    state = propagate_field_free(
        initial,
        u / kappa,
        kappa,
    )

    time_s = (
        tau_max * 1e-15
        + u * lifetime_ps * 1e-12
    )

    row = calculate_observables(
        state, time_s
    )

    post_rows.append(row)

    if u == 0.0:

        # Verify continuity at the pulse end
        for name in row:

            np.testing.assert_allclose(
                row[name],
                rows[-1][name],
                atol=1e-12,
                rtol=0.0,
            )

    else:

        rows.append(row)

print("Pulse-end continuity checks PASSED")


# -------------------------------------------------
# Locate the maximum GME entropy
# -------------------------------------------------

best = max(
    post_rows,
    key=lambda row: row["GME_S"],
)

t_GME_ps = (
    best["time_s"] - tau_max * 1e-15
) * 1e12

print("\nMaximum sampled GME:")

print(f"GME entropy:  {best['GME_S']:.10f}")
print(f"Time:         {t_GME_ps:.8f} ps")

print(
    f"Difference from symmetric W state: "
    f"{S_W - best['GME_S']:.10e}"
)

print("\nBipartition entropies:")

for name in ["S_I", "S_E", "S_L"]:

    print(f"{name}: {best[name]:.10f}")


# -------------------------------------------------
# Save numerical data
# -------------------------------------------------

output.mkdir(parents=True, exist_ok=True)

filename = output / "Fig3_numerical.csv"

with open(filename, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys()),
    )

    writer.writeheader()
    writer.writerows(rows)

data = np.genfromtxt(
    filename,
    delimiter=",",
    names=True,
)

t = data["time_s"]

assert np.all(np.diff(t) > 0)


# -------------------------------------------------
# Create Fig. 3
# -------------------------------------------------

fig, axs = plt.subplots(
    2, 1,
    figsize=(7, 6),
    sharex=True,
)


# Panel a: Populations

population_styles = [
    ("Pa", "blue", "-", r"$P_\alpha$"),
    ("Pb", "red", "--", r"$P_\beta$"),
    ("Pgamma", "black", "-.", r"$P_\gamma$"),
    ("Pdelta", "gray", ":", r"$P_\delta$"),
]

axs[0].plot(
    t, 1.0 - data["Pg"],
    color="purple",
    label=r"$1-P_g$",
)

for name, color, style, label in population_styles:

    axs[0].plot(
        t, data[name],
        color=color,
        linestyle=style,
        label=label,
    )

axs[0].set_ylabel("Population")


# Panel b: Entanglement entropy

entropy_styles = [
    ("S_E", "blue", "-", r"$e|I\gamma$"),
    ("S_I", "red", "--", r"$I|e\gamma$"),
    ("S_L", "black", "-.", r"$\gamma|eI$"),
]

axs[1].axhline(
    S_W,
    color="gray",
    linestyle=":",
    label=r"$S_{\mathrm{GME}}^W$",
)

for name, color, style, label in entropy_styles:

    axs[1].plot(
        t, data[name],
        color=color,
        linestyle=style,
        label=label,
    )

axs[1].fill_between(
    t, 0, data["GME_S"],
    color="gray",
    alpha=0.3,
    label="GME",
)

axs[1].set_ylabel(r"$S_{\mathrm{vN}}$")
axs[1].set_xlabel("Time (s)")


# Formatting

for i, ax in enumerate(axs):

    ax.set_xscale("log")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(bottom=0)

    ax.text(
        0.03, 0.95,
        f"({chr(97 + i)})",
        transform=ax.transAxes,
        fontsize=13,
        va="top",
    )

    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=10,
    )

    ax.axvline(
        tau_max * 1e-15,
        color="black",
        linewidth=0.8,
        alpha=0.7,
    )

    axs[1].axvline(
        best["time_s"],
        color="gray",
        linestyle="--",
        linewidth=1.0,
    )

fig.align_ylabels(axs)
fig.tight_layout()

fig.savefig(
    output / "Fig3_numerical.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    output / "Fig3_numerical.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("\nNumerical reproduction of Fig. 3 saved")

print(
    f"Computation time: "
    f"{perf_counter() - start:.3f} s"
)
