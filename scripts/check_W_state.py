
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import load_wavefunction
from field_free import propagate_field_free

from entanglement import (
    construct_ionized_state,
    bipartition_entanglement,
)


import argparse

root = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(
    description="Analyze W-state generation"
)

parser.add_argument(
    "--duration",
    type=float,
    default=13.0,
    help="Pulse duration in fs (default: 13.0)",
)

args = parser.parse_args()

results = (
    root
    / "results"
    / "W_state"
    / f"{args.duration:g}fs"
)

print(f"Loading wavefunctions from: {results}")

kappa = 7.313498162835e-7
AUtime_ps = 2.4188843265857e-5

initial = load_wavefunction(
    results / "helium_wavefunction_pulse_end"
)

start = perf_counter()


# -------------------------------------------------
# Initial electron-ion state
# -------------------------------------------------

alpha = initial["alpha"]
beta = initial["beta"]

Pa = np.linalg.norm(alpha)**2
Pb = np.linalg.norm(beta)**2

p = Pa / (Pa + Pb)
q = Pb / (Pa + Pb)

overlap = np.vdot(alpha, beta) / np.sqrt(Pa * Pb)

print("Initial zero-photon state:")

print(f"Relative alpha population: {p:.10f}")
print(f"Relative beta population:  {q:.10f}")
print(f"Population ratio Pb/Pa:    {Pb / Pa:.10f}")

print(f"Electron overlap:          {overlap}")
print(f"Absolute overlap:          {abs(overlap):.10f}")


# -------------------------------------------------
# Analytical benchmarks
# -------------------------------------------------

def binary_entropy(x):

    if x <= 0.0 or x >= 1.0:
        return 0.0

    return (
        -x * np.log2(x)
        - (1.0 - x) * np.log2(1.0 - x)
    )


S_W = binary_entropy(1.0 / 3.0)

S_ideal = min(
    binary_entropy(p),
    binary_entropy(q / 2.0),
)

print("\nAnalytical benchmarks:")

print(f"Symmetric W-state entropy: {S_W:.10f}")

print(
    f"Ideal GME for our populations: "
    f"{S_ideal:.10f}"
)

print(
    f"Half-decay time (ps): "
    f"{np.log(2.0) / kappa * AUtime_ps:.8f}"
)


# -------------------------------------------------
# Time-dependent entanglement
# -------------------------------------------------

# Refine the observation grid near the expected
# maximum of the GME.

times = np.unique(
    np.concatenate([
        np.linspace(0.0, 5.0, 41),
        np.linspace(0.4, 1.0, 61),
        [np.log(2.0)],
    ])
)

rows = []

for u in times:

    state = propagate_field_free(
        initial,
        u / kappa,
        kappa,
    )

    A = construct_ionized_state(state)

    measures = bipartition_entanglement(A)

    S = measures["entropy"]
    EN = measures["log_negativity"]

    # Relative populations in the normalized
    # ionized state, including all four channels.

    Pa = np.linalg.norm(A[0, :, 0])**2
    Pb = np.linalg.norm(A[1, :, 0])**2

    Pgamma = np.linalg.norm(A[0, :, 1:])**2
    Pdelta = np.linalg.norm(A[1, :, 1:])**2

    rows.append([
        u,
        u / kappa * AUtime_ps,

        Pa,
        Pb,
        Pgamma,
        Pdelta,

        S[0],
        S[1],
        S[2],

        EN[0],
        EN[1],
        EN[2],

        measures["GME_entropy"],
        measures["GME_log_negativity"],
    ])


# -------------------------------------------------
# Save results
# -------------------------------------------------

data = np.asarray(rows)

np.savetxt(
    results / "W_state_dynamics.csv",
    data,
    delimiter=",",
    header=(
        "kappa_T,time_ps,"
        "Pa,Pb,Pgamma,Pdelta,"
        "S_I,S_E,S_L,"
        "EN_I,EN_E,EN_L,"
        "GME_S,GME_EN"
    ),
    comments="",
)


# -------------------------------------------------
# Locate maximum GME
# -------------------------------------------------

idx = np.argmax(data[:, 12])

maximum = data[idx]

print("\nMaximum sampled GME entropy:")

print(f"GME:          {maximum[12]:.10f}")
print(f"kappa*T:      {maximum[0]:.10f}")
print(f"Time (ps):    {maximum[1]:.10f}")

print(
    f"Difference from W state: "
    f"{S_W - maximum[12]:+.10e}"
)

print("\nPopulations at maximum GME:")

print(f"Alpha: {maximum[2]:.10f}")
print(f"Beta:  {maximum[3]:.10f}")
print(f"Gamma: {maximum[4]:.10f}")
print(f"Delta: {maximum[5]:.10e}")

print("\nBipartition entropies at maximum GME:")

print(f"Ion:      {maximum[6]:.10f}")
print(f"Electron: {maximum[7]:.10f}")
print(f"Photon:   {maximum[8]:.10f}")

idx_EN = np.argmax(data[:, 13])

print("\nMaximum sampled GME logarithmic negativity:")

print(f"GME:       {data[idx_EN, 13]:.10f}")
print(f"Time (ps): {data[idx_EN, 1]:.10f}")


# -------------------------------------------------
# Plot dynamics
# -------------------------------------------------

t = data[:, 1]

fig, axs = plt.subplots(
    3, 1,
    figsize=(9, 11),
    sharex=True,
)

# Populations
axs[0].plot(t, data[:, 2], label=r"$P_\alpha$")
axs[0].plot(t, data[:, 3], "--", label=r"$P_\beta$")
axs[0].plot(t, data[:, 4], "-.", label=r"$P_\gamma$")
axs[0].plot(t, data[:, 5], ":", label=r"$P_\delta$")

axs[0].axhline(
    1.0 / 3.0,
    color="gray",
    linestyle=":",
)

axs[0].set_ylabel("Relative population")


# Bipartition entropies
axs[1].plot(t, data[:, 6], "r--", label=r"$I|e\gamma$")
axs[1].plot(t, data[:, 7], "b-", label=r"$e|I\gamma$")
axs[1].plot(t, data[:, 8], "k-.", label=r"$\gamma|eI$")

axs[1].fill_between(
    t, 0, data[:, 12],
    color="gray",
    alpha=0.25,
    label="GME",
)

axs[1].axhline(
    S_W,
    color="gray",
    linestyle=":",
    label="Symmetric W state",
)

axs[1].set_ylabel(r"$S_{\mathrm{vN}}$")


# Bipartition logarithmic negativities
axs[2].plot(t, data[:, 9], "r--", label=r"$I|e\gamma$")
axs[2].plot(t, data[:, 10], "b-", label=r"$e|I\gamma$")
axs[2].plot(t, data[:, 11], "k-.", label=r"$\gamma|eI$")

axs[2].fill_between(
    t, 0, data[:, 13],
    color="gray",
    alpha=0.25,
    label="GME",
)

EN_W = 2.0 * np.log2(
    np.sqrt(1.0 / 3.0)
    + np.sqrt(2.0 / 3.0)
)

axs[2].axhline(
    EN_W,
    color="gray",
    linestyle=":",
    label="Symmetric W state",
)

axs[2].set_ylabel(r"$E_N$")
axs[2].set_xlabel("Post-pulse time (ps)")


for ax in axs:

    ax.axvline(
        maximum[1],
        color="gray",
        linestyle="--",
        linewidth=0.8,
    )

    ax.legend()
    ax.grid(alpha=0.2)
    ax.set_ylim(bottom=0)

fig.suptitle("Near-symmetric W-state generation")

fig.tight_layout()

fig.savefig(
    results / "W_state_dynamics.png",
    dpi=300,
)

plt.close(fig)

print(
    f"\nComputation time: "
    f"{perf_counter() - start:.3f} s"
)
