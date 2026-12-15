from pathlib import Path
import argparse
import csv

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    bipartition_entanglement,
)

from classical_correlations import (
    photon_number_probabilities,
    mutual_information,
)

root = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--directory",
    type=Path,
    default=root / "results" / "two_pulse",
)

parser.add_argument(
    "--fields",
    type=float,
    nargs="+",
    default=[0.1, 0.25, 0.5, 1.0],
)

args = parser.parse_args()
results = args.directory

channels = ["alpha", "beta", "gamma", "delta"]


def probabilities(state):
    """Unnormalized measurement probabilities."""

    Ne = len(state["alpha"])

    P = np.zeros((2, Ne, 2))

    P[0, :, 0] = np.abs(state["alpha"])**2
    P[1, :, 0] = np.abs(state["beta"])**2

    P[0, :, 1] = np.sum(
        np.abs(state["gamma"])**2, axis=1
    )

    P[1, :, 1] = np.sum(
        np.abs(state["delta"])**2, axis=1
    )

    return P


def correlations(P):

    P = P / P.sum()

    return np.array([
        mutual_information(P, axis)
        for axis in range(3)
    ])


rows = []

for f in sorted(args.fields):

    rotation = load_wavefunction(
        results / "rotation_only"
        / f"f_{f:.6f}"
        / "helium_wavefunction_pulse_end"
    )

    physical = load_wavefunction(
        results / "with_ionization"
        / f"f_{f:.6f}"
        / "helium_wavefunction_pulse_end"
    )

    for name in ["eps", "eps_l", "we", "wp"]:
        np.testing.assert_array_equal(
            rotation[name], physical[name]
        )

    new = {
        name: physical[name] - rotation[name]
        for name in channels
    }

    p_rot = probabilities(rotation)
    p_new = probabilities(new)
    p_coh = probabilities(physical)

    # Incoherent addition
    p_inc = p_rot + p_new

    # Interference contribution
    p_int = p_coh - p_inc

    # Sum over photon number before taking
    # the absolute value, as in Step 226.
    D_int = (
        np.abs(p_int.sum(axis=2)).sum()
        / p_rot.sum()
    )

    C_rot = correlations(p_rot)
    C_inc = correlations(p_inc)
    C_coh = correlations(p_coh)

    A = construct_ionized_state(physical)
    S = bipartition_entanglement(A)["entropy"]

    row = {
        "field_ratio": f,
        "intensity_ratio": f**2,
        "duration_fs": 3.591290710041 / f,

        "additional_depletion":
            abs(rotation["g"])**2
            - abs(physical["g"])**2,

        "relative_new_population":
            p_new.sum() / p_rot.sum(),

        "D_int": D_int,
    }

    for i, label in enumerate(["I", "E", "L"]):

        row[f"S_{label}"] = S[i]

        row[f"C_{label}_rotation"] = C_rot[i]
        row[f"C_{label}_incoherent"] = C_inc[i]
        row[f"C_{label}_coherent"] = C_coh[i]

    rows.append(row)

    print(
        f"f = {f:.2f}  "
        f"C_rot = {C_rot[1]:.6f}  "
        f"C_inc = {C_inc[1]:.6f}  "
        f"C_coh = {C_coh[1]:.6f}"
    )


# Save results

filename = results / "control_intensity_scan.csv"

with open(filename, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0].keys()),
    )

    writer.writeheader()
    writer.writerows(rows)

print(f"\nResults saved to {filename}")


# Plot results

data = np.genfromtxt(
    filename,
    delimiter=",",
    names=True,
)

data = np.atleast_1d(data)

x = 100 * data["intensity_ratio"]

fig, axs = plt.subplots(
    2, 1,
    figsize=(7, 7),
    sharex=True,
)

axs[0].plot(
    x, data["S_E"],
    "k:", label="Quantum entropy",
)

axs[0].plot(
    x, data["C_E_rotation"],
    "b-o", label="Rotation only",
)

axs[0].plot(
    x, data["C_E_incoherent"],
    "g--s", label="Incoherent addition",
)

axs[0].plot(
    x, data["C_E_coherent"],
    "r-o", label="Coherent addition",
)

axs[0].set_ylabel("Correlation (bits)")
axs[0].legend(frameon=False)


axs[1].plot(
    x,
    100 * data["relative_new_population"],
    "b-o",
    label="Additional population",
)

axs[1].plot(
    x,
    100 * data["D_int"],
    "r--o",
    label="Absolute interference",
)

axs[1].set_ylabel("Relative contribution (%)")
axs[1].set_xlabel("Relative control intensity (%)")

axs[1].legend(frameon=False)

for i, ax in enumerate(axs):

    ax.set_xscale("log")
    ax.grid(alpha=0.2)

    ax.text(
        0.03, 0.94,
        f"({chr(97+i)})",
        transform=ax.transAxes,
        va="top",
    )

fig.tight_layout()

fig.savefig(
    results / "control_intensity_scan.png",
    dpi=300,
)

fig.savefig(
    results / "control_intensity_scan.pdf",
)

plt.close(fig)