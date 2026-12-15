from pathlib import Path
from time import perf_counter
import argparse
import csv

import numpy as np

from wavefunction import load_wavefunction
from pulse_snapshots import load_pulse_snapshot
from field_free import propagate_field_free

from entanglement import (
    construct_ionized_state,
    reduced_density_matrix,
    density_eigenvalues,
)

from classical_correlations import classical_correlations

root = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "directory",
    type=Path,
)

args = parser.parse_args()
directory = args.directory

kappa = 7.313498162835e-7
AUtime_fs = 0.024188843265857
AUtime_ps = AUtime_fs / 1000.0

start = perf_counter()

# Load reference wavefunction and continuum grids

reference = load_wavefunction(
    directory / "helium_wavefunction_pulse_end"
)

snapshot_directory = directory / "pulse_snapshots"

with open(snapshot_directory / "manifest.csv") as file:
    manifest = list(csv.DictReader(file))

snapshot_times = np.array([
    float(row["time_au"])
    for row in manifest
])

assert np.all(np.diff(snapshot_times) > 0)

t_end = snapshot_times[-1]

rows = []


# -------------------------------------------------
# Calculate observables
# -------------------------------------------------

def calculate_observables(state, time_au, stage):

    P_ionized = sum(
        np.vdot(state[name], state[name]).real
        for name in ["alpha", "beta", "gamma", "delta"]
    )

    row = {
        "stage": stage,
        "time_fs": time_au * AUtime_fs,
        "post_time_ps": (time_au - t_end) * AUtime_ps,
        "P_ionized": P_ionized,
    }

    # The conditioned state is undefined before ionization

    if P_ionized < 1e-8:

        S = np.full(3, np.nan)
        C = np.full(3, np.nan)

    else:

        A = construct_ionized_state(state)

        S = []

        for axis in range(3):

            rho = reduced_density_matrix(A, axis)
            lam = density_eigenvalues(rho)

            lam = lam[lam > 0]

            S.append(-np.sum(lam * np.log2(lam)))

        S = np.asarray(S)

        C = classical_correlations(
            A
        )["mutual_information"]

        # Classical correlations cannot exceed the
        # corresponding pure-state entanglement entropy.

        assert np.all(C <= S + 1e-10)

    for i, label in enumerate(["I", "E", "L"]):

        row[f"S_{label}"] = S[i]
        row[f"C_{label}"] = C[i]

    row["GME_S"] = np.min(S)
    row["C_min"] = np.min(C)

    return row


# -------------------------------------------------
# Stage 1: Laser dynamics from binary snapshots
# -------------------------------------------------

print(f"Laser snapshots: {len(manifest)}")

for i, entry in enumerate(manifest):

    time_au = float(entry["time_au"])

    state = load_pulse_snapshot(
        snapshot_directory / entry["filename"],
        reference,
    )

    row = calculate_observables(
        state, time_au, "laser"
    )

    rows.append(row)

    if i % 10 == 0:

        print(
            f"[{i+1}/{len(manifest)}] "
            f"t = {row['time_fs']:9.3f} fs  "
            f"C_E = {row['C_E']:.6f}"
        )


# Verify the final snapshot

for name in ["g", "alpha", "beta", "gamma", "delta"]:

    np.testing.assert_allclose(
        state[name],
        reference[name],
        atol=1e-14,
        rtol=0.0,
    )

print("Final snapshot consistency: PASSED")

print("\nControl-pulse-end correlations:")

for name in ["S_I", "S_E", "S_L", "C_I", "C_E", "C_L"]:

    print(f"{name}: {rows[-1][name]:.10f}")


# -------------------------------------------------
# Stage 2: Analytical spontaneous emission
# -------------------------------------------------

times = np.unique(
    np.concatenate([
        np.geomspace(1e-4, 0.05, 15),
        np.linspace(0.05, 5.0, 61),
        np.linspace(0.4, 0.9, 26),
        [np.log(2.0)],
    ])
)

print(f"\nPost-pulse observations: {len(times)}")

for i, u in enumerate(times):

    T = u / kappa

    state = propagate_field_free(
        reference,
        T,
        kappa,
    )

    row = calculate_observables(
        state,
        t_end + T,
        "fluorescence",
    )

    rows.append(row)

    if i % 10 == 0:

        print(
            f"[{i+1}/{len(times)}] "
            f"T = {row['post_time_ps']:8.3f} ps  "
            f"GME = {row['GME_S']:.6f}  "
            f"C_min = {row['C_min']:.6f}"
        )


# -------------------------------------------------
# Analyze maximal GME
# -------------------------------------------------

post = [
    row for row in rows
    if row["stage"] == "fluorescence"
]

best = max(post, key=lambda row: row["GME_S"])

best_classical = max(
    post, key=lambda row: row["C_min"]
)

print("\nAt maximum sampled GME:")

print(f"Time (ps): {best['post_time_ps']:.8f}")

for label in ["I", "E", "L"]:

    print(
        f"{label}: "
        f"S = {best[f'S_{label}']:.8f}, "
        f"C = {best[f'C_{label}']:.8f}"
    )

print(f"\nGME entropy: {best['GME_S']:.10f}")
print(f"C_min:       {best['C_min']:.10f}")

eta = best["C_min"] / best["GME_S"]

print(f"Accessible GME entropy fraction: {100*eta:.6f}%")

print("\nMaximum sampled C_min:")
print(f"Value: {best_classical['C_min']:.10f}")
print(f"Time:  {best_classical['post_time_ps']:.8f} ps")


# -------------------------------------------------
# Save data
# -------------------------------------------------

filename = directory / "control_correlation_dynamics.csv"

with open(filename, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0].keys()),
    )

    writer.writeheader()
    writer.writerows(rows)

print(f"\nResults saved to {filename}")

print(
    f"Computation time: "
    f"{perf_counter() - start:.3f} s"
)