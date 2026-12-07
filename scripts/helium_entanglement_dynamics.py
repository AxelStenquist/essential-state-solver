
from pathlib import Path
from time import perf_counter

import csv
import numpy as np

import argparse

from wavefunction import (
    load_wavefunction,
    calculate_populations,
)

from field_free import propagate_field_free

from entanglement import (
    construct_ionized_state,
    reduced_density_matrix,
    bipartition_entanglement,
    logarithmic_negativity,
    local_eigenbasis,
    compressed_negativity_bounds,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--early",
    action="store_true",
    help="Refine early spontaneous-emission dynamics",
)

args = parser.parse_args()

if args.early:

    results = (
        root / "results" / "article"
        / "44fs_single_pulse"
    )

else:

    results = root / "results"


# Physical parameters
kappa = 7.313498162835e-7
AUtime_ps = 2.4188843265857e-5

# Required compression accuracy
tolerance = 1e-4

# Load the pulse-end wavefunction
initial = load_wavefunction(
    results / "helium_wavefunction_pulse_end"
)

if args.early:

    lifetime_ps = 33.07424535624

    tau_max_ps = 0.044

    first_post_pulse_ps = lifetime_ps / 16.0

    plotted_times = np.geomspace(
        tau_max_ps,
        tau_max_ps + first_post_pulse_ps,
        17,
    )

    # Exclude the two already calculated endpoints
    T_ps = plotted_times[1:-1] - tau_max_ps

    # Convert to dimensionless kappa*T
    times = T_ps / lifetime_ps

else:

    times = np.unique(
        np.concatenate([
            np.linspace(0.0, 5.0, 81),
            np.linspace(0.4, 0.9, 51),
            [np.log(2.0)],
        ])
    )

rows = []

start_total = perf_counter()

for step, u in enumerate(times):

    start = perf_counter()

    T = u / kappa

    # ---------------------------------------------
    # 1. Reconstruct the wavefunction
    # ---------------------------------------------

    state = propagate_field_free(
        initial, T, kappa
    )

    populations = calculate_populations(state)

    A = construct_ionized_state(state)

    # ---------------------------------------------
    # 2. Pure bipartition entanglements
    # ---------------------------------------------

    bipartition = bipartition_entanglement(A)

    S = bipartition["entropy"]
    EN = bipartition["log_negativity"]

    # ---------------------------------------------
    # 3. Ion-electron logarithmic negativity
    # ---------------------------------------------

    rho_ie = reduced_density_matrix(A, (0, 1))

    EN_ie = logarithmic_negativity(
        rho_ie,
        (A.shape[0], A.shape[1]),
    )

    # ---------------------------------------------
    # 4. Ion-photon logarithmic negativity
    # ---------------------------------------------

    rho_il = reduced_density_matrix(A, (0, 2))

    EN_il = logarithmic_negativity(
        rho_il,
        (A.shape[0], A.shape[2]),
    )

    # ---------------------------------------------
    # 5. Electron-photon logarithmic negativity
    # ---------------------------------------------

    _, Ue = local_eigenbasis(A, 1)
    _, Ul = local_eigenbasis(A, 2)

    for rank in [24, 32, 48]:

        bounds = compressed_negativity_bounds(
            A,
            Ue[:, :rank],
            Ul[:, :rank],
        )

        uncertainty = (
            bounds["upper"] - bounds["lower"]
        )

        if uncertainty <= tolerance:
            break

    if uncertainty > tolerance:

        print(
            f"WARNING: Compression tolerance "
            f"not reached at kappa*T = {u:.6f}"
        )

    # Use the lower bound as our reported value
    EN_el = bounds["lower"]

    # ---------------------------------------------
    # 6. Store observables
    # ---------------------------------------------

    row = {
        "kappa_T": u,
        "time_ps": T * AUtime_ps,

        "Pg": populations["g"],
        "Pa": populations["alpha"],
        "Pb": populations["beta"],
        "Pgamma": populations["gamma"],
        "Pdelta": populations["delta"],
        "Ptotal": populations["total"],

        "S_I": S[0],
        "S_E": S[1],
        "S_L": S[2],

        "EN_I": EN[0],
        "EN_E": EN[1],
        "EN_L": EN[2],

        "EN_IE": EN_ie,
        "EN_IL": EN_il,
        "EN_EL": EN_el,

        "GME_S": bipartition["GME_entropy"],
        "GME_EN": bipartition["GME_log_negativity"],

        "EN_EL_lower": bounds["lower"],
        "EN_EL_upper": bounds["upper"],
        "EN_EL_uncertainty": uncertainty,

        "discarded": bounds["discarded"],
        "rank": rank,
    }

    rows.append(row)

    elapsed = perf_counter() - start

    print(
        f"[{step + 1:3d}/{len(times)}] "
        f"kappa*T = {u:7.4f}  "
        f"GME = {row['GME_S']:.6f}  "
        f"EN_EL = {EN_el:.6f}  "
        f"rank = {rank:2d}  "
        f"error <= {uncertainty:.2e}  "
        f"time = {elapsed:.3f} s"
    )


# -------------------------------------------------
# Save all observables
# -------------------------------------------------

filename = results / (
    "helium_entanglement_early.csv"
    if args.early
    else "helium_entanglement_dynamics.csv"
)

with open(filename, "w", newline="") as output:

    writer = csv.DictWriter(
        output,
        fieldnames=list(rows[0].keys()),
    )

    writer.writeheader()
    writer.writerows(rows)


# -------------------------------------------------
# Summary
# -------------------------------------------------

print("\n--- Entanglement dynamics completed ---")

print(
    f"Total computation time: "
    f"{perf_counter() - start_total:.3f} s"
)

print(f"Observation times: {len(rows)}")

print(
    f"Maximum compression uncertainty: "
    f"{max(row['EN_EL_uncertainty'] for row in rows):.6e}"
)

for measure in ["GME_S", "GME_EN", "EN_IL", "EN_EL"]:

    maximum = max(
        rows,
        key=lambda row: row[measure],
    )

    print(f"\nMaximum {measure}:")

    print(f"  Value: {maximum[measure]:.10f}")
    print(f"  kappa*T: {maximum['kappa_T']:.10f}")
    print(f"  Time (ps): {maximum['time_ps']:.6f}")


print("\nElectron bipartition entanglement:")

print(
    f"  Entropy change: "
    f"{rows[-1]['S_E'] - rows[0]['S_E']:+.10e}"
)

print(
    f"  Log. negativity change: "
    f"{rows[-1]['EN_E'] - rows[0]['EN_E']:+.10e}"
)

print(f"\nResults saved to {filename}")
