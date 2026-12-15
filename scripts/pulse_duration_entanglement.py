
from pathlib import Path
from time import perf_counter
import csv

import numpy as np

from wavefunction import (
    load_wavefunction,
    calculate_populations,
)

from entanglement import (
    construct_ionized_state,
    bipartition_entanglement,
    reduced_density_matrix,
    logarithmic_negativity,
    local_eigenbasis,
    compressed_negativity_bounds,
)

root = Path(__file__).resolve().parents[1]

results = (
    root / "results" / "article" / "duration_scan"
)

durations = np.arange(4, 45, 2)

compression_tolerance = 1e-4

filename = results / "duration_entanglement.csv"

if filename.exists():

    with open(filename) as f:
        rows = list(csv.DictReader(f))

else:

    rows = []

completed = {
    float(row["duration_fs"])
    for row in rows
}

print(f"Previously calculated durations: {len(completed)}")

start = perf_counter()

print(
    f"{'Duration':>10}"
    f"{'S_I':>12}"
    f"{'S_E':>12}"
    f"{'S_L':>12}"
    f"{'EN_IE':>12}"
    f"{'EN_EL':>12}"
    f"{'Rank':>8}"
)

for tau in durations:

    if tau in completed:
        print(f"Skipping {tau:g} fs (already calculated)")
        continue

    directory = results / f"{tau:g}fs"

    state = load_wavefunction(
        directory / "helium_wavefunction_pulse_end"
    )

    pop = calculate_populations(state)

    A = construct_ionized_state(state)

    Ni, Ne, Nl = A.shape

    # ---------------------------------------------
    # Pure-state bipartitions
    # ---------------------------------------------

    measures = bipartition_entanglement(A)

    S = measures["entropy"]
    EN = measures["log_negativity"]

    # ---------------------------------------------
    # Ion-electron negativity
    # ---------------------------------------------

    rho_ie = reduced_density_matrix(A, (0, 1))

    EN_IE = logarithmic_negativity(
        rho_ie, (Ni, Ne)
    )

    del rho_ie

    # ---------------------------------------------
    # Ion-photon negativity
    # ---------------------------------------------

    rho_il = reduced_density_matrix(A, (0, 2))

    EN_IL = logarithmic_negativity(
        rho_il, (Ni, Nl)
    )

    del rho_il

    # ---------------------------------------------
    # Electron-photon negativity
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

        if uncertainty <= compression_tolerance:
            break

    if uncertainty > compression_tolerance:

        print(
            f"WARNING: Compression tolerance "
            f"not reached for tau = {tau} fs"
        )

    # ---------------------------------------------
    # Store results
    # ---------------------------------------------

    row = {
        "duration_fs": tau,
        "area_pi": 6.131251823305 * tau / 44.0,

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

        "EN_IE": EN_IE,
        "EN_IL": EN_IL,
        "EN_EL": bounds["lower"],
        "EN_EL_upper": bounds["upper"],
        "EN_EL_uncertainty": uncertainty,

        "rank": rank,
    }

    rows.append(row)

    print(
        f"{tau:10.2f}"
        f"{S[0]:12.6f}"
        f"{S[1]:12.6f}"
        f"{S[2]:12.6f}"
        f"{EN_IE:12.6f}"
        f"{bounds['lower']:12.6f}"
        f"{rank:8d}"
    )


# -------------------------------------------------
# Save scan
# -------------------------------------------------

rows.sort(
    key=lambda row: float(row["duration_fs"])
)

filename = results / "duration_entanglement.csv"

with open(filename, "w", newline="") as output:

    writer = csv.DictWriter(
        output,
        fieldnames=list(rows[0].keys()),
    )

    writer.writeheader()
    writer.writerows(rows)

print(f"\nResults saved to {filename}")

print(
    f"Maximum compression uncertainty: "
    f"{max(float(row['EN_EL_uncertainty']) for row in rows):.6e}"
)

print(
    f"Computation time: "
    f"{perf_counter() - start:.3f} s"
)
