
from pathlib import Path
from time import perf_counter

import numpy as np

from wavefunction import load_wavefunction
from field_free import propagate_field_free
import argparse

from entanglement import (
    construct_ionized_state,
    reduced_density_matrix,
    bipartition_entanglement,
    logarithmic_negativity,
    local_eigenbasis,
    compressed_negativity_bounds,
)

root = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(
    description="Compare entanglement convergence"
)

parser.add_argument(
    "reference",
    help="Reference simulation directory",
)

parser.add_argument(
    "refined",
    help="Refined simulation directory",
)

parser.add_argument(
    "--rank",
    type=int,
    default=32,
    help="Number of retained local modes (default: 32)",
)

args = parser.parse_args()

convergence = root / "results" / "convergence"

kappa = 7.313498162835e-7

rank = args.rank

if rank <= 0:
    raise ValueError("Rank must be positive")


def calculate_entanglements(A):

    # Pure bipartitions
    bipartition = bipartition_entanglement(A)

    S = bipartition["entropy"]
    EN = bipartition["log_negativity"]

    # Ion-electron
    rho_ie = reduced_density_matrix(A, (0, 1))

    EN_ie = logarithmic_negativity(
        rho_ie,
        (A.shape[0], A.shape[1]),
    )

    # Ion-photon
    rho_il = reduced_density_matrix(A, (0, 2))

    EN_il = logarithmic_negativity(
        rho_il,
        (A.shape[0], A.shape[2]),
    )

    # Electron-photon
    _, Ue = local_eigenbasis(A, 1)
    _, Ul = local_eigenbasis(A, 2)

    bounds = compressed_negativity_bounds(
        A,
        Ue[:, :rank],
        Ul[:, :rank],
    )

    return {
        "S_I": S[0],
        "S_E": S[1],
        "S_L": S[2],

        "EN_I": EN[0],
        "EN_E": EN[1],
        "EN_L": EN[2],

        "EN_IE": EN_ie,
        "EN_IL": EN_il,
        "EN_EL": bounds["lower"],

        "GME_S": bipartition["GME_entropy"],
        "GME_EN": bipartition["GME_log_negativity"],

        "EL_lower": bounds["lower"],
        "EL_upper": bounds["upper"],

        "EL_uncertainty": (
            bounds["upper"] - bounds["lower"]
        ),
    }


# -------------------------------------------------
# Load the two simulations
# -------------------------------------------------

coarse = load_wavefunction(
    convergence
    / args.reference
    / "helium_wavefunction_pulse_end"
)

fine = load_wavefunction(
    convergence
    / args.refined
    / "helium_wavefunction_pulse_end"
)

print("Reference:", args.reference)
print("Refined:  ", args.refined)

print("Reference grid:", coarse["gamma"].shape)
print("Refined grid:  ", fine["gamma"].shape)

times = [
    0.0,
    0.5,
    np.log(2.0),
    5.0,
]

start_total = perf_counter()

for u in times:

    print(f"\n--- kappa*T = {u:.6f} ---")

    T = u / kappa

    values = []

    for initial in [coarse, fine]:

        state = propagate_field_free(
            initial, T, kappa
        )

        A = construct_ionized_state(state)

        values.append(
            calculate_entanglements(A)
        )

    coarse_values, fine_values = values

    print(
        f"{'Measure':<20}"
        f"{'Reference':>16}"
        f"{'Refined':>16}"
        f"{'Difference':>16}"
    )

    print("-" * 68)

    for name in coarse_values:

        if name in ("EL_lower", "EL_upper"):
            continue

        a = coarse_values[name]
        b = fine_values[name]

        print(
            f"{name:<20}"
            f"{a:16.10f}"
            f"{b:16.10f}"
            f"{b - a:+16.6e}"
        )

    # Maximum possible difference consistent
    # with the two compression intervals
    max_difference = max(
        abs(
            fine_values["EL_upper"]
            - coarse_values["EL_lower"]
        ),
        abs(
            coarse_values["EL_upper"]
            - fine_values["EL_lower"]
        ),
    )

    print(
        "\nMaximum EL difference allowed "
        "by compression bounds:"
    )

    print(f"  {max_difference:.6e}")


print(
    f"\nTotal computation time: "
    f"{perf_counter() - start_total:.3f} s"
)
