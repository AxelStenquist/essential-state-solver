
from pathlib import Path
from time import perf_counter

import numpy as np

from wavefunction import (
    load_wavefunction,
    calculate_populations,
)

from pulse_snapshots import (
    load_manifest,
    load_pulse_snapshot,
)

from entanglement import (
    construct_ionized_state,
    reduced_density_matrix,
    logarithmic_negativity,
    local_eigenbasis,
    compressed_negativity_bounds,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

AUtime_fs = 0.024188843265857

minimum_ionization = 1e-8
compression_tolerance = 1e-4

reference = load_wavefunction(
    results / "helium_wavefunction_pulse_end"
)

manifest = load_manifest(
    results / "pulse_snapshots"
)

rows = []

start = perf_counter()

print(
    f"{'Time (fs)':>12}"
    f"{'EN_IE':>12}"
    f"{'EN_IL':>12}"
    f"{'EN_EL':>12}"
    f"{'Uncertainty':>15}"
    f"{'Rank':>8}"
)

for entry in manifest:

    state = load_pulse_snapshot(
        entry["filename"],
        reference,
    )

    t = entry["time_au"] * AUtime_fs

    pop = calculate_populations(state)

    P_ionized = (
        pop["alpha"]
        + pop["beta"]
        + pop["gamma"]
        + pop["delta"]
    )

    if P_ionized < minimum_ionization:

        rows.append([t] + [np.nan] * 6)

        continue

    A = construct_ionized_state(state)

    Ni, Ne, Nl = A.shape

    # ---------------------------------------------
    # Ion-electron logarithmic negativity
    # ---------------------------------------------

    rho_ie = reduced_density_matrix(
        A, (0, 1)
    )

    EN_IE = logarithmic_negativity(
        rho_ie,
        (Ni, Ne),
    )

    del rho_ie

    # ---------------------------------------------
    # Ion-photon logarithmic negativity
    # ---------------------------------------------

    rho_il = reduced_density_matrix(
        A, (0, 2)
    )

    EN_IL = logarithmic_negativity(
        rho_il,
        (Ni, Nl),
    )

    del rho_il

    # ---------------------------------------------
    # Electron-photon logarithmic negativity
    # ---------------------------------------------

    _, Ue = local_eigenbasis(A, 1)
    _, Ul = local_eigenbasis(A, 2)

    for rank in [24, 32, 48]:

        bounds = compressed_negativity_bounds(
            A,
            Ue[:, :rank],
            Ul[:, :rank],
        )

        lower = bounds["lower"]
        upper = bounds["upper"]

        uncertainty = upper - lower

        if uncertainty <= compression_tolerance:
            break

    if uncertainty > compression_tolerance:

        print(
            "WARNING: Compression tolerance "
            f"not reached at t = {t:.4f} fs"
        )

    rows.append([
        t,
        EN_IE,
        EN_IL,
        lower,
        upper,
        uncertainty,
        rank,
    ])

    print(
        f"{t:12.4f}"
        f"{EN_IE:12.8f}"
        f"{EN_IL:12.8f}"
        f"{lower:12.8f}"
        f"{uncertainty:15.6e}"
        f"{rank:8d}"
    )


# -------------------------------------------------
# Save results
# -------------------------------------------------

data = np.asarray(rows)

np.savetxt(
    results / "helium_pulse_pairwise.csv",
    data,
    delimiter=",",
    header=(
        "time_fs,EN_IE,EN_IL,"
        "EN_EL,EN_EL_upper,"
        "EN_EL_uncertainty,rank"
    ),
    comments="",
)


# -------------------------------------------------
# Summary
# -------------------------------------------------

print("\nMaximum sampled pairwise entanglement:")

for name, column in [
    ("EN_IE", 1),
    ("EN_IL", 2),
    ("EN_EL", 3),
]:

    idx = np.nanargmax(data[:, column])

    print(
        f"{name:>10}: "
        f"{data[idx, column]:.10f} "
        f"at t = {data[idx, 0]:.4f} fs"
    )

print("\nPulse-end pairwise entanglement:")

print(f"EN_IE: {data[-1, 1]:.10f}")
print(f"EN_IL: {data[-1, 2]:.10f}")
print(f"EN_EL: {data[-1, 3]:.10f}")

print(
    "Maximum compression uncertainty: "
    f"{np.nanmax(data[:, 5]):.6e}"
)

print(
    "Maximum required compression rank: "
    f"{np.nanmax(data[:, 6]):.0f}"
)

print(
    f"\nComputation time: "
    f"{perf_counter() - start:.3f} s"
)
