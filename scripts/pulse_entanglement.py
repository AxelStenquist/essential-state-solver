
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
    bipartition_entanglement,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

AUtime_fs = 0.024188843265857

minimum_ionization = 1e-8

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
    f"{'P_ionized':>15}"
    f"{'S_I':>12}"
    f"{'S_E':>12}"
    f"{'S_L':>12}"
    f"{'GME':>12}"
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

        S = np.full(3, np.nan)
        EN = np.full(3, np.nan)

        GME_S = np.nan
        GME_EN = np.nan

    else:

        A = construct_ionized_state(state)

        measures = bipartition_entanglement(A)

        S = measures["entropy"]
        EN = measures["log_negativity"]

        GME_S = measures["GME_entropy"]
        GME_EN = measures["GME_log_negativity"]

    rows.append([
        t,
        pop["g"],
        pop["alpha"],
        pop["beta"],
        pop["gamma"],
        pop["delta"],
        P_ionized,
        pop["total"],
        S[0],
        S[1],
        S[2],
        EN[0],
        EN[1],
        EN[2],
        GME_S,
        GME_EN,
    ])

    print(
        f"{t:12.4f}"
        f"{P_ionized:15.6e}"
        f"{S[0]:12.6f}"
        f"{S[1]:12.6f}"
        f"{S[2]:12.6f}"
        f"{GME_S:12.6f}"
    )

data = np.asarray(rows)


# -------------------------------------------------
# Save entanglement dynamics
# -------------------------------------------------

np.savetxt(
    results / "helium_pulse_entanglement.csv",
    data,
    delimiter=",",
    header=(
        "time_fs,Pg,Pa,Pb,Pgamma,Pdelta,"
        "Pionized,Ptotal,"
        "S_I,S_E,S_L,"
        "EN_I,EN_E,EN_L,"
        "GME_S,GME_EN"
    ),
    comments="",
)


# -------------------------------------------------
# Validate pulse-end entanglement
# -------------------------------------------------

A_final = construct_ionized_state(reference)

final_measures = bipartition_entanglement(
    A_final
)

np.testing.assert_allclose(
    data[-1, 8:11],
    final_measures["entropy"],
    atol=1e-12,
    rtol=0.0,
)

np.testing.assert_allclose(
    data[-1, 11:14],
    final_measures["log_negativity"],
    atol=1e-12,
    rtol=0.0,
)

print("\nPulse-end entanglement test PASSED")


# -------------------------------------------------
# Maximum entanglement during the pulse
# -------------------------------------------------

quantities = {
    "S_I": 8,
    "S_E": 9,
    "S_L": 10,
    "EN_I": 11,
    "EN_E": 12,
    "EN_L": 13,
    "GME_S": 14,
    "GME_EN": 15,
}

print("\nMaximum sampled entanglement:")

for name, column in quantities.items():

    idx = np.nanargmax(data[:, column])

    print(
        f"{name:>10}: "
        f"{data[idx, column]:.10f} "
        f"at t = {data[idx, 0]:.4f} fs"
    )

print("\nPulse-end entanglement:")

for name, column in quantities.items():

    print(
        f"{name:>10}: "
        f"{data[-1, column]:.10f}"
    )

print(
    f"\nComputation time: "
    f"{perf_counter() - start:.3f} s"
)
