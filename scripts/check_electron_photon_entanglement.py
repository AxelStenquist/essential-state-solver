
from pathlib import Path
from time import perf_counter

import numpy as np

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    reduced_density_matrix,
    local_eigenbasis,
    project_subsystem,
    negativity,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

ranks = [2, 4, 8, 12, 16, 24, 32]

for stage in ["pulse_end", "final"]:

    state = load_wavefunction(
        results / f"helium_wavefunction_{stage}"
    )

    A = construct_ionized_state(state)

    print(f"\n--- {stage} ---")

    # Calculate local eigenbases only once
    start = perf_counter()

    lambda_e, Ue = local_eigenbasis(A, 1)
    lambda_l, Ul = local_eigenbasis(A, 2)

    print(
        f"Basis calculation time: "
        f"{perf_counter() - start:.3f} s"
    )

    print(
        f"\n{'Rank':>6}"
        f"{'Discarded':>15}"
        f"{'Log. neg.':>15}"
        f"{'Lower bound':>15}"
        f"{'Time (s)':>12}"
    )

    print("-" * 63)

    for r in ranks:

        start = perf_counter()

        # Compress the electron subsystem
        B = project_subsystem(
            A, Ue[:, :r], 1
        )

        # Compress the photon subsystem
        B = project_subsystem(
            B, Ul[:, :r], 2
        )

        # Retained population
        retained = np.sum(np.abs(B)**2)
        discarded = 1.0 - retained

        # Normalize the compressed state
        B /= np.sqrt(retained)

        # Trace out the ion
        rho_el = reduced_density_matrix(
            B, (1, 2)
        )

        # Pairwise negativity
        N = negativity(rho_el, (r, r))

        E_N = np.log2(1.0 + 2.0 * N)

        lower_bound = np.log2(
            1.0 + 2.0 * retained * N
        )

        elapsed = perf_counter() - start

        print(
            f"{r:6d}"
            f"{discarded:15.6e}"
            f"{E_N:15.10f}"
            f"{lower_bound:15.10f}"
            f"{elapsed:12.3f}"
        )
