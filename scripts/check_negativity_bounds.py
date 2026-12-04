
from pathlib import Path
from time import perf_counter

from wavefunction import load_wavefunction

from entanglement import (
    construct_ionized_state,
    local_eigenbasis,
    compressed_negativity_bounds,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

ranks = [2, 4, 8, 12, 16, 24, 32]

for stage in ["pulse_end", "final"]:

    state = load_wavefunction(
        results / f"helium_wavefunction_{stage}"
    )

    A = construct_ionized_state(state)

    _, Ue = local_eigenbasis(A, 1)
    _, Ul = local_eigenbasis(A, 2)

    print(f"\n--- {stage} ---")

    print(
        f"{'Rank':>6}"
        f"{'Discarded':>15}"
        f"{'Lower bound':>15}"
        f"{'Upper bound':>15}"
        f"{'Interval':>15}"
        f"{'Time (s)':>12}"
    )

    print("-" * 78)

    for r in ranks:

        start = perf_counter()

        bounds = compressed_negativity_bounds(
            A,
            Ue[:, :r],
            Ul[:, :r],
        )

        width = (
            bounds["upper"] - bounds["lower"]
        )

        elapsed = perf_counter() - start

        print(
            f"{r:6d}"
            f"{bounds['discarded']:15.6e}"
            f"{bounds['lower']:15.10f}"
            f"{bounds['upper']:15.10f}"
            f"{width:15.6e}"
            f"{elapsed:12.3f}"
        )
