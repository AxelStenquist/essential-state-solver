
from pathlib import Path

import numpy as np

from wavefunction import (
    load_wavefunction,
    calculate_populations,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

for stage in ["pulse_end", "final"]:

    state = load_wavefunction(
        results / f"helium_wavefunction_{stage}"
    )

    populations = calculate_populations(state)

    print(f"\n--- {stage} ---")

    for channel, population in populations.items():

        print(f"{channel}: {population:.12e}")

    alpha = state["alpha"]
    beta = state["beta"]

    # Complex overlap
    overlap = np.vdot(alpha, beta)

    # Overlap between individually normalized wavepackets
    normalized_overlap = overlap / np.sqrt(
        populations["alpha"]
        * populations["beta"]
    )

    print("\nElectron wavepacket overlap:")

    print(f"  Real part: {overlap.real:.12e}")
    print(f"  Imaginary part: {overlap.imag:.12e}")

    print(
        f"  Normalized magnitude: "
        f"{abs(normalized_overlap):.12e}"
    )

    print(
        f"  Squared normalized magnitude: "
        f"{abs(normalized_overlap)**2:.12e}"
    )
