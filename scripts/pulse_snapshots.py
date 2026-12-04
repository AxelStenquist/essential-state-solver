
from pathlib import Path
import csv

import numpy as np


def load_manifest(directory):
    """
    Read the observation times and filenames
    of the binary wavefunction snapshots.
    """

    directory = Path(directory)

    with open(directory / "manifest.csv") as f:

        reader = csv.DictReader(f)

        entries = [
            {
                "step": int(row["step"]),
                "time_au": float(row["time_au"]),
                "filename": directory / row["filename"],
            }
            for row in reader
        ]

    if not entries:
        raise ValueError("Empty snapshot manifest")

    return entries


def load_pulse_snapshot(filename, reference):
    """
    Read a binary wavefunction snapshot.

    The reference wavefunction provides the energy
    grids and quadrature weights.

    Binary channel ordering:
        g, alpha, beta, gamma, delta
    """

    filename = Path(filename)

    Ne = len(reference["eps"])
    Np = len(reference["eps_l"])

    expected_size = 1 + 2 * Ne + 2 * Ne * Np

    expected_bytes = 16 * expected_size

    if filename.stat().st_size != expected_bytes:

        raise ValueError(
            f"Incorrect binary file size: {filename}"
        )

    data = np.fromfile(
        filename,
        dtype="<c16",
    )

    state = reference.copy()

    offset = 0

    # Neutral ground state
    state["g"] = data[offset]
    offset += 1

    # Alpha amplitudes
    state["alpha"] = data[
        offset:offset + Ne
    ]
    offset += Ne

    # Beta amplitudes
    state["beta"] = data[
        offset:offset + Ne
    ]
    offset += Ne

    # Gamma amplitudes
    state["gamma"] = data[
        offset:offset + Ne * Np
    ].reshape(Ne, Np)

    offset += Ne * Np

    # Delta amplitudes
    state["delta"] = data[
        offset:offset + Ne * Np
    ].reshape(Ne, Np)

    offset += Ne * Np

    assert offset == expected_size

    return state
