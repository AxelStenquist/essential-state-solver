from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
results = root / "results" / "two_pulse"


def load_result(directory, f=0.1):

    data = np.genfromtxt(
        directory / "control_intensity_scan.csv",
        delimiter=",",
        names=True,
    )

    data = np.atleast_1d(data)

    mask = np.isclose(data["field_ratio"], f)

    if np.count_nonzero(mask) != 1:
        raise ValueError("Expected exactly one field ratio")

    return data[mask][0]


coarse = load_result(results)

fine = load_result(
    results / "convergence" / "Ne401"
    / "results" / "two_pulse"
)

quantities = [
    "additional_depletion",
    "relative_new_population",
    "D_int",
    "S_I",
    "S_E",
    "S_L",
    "C_E_rotation",
    "C_E_incoherent",
    "C_E_coherent",
    "C_I_coherent",
    "C_L_coherent",
]

print(
    f"{'Quantity':>26}"
    f"{'Ne = 201':>16}"
    f"{'Ne = 401':>16}"
    f"{'Difference':>16}"
)

for name in quantities:

    a = coarse[name]
    b = fine[name]

    print(
        f"{name:>26}"
        f"{a:16.9f}"
        f"{b:16.9f}"
        f"{b-a:+16.3e}"
    )

relative_error = abs(
    (fine["D_int"] - coarse["D_int"])
    / fine["D_int"]
)

print(
    "\nRelative change in absolute interference: "
    f"{100 * relative_error:.6f}%"
)