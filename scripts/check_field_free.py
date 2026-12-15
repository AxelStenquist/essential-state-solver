
from pathlib import Path

import numpy as np

from wavefunction import (
    load_wavefunction,
    calculate_populations,
)

from field_free import propagate_field_free

root = Path(__file__).resolve().parents[1]
results = root / "results"

kappa = 7.313498162835e-7

initial = load_wavefunction(
    results / "helium_wavefunction_pulse_end"
)

reference = load_wavefunction(
    results / "helium_wavefunction_final"
)

# Propagate over five lifetimes
T = 5.0 / kappa

final = propagate_field_free(
    initial, T, kappa
)

pop_python = calculate_populations(final)
pop_cpp = calculate_populations(reference)

print("Population comparison:")

print(
    f"{'Channel':>10}"
    f"{'Python':>20}"
    f"{'C++':>20}"
    f"{'Error':>15}"
)

for channel in pop_python:

    error = abs(
        pop_python[channel] - pop_cpp[channel]
    )

    print(
        f"{channel:>10}"
        f"{pop_python[channel]:20.12e}"
        f"{pop_cpp[channel]:20.12e}"
        f"{error:15.6e}"
    )


print("\nComplex amplitude comparison:")

for channel in [
    "alpha", "beta", "gamma", "delta"
]:

    difference = (
        final[channel] - reference[channel]
    )

    absolute_error = np.linalg.norm(difference)

    relative_error = (
        absolute_error
        / np.linalg.norm(reference[channel])
    )

    print(
        f"{channel:>10}: "
        f"absolute = {absolute_error:.6e}, "
        f"relative = {relative_error:.6e}"
    )


# Check zero-duration propagation
unchanged = propagate_field_free(
    initial, 0.0, kappa
)

for channel in [
    "alpha", "beta", "gamma", "delta"
]:

    np.testing.assert_allclose(
        unchanged[channel],
        initial[channel],
        atol=1e-14,
        rtol=0.0,
    )

print("\nZero-duration propagation test PASSED")
