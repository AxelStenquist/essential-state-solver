
from pathlib import Path

import numpy as np

from wavefunction import (
    load_wavefunction,
    calculate_populations,
)

from pulse_snapshots import (
    load_manifest,
    load_pulse_snapshot,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

AUtime_fs = 0.024188843265857

reference = load_wavefunction(
    results / "helium_wavefunction_pulse_end"
)

manifest = load_manifest(
    results / "pulse_snapshots"
)

print(f"Number of snapshots: {len(manifest)}")

print(
    f"First observation time: "
    f"{manifest[0]['time_au'] * AUtime_fs:.8f} fs"
)

print(
    f"Last observation time:  "
    f"{manifest[-1]['time_au'] * AUtime_fs:.8f} fs"
)


# -------------------------------------------------
# Test 1: Initial wavefunction
# -------------------------------------------------

initial = load_pulse_snapshot(
    manifest[0]["filename"],
    reference,
)

np.testing.assert_allclose(
    initial["g"],
    1.0,
    atol=1e-14,
    rtol=0.0,
)

for channel in [
    "alpha", "beta", "gamma", "delta"
]:

    np.testing.assert_allclose(
        initial[channel],
        0.0,
        atol=1e-14,
        rtol=0.0,
    )

print("\nInitial wavefunction test PASSED")


# -------------------------------------------------
# Test 2: Final binary versus CSV wavefunction
# -------------------------------------------------

final = load_pulse_snapshot(
    manifest[-1]["filename"],
    reference,
)

print("\nBinary versus CSV comparison:")

for channel in [
    "g", "alpha", "beta", "gamma", "delta"
]:

    error = np.linalg.norm(
        np.asarray(final[channel])
        - np.asarray(reference[channel])
    )

    print(f"{channel:>10}: {error:.6e}")

    np.testing.assert_allclose(
        final[channel],
        reference[channel],
        atol=1e-14,
        rtol=1e-12,
    )

print("\nFinal wavefunction test PASSED")


# -------------------------------------------------
# Test 3: Observation times
# -------------------------------------------------

times = np.array([
    entry["time_au"] for entry in manifest
])

steps = np.array([
    entry["step"] for entry in manifest
])

assert np.all(np.diff(times) > 0)
assert np.all(np.diff(steps) > 0)

dt = (
    (times[-1] - times[0])
    / (steps[-1] - steps[0])
)

expected_times = (
    times[0] + (steps - steps[0]) * dt
)

np.testing.assert_allclose(
    times,
    expected_times,
    atol=1e-10,
    rtol=0.0,
)

print("\nObservation-time test PASSED")
print(f"Integration time step: {dt:.12f} a.u.")


# -------------------------------------------------
# Test 4: Population dynamics
# -------------------------------------------------

pop_reference = np.genfromtxt(
    results / "helium_populations.csv",
    delimiter=",",
    names=True,
)

# Identify the time column
time_column = (
    "t" if "t" in pop_reference.dtype.names
    else "time"
)

reference_times = pop_reference[time_column]

channels = {
    "g": "Pg",
    "alpha": "Pa",
    "beta": "Pb",
    "gamma": "Pgamma",
    "delta": "Pdelta",
    "total": "Ptotal",
}

max_errors = {
    channel: 0.0 for channel in channels
}

max_population_error = 0.0

for entry in manifest:

    state = load_pulse_snapshot(
        entry["filename"],
        reference,
    )

    pop = calculate_populations(state)

    t = entry["time_au"]

    # Find the corresponding population CSV row
    idx = np.argmin(
        np.abs(reference_times - t)
    )

    np.testing.assert_allclose(
        reference_times[idx],
        t,
        atol=1e-7,
        rtol=0.0,
    )

    for channel, column in channels.items():

        error = abs(
            pop[channel]
            - pop_reference[column][idx]
        )

        max_errors[channel] = max(
            max_errors[channel],
            error,
        )

    max_population_error = max(
        max_population_error,
        abs(pop["total"] - 1.0),
    )


print("\nMaximum population differences:")

for channel, error in max_errors.items():

    print(f"{channel:>10}: {error:.6e}")

    assert error < 1e-9

print("\nPopulation dynamics test PASSED")

print(
    f"\nMaximum sampled normalization error: "
    f"{max_population_error:.6e}"
)

print("\nAll snapshot checks PASSED")
