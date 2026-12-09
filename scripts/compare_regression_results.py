import argparse
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser()

parser.add_argument("before", type=Path)
parser.add_argument("after", type=Path)

parser.add_argument("--atol", type=float, default=1e-12)
parser.add_argument("--rtol", type=float, default=1e-10)

args = parser.parse_args()


def find_results(directory):

    files = {}

    for path in directory.rglob("*.csv"):

        name = path.name

        # Select numerical physical observables
        if any(key in name for key in (
            "population",
            "wavefunction",
            "spectrum",
            "spectra",
            "fluorescence"
        )):
            files[path.relative_to(directory)] = path

    return files


before = find_results(args.before)
after = find_results(args.after)

if not before:
    raise RuntimeError("No reference results found")

if before.keys() != after.keys():
    raise RuntimeError(
        f"Different sets of result files:\n"
        f"Missing: {before.keys() - after.keys()}\n"
        f"Additional: {after.keys() - before.keys()}"
    )


print(f"Absolute tolerance: {args.atol:.1e}")
print(f"Relative tolerance: {args.rtol:.1e}")
print()


for relative_path in sorted(before):

    old = np.loadtxt(
        before[relative_path],
        delimiter=",",
        skiprows=1,
        ndmin=2
    )

    new = np.loadtxt(
        after[relative_path],
        delimiter=",",
        skiprows=1,
        ndmin=2
    )

    if old.shape != new.shape:
        raise RuntimeError(
            f"Shape mismatch: {relative_path}"
        )

    if not (
        np.all(np.isfinite(old))
        and np.all(np.isfinite(new))
    ):
        raise RuntimeError(
            f"Non-finite data: {relative_path}"
        )

    difference = np.abs(new - old)

    max_absolute_error = np.max(difference)

    np.testing.assert_allclose(
        new,
        old,
        atol=args.atol,
        rtol=args.rtol,
        equal_nan=False,
        err_msg=str(relative_path)
    )

    print(
        f"{relative_path.name}: PASSED "
        f"(max abs error: {max_absolute_error:.3e})"
    )


print()
print(f"All {len(before)} result files agree")

# Compare binary wavefunction snapshots

before_bins = {
    p.relative_to(args.before): p
    for p in args.before.rglob("snapshot_*.bin")
}

after_bins = {
    p.relative_to(args.after): p
    for p in args.after.rglob("snapshot_*.bin")
}

if before_bins.keys() != after_bins.keys():
    raise RuntimeError(
        "Different sets of binary snapshots"
    )


# Verify that snapshots correspond to the same times

before_manifests = {
    p.relative_to(args.before): p
    for p in args.before.rglob("manifest.csv")
}

after_manifests = {
    p.relative_to(args.after): p
    for p in args.after.rglob("manifest.csv")
}

if before_manifests.keys() != after_manifests.keys():
    raise RuntimeError("Different snapshot manifests")

for relative_path in before_manifests:

    if (
        before_manifests[relative_path].read_bytes()
        != after_manifests[relative_path].read_bytes()
    ):
        raise RuntimeError(
            f"Different snapshot times: {relative_path}"
        )


max_snapshot_error = 0.0
max_wavefunction_error = 0.0

for relative_path in sorted(before_bins):

    old = np.fromfile(
        before_bins[relative_path],
        dtype="<c16"
    )

    new = np.fromfile(
        after_bins[relative_path],
        dtype="<c16"
    )

    if old.shape != new.shape or old.size == 0:
        raise RuntimeError(
            f"Invalid snapshot shape: {relative_path}"
        )

    if not (
        np.all(np.isfinite(old))
        and np.all(np.isfinite(new))
    ):
        raise RuntimeError(
            f"Non-finite snapshot: {relative_path}"
        )

    np.testing.assert_allclose(
        new,
        old,
        atol=args.atol,
        rtol=args.rtol,
        equal_nan=False,
        err_msg=str(relative_path)
    )

    max_snapshot_error = max(
        max_snapshot_error,
        np.max(np.abs(new - old))
    )

    max_wavefunction_error = max(
        max_wavefunction_error,
        np.linalg.norm(new - old)
    )


if before_bins:

    print()
    print(f"All {len(before_bins)} binary snapshots agree")

    print(
        "Maximum amplitude error: "
        f"{max_snapshot_error:.3e}"
    )

    print(
        "Maximum wavefunction error: "
        f"{max_wavefunction_error:.3e}"
    )