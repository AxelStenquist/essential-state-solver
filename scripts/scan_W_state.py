
from pathlib import Path

import numpy as np

from wavefunction import load_wavefunction

root = Path(__file__).resolve().parents[1]
results = root / "results" / "W_state"

def entropy_from_determinant(d):
    """
    Entropy of a normalized two-dimensional
    density matrix with determinant d.
    """

    d = np.clip(d, 0.0, 0.25)

    discriminant = np.sqrt(1.0 - 4.0 * d)

    probabilities = np.array([
        (1.0 + discriminant) / 2.0,
        (1.0 - discriminant) / 2.0,
    ])

    positive = probabilities[probabilities > 0]

    return -np.sum(
        positive * np.log2(positive)
    )


def predicted_GME(p, q, overlap):
    """
    Maximum GME entropy in the effective
    three-branch model.
    """

    eta2 = abs(overlap)**2

    det_e = p * q * (1.0 - eta2)

    det_i = (
        q / 2.0 * (1.0 - q / 2.0)
        - p * q / 2.0 * eta2
    )

    S_e = entropy_from_determinant(det_e)
    S_i = entropy_from_determinant(det_i)

    # At half decay, S_photon = S_ion
    return min(S_e, S_i), S_e, S_i


durations = [12.7, 13.0, 13.1, 13.22, 13.4]

rows = []

print(
    f"{'Duration (fs)':>15}"
    f"{'Area/pi':>12}"
    f"{'P_beta':>12}"
    f"{'Overlap':>12}"
    f"{'S_e':>12}"
    f"{'S_i':>12}"
    f"{'GME':>12}"
)

for tau in durations:

    directory = results / f"{tau:g}fs"

    state = load_wavefunction(
        directory / "helium_wavefunction_pulse_end"
    )

    alpha = state["alpha"]
    beta = state["beta"]

    Pa = np.linalg.norm(alpha)**2
    Pb = np.linalg.norm(beta)**2

    p = Pa / (Pa + Pb)
    q = Pb / (Pa + Pb)

    overlap = (
        np.vdot(alpha, beta)
        / np.sqrt(Pa * Pb)
    )

    GME, S_e, S_i = predicted_GME(
        p, q, overlap
    )

    area = 1.811506220522 * tau / 13.0

    rows.append([
        tau, area, q, abs(overlap),
        S_e, S_i, GME
    ])

    print(
        f"{tau:15.3f}"
        f"{area:12.6f}"
        f"{q:12.6f}"
        f"{abs(overlap):12.6f}"
        f"{S_e:12.6f}"
        f"{S_i:12.6f}"
        f"{GME:12.6f}"
    )

data = np.asarray(rows)

best = data[np.argmax(data[:, -1])]

print("\nBest sampled pulse duration:")
print(f"Duration:      {best[0]:.6f} fs")
print(f"Pulse area/pi: {best[1]:.6f}")
print(f"Predicted GME: {best[-1]:.10f}")

np.savetxt(
    results / "pulse_duration_scan.csv",
    data,
    delimiter=",",
    header=(
        "duration_fs,area_pi,P_beta,"
        "overlap,S_e,S_i,GME"
    ),
    comments="",
)
