from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import argparse

from wavefunction import load_wavefunction
from entanglement import (
    construct_ionized_state,
    bipartition_entanglement,
)
from classical_correlations import (
    classical_correlations,
    photon_number_probabilities,
    mutual_information,
)

root = Path(__file__).resolve().parents[1]
results = root / "results" / "two_pulse"

parser = argparse.ArgumentParser()

parser.add_argument(
    "f",
    type=float,
    nargs="?",
    default=1.0,
    help="Relative control-pulse field amplitude",
)

args = parser.parse_args()
f = args.f

rotation_dir = results / "rotation_only" / f"f_{f:.6f}"
physical_dir = results / "with_ionization" / f"f_{f:.6f}"

rotation = load_wavefunction(
    rotation_dir / "helium_wavefunction_pulse_end"
)

physical = load_wavefunction(
    physical_dir / "helium_wavefunction_pulse_end"
)

channels = ["alpha", "beta", "gamma", "delta"]

# Verify identical continuum grids
for name in ["eps", "eps_l", "we", "wp"]:
    np.testing.assert_array_equal(
        rotation[name], physical[name]
    )

# Verify identical states before the control pulse
start_rotation = load_wavefunction(
    rotation_dir / "helium_wavefunction_control_start"
)

start_physical = load_wavefunction(
    physical_dir / "helium_wavefunction_control_start"
)

for name in ["g"] + channels:
    np.testing.assert_allclose(
        start_rotation[name],
        start_physical[name],
        atol=1e-14,
        rtol=0.0,
    )

print("Initial state and grid consistency: PASSED")

# Separate additional photoelectron amplitudes
new = {
    name: physical[name] - rotation[name]
    for name in channels
}


def population(state):
    return sum(
        np.linalg.norm(state[name])**2
        for name in channels
    )


P_rotation = population(rotation)
P_physical = population(physical)
P_new = population(new)

P_interference = 2.0 * sum(
    np.vdot(rotation[name], new[name]).real
    for name in channels
)

delta_Pg = (
    abs(rotation["g"])**2
    - abs(physical["g"])**2
)

np.testing.assert_allclose(
    P_physical,
    P_rotation + P_new + P_interference,
    atol=1e-12,
    rtol=0.0,
)

print("\nPopulation analysis:")
print(f"Original population:   {P_rotation:.10e}")
print(f"Physical population:   {P_physical:.10e}")
print(f"Additional depletion:  {delta_Pg:.10e}")
print(f"New population:        {P_new:.10e}")
print(f"Signed interference:   {P_interference:+.10e}")
print(f"Relative new population: {100*P_new/P_rotation:.5f}%")

# Quantum and classical correlations
print("\nCorrelation analysis:")

for name, state in [
    ("Rotation only", rotation),
    ("Physical pulse", physical),
]:

    A = construct_ionized_state(state)

    S = bipartition_entanglement(A)["entropy"]
    C = classical_correlations(A)["mutual_information"]

    print(f"\n{name}")

    for i, subsystem in enumerate(["Ion", "Electron", "Photon"]):
        print(
            f"{subsystem:>10}: "
            f"S = {S[i]:.8f}, "
            f"C = {C[i]:.8f}"
        )

    print(f"C_e / S_e = {C[1]/S[1]:.8f}")

# Photoelectron spectra in eV
AUenergy_eV = 27.211386245988

energy = rotation["eps"] * AUenergy_eV
weights = rotation["we"] * AUenergy_eV


def spectra(state):

    Sa = (
        np.abs(state["alpha"])**2
        + np.sum(np.abs(state["gamma"])**2, axis=1)
    )

    Sb = (
        np.abs(state["beta"])**2
        + np.sum(np.abs(state["delta"])**2, axis=1)
    )

    return np.array([Sa, Sb]) / weights


S_rotation = spectra(rotation)
S_physical = spectra(physical)
S_new = spectra(new)

S_interference = S_physical - S_rotation - S_new

# Integrated absolute interference
D_int = np.sum(
    np.abs(S_interference) * weights
) / P_rotation

print(f"\nRelative absolute interference: {100*D_int:.6f}%")


# Incoherent addition of the new wavepacket

new_state = {**rotation, **new}

A_rotation = construct_ionized_state(rotation)
A_new = construct_ionized_state(new_state)

# Recover the unnormalized probabilities
p_rotation = (
    P_rotation
    * photon_number_probabilities(A_rotation)
)

p_new = (
    P_new
    * photon_number_probabilities(A_new)
)

# Add probabilities instead of amplitudes
p_incoherent = p_rotation + p_new

# Condition on ionization
p_incoherent /= np.sum(p_incoherent)

C_incoherent = np.array([
    mutual_information(p_incoherent, axis)
    for axis in range(3)
])

print("\nIncoherent addition:")

for name, value in zip(
    ["Ion", "Electron", "Photon"],
    C_incoherent,
):
    print(f"{name:>10}: C = {value:.8f}")




# Plot all four spectral contributions
fig, axs = plt.subplots(
    2, 2, figsize=(11, 7), sharex=True
)

for ax, spectrum, title in [
    (axs[0, 0], S_rotation, "Rotation only"),
    (axs[0, 1], S_physical, "Including ionization"),
    (axs[1, 0], S_new, "Additional wavepacket"),
    (axs[1, 1], S_interference, "Interference"),
]:

    ax.plot(energy, spectrum[0], "b-", label="a")
    ax.plot(energy, spectrum[1], "r--", label="b")

    ax.plot(
        energy, spectrum.sum(axis=0),
        color="gray", linestyle=":", label="Total"
    )

    ax.set_title(title)
    ax.set_xlim(-0.4, 0.4)
    ax.legend()
    ax.grid(alpha=0.2)

ymax = max(S_rotation.sum(axis=0).max(),
           S_physical.sum(axis=0).max())

for ax in axs[0]:
    ax.set_ylim(0, 1.05 * ymax)

for ax in axs[:, 0]:
    ax.set_ylabel("Spectrum (1/eV)")

for ax in axs[1]:
    ax.set_xlabel("Relative electron energy (eV)")

axs[1, 1].axhline(0, color="black", linewidth=0.7)

fig.tight_layout()

fig.savefig(
    physical_dir / "control_ionization_comparison.png",
    dpi=300,
)

plt.close(fig)

print("\nComparison figure saved")