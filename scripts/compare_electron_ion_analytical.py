
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

root = Path(__file__).resolve().parents[1]
results = root / "results"

# Load numerical amplitudes from C++
data = np.genfromtxt(
    results / "electron_ion_amplitudes.csv",
    delimiter=",",
    names=True,
)

epsilon = data["energy"]

alpha_cpp = (
    data["alpha_real"] + 1j * data["alpha_imag"]
)

beta_cpp = (
    data["beta_real"] + 1j * data["beta_imag"]
)

# Same parameters as electron_ion_demo.cpp
E0 = 0.1
z_ag = 1.0
z_ba = 4.0
sigma = 20.0

t_start = -100.0
t_end = 100.0

VI0 = z_ag * E0 / 2.0
Omega0 = z_ba * E0

# Fine time grid for independent quadrature
t = np.linspace(t_start, t_end, 20001)

envelope = np.exp(-0.5 * (t / sigma)**2)

VI = VI0 * envelope

# Analytical ground-state amplitude
g = np.exp(
    -0.5 * np.pi**1.5 * VI0**2 * sigma
    * (erf(t / sigma) - erf(t_start / sigma))
)

# Pulse area from each ionization time to t_end
theta = (
    Omega0 * sigma * np.sqrt(np.pi / 2)
    * (
        erf(t_end / (np.sqrt(2) * sigma))
        - erf(t / (np.sqrt(2) * sigma))
    )
)

# Source terms for the two ionic channels
source_alpha = (
    -1j * VI * g * np.cos(theta / 2)
)

source_beta = (
    -VI * g * np.sin(theta / 2)
)

# Analytical amplitudes
alpha_exact = np.empty(len(epsilon), dtype=complex)
beta_exact = np.empty(len(epsilon), dtype=complex)

for k, energy in enumerate(epsilon):

    phase = np.exp(
        -1j * energy * (t_end - t)
    )

    alpha_exact[k] = np.trapezoid(
        source_alpha * phase, t
    )

    beta_exact[k] = np.trapezoid(
        source_beta * phase, t
    )

# Numerical errors
alpha_error = np.max(
    np.abs(alpha_cpp - alpha_exact)
)

beta_error = np.max(
    np.abs(beta_cpp - beta_exact)
)

print(f"Maximum alpha amplitude error: {alpha_error:.3e}")
print(f"Maximum beta amplitude error:  {beta_error:.3e}")

# Spectra
Sa_cpp = np.abs(alpha_cpp)**2
Sb_cpp = np.abs(beta_cpp)**2

Sa_exact = np.abs(alpha_exact)**2
Sb_exact = np.abs(beta_exact)**2

# Plot comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(
    epsilon, Sa_cpp,
    label="C++ alpha"
)

axes[0].plot(
    epsilon, Sa_exact,
    "--", label="Analytical alpha"
)

axes[0].plot(
    epsilon, Sb_cpp,
    label="C++ beta"
)

axes[0].plot(
    epsilon, Sb_exact,
    "--", label="Analytical beta"
)

axes[0].set_xlabel("Electron energy detuning (a.u.)")
axes[0].set_ylabel(r"$dP/d\epsilon$")
axes[0].legend()
axes[0].grid(alpha=0.3)

# # Relative phase
# phase_cpp = np.angle(
#     alpha_cpp * np.conj(beta_cpp)
# )

# phase_exact = np.angle(
#     alpha_exact * np.conj(beta_exact)
# )

# axes[1].plot(
#     epsilon, phase_cpp,
#     label="C++"
# )

# axes[1].plot(
#     epsilon, phase_exact,
#     "--", label="Analytical"
# )

# axes[1].set_xlabel("Electron energy detuning (a.u.)")
# axes[1].set_ylabel(r"$\arg(\alpha\beta^*)$")
# axes[1].legend()
# axes[1].grid(alpha=0.3)

# Relative phase, restricted to appreciable spectral weight
threshold = 1e-4 * max(
    np.max(np.abs(alpha_cpp)**2),
    np.max(np.abs(beta_cpp)**2)
)

mask = (
    (np.abs(alpha_cpp)**2 > threshold)
    & (np.abs(beta_cpp)**2 > threshold)
)

phase_cpp = np.angle(alpha_cpp * np.conj(beta_cpp))
phase_exact = np.angle(alpha_exact * np.conj(beta_exact))

axes[1].plot(
    epsilon,
    np.where(mask, phase_cpp, np.nan),
    label="C++"
)

axes[1].plot(
    epsilon,
    np.where(mask, phase_exact, np.nan),
    "--",
    label="Analytical"
)

fig.tight_layout()

fig.savefig(
    results / "electron_ion_analytical_comparison.png",
    dpi=300
)

plt.close(fig)
