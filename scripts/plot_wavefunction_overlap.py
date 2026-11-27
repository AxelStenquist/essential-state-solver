
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import load_wavefunction

root = Path(__file__).resolve().parents[1]
results = root / "results"

Omega0 = 7.034192392422e-3

state = load_wavefunction(
    results / "helium_wavefunction_pulse_end"
)

eps = state["eps"]
we = state["we"]

alpha = state["alpha"]
beta = state["beta"]

# Convert weighted amplitudes to spectral densities
Salpha = np.abs(alpha)**2 / we
Sbeta = np.abs(beta)**2 / we

# Complex overlap density
overlap_density = np.conj(alpha) * beta / we

# Relative spectral phase
phase = np.angle(overlap_density)

# Mask the phase where the overlap density is negligible
mask = (
    np.abs(overlap_density)
    > 1e-4 * np.max(np.abs(overlap_density))
)

phase[~mask] = np.nan

# Cumulative overlap
# The discrete amplitudes already contain the weights
cumulative = np.cumsum(
    np.conj(alpha) * beta
)

x = eps / Omega0

fig, axs = plt.subplots(2, 2, figsize=(12, 8))


# Panel 1: Photoelectron spectra
axs[0, 0].plot(
    x, Salpha, label=r"$|\alpha|^2$"
)

axs[0, 0].plot(
    x, Sbeta, label=r"$|\beta|^2$"
)

axs[0, 0].set_title("Photoelectron spectra")
axs[0, 0].set_ylabel(r"$dP/d\epsilon$")


# Panel 2: Relative spectral phase
axs[0, 1].plot(x, phase)

axs[0, 1].set_title("Relative spectral phase")

axs[0, 1].set_ylabel(
    r"$\arg(\alpha^*\beta)$"
)

axs[0, 1].set_yticks(
    [-np.pi, -np.pi/2, 0, np.pi/2, np.pi],
    [r"$-\pi$", r"$-\pi/2$", "0",
     r"$\pi/2$", r"$\pi$"],
)


# Panel 3: Complex overlap density
axs[1, 0].plot(
    x,
    overlap_density.real,
    label="Real part",
)

axs[1, 0].plot(
    x,
    overlap_density.imag,
    label="Imaginary part",
)

axs[1, 0].set_title("Overlap density")
axs[1, 0].set_ylabel(r"$\alpha^*(\epsilon)\beta(\epsilon)$")


# Panel 4: Cumulative overlap
axs[1, 1].plot(
    x,
    cumulative.real,
    label="Real part",
)

axs[1, 1].plot(
    x,
    cumulative.imag,
    label="Imaginary part",
)

axs[1, 1].set_title("Cumulative overlap")

axs[1, 1].set_ylabel(
    r"$\int^{\epsilon}\alpha^*(\epsilon')"
    r"\beta(\epsilon')\,d\epsilon'$"
)

for ax in axs.flat:

    ax.set_xlabel(r"$\epsilon/\Omega_0$")
    ax.set_xlim(-1, 1)
    ax.grid(alpha=0.3)

    ax.axhline(
        0, color="black", linewidth=0.7
    )

axs[0, 0].legend()
axs[1, 0].legend()
axs[1, 1].legend()

fig.tight_layout()

fig.savefig(
    results / "helium_wavefunction_overlap.png",
    dpi=300,
)

plt.close(fig)


# Numerical diagnostics
negative = eps < 0
positive = eps > 0
central = eps == 0

print("Overlap contributions:")

print(
    "  Negative energies:",
    np.vdot(alpha[negative], beta[negative]),
)

print(
    "  Positive energies:",
    np.vdot(alpha[positive], beta[positive]),
)

print(
    "  Zero energy:",
    np.vdot(alpha[central], beta[central]),
)

print("  Total:", np.vdot(alpha, beta))
