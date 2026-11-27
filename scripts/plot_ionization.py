
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[1]
results_dir = project_root / "results"

# Load population dynamics
pop = np.genfromtxt(
    results_dir / "ionization_populations.csv",
    delimiter=",",
    names=True,
)

# Load photoelectron spectrum
spec = np.genfromtxt(
    results_dir / "photoelectron_spectrum.csv",
    delimiter=",",
    names=True,
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# Population dynamics
axes[0].plot(pop["time"], pop["Pg"], label=r"$P_g$")
axes[0].plot(pop["time"], pop["Pion"], label=r"$P_{\mathrm{ion}}$")

axes[0].set_xlabel("Time (a.u.)")
axes[0].set_ylabel("Population")
axes[0].set_ylim(-0.05, 1.05)
axes[0].legend()
axes[0].grid(alpha=0.3)

# Photoelectron spectrum
axes[1].plot(
    spec["energy"],
    spec["spectrum"],
    linewidth=2,
)

axes[1].set_xlabel("Electron energy detuning (a.u.)")
axes[1].set_ylabel(r"$dP/d\epsilon$")
axes[1].grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    results_dir / "ionization_results.png",
    dpi=300,
)

plt.close(fig)

# Numerical checks
max_norm_error = np.max(
    np.abs(pop["Ptotal"] - 1.0)
)

spectrum_integral = np.trapezoid(
    spec["spectrum"],
    spec["energy"]
)

print(f"Maximum norm error: {max_norm_error:.3e}")
print(f"Integrated spectrum: {spectrum_integral:.8f}")
print(f"Final ionized population: {pop['Pion'][-1]:.8f}")
