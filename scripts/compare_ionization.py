
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

# Load population dynamics
herm = np.genfromtxt(
    results / "ionization_populations.csv",
    delimiter=",",
    names=True
)

nonherm = np.genfromtxt(
    results / "nonhermitian_populations.csv",
    delimiter=",",
    names=True
)

# Load spectra
spec_h = np.genfromtxt(
    results / "photoelectron_spectrum.csv",
    delimiter=",",
    names=True
)

spec_nh = np.genfromtxt(
    results / "nonhermitian_spectrum.csv",
    delimiter=",",
    names=True
)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Ground-state population
axes[0].plot(
    herm["time"], herm["Pg"],
    label="Hermitian"
)

axes[0].plot(
    nonherm["time"], nonherm["Pg"],
    "--", label="Non-Hermitian"
)

axes[0].set_xlabel("Time (a.u.)")
axes[0].set_ylabel(r"$P_g$")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Total population
axes[1].plot(
    herm["time"], herm["Ptotal"],
    label="Hermitian"
)

axes[1].plot(
    nonherm["time"], nonherm["Ptotal"],
    "--", label="Non-Hermitian"
)

axes[1].set_xlabel("Time (a.u.)")
axes[1].set_ylabel("Total population")
axes[1].legend()
axes[1].grid(alpha=0.3)

# Photoelectron spectra
axes[2].plot(
    spec_h["energy"], spec_h["spectrum"],
    label="Hermitian"
)

axes[2].plot(
    spec_nh["energy"], spec_nh["spectrum"],
    "--", label="Non-Hermitian"
)

axes[2].set_xlabel("Electron energy detuning (a.u.)")
axes[2].set_ylabel(r"$dP/d\epsilon$")
axes[2].legend()
axes[2].grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    results / "ionization_comparison.png",
    dpi=300
)

plt.close(fig)

# Numerical comparisons
print(
    "Maximum ground-population difference:",
    np.max(np.abs(herm["Pg"] - nonherm["Pg"]))
)

print(
    "Maximum non-Hermitian norm deviation:",
    np.max(np.abs(nonherm["Ptotal"] - 1.0))
)

print(
    "Maximum spectral difference:",
    np.max(np.abs(spec_h["spectrum"] - spec_nh["spectrum"]))
)
