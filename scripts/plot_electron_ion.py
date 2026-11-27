
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

# Load C++ results
pop = np.genfromtxt(
    results / "electron_ion_populations.csv",
    delimiter=",",
    names=True,
)

spec = np.genfromtxt(
    results / "electron_ion_spectra.csv",
    delimiter=",",
    names=True,
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# Population dynamics
axes[0].plot(pop["time"], pop["Pg"], label=r"$P_g$")
axes[0].plot(pop["time"], pop["Pa"], label=r"$P_a$")
axes[0].plot(pop["time"], pop["Pb"], label=r"$P_b$")

axes[0].set_xlabel("Time (a.u.)")
axes[0].set_ylabel("Population")
axes[0].set_ylim(-0.05, 1.05)
axes[0].legend()
axes[0].grid(alpha=0.3)

# Channel-resolved photoelectron spectra
axes[1].plot(
    spec["energy"], spec["Sa"],
    label=r"$|a,\epsilon\rangle$"
)

axes[1].plot(
    spec["energy"], spec["Sb"],
    label=r"$|b,\epsilon\rangle$"
)

axes[1].plot(
    spec["energy"],
    spec["Sa"] + spec["Sb"],
    "--",
    label="Total"
)

axes[1].set_xlabel("Electron energy detuning (a.u.)")
axes[1].set_ylabel(r"$dP/d\epsilon$")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    results / "electron_ion_results.png",
    dpi=300
)

plt.close(fig)

# Numerical checks
print(
    "Maximum norm deviation:",
    np.max(np.abs(pop["Ptotal"] - 1.0))
)

print(
    "Integrated ionic ground spectrum:",
    np.trapezoid(spec["Sa"], spec["energy"])
)

print(
    "Integrated ionic excited spectrum:",
    np.trapezoid(spec["Sb"], spec["energy"])
)

print(
    "Final ionic populations:",
    pop["Pa"][-1], pop["Pb"][-1]
)
