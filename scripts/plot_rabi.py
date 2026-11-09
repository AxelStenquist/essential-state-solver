
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Project directories
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"

# Load C++ simulation results
data = np.loadtxt(
    results_dir / "rabi_gaussian.csv",
    delimiter=",",
    skiprows=1,
)

t, Pa, Pb, envelope = data.T

# Create figure
fig, axs = plt.subplots(
    2, 1, figsize=(7, 6), sharex=True
)

# Populations
axs[0].plot(t, Pa, label=r"$P_a$")
axs[0].plot(t, Pb, label=r"$P_b$")

axs[0].set_ylabel("Population")
axs[0].legend()
axs[0].grid(alpha=0.3)

# Laser envelope
axs[1].plot(t, envelope, color="black")

axs[1].set_xlabel("Time (a.u.)")
axs[1].set_ylabel(r"$\Lambda(t)$")
axs[1].grid(alpha=0.3)

fig.tight_layout()

# Save figure
output_path = results_dir / "rabi_gaussian.png"
fig.savefig(output_path, dpi=200)

print(f"Loaded {len(t)} time points")
print(f"Final Pb = {Pb[-1]:.8f}")
print(f"Figure saved to {output_path}")
