
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Locate the project directory
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"

# Load C++ simulation results
data = np.loadtxt(
    results_dir / "two_pulses.csv",
    delimiter=",",
    skiprows=1,
)

t, Pa, Pb, field = data.T

# Create figure
fig, axs = plt.subplots(
    2, 1, figsize=(7, 6), sharex=True
)

# Populations
axs[0].plot(t, Pa, label=r"$P_a$")
axs[0].plot(t, Pb, label=r"$P_b$")

axs[0].set_ylabel("Population")
axs[0].set_ylim(-0.05, 1.05)
axs[0].legend()
axs[0].grid(alpha=0.3)

# Total laser envelope
axs[1].plot(t, field, color="black")

axs[1].set_xlabel("Time (a.u.)")
axs[1].set_ylabel(r"$\sum_j E_j\Lambda_j(t)$")
axs[1].grid(alpha=0.3)

# Mark the two pulse centers
for ax in axs:
    ax.axvline(-6, color="gray", linestyle=":", alpha=0.6)
    ax.axvline(10, color="gray", linestyle=":", alpha=0.6)

fig.tight_layout()

# Save figure
output_path = results_dir / "two_pulses.png"
fig.savefig(output_path, dpi=200)

print(f"Final Pa = {Pa[-1]:.8f}")
print(f"Final Pb = {Pb[-1]:.8f}")
print(f"Figure saved to {output_path}")
