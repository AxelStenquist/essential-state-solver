
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Locate the project directory
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"

# Load C++ simulation results
data = np.loadtxt(
    results_dir / "delay_scan.csv",
    delimiter=",",
    skiprows=1,
)

delay, Pb_numerical, Pb_analytical = data.T

# Plot
fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(
    delay, Pb_numerical,
    label="Numerical (RK4)",
    linewidth=2,
)

ax.plot(
    delay, Pb_analytical,
    "--",
    label="Analytical",
    linewidth=1.5,
)

ax.set_xlabel("Pulse delay (a.u.)")
ax.set_ylabel(r"Final population $P_b$")
ax.set_ylim(-0.05, 1.05)
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

# Save figure
output_path = results_dir / "delay_scan.png"
fig.savefig(output_path, dpi=200)

print(f"Figure saved to {output_path}")
print(
    "Maximum numerical error:",
    np.max(np.abs(Pb_numerical - Pb_analytical))
)
