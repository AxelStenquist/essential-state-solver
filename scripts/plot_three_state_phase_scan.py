
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[1]
results_dir = project_root / "results"

data = np.genfromtxt(
    results_dir / "three_state_phase_scan.csv",
    delimiter=",",
    names=True,
)

phase = data["phase"]
P0 = data["P0"]
P1 = data["P1"]
P2 = data["P2"]

fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(phase / np.pi, P0, label=r"$P_0$")
ax.plot(phase / np.pi, P1, label=r"$P_1$")
ax.plot(phase / np.pi, P2, label=r"$P_2$")

ax.set_xlabel(r"Direct coupling phase $\phi_{02}/\pi$")
ax.set_ylabel("Final population")
ax.set_xlim(0, 2)
ax.set_ylim(-0.05, 1.05)

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    results_dir / "three_state_phase_scan.png",
    dpi=300,
)

plt.close(fig)

print(
    "Maximum norm error:",
    np.max(np.abs(P0 + P1 + P2 - 1.0))
)

print(
    "P2 variation:",
    np.max(P2) - np.min(P2)
)
