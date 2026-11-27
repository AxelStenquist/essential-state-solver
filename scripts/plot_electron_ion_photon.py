
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

data = np.genfromtxt(
    results / "electron_ion_photon_populations.csv",
    delimiter=",",
    names=True
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# Individual populations
for key, label in [
    ("Pg", r"$P_g$"),
    ("Pa", r"$P_\alpha$"),
    ("Pb", r"$P_\beta$"),
    ("Pgamma", r"$P_\gamma$"),
    ("Pdelta", r"$P_\delta$")
]:
    axes[0].plot(data["time"], data[key], label=label)

axes[0].set_xlabel("Time (a.u.)")
axes[0].set_ylabel("Population")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Total population
axes[1].plot(
    data["time"],
    data["Ptotal"],
    label="Total population"
)

axes[1].axhline(1.0, color="black", linestyle="--")

axes[1].set_xlabel("Time (a.u.)")
axes[1].set_ylabel("Total population")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    results / "electron_ion_photon_populations.png",
    dpi=300
)

plt.close(fig)

print(
    "Maximum norm deviation:",
    np.max(np.abs(data["Ptotal"] - 1.0))
)

print(
    "Final populations:"
)

for key in ["Pg", "Pa", "Pb", "Pgamma", "Pdelta"]:
    print(f"{key}: {data[key][-1]:.12e}")
