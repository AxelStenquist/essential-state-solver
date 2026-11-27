from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"

data = np.genfromtxt(
    results / "fluorescence_spectrum.csv",
    delimiter=",",
    names=True
)

fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(
    data["photon_energy"],
    data["Sgamma"],
    label=r"$\gamma$"
)

ax.plot(
    data["photon_energy"],
    data["Sdelta"],
    label=r"$\delta$"
)

ax.plot(
    data["photon_energy"],
    data["Stotal"],
    "--",
    label="Total"
)

ax.set_xlabel("Photon energy detuning (a.u.)")
ax.set_ylabel(r"$dP/d\epsilon_\ell$")

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    results / "fluorescence_spectrum.png",
    dpi=300
)

plt.close(fig)

# Check spectral normalization
integrated = np.trapezoid(
    data["Stotal"],
    data["photon_energy"]
)

print(f"Integrated fluorescence spectrum: {integrated:.12e}")
print(f"Maximum spectral density: {np.max(data['Stotal']):.12e}")
