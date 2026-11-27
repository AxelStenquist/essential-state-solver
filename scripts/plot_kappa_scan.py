
from pathlib import Path
import re

import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results" / "kappa_scan"

kappa_values = [
    "1e-2",
    "1e-3",
    "1e-4",
    "1e-5",
    "1e-6",
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

kappas = []
norm_errors = []
early_populations = []
final_populations = []

for name in kappa_values:

    kappa = float(name)
    folder = results / name

    early = np.genfromtxt(
        folder / "fluorescence_pulse_end.csv",
        delimiter=",",
        names=True,
    )

    late = np.genfromtxt(
        folder / "fluorescence_final.csv",
        delimiter=",",
        names=True,
    )

    label = rf"$\kappa=10^{{{int(np.log10(kappa))}}}$"

    # Panel 1: Early fluorescence divided by kappa
    axes[0, 0].plot(
        early["photon_energy"],
        early["Stotal"] / kappa,
        label=label,
    )

    # Panel 2: Final fluorescence on original energy axis
    axes[0, 1].semilogy(
        late["photon_energy"],
        late["Stotal"],
        label=label,
    )

    # Panel 3: Rescaled final fluorescence
    axes[1, 0].plot(
        late["photon_energy"] / kappa,
        kappa * late["Stotal"],
        label=label,
    )

    # Integrated fluorescence probabilities
    P_early = np.trapezoid(
        early["Stotal"],
        early["photon_energy"],
    )

    P_late = np.trapezoid(
        late["Stotal"],
        late["photon_energy"],
    )

    # Read corrected population from simulation log
    log = (folder / "run.log").read_text()

    match = re.search(
        r"Corrected final population:\s*([0-9.eE+-]+)",
        log,
    )

    if match is None:
        raise ValueError(
            f"Corrected population missing for {name}"
        )

    P_corrected = float(match.group(1))

    kappas.append(kappa)
    norm_errors.append(abs(P_corrected - 1.0))
    early_populations.append(P_early)
    final_populations.append(P_late)

    print(f"\nkappa = {kappa:.1e}")
    print(f"  Early fluorescence: {P_early:.12e}")
    print(f"  Early fluorescence / kappa: {P_early/kappa:.8e}")
    print(f"  Final fluorescence: {P_late:.12e}")
    print(f"  Corrected norm error: {P_corrected - 1:.6e}")

# Analytical weak-decay limit
P_beta = 0.09029245679926

tau = 5.0

x = np.linspace(-5.0, 5.0, 2001)

analytical = (
    P_beta / (2.0 * np.pi)
    * (
        1.0
        + np.exp(-tau)
        - 2.0 * np.exp(-tau / 2.0)
        * np.cos(x * tau)
    )
    / (x**2 + 0.25)
)

axes[1, 0].plot(
    x,
    analytical,
    "k--",
    linewidth=1.5,
    label="Analytical weak-decay limit",
)

# Panel 4: Population conservation
axes[1, 1].loglog(
    kappas,
    norm_errors,
    "o-",
    label="Corrected population error",
)


# Figure formatting
axes[0, 0].set_title("Pulse-end fluorescence")
axes[0, 0].set_xlabel(r"$\epsilon_\ell$ (a.u.)")
axes[0, 0].set_ylabel(r"$S(\epsilon_\ell)/\kappa$")
axes[0, 0].set_xlim(-1, 1)

axes[0, 1].set_title("Final fluorescence")
axes[0, 1].set_xlabel(r"$\epsilon_\ell$ (a.u.)")
axes[0, 1].set_ylabel(r"$S(\epsilon_\ell)$")
axes[0, 1].set_xlim(-0.5, 0.5)

axes[1, 0].set_title("Rescaled final fluorescence")
axes[1, 0].set_xlabel(r"$\epsilon_\ell/\kappa$")
axes[1, 0].set_ylabel(r"$\kappa S(\epsilon_\ell)$")
axes[1, 0].set_xlim(-5, 5)

axes[1, 1].set_title("Population conservation")
axes[1, 1].set_xlabel(r"$\kappa$ (a.u.)")
axes[1, 1].set_ylabel(r"$|P_{\mathrm{corrected}}-1|$")

for ax in axes.flat:
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    results / "kappa_scan.png",
    dpi=300,
)

plt.close(fig)

print("\n--- Analytical comparison ---")

for name in kappa_values:

    kappa = float(name)

    late = np.genfromtxt(
        results / name / "fluorescence_final.csv",
        delimiter=",",
        names=True,
    )

    x_num = late["photon_energy"] / kappa
    S_num = kappa * late["Stotal"]

    S_exact = (
        P_beta / (2.0 * np.pi)
        * (
            1.0
            + np.exp(-tau)
            - 2.0 * np.exp(-tau / 2.0)
            * np.cos(x_num * tau)
        )
        / (x_num**2 + 0.25)
    )

    # Compare the central resonance
    mask = np.abs(x_num) <= 5.0

    max_error = np.max(
        np.abs(S_num[mask] - S_exact[mask])
    )

    relative_error = (
        max_error / np.max(S_exact[mask])
    )

    print(f"kappa = {kappa:.1e}")
    print(f"  Maximum spectral error: {max_error:.6e}")
    print(f"  Relative peak-scaled error: {relative_error:.6e}")
