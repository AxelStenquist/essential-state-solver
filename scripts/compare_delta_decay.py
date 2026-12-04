
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import load_wavefunction
from field_free import propagate_field_free

from entanglement import (
    construct_ionized_state,
    schmidt_coefficients,
)

root = Path(__file__).resolve().parents[1]
results = root / "results"

kappa = 7.313498162835e-7
AUtime_ps = 2.4188843265857e-5

initial = load_wavefunction(
    results / "helium_wavefunction_pulse_end"
)

times = np.linspace(0.0, 5.0, 81)

S = np.zeros((2, len(times)))
EN = np.zeros((2, len(times)))

for model, decay_delta in enumerate([True, False]):

    print(f"\nDecay delta: {decay_delta}")

    for n, u in enumerate(times):

        T = u / kappa

        state = propagate_field_free(
            initial,
            T,
            kappa,
            decay_delta=decay_delta,
        )

        A = construct_ionized_state(state)

        # Electron versus ion-photon bipartition
        s = schmidt_coefficients(A, axis=1)

        probabilities = s**2
        positive = probabilities[probabilities > 0]

        S[model, n] = -np.sum(
            positive * np.log2(positive)
        )

        EN[model, n] = 2.0 * np.log2(np.sum(s))

    print(f"Initial S:  {S[model, 0]:.12f}")
    print(f"Final S:    {S[model, -1]:.12f}")

    print(
        f"Change S:   "
        f"{S[model, -1] - S[model, 0]:+.12e}"
    )

    print(f"Initial EN: {EN[model, 0]:.12f}")
    print(f"Final EN:   {EN[model, -1]:.12f}")

    print(
        f"Change EN:  "
        f"{EN[model, -1] - EN[model, 0]:+.12e}"
    )

    print(
        f"Maximum EN deviation: "
        f"{np.max(np.abs(EN[model] - EN[model, 0])):.12e}"
    )


# -------------------------------------------------
# Plot the results
# -------------------------------------------------

t = times / kappa * AUtime_ps

fig, axs = plt.subplots(
    2, 2, figsize=(12, 8), sharex=True
)

labels = [
    r"With $\delta$ decay",
    r"Without $\delta$ decay",
]

colors = ["blue", "red"]
styles = ["-", "--"]

for model in range(2):

    kwargs = {
        "color": colors[model],
        "linestyle": styles[model],
        "label": labels[model],
    }

    axs[0, 0].plot(t, S[model], **kwargs)
    axs[0, 1].plot(t, EN[model], **kwargs)

    axs[1, 0].plot(
        t, S[model] - S[model, 0], **kwargs
    )

    axs[1, 1].plot(
        t, EN[model] - EN[model, 0], **kwargs
    )

axs[0, 0].set_title("Von Neumann entropy")
axs[0, 1].set_title("Logarithmic negativity")

axs[1, 0].set_title("Entropy conservation")
axs[1, 1].set_title("Logarithmic negativity conservation")

axs[0, 0].set_ylabel(r"$S_{e|I\gamma}$")
axs[0, 1].set_ylabel(r"$E_N(e|I\gamma)$")

axs[1, 0].set_ylabel(r"$\Delta S_{e|I\gamma}$")
axs[1, 1].set_ylabel(r"$\Delta E_N(e|I\gamma)$")

for ax in axs.flat:

    ax.legend()
    ax.grid(alpha=0.25)

    ax.ticklabel_format(
        axis="y",
        style="plain",
        useOffset=False,
    )

for ax in axs[1]:

    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xlabel("Post-pulse time (ps)")

fig.tight_layout()

fig.savefig(
    results / "helium_delta_decay_comparison.png",
    dpi=300,
)

plt.close(fig)


# Fraction of the final negativity decrease
# recovered by neglecting delta decay

loss = EN[0, 0] - EN[0, -1]
recovered = EN[1, -1] - EN[0, -1]

if loss > 0:

    print(
        f"\nRecovered logarithmic negativity: "
        f"{100 * recovered / loss:.4f}%"
    )
