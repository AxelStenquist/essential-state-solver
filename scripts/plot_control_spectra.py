from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from wavefunction import load_wavefunction
from entanglement import construct_ionized_state
from classical_correlations import classical_correlations

root = Path(__file__).resolve().parents[1]
directory = (
    root / 'results' / 'two_pulse' / 'convergence' / 'Ne401'
    / 'results' / 'two_pulse' / 'with_ionization' / 'f_0.100000'
)

before = load_wavefunction(directory / 'helium_wavefunction_control_start')
physical = load_wavefunction(directory / 'helium_wavefunction_pulse_end')

for key in ['eps', 'eps_l', 'we', 'wp']:
    np.testing.assert_array_equal(before[key], physical[key])

# Ideal instantaneous ionic rotation: theta = phi = pi/2.
ideal = before.copy()
for a, b in [('alpha', 'beta'), ('gamma', 'delta')]:
    ideal[a] = (before[a] - before[b]) / np.sqrt(2)
    ideal[b] = (before[a] + before[b]) / np.sqrt(2)

AUenergy_eV = 27.211386245988
energy = before['eps'] * AUenergy_eV
weights = before['we'] * AUenergy_eV


def spectra(state):
    Sa = abs(state['alpha'])**2 + np.sum(abs(state['gamma'])**2, axis=1)
    Sb = abs(state['beta'])**2 + np.sum(abs(state['delta'])**2, axis=1)
    return np.array([Sa, Sb]) / weights


np.testing.assert_allclose(
    spectra(before).sum(axis=0), spectra(ideal).sum(axis=0),
    atol=1e-12, rtol=1e-12,
)
print('Ideal rotation spectrum invariance: PASSED')

cases = [
    (before, 'Before control pulse'),
    (ideal, r'Ideal $\pi/2$ rotation'),
    (physical, r'Physical pulse, $I_2/I_1=0.01$'),
]

fig, axs = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True, sharey=True)

for i, (state, title) in enumerate(cases):
    ax = axs[i]
    S = spectra(state)
    A = construct_ionized_state(state)
    C = classical_correlations(A)['mutual_information'][1]

    ax.plot(energy, S[0], 'b-', lw=1.6, label=r'$|a\rangle$')
    ax.plot(energy, S[1], 'r--', lw=1.6, label=r'$|b\rangle$')
    ax.plot(energy, S.sum(axis=0), color='gray', ls=':', lw=1.2, label='Total')
    ax.set_title(title)
    ax.set_ylabel(r'Spectrum (eV$^{-1}$)')
    ax.text(0.03, 0.93, f'({chr(97+i)})', transform=ax.transAxes, va='top')
    ax.text(0.97, 0.93, rf'$C_{{e|I\gamma}}={C:.4f}$',
            transform=ax.transAxes, ha='right', va='top')
    print(f'{title}: C_E = {C:.10f}')

axs[-1].set_xlabel('Relative photoelectron energy (eV)')
axs[-1].set_xlim(-0.25, 0.25)
axs[-1].set_ylim(bottom=0)
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
fig.align_ylabels(axs)
fig.tight_layout(rect=[0, 0, 1, 0.95])

output = root / 'results' / 'article'
output.mkdir(parents=True, exist_ok=True)
fig.savefig(output / 'control_photoelectron_spectra.png', dpi=300, bbox_inches='tight')
fig.savefig(output / 'control_photoelectron_spectra.pdf', bbox_inches='tight')
plt.close(fig)
print('Control photoelectron spectra figure saved')
