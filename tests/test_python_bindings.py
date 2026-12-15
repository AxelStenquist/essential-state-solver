import numpy as np
import essential_state as es


# ======================================================
# Test 1: Bell state
# ======================================================

layout = es.SubsystemLayout([
    ("A", 2),
    ("B", 2)
])

psi = np.array(
    [1, 0, 0, 1j],
    dtype=np.complex128
) / np.sqrt(2)


rho_A = es.reduced_density_matrix(
    psi, layout, ["A"]
)

np.testing.assert_allclose(
    rho_A,
    0.5 * np.eye(2),
    atol=1e-12
)


measures = es.bipartition_measures(
    psi, layout, ["A"]
)

np.testing.assert_allclose(
    [
        measures.entropy,
        measures.purity,
        measures.negativity,
        measures.log_negativity
    ],
    [1.0, 0.5, 0.5, 1.0],
    atol=1e-12
)

print("Python Bell-state entanglement: PASSED")


# ======================================================
# Test 2: Mixed-state negativity
# ======================================================

rho = np.outer(psi, psi.conj())

measures = es.mixed_state_negativity(
    rho, layout, ["A"]
)

np.testing.assert_allclose(
    measures.log_negativity,
    1.0,
    atol=1e-12
)

print("Python mixed-state negativity: PASSED")


# ======================================================
# Test 3: Classical correlations
# ======================================================

distribution = es.measurement_probabilities(
    psi, layout
)

C = es.classical_mutual_information(
    distribution,
    ["A"],
    ["B"]
)

np.testing.assert_allclose(
    C, 1.0, atol=1e-12
)

print("Python classical correlations: PASSED")


# ======================================================
# Test 4: Helium channel mapping
# ======================================================

Ne = 2
Np = 2

source = es.StateLayout()

source.add_channel("g", [])
source.add_channel("alpha", [Ne])
source.add_channel("beta", [Ne])
source.add_channel("gamma", [Ne, Np])
source.add_channel("delta", [Ne, Np])


target = es.SubsystemLayout([
    ("ion", 2),
    ("electron", Ne),
    ("photon", Np + 1)
])


Axis = es.AxisMapping

mapping = es.ChannelMapping(source, target)

mapping.add_channel("alpha", [
    Axis.fixed(0),
    Axis.continuum(0),
    Axis.fixed(0)
])

mapping.add_channel("beta", [
    Axis.fixed(1),
    Axis.continuum(0),
    Axis.fixed(0)
])

mapping.add_channel("gamma", [
    Axis.fixed(0),
    Axis.continuum(0),
    Axis.continuum(1, 1)
])

mapping.add_channel("delta", [
    Axis.fixed(1),
    Axis.continuum(0),
    Axis.continuum(1, 1)
])


psi = np.zeros(
    source.size(),
    dtype=np.complex128
)

psi[source.index("g", [])] = np.sqrt(0.6)

psi[source.index("alpha", [0])] = np.sqrt(0.2)

psi[source.index("delta", [1, 1])] = (
    1j * np.sqrt(0.2)
)


conditional = es.normalize_state(
    mapping.embed(psi)
)


np.testing.assert_allclose(
    conditional.retained_population,
    0.4,
    atol=1e-12
)


expected = np.zeros(
    target.size(),
    dtype=np.complex128
)

expected[target.index([0, 0, 0])] = (
    1 / np.sqrt(2)
)

expected[target.index([1, 1, 2])] = (
    1j / np.sqrt(2)
)


np.testing.assert_allclose(
    conditional.amplitudes,
    expected,
    atol=1e-12
)

print("Python helium channel mapping: PASSED")


# ======================================================
# Test 5: Multipartite correlations
# ======================================================

quantum = es.multipartite_measures(
    conditional.amplitudes,
    target
)

groups = [
    [],
    [],
    [0, 1, 1]
]

distribution = es.measurement_probabilities(
    conditional.amplitudes,
    target,
    groups
)

classical = es.classical_correlations(
    distribution
)


np.testing.assert_allclose(
    quantum.GME_entropy,
    1.0,
    atol=1e-12
)

np.testing.assert_allclose(
    quantum.GME_log_negativity,
    1.0,
    atol=1e-12
)

np.testing.assert_allclose(
    classical.C_min,
    1.0,
    atol=1e-12
)

print("Python multipartite correlations: PASSED")

# ======================================================
# Test 6: Continuum grids
# ======================================================

grid = es.ContinuumGrid(-0.2, 0.2, 5)

np.testing.assert_allclose(
    grid.energies(),
    np.linspace(-0.2, 0.2, 5),
    atol=1e-14
)

np.testing.assert_allclose(
    grid.weights(),
    [0.05, 0.1, 0.1, 0.1, 0.05],
    atol=1e-14
)


# Nonuniform grid

grid = es.ContinuumGrid(
    [-0.2, 0.0, 0.3]
)

np.testing.assert_allclose(
    grid.energies(),
    [-0.2, 0.0, 0.3],
    atol=1e-14
)

np.testing.assert_allclose(
    grid.weights(),
    [0.1, 0.25, 0.15],
    atol=1e-14
)

print("Python continuum grids: PASSED")

# ======================================================
# Test 7: Physical systems
# ======================================================

system = es.PhysicalSystem()

system.add_state("g", 0.0)
system.add_state("a", 0.0)
system.add_state("b", 0.1)

system.add_continuum(
    "electron", grid
)


system.add_channel(
    "g", "g", []
)

system.add_channel(
    "alpha", "a", ["electron"]
)

system.add_channel(
    "beta", "b", ["electron"]
)


# Verify internal state energies

np.testing.assert_allclose(
    system.state_energy("b"),
    0.1,
    atol=1e-14
)


# Verify the automatically constructed layout

layout = system.build_layout()

assert layout.size() == 7

assert layout.num_channels() == 3

assert layout.index("g", []) == 0

assert layout.index("alpha", [0]) == 1

assert layout.index("beta", [0]) == 4


# Retrieve the stored continuum

retrieved_grid = system.continuum(
    "electron"
)

np.testing.assert_allclose(
    retrieved_grid.energies(),
    grid.energies(),
    atol=1e-14
)

print("Python physical systems: PASSED")

# ======================================================
# Test 8: Fields and interactions
# ======================================================

driven = es.PhysicalSystem(system)


# Python callback for a complex laser field

driven.add_field(
    "laser",
    lambda t: np.exp(-t*t) * np.exp(0.3j)
)


# Photoionization

driven.add_directional_interaction(
    "g",
    "alpha",
    0.1,
    field_name="laser"
)


# Ionic coupling

driven.add_hermitian_interaction(
    "alpha",
    "beta",
    0.2,
    field_name="laser"
)


# Population loss

driven.add_decay(
    "beta", 0.05
)


# Energy-dependent matrix element

def coupling(source_energies, target_energies):

    eps = target_energies[0]

    return 0.1 * np.exp(-eps**2)


driven.add_energy_dependent_hermitian_interaction(
    "g",
    "beta",
    coupling,
    field_name="laser"
)


# Interactions must not change the basis

assert driven.build_layout().size() == layout.size()

print("Python field and interaction registration: PASSED")

# ======================================================
# Test 9: Populations and spectra
# ======================================================

psi = np.zeros(
    layout.size(),
    dtype=np.complex128
)

psi[layout.index("g", [])] = np.sqrt(0.6)

psi[layout.index("alpha", [0])] = np.sqrt(0.1)

psi[layout.index("alpha", [1])] = 1j * np.sqrt(0.3)


# Individual channel population

P_alpha = es.channel_population(
    psi, layout, "alpha"
)

np.testing.assert_allclose(
    P_alpha, 0.4, atol=1e-12
)


# All channel populations

populations = es.calculate_populations(
    psi, layout
)

P = {
    entry.name: entry.population
    for entry in populations
}

np.testing.assert_allclose(
    P["g"], 0.6, atol=1e-12
)

np.testing.assert_allclose(
    P["alpha"], 0.4, atol=1e-12
)

np.testing.assert_allclose(
    P["beta"], 0.0, atol=1e-12
)


# Photoelectron spectrum

spectrum = es.channel_spectrum(
    psi,
    layout,
    "alpha",
    0,
    grid
)


# Integrate the spectrum

integrated_population = np.dot(
    spectrum,
    grid.weights()
)

np.testing.assert_allclose(
    integrated_population,
    P_alpha,
    atol=1e-12
)

print("Python populations and spectra: PASSED")

# ======================================================
# Test 10: Multistage simulation
# ======================================================

Omega = 0.8
phase = 0.3
rate = 0.2

pulse_duration = 2.0
decay_duration = 2.0

pulse_steps = 200


# Base physical system

base = es.PhysicalSystem()

base.add_state("g", 0.0)
base.add_state("e", 0.0)

base.add_channel("g", "g", [])
base.add_channel("e", "e", [])


# Laser-driven stage

driven = es.PhysicalSystem(base)

driven.add_field(
    "laser",
    lambda t: np.exp(1j * phase)
)

driven.add_hermitian_interaction(
    "g",
    "e",
    Omega / 2,
    field_name="laser"
)


# Field-free decay stage

decaying = es.PhysicalSystem(base)

decaying.add_decay("e", rate)


# Configure simulation

simulation = es.Simulation(base)

simulation.set_initial_state("g")

simulation.add_uniform_rk4_stage(
    driven,
    0.0,
    pulse_duration,
    pulse_steps
)

simulation.add_stage(
    decaying,
    pulse_duration,
    pulse_duration + decay_duration,
    es.PropagationMethod.Analytical
)

simulation.set_observation_times(
    [2.5, 3.0, 4.0]
)

simulation.set_store_wavefunctions(True)


# Run simulation

result = simulation.run()


# Analytical solution after first pulse

a = np.cos(Omega * pulse_duration / 2)

b = (
    -1j
    * np.exp(1j * phase)
    * np.sin(Omega * pulse_duration / 2)
)


expected_pulse_end = np.array([a, b])


# Analytical solution after subsequent decay

expected_final = np.array([
    a,
    b * np.exp(-rate * decay_duration / 2)
])


# Compare pulse-end wavefunction

times = np.asarray(result.times)

pulse_end_index = np.argmin(
    np.abs(times - pulse_duration)
)

np.testing.assert_allclose(
    times[pulse_end_index],
    pulse_duration,
    atol=1e-14
)

np.testing.assert_allclose(
    result.wavefunctions[pulse_end_index],
    expected_pulse_end,
    atol=1e-9,
    rtol=0
)


# Compare final wavefunction

np.testing.assert_allclose(
    result.final_state,
    expected_final,
    atol=1e-9,
    rtol=0
)


# Compare final populations

P = {
    entry.name: entry.population
    for entry in result.populations[-1]
}

np.testing.assert_allclose(
    P["g"],
    np.abs(expected_final[0])**2,
    atol=1e-9,
    rtol=0
)

np.testing.assert_allclose(
    P["e"],
    np.abs(expected_final[1])**2,
    atol=1e-9,
    rtol=0
)


assert len(result.times) == pulse_steps + 4

assert len(result.wavefunctions) == len(result.times)


error = np.linalg.norm(
    result.final_state - expected_final
)

print(f"Multistage wavefunction error: {error:.3e}")

print("Python multistage simulation: PASSED")

# ======================================================
# Test 11: Python observers
# ======================================================

observed_times = []

observed_states = []

observed_populations = []


def observer(t, state, layout):

    observed_times.append(t)

    observed_states.append(state)

    observed_populations.append(
        es.channel_population(
            state, layout, "e"
        )
    )


simulation.add_observer(observer)

observed_result = simulation.run()


np.testing.assert_allclose(
    observed_times,
    observed_result.times,
    atol=1e-14,
    rtol=0
)


np.testing.assert_allclose(
    observed_states[0],
    [1.0, 0.0],
    atol=1e-14
)


np.testing.assert_allclose(
    observed_states[-1],
    observed_result.final_state,
    atol=1e-12
)


np.testing.assert_allclose(
    observed_populations[-1],
    np.abs(expected_final[1])**2,
    atol=1e-9,
    rtol=0
)


# Verify that clearing observers works

simulation.clear_observers()

number_observed = len(observed_times)

simulation.run()

assert len(observed_times) == number_observed


print("Python simulation observers: PASSED")

# ======================================================
# Test 12: Initial continuum wave packets
# ======================================================

grid = es.ContinuumGrid(
    [-0.2, 0.0, 0.3]
)


system = es.PhysicalSystem()

system.add_state("a", 0.0)

system.add_continuum(
    "electron", grid
)

system.add_channel(
    "alpha", "a", ["electron"]
)


simulation = es.Simulation(system)


# Python amplitude function

def amplitude(energies):

    eps = energies[0]

    return np.exp(-eps**2) * (1 + 1j * eps)


population = 0.4


# Construct the wave packet in C++

wavepacket = simulation.make_channel_wavepacket(
    "alpha",
    amplitude,
    population=population
)


# Independent NumPy reference

eps = grid.energies()

expected = (
    np.exp(-eps**2)
    * (1 + 1j * eps)
    * np.sqrt(grid.weights())
)

expected *= (
    np.sqrt(population)
    / np.linalg.norm(expected)
)


np.testing.assert_allclose(
    wavepacket,
    expected,
    atol=1e-14,
    rtol=0
)


np.testing.assert_allclose(
    np.vdot(wavepacket, wavepacket).real,
    population,
    atol=1e-14
)


# Use the wave packet as an initial state

simulation.set_initial_wavepacket(
    "alpha",
    amplitude,
    population=population
)


# Free propagation

duration = 2.0

simulation.add_stage(
    system,
    0.0,
    duration,
    es.PropagationMethod.Analytical
)


result = simulation.run()


expected_final = (
    expected
    * np.exp(-1j * eps * duration)
)


np.testing.assert_allclose(
    result.final_state,
    expected_final,
    atol=1e-12,
    rtol=0
)


print("Python initial continuum wave packets: PASSED")

# ======================================================
# Test 13: Energy-dependent interaction callbacks
# ======================================================

system = es.PhysicalSystem()

system.add_state("g", 0.0)

system.add_state("e", 0.0)

system.add_channel("g", "g", [])

system.add_channel("e", "e", [])


V = 0.2 + 0.1j

evaluations = []


def coupling(source_energies, target_energies):

    evaluations.append(
        (source_energies, target_energies)
    )

    return V


system.add_energy_dependent_hermitian_interaction(
    "g",
    "e",
    coupling
)


simulation = es.Simulation(system)


# Supply the initial state directly as a NumPy array

simulation.set_initial_wavefunction(
    np.array([1.0, 0.0], dtype=np.complex128)
)


# Use the ordinary single-stage interface

duration = 1.0

simulation.set_time_interval(
    0.0, duration
)

simulation.set_time_step(0.005)

simulation.set_observation_times(
    [0.5]
)


result = simulation.run()


# Analytical reference

expected = np.array([
    np.cos(np.abs(V) * duration),

    -1j * V / np.abs(V)
    * np.sin(np.abs(V) * duration)
])


np.testing.assert_allclose(
    result.final_state,
    expected,
    atol=1e-10,
    rtol=0
)


assert len(evaluations) > 0

assert all(
    len(source) == 0 and len(target) == 0
    for source, target in evaluations
)


np.testing.assert_allclose(
    result.times,
    [0.0, 0.5, 1.0],
    atol=1e-14,
    rtol=0
)


print("Python energy-dependent propagation: PASSED")

# ======================================================
# Test 14: Physical units
# ======================================================

np.testing.assert_equal(
    es.units.atomic_time_to_fs,
    0.024188843265
)

np.testing.assert_allclose(
    es.units.au_to_fs(1.0),
    es.units.atomic_time_to_fs,
    atol=1e-14,
    rtol=0
)

np.testing.assert_allclose(
    es.units.fs_to_au(
        es.units.au_to_fs(100.0)
    ),
    100.0,
    atol=1e-12,
    rtol=0
)

print("Python physical units: PASSED")

# ======================================================
# Test 15: Native laser pulses
# ======================================================

E0 = 0.2
t0 = 1.0
tau = 4.0

pulse = es.LaserPulse(
    es.PulseShape.Gaussian,
    E0, t0, tau
)


# Test peak amplitude

np.testing.assert_allclose(
    pulse.envelope(t0),
    1.0,
    atol=1e-14
)

np.testing.assert_allclose(
    pulse.field_envelope(t0),
    E0,
    atol=1e-14
)


# Test Gaussian intensity FWHM

for t in [t0 - tau / 2, t0 + tau / 2]:

    np.testing.assert_allclose(
        pulse.field_envelope(t)**2,
        E0**2 / 2,
        atol=1e-14
    )


# Test super-Gaussian pulse

super_gaussian = es.LaserPulse(
    es.PulseShape.SuperGaussian,
    E0, t0, tau, 4.0
)

for t in np.linspace(-5, 7, 25):

    x = (t - t0) / tau

    expected = E0 * np.exp(
        -0.5 * np.log(2) * (2 * abs(x))**4
    )

    np.testing.assert_allclose(
        super_gaussian.field_envelope(t),
        expected,
        atol=1e-14
    )


print("Python native laser pulses: PASSED")

# ======================================================
# Test 16: Pulse sequences
# ======================================================

pulse = es.LaserPulse(
    es.PulseShape.Gaussian,
    1.0, 0.0, 4.0
)


# Constructive interference

sequence = es.PulseSequence()

sequence.add_pulse(pulse)
sequence.add_pulse(pulse)

np.testing.assert_allclose(
    sequence.complex_envelope(0.0),
    2.0,
    atol=1e-14
)


# Destructive interference

sequence = es.PulseSequence()

sequence.add_pulse(pulse)
sequence.add_pulse(pulse, phase=np.pi)

np.testing.assert_allclose(
    sequence.complex_envelope(0.0),
    0.0,
    atol=1e-14
)


# Relative phase pi/2

sequence = es.PulseSequence()

sequence.add_pulse(pulse)
sequence.add_pulse(pulse, phase=np.pi / 2)

np.testing.assert_allclose(
    sequence.complex_envelope(0.0),
    1.0 + 1j,
    atol=1e-14
)


print("Python pulse sequence interference: PASSED")

# ======================================================
# Test 17: Native pulse propagation
# ======================================================

base = es.PhysicalSystem()

base.add_state("g", 0.0)
base.add_state("e", 0.0)

base.add_channel("g", "g", [])
base.add_channel("e", "e", [])


E0 = 0.8
tau = 2.0
t0 = 0.0
phase = 0.3


pulse = es.LaserPulse(
    es.PulseShape.Gaussian,
    E0, t0, tau
)

sequence = es.PulseSequence()
sequence.add_pulse(pulse, phase=phase)


# Independent Python reference field

def reference_field(t):

    return (
        E0
        * np.exp(-2 * np.log(2) * ((t - t0) / tau)**2)
        * np.exp(1j * phase)
    )


def propagate(field):

    system = es.PhysicalSystem(base)

    system.add_field("laser", field)

    system.add_hermitian_interaction(
        "g",
        "e",
        0.5,
        field_name="laser"
    )

    simulation = es.Simulation(system)

    simulation.set_initial_state("g")

    simulation.add_uniform_rk4_stage(
        system,
        -4.0,
        4.0,
        800
    )

    return simulation.run().final_state


# Compare native sequence with Python function

psi_native = propagate(sequence)
psi_python = propagate(reference_field)

np.testing.assert_allclose(
    psi_native,
    psi_python,
    atol=1e-12,
    rtol=0
)


# Also test the direct LaserPulse overload

psi_native = propagate(pulse)

psi_python = propagate(
    lambda t: reference_field(t) * np.exp(-1j * phase)
)

np.testing.assert_allclose(
    psi_native,
    psi_python,
    atol=1e-12,
    rtol=0
)


print("Python native pulse propagation: PASSED")

# ======================================================
# Test 18: Simulation observables
# ======================================================

grid = es.ContinuumGrid(
    [-0.2, 0.0, 0.3]
)

system = es.PhysicalSystem()

system.add_state("a", 0.0)

system.add_continuum("electron", grid)

system.add_channel(
    "alpha", "a", ["electron"]
)


simulation = es.Simulation(system)

simulation.set_initial_wavepacket(
    "alpha",
    lambda energies: np.exp(-energies[0]**2),
    population=0.4
)


# Analytical free propagation

simulation.add_stage(
    system,
    0.0,
    2.0,
    es.PropagationMethod.Analytical
)

simulation.set_observation_times(
    [0.5, 1.0, 1.5]
)

simulation.set_store_wavefunctions(False)


# Register observables with different strides

simulation.add_observable(
    es.ChannelSpectrumObservable(
        "spectrum",
        "alpha",
        0,
        grid,
        stride=2
    )
)

simulation.add_observable(
    es.ChannelSpectrumObservable(
        "spectrum_all",
        "alpha",
        0,
        grid,
        stride=1
    )
)


# Run simulation

result = simulation.run()

spectrum = result.observable("spectrum")

spectrum_all = result.observable("spectrum_all")


# Check sampling times

np.testing.assert_allclose(
    spectrum.times,
    [0.0, 1.0, 2.0]
)

np.testing.assert_allclose(
    spectrum_all.times,
    [0.0, 0.5, 1.0, 1.5, 2.0]
)


# Independent NumPy spectrum reference

energies = grid.energies()

expected = np.exp(-2 * energies**2)

expected *= (
    0.4 / np.dot(expected, grid.weights())
)


# Free propagation must preserve the spectrum

for values in spectrum_all.values:

    np.testing.assert_allclose(
        values,
        expected,
        atol=1e-14,
        rtol=0
    )


# Integrated spectrum must equal population

for values in spectrum.values:

    np.testing.assert_allclose(
        np.dot(values, grid.weights()),
        0.4,
        atol=1e-14,
        rtol=0
    )


# No intermediate wavefunctions stored

assert len(result.wavefunctions) == 0


# Repeated simulations must not accumulate results

result2 = simulation.run()

assert len(
    result2.observable("spectrum").times
) == 3

assert len(
    result.observable("spectrum").times
) == 3


# Duplicate observable names must be rejected

try:

    simulation.add_observable(
        es.ChannelSpectrumObservable(
            "spectrum", "alpha", 0, grid
        )
    )

except ValueError:

    pass

else:

    raise AssertionError(
        "Duplicate observable name was accepted"
    )


# Zero stride must be rejected

try:

    simulation.add_observable(
        es.ChannelSpectrumObservable(
            "invalid", "alpha", 0, grid,
            stride=0
        )
    )

except ValueError:

    pass

else:

    raise AssertionError(
        "Zero observable stride was accepted"
    )


# Test removal of observables

simulation.clear_observables()

result3 = simulation.run()

assert len(result3.observables) == 0

assert len(result3.populations) == 5


print("Python simulation observables: PASSED")

# ======================================================
# Test 19: Quantum-information observables
# ======================================================

system = es.PhysicalSystem()

system.add_state("g", 0.0)
system.add_state("c0", 0.0)
system.add_state("c1", 0.0)

system.add_channel("g", "g", [])
system.add_channel("c0", "c0", [])
system.add_channel("c1", "c1", [])


subsystems = es.SubsystemLayout([
    ("ion", 2),
    ("electron", 2),
    ("photon", 2)
])


mapping = es.ChannelMapping(
    system.build_layout(),
    subsystems
)


Axis = es.AxisMapping

mapping.add_channel("c0", [
    Axis.fixed(0),
    Axis.fixed(0),
    Axis.fixed(0)
])

mapping.add_channel("c1", [
    Axis.fixed(1),
    Axis.fixed(1),
    Axis.fixed(1)
])


# Initial state including the neutral channel

psi = np.array([
    np.sqrt(0.6),
    np.sqrt(0.2),
    1j * np.sqrt(0.2)
])


simulation = es.Simulation(system)

simulation.set_initial_wavefunction(psi)


simulation.add_stage(
    system,
    0.0,
    2.0,
    es.PropagationMethod.Analytical
)

simulation.set_observation_times(
    [0.5, 1.0, 1.5]
)

simulation.set_store_wavefunctions(False)


# Quantum observables

simulation.add_observable(
    es.EntanglementObservable(
        mapping,
        stride=2
    )
)


# Fully resolved classical correlations

simulation.add_observable(
    es.ClassicalCorrelationObservable(
        mapping,
        stride=1
    )
)


# Classical correlations with unresolved photon

simulation.add_observable(
    es.ClassicalCorrelationObservable(
        mapping,
        groups=[[], [], [0, 0]],
        stride=2,
        name="coarse_correlations"
    )
)


result = simulation.run()


Q = result.observable("entanglement")

C = result.observable("classical_correlations")

C_coarse = result.observable("coarse_correlations")

# Sampling

np.testing.assert_allclose(
    Q.times,
    [0.0, 1.0, 2.0]
)

np.testing.assert_allclose(
    C.times,
    [0.0, 0.5, 1.0, 1.5, 2.0]
)


# Retained population

np.testing.assert_allclose(
    Q.column("population"),
    0.4,
    atol=1e-14
)

np.testing.assert_allclose(
    C.column("population"),
    0.4,
    atol=1e-14
)


# Global quantum measures

np.testing.assert_allclose(
    Q.column("GME_entropy"),
    1.0,
    atol=1e-12
)

np.testing.assert_allclose(
    Q.column("GME_negativity"),
    0.5,
    atol=1e-12
)

np.testing.assert_allclose(
    Q.column("GME_LN"),
    1.0,
    atol=1e-12
)


# Individual bipartitions

for name in ["ion", "electron", "photon"]:

    np.testing.assert_allclose(
        Q.column(f"S_{name}"),
        1.0,
        atol=1e-12
    )

    np.testing.assert_allclose(
        Q.column(f"purity_{name}"),
        0.5,
        atol=1e-12
    )

    np.testing.assert_allclose(
        Q.column(f"N_{name}"),
        0.5,
        atol=1e-12
    )

    np.testing.assert_allclose(
        Q.column(f"LN_{name}"),
        1.0,
        atol=1e-12
    )

    np.testing.assert_allclose(
        C.column(f"C_{name}"),
        1.0,
        atol=1e-12
    )


np.testing.assert_allclose(
    C.column("C_min"),
    1.0,
    atol=1e-12
)


# Coarse-grained correlations

np.testing.assert_allclose(
    C_coarse.column("C_ion"),
    1.0,
    atol=1e-12
)

np.testing.assert_allclose(
    C_coarse.column("C_electron"),
    1.0,
    atol=1e-12
)

np.testing.assert_allclose(
    C_coarse.column("C_photon"),
    0.0,
    atol=1e-12
)

np.testing.assert_allclose(
    C_coarse.column("C_min"),
    0.0,
    atol=1e-12
)


assert len(result.wavefunctions) == 0


print("Python entanglement observable: PASSED")

print("Python classical correlation observable: PASSED")

# Initial neutral state with no retained population

simulation.set_initial_state("g")

empty_result = simulation.run()


Q_empty = empty_result.observable(
    "entanglement"
)

C_empty = empty_result.observable(
    "classical_correlations"
)


np.testing.assert_allclose(
    Q_empty.column("population"),
    0.0,
    atol=1e-14
)


assert np.all(
    np.isnan(
        Q_empty.column("GME_entropy")
    )
)

assert np.all(
    np.isnan(
        Q_empty.column("GME_LN")
    )
)

assert np.all(
    np.isnan(
        C_empty.column("C_min")
    )
)


print("Python undefined conditional observables: PASSED")

# ======================================================
# Test 20: Automatic continuum spectrum observables
# ======================================================

electron_grid = es.ContinuumGrid(
    [-0.2, 0.0, 0.3]
)

photon_grid = es.ContinuumGrid(
    [-0.1, 0.1]
)


system = es.PhysicalSystem()

system.add_state("g", 0.0)
system.add_state("a", 0.0)

system.add_continuum("electron", electron_grid)
system.add_continuum("photon", photon_grid)


system.add_channel("g", "g", [])

system.add_channel(
    "alpha", "a", ["electron"]
)

system.add_channel(
    "gamma", "a", ["photon", "electron"]
)

system.add_channel(
    "beta", "a", ["photon"]
)


layout = system.build_layout()

psi = np.zeros(
    layout.size(),
    dtype=np.complex128
)


# Populate the channels

psi[layout.index("g", [])] = np.sqrt(0.3)

psi[layout.index("alpha", [0])] = np.sqrt(0.2)

psi[layout.index("gamma", [0, 1])] = np.sqrt(0.3)

psi[layout.index("gamma", [1, 2])] = 1j * np.sqrt(0.1)

psi[layout.index("beta", [1])] = np.sqrt(0.1)


# Configure free propagation

simulation = es.Simulation(system)

simulation.set_initial_wavefunction(psi)

simulation.add_stage(
    system,
    0.0,
    2.0,
    es.PropagationMethod.Analytical
)

simulation.set_observation_times([1.0])

simulation.set_store_wavefunctions(False)


# Register total spectra

simulation.add_observable(
    es.ContinuumSpectrumObservable(
        system,
        "electron"
    )
)

simulation.add_observable(
    es.ContinuumSpectrumObservable(
        system,
        "photon"
    )
)


result = simulation.run()

S_e = result.observable(
    "electron_spectrum"
)

S_p = result.observable(
    "photon_spectrum"
)


# Independent reference spectra

expected_e = (
    np.array([0.2, 0.3, 0.1])
    / electron_grid.weights()
)

expected_p = (
    np.array([0.3, 0.2])
    / photon_grid.weights()
)


# Check all observation times

for values in S_e.values:

    np.testing.assert_allclose(
        values,
        expected_e,
        atol=1e-14,
        rtol=0
    )

    np.testing.assert_allclose(
        np.dot(values, electron_grid.weights()),
        0.6,
        atol=1e-14,
        rtol=0
    )


for values in S_p.values:

    np.testing.assert_allclose(
        values,
        expected_p,
        atol=1e-14,
        rtol=0
    )

    np.testing.assert_allclose(
        np.dot(values, photon_grid.weights()),
        0.5,
        atol=1e-14,
        rtol=0
    )


print("Python automatic continuum spectra: PASSED")

# ======================================================
# Test 21: Observable boundary sampling
# ======================================================

simulation = es.Simulation(system)

simulation.set_initial_wavefunction(psi)


# Two analytical propagation stages

simulation.add_stage(
    system,
    0.0,
    1.5,
    es.PropagationMethod.Analytical
)

simulation.add_stage(
    system,
    1.5,
    3.0,
    es.PropagationMethod.Analytical
)


simulation.set_observation_times(
    [0.5, 1.0, 2.0, 2.5]
)

simulation.set_store_wavefunctions(False)


# Observable including stage boundaries

simulation.add_observable(
    es.ContinuumSpectrumObservable(
        system,
        "electron",
        stride=4,
        name="with_boundaries"
    )
)


# Observable without stage boundaries

observable = es.ContinuumSpectrumObservable(
    system,
    "electron",
    stride=4,
    name="without_boundaries"
)

observable.include_boundaries = False

simulation.add_observable(observable)


# Run simulation

result = simulation.run()


np.testing.assert_allclose(
    result.times,
    [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
)


# Regular sampling plus stage boundaries

np.testing.assert_allclose(
    result.observable("with_boundaries").times,
    [0.0, 1.5, 2.0, 3.0]
)


# Only regular sampling

np.testing.assert_allclose(
    result.observable("without_boundaries").times,
    [0.0, 2.0]
)


print("Python observable boundary sampling: PASSED")

# ======================================================
# Test 22: Observable compatibility validation
# ======================================================

grid = es.ContinuumGrid(
    [-0.2, 0.0, 0.3]
)

wrong_grid = es.ContinuumGrid(
    [-0.4, 0.0, 0.6]
)


system = es.PhysicalSystem()

system.add_state("g", 0.0)
system.add_state("a", 0.0)

system.add_continuum("electron", grid)

system.add_channel("g", "g", [])

system.add_channel(
    "alpha", "a", ["electron"]
)


simulation = es.Simulation(system)


# A compatible observable must be accepted

simulation.add_observable(
    es.ChannelSpectrumObservable(
        "valid_spectrum",
        "alpha",
        0,
        grid
    )
)

# Same number of grid points, but different energies

with np.testing.assert_raises(ValueError):

    simulation.add_observable(
        es.ChannelSpectrumObservable(
            "wrong_grid",
            "alpha",
            0,
            wrong_grid
        )
    )


# Invalid continuum axis

with np.testing.assert_raises(ValueError):

    simulation.add_observable(
        es.ChannelSpectrumObservable(
            "wrong_axis",
            "alpha",
            1,
            grid
        )
    )


# Nonexistent channel

with np.testing.assert_raises(ValueError):

    simulation.add_observable(
        es.ChannelSpectrumObservable(
            "wrong_channel",
            "beta",
            0,
            grid
        )
    )


print("Python spectrum compatibility: PASSED")

other_system = es.PhysicalSystem()

other_system.add_state("g", 0.0)
other_system.add_state("a", 0.0)

other_system.add_continuum(
    "electron",
    wrong_grid
)

other_system.add_channel("g", "g", [])

other_system.add_channel(
    "alpha", "a", ["electron"]
)


assert (
    system.build_layout().size()
    == other_system.build_layout().size()
)


with np.testing.assert_raises(ValueError):

    simulation.add_observable(
        es.ContinuumSpectrumObservable(
            other_system,
            "electron"
        )
    )


print("Python continuum compatibility: PASSED")

wrong_layout = es.StateLayout()

wrong_layout.add_channel(
    "alpha", [3]
)

wrong_layout.add_channel(
    "g", []
)


assert (
    wrong_layout.size()
    == system.build_layout().size()
)


subsystems = es.SubsystemLayout([
    ("ion", 2),
    ("electron", 3)
])


wrong_mapping = es.ChannelMapping(
    wrong_layout,
    subsystems
)


wrong_mapping.add_channel("alpha", [
    es.AxisMapping.fixed(0),
    es.AxisMapping.continuum(0)
])


# Entanglement observable must reject this mapping

with np.testing.assert_raises(ValueError):

    simulation.add_observable(
        es.EntanglementObservable(
            wrong_mapping
        )
    )


# Classical correlations must also reject it

with np.testing.assert_raises(ValueError):

    simulation.add_observable(
        es.ClassicalCorrelationObservable(
            wrong_mapping
        )
    )


print("Python mapping compatibility: PASSED")

simulation.set_initial_state("g")

simulation.add_stage(
    system,
    0.0,
    1.0,
    es.PropagationMethod.Analytical
)


result = simulation.run()


assert set(result.observables) == {
    "valid_spectrum"
}


print("Python observable registration safety: PASSED")

# ======================================================
# Test 23: Custom Python observables
# ======================================================

omega = 0.7

system = es.PhysicalSystem()

system.add_state("a", 0.0)
system.add_state("b", omega)

system.add_channel("a", "a", [])
system.add_channel("b", "b", [])


simulation = es.Simulation(system)


# Initial coherent superposition

psi = np.array([
    np.sqrt(0.6),
    1j * np.sqrt(0.4)
])

simulation.set_initial_wavefunction(psi)


# Analytical free propagation

simulation.add_stage(
    system,
    0.0,
    2.0,
    es.PropagationMethod.Analytical
)

simulation.set_observation_times(
    [0.5, 1.0, 1.5]
)

simulation.set_store_wavefunctions(False)

def coherence_observable(t, state, layout):

    a = state[layout.index("a", [])]

    b = state[layout.index("b", [])]

    coherence = a * np.conj(b)

    return np.array([
        coherence.real,
        coherence.imag,
        abs(coherence)
    ])


simulation.add_observable(
    es.CustomObservable(
        "coherence",
        coherence_observable,
        columns=[
            "real",
            "imag",
            "magnitude"
        ],
        stride=3
    )
)


result = simulation.run()

coherence = result.observable("coherence")

# Stride 3 plus automatic final observation

np.testing.assert_allclose(
    coherence.times,
    [0.0, 1.5, 2.0]
)


times = np.asarray(coherence.times)


# Analytical coherence

expected = (
    -1j
    * np.sqrt(0.24)
    * np.exp(1j * omega * times)
)


np.testing.assert_allclose(
    coherence.column("real"),
    expected.real,
    atol=1e-14,
    rtol=0
)

np.testing.assert_allclose(
    coherence.column("imag"),
    expected.imag,
    atol=1e-14,
    rtol=0
)

np.testing.assert_allclose(
    coherence.column("magnitude"),
    np.sqrt(0.24),
    atol=1e-14,
    rtol=0
)


assert len(result.wavefunctions) == 0


print("Python custom observable: PASSED")

result2 = simulation.run()

coherence2 = result2.observable("coherence")


np.testing.assert_array_equal(
    coherence.times,
    coherence2.times
)

np.testing.assert_allclose(
    coherence.values,
    coherence2.values,
    atol=1e-14,
    rtol=0
)


assert len(coherence.times) == 3

assert len(coherence2.times) == 3


print("Python repeated custom observable: PASSED")

simulation.clear_observables()


def invalid_observable(t, state, layout):

    if t == 0.0:

        return np.array([1.0, 2.0])

    return np.array([1.0])


simulation.add_observable(
    es.CustomObservable(
        "invalid",
        invalid_observable
    )
)


with np.testing.assert_raises(RuntimeError):

    simulation.run()


simulation.clear_observables()


print("Python custom observable validation: PASSED")

print("\nAll Python binding tests PASSED")