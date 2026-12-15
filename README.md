# Essential State Solver

A C++ library with a Python interface for time-dependent essential-state quantum dynamics in atomic physics, including discrete states, discretized continua and electron–ion–photon correlations.

The aim is to describe the physical system in Python, perform numerical propagation and quantum-information calculations in C++, and analyze the results in Jupyter.

**Start here:** [Helium research notebook](examples/helium_research.ipynb).

## Features

- Named internal states, physical channels and uniform or nonuniform continuum energy grids.
- Automatic sparse Hamiltonian construction from physical interactions.
- Hermitian couplings, directional couplings with effective depletion, and energy-dependent transition matrix elements.
- Native flat-top, Gaussian and super-Gaussian laser pulses, complex pulse sequences and user-defined field envelopes.
- Fourth-order Runge–Kutta (RK4) and analytical field-free propagation, combined in consecutive propagation stages.
- Initial discrete states, arbitrary wavefunctions and continuum wave packets.
- Channel populations, channel-resolved and total continuum spectra, and optional wavefunction storage.
- Subsystem mappings, reduced density matrices, pure-state bipartite and multipartite entanglement measures, and mixed-state negativity and logarithmic negativity.
- Classical mutual information for specified measurement outcomes, including coarse-grained measurements.
- Native and custom Python observables with independent sampling strides and automatic stage-boundary sampling.

## Installation (Ubuntu / WSL)

The following workflow is intended for Ubuntu, including Ubuntu running under Windows Subsystem for Linux (WSL). The C++ core requires a C++17 compiler, CMake 3.20 or newer and Eigen 3.3 or newer. The Python interface is built with pybind11. Python 3.12 has been used during development.

### 1. Install system dependencies

```bash
sudo apt update
sudo apt install git build-essential cmake libeigen3-dev python3 python3-dev python3-venv
```

### 2. Clone the repository and create a virtual environment

```bash
git clone https://github.com/AxelStenquist/essential-state-solver.git
cd essential-state-solver
```

Access to the repository is required if it is private. These instructions assume the checked-out branch contains the Python interface and research notebook.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Activate the environment again whenever opening a new terminal.

### 3. Build the C++ library and Python extension

From the repository root, with `.venv` active:

```bash
cmake -S . -B build-release \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTING=ON \
    -DBUILD_PYTHON_BINDINGS=ON \
    -DPython_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"

cmake --build build-release
```

A Release build is recommended for research calculations. To compile in parallel, append `--parallel 2` (or another suitable job count) to the build command. Eigen-heavy compilation can consume substantial memory.

### 4. Register the Python module

```bash
python scripts/register_python_module.py
python -c "import essential_state as es; print(es.__file__)"
```

The registration script adds the local `build-release` directory to the active virtual environment using a `.pth` file. This is a development installation, not a separately distributed Python package. Keep the build directory in place, and rerun registration after relocating the repository or recreating the environment.

### 5. Run the tests

```bash
ctest --test-dir build-release --output-on-failure
python tests/test_python_bindings.py
```

The reference development build contains 40 CTest entries with Python bindings enabled, including the Python binding suite. Running the Python test script separately displays its individual checks.

### Rebuilding after code changes

```bash
source .venv/bin/activate
cmake --build build-release
ctest --test-dir build-release --output-on-failure
```

Restart running Python processes or Jupyter kernels after rebuilding the compiled extension.

### C++-only installation

The Python interface is optional. To build just the C++ library, examples and tests:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

## Quick start: run the helium notebook

Open [`examples/helium_research.ipynb`](examples/helium_research.ipynb).

**VS Code:** Open the repository in a WSL-connected VS Code window, with the Python and Jupyter extensions installed. Select the repository's `.venv/bin/python` as the notebook kernel, then run all cells.

**JupyterLab:** From the project root, activate the environment and launch:

```bash
source .venv/bin/activate
python -m jupyterlab
```

Open the notebook and select the kernel associated with `.venv`. If the kernel is not listed, register it explicitly:

```bash
python -m ipykernel install --user \
    --name essential-state-solver \
    --display-name "Python (essential-state-solver)"
```

The notebook is the main research example. It defines the physical parameters, continuum grids, interactions, subsystem mapping, propagation stages and observables, then plots populations, photoelectron and fluorescence spectra, entanglement and classical correlations.

It does not require previously generated C++ reference files.

## Minimal Python example: resonant Rabi oscillations

The following example demonstrates a two-state system in a resonant rotating frame. A flat-top pulse drives a Hermitian transition. A custom observable records the excited-state population without storing intermediate wavefunctions.

```python
import numpy as np
import matplotlib.pyplot as plt
import essential_state as es

system = es.PhysicalSystem()
system.add_state("g", 0.0)
system.add_state("e", 0.0)
system.add_channel("g", "g", [])
system.add_channel("e", "e", [])

E0 = 0.1
z = 1.0
Omega = z * E0
T = 2 * np.pi / Omega

pulse = es.LaserPulse(
    es.PulseShape.FlatTop,
    E0=E0, t0=T / 2, tau=2 * T
)
system.add_field("laser", pulse)
system.add_hermitian_interaction(
    "g", "e", z / 2, field_name="laser"
)

simulation = es.Simulation(system)
simulation.set_initial_state("g")
simulation.add_uniform_rk4_stage(system, 0.0, T, 1000)
simulation.set_store_wavefunctions(False)

def excited_population(t, psi, layout):
    return np.array([abs(psi[layout.index("e", [])])**2])

simulation.add_observable(
    es.CustomObservable(
        "excited_population",
        excited_population,
        columns=["P_e"],
        stride=10
    )
)

result = simulation.run()
series = result.observable("excited_population")
t = np.asarray(series.times)

plt.plot(t, series.column("P_e"), label="RK4")
plt.plot(t, np.sin(Omega * t / 2)**2, "--", label="Analytical")
plt.xlabel("Time (a.u.)")
plt.ylabel("Excited-state population")
plt.legend()
plt.show()
```

The analytical excited-state population is $\sin^2(\Omega t/2)$. The numerical example covers one full Rabi cycle, entirely within the flat-top pulse window.

## Python workflow and API overview

| Component | Purpose |
|---|---|
| `PhysicalSystem` | Define internal states, continua, physical channels, fields and interactions. |
| `ContinuumGrid`, `make_symmetric_log_grid` | Define energy grids and quadrature rules. |
| `LaserPulse`, `PulseSequence` | Specify pulse envelopes, peak fields and relative phases. |
| `Simulation` | Configure initial conditions, propagation stages and observations. |
| `SubsystemLayout`, `ChannelMapping`, `AxisMapping` | Embed a physical wavefunction in a tensor-product subsystem basis. |
| `normalize_state`, `reduced_density_matrix` | Condition on a retained state and construct reduced density matrices. |
| `multipartite_measures`, `mixed_state_negativity` | Calculate quantum entanglement measures. |
| `measurement_probabilities`, `classical_correlations` | Calculate measurement-based classical correlations. |
| `SimulationResult` | Access observation times, populations, optional wavefunctions, observables and the final state. |

### Propagation and sampling

Use `add_uniform_rk4_stage(system, start, end, steps)` for laser-driven propagation, or `add_stage(system, start, end, es.PropagationMethod.Analytical)` for supported field-free dynamics. Consecutive stages must share a compatible physical basis and meet at the same time.

The analytical propagator supports the implemented class of static diagonal and non-cascading directional interactions; it is not a general matrix-exponential solver. Use RK4 for other supported Hamiltonians.

`set_observation_times(...)` sets additional observation times. Uniform RK4 stages use their defined time grid; analytical stages can be sampled at nonuniform times, including geometrically spaced delays. Stage boundaries are automatically included in the simulation's observation schedule.

### Observables

Observables are evaluated during propagation. Each has a name, a sampling stride and an optional set of named output columns.

| Factory | Typical output |
|---|---|
| `ChannelSpectrumObservable(name, channel, axis, grid, stride=1)` | One channel's continuum spectrum. |
| `ContinuumSpectrumObservable(system, continuum, stride=1, name="")` | Sum over channels containing the named continuum. |
| `EntanglementObservable(mapping, stride=1, min_population=1e-15, name="entanglement")` | Retained population, bipartition entropies, purities, negativities, logarithmic negativities and their multipartite minima. |
| `ClassicalCorrelationObservable(mapping, groups, stride=1, min_population=1e-15, name="classical_correlations")` | Retained population and measurement-based bipartition mutual information. |
| `CustomObservable(name, callback, columns=[], stride=1, include_boundaries=True)` | User-defined real-valued vector. |

For a configured simulation with an electron continuum and a subsystem mapping:

```python
simulation.add_observable(
    es.ContinuumSpectrumObservable(system, "electron", stride=5)
)
simulation.add_observable(
    es.EntanglementObservable(mapping, stride=10)
)
simulation.add_observable(
    es.ClassicalCorrelationObservable(mapping, groups, stride=10)
)
simulation.set_store_wavefunctions(False)

result = simulation.run()

spectrum = result.observable("electron_spectrum")
Q = result.observable("entanglement")
C = result.observable("classical_correlations")

spectra = np.asarray(spectrum.values)
entropy = Q.column("GME_entropy")
classical = C.column("C_min")
```

`stride` counts simulation observations, not physical time or necessarily integration steps. By default, the start, stage boundaries and final time are also sampled; there are no duplicate evaluations at coinciding boundaries. Set an observable's `include_boundaries` property to `False` before registration for stride-only sampling.

Each result has its own `times` and `values`; use those times for plotting. Named results can be accessed with `.column(name)`. For custom observables, the callback receives `(t, psi, layout)` and should return a one-dimensional real NumPy array of consistent size. Callbacks receive copies of the wavefunction and layout. Avoid modifying the simulation configuration from inside a callback.

`set_store_wavefunctions(False)` prevents intermediate wavefunction storage but retains `result.final_state`. Native observables avoid Python callback overhead. Register observables once per simulation configuration, or use `clear_observables()` before registering again.

## Helium research example

The five-channel model describes neutral helium photoionization, resonant ionic Rabi coupling and spontaneous emission. It is based on Eq. (4) of [doi:10.1088/1361-6633/adf354](https://doi.org/10.1088/1361-6633/adf354).

| Channel | Ionic state | Continuum degrees of freedom |
|---|---|---|
| `g` | Neutral ground state | None |
| `alpha` | Ionic ground state | Electron |
| `beta` | Ionic excited state | Electron |
| `gamma` | Ionic ground state | Electron and photon |
| `delta` | Ionic excited state | Electron and photon |

The laser couples `g → alpha`, `alpha ↔ beta` and `gamma ↔ delta`. Spontaneous emission couples `beta → gamma`; decay of `delta` into the omitted two-photon sector is represented as population loss.

Representative parameters used for the small scientific regression calculations:

| Parameter | Value |
|---|---:|
| Laser photon energy | 1.5 a.u. |
| Peak intensity | 1.246759 × 10¹³ W/cm² |
| First-pulse intensity FWHM | 4 fs |
| Ionization dipole matrix element | 0.502 a.u. |
| Ionic transition dipole matrix element | 0.37323 a.u. |
| Spontaneous decay rate | 7.313498 × 10⁻⁷ a.u. |
| Spontaneous lifetime | 33.07 ps |
| Electron grid points | 41 |
| Photon grid points | 585 |
| Wavefunction dimension | 48,053 |

These are convenient development parameters, not a claim of convergence for all observables. The earlier C++ example used a 44 fs default first pulse; pass the pulse duration explicitly when comparing runs.

### Single-pulse and control-pulse experiments

Change the parameters at the top of the research notebook.

| Experiment | `control_enabled` | `control_ionization` | `post_pulse_lifetimes` |
|---|---|---|---|
| Single pulse with decay | `False` | `False` | `5.0` |
| Ionic rotation only | `True` | `False` | `0.0` |
| Rotation and additional ionization | `True` | `True` | `0.0` |
| Two pulses followed by decay | `True` | As desired | `5.0` |

`control_field_ratio` sets the peak field amplitude relative to the first pulse (not the intensity ratio). `control_area` sets the desired Rabi pulse area in radians, `control_phase` sets the relative phase in radians, and `control_gap_fs` sets the delay between the end of the first propagation window and the start of the control window, not the center-to-center delay. The control duration is calculated from the requested area and amplitude.

The notebook uses RK4 during the non-overlapping laser windows and analytical propagation in the field-free gap and optional post-pulse stage. Geometrically spaced post-pulse observation times resolve early and late decay dynamics without introducing an RK4 time-stepping requirement during analytical propagation.

### Quantum-information analysis

The mapping excludes the neutral ground-state channel and embeds the ionized part into an ion × electron × photon tensor-product basis. Photon index zero represents vacuum; the remaining indices represent discretized one-photon energies.

The entanglement observables describe the normalized **conditional ionized state in the retained basis**, not the entire neutral-plus-ionized state. The retained population is returned separately. When it vanishes or is below the configured threshold, conditional correlation measures are returned as `NaN`.

The notebook's classical measurement groups can distinguish vacuum from one photon without resolving individual photon energies. These classical mutual informations depend on the chosen measurement basis and coarse graining; they are not optimized over all possible measurements.

## C++ examples and reproducible regression data

The compiled `helium_demo` executable provides a standalone C++ implementation and exports populations, spectra and selected wavefunctions to CSV and other result files. Earlier standalone examples and analysis scripts are retained.

A small single-pulse run, from the repository root:

```bash
./build-release/helium_demo 5.0 4 41 101 4.0
```

The arguments are target RK4 step (a.u.), electron bandwidth in units of peak Rabi frequency, electron grid points, the legacy photon-grid point argument, and first-pulse intensity FWHM (fs). The current helium implementation uses a separately specified nonuniform photon grid; the fourth positional argument does not directly set its actual grid size.

To stop at the first pulse end, append `--pulse-end-only`. To reproduce the two control-pulse modes, append `--control 0.5` or `--control-ionization 0.5`. These modes stop at the end of the control pulse.

### Scientific regression notebook

[`examples/helium_python.ipynb`](examples/helium_python.ipynb) is the development and scientific validation notebook. Unlike the clean research notebook, its reference comparisons require generated result files.

The current native-pulse reference calculations can be generated in isolated directories as follows, from the repository root:

```bash
solver="$(realpath build-release/helium_demo)"
ref="$(pwd)/results/refactoring"

mkdir -p "$ref/python_native_reference"
(
    cd "$ref/python_native_reference" || exit 1
    "$solver" 5.0 4 41 101 4.0
)

mkdir -p "$ref/python_native_control_reference/rotation_only"
(
    cd "$ref/python_native_control_reference/rotation_only" || exit 1
    "$solver" 5.0 4 41 101 4.0 --control 0.5
)

mkdir -p "$ref/python_native_control_reference/with_ionization"
(
    cd "$ref/python_native_control_reference/with_ionization" || exit 1
    "$solver" 5.0 4 41 101 4.0 --control-ionization 0.5
)
```

Check the reference directory variables in the regression notebook before running it. The original pre-native-pulse reference data are distinct from these regenerated references. Generated data are excluded from Git. Preserve independent reference data if using them to detect future numerical changes; regenerating references with a modified implementation does not by itself establish correctness.

The regression notebook uses common observation schedules for direct comparisons. For a research run using a different sampling schedule, compare results at common physical times (especially stage boundaries), not entire arrays by index.

## Physical and numerical conventions

- Atomic units are used internally. `es.units.fs_to_au`, `es.units.au_to_fs` and `es.units.atomic_time_to_fs` provide time conversions.
- The Gaussian field envelope is $E(t)=E_0\exp[-2\ln 2\,((t-t_0)/\tau)^2]$, with intensity FWHM $\tau$. In the rotating-wave convention used in helium, the coupling is $zE(t)/2$; the peak field is already included in the pulse.
- Discretized continuum amplitudes contain square roots of quadrature weights, so standard discrete scalar products give probabilities. Spectrum densities remove the appropriate quadrature weights; integrate them using the corresponding grid weights, not a plain sum.
- The state vector can be unnormalized when physical population is lost to omitted channels. Normalization of conditional states is explicit.
- Pure-state entanglement is calculated from Schmidt coefficients. `GME_entropy`, `GME_negativity` and `GME_LN` are the minima over unique nontrivial bipartitions of the conditional pure state. They are not mixed-state convex-roof measures or pairwise entanglement after tracing out another subsystem.
- Classical correlations are Shannon mutual information of specified measurement outcomes. Entropies and logarithmic negativities use base-two logarithms; ordinary negativity is dimensionless.
- Time step, continuum bandwidth, grid resolution, observation sampling and retained basis must be checked for convergence for each scientific quantity of interest.

### Model limitations

The current helium model uses a truncated essential-state basis, the rotating-wave approximation, Markovian ionization and spontaneous-emission depletion, constant spontaneous-emission coupling evaluated at resonance, vacuum and one-photon sectors, finite continuum bandwidths and negligible recoil. Additional emitted photons are omitted from the explicit wavefunction. RK4 does not exactly preserve norm, and finite continua need not reproduce ideal Markovian depletion at all times.

The general solver supports more than this specific model, but it does not automatically establish the physical validity of a chosen Hamiltonian or basis.

## Tests and benchmarks

The automated tests cover dense and sparse propagation, Rabi oscillations, pulse phases and coherent control, directional depletion, continuum discretization, analytical fluorescence, subsystem mappings, reduced states, Bell/GHZ/W-state entanglement, classical correlations, Python bindings, native and custom observables, sampling schedules and registration validation.

The helium implementation has additionally been compared with earlier implementations, analytical results where available and independent NumPy calculations. These regression checks establish agreement for the tested configurations, not universal physical convergence.

Existing benchmark executables can be run after a Release build:

```bash
./build-release/benchmark_rk4
./build-release/benchmark_sparse
./build-release/benchmark_time_dependent_sparse
```

The core includes dense and sparse Eigen representations and a split time-dependent sparse Hamiltonian that avoids reconstructing the full Hamiltonian at every step. Earlier tridiagonal benchmarks showed approximately quadratic dense and linear sparse scaling; performance depends on the Hamiltonian, compiler, grid size and hardware. Production-scale profiling and optimization are future work.

## Repository structure

| Path | Contents |
|---|---|
| `include/` | C++ public headers. |
| `src/` | Numerical propagation, physical systems, observables and quantum-information implementations. |
| `bindings/` | pybind11 interface for the `essential_state` Python module. |
| `examples/` | C++ examples, helium research notebook and regression notebook. |
| `tests/` | C++ unit tests and Python binding tests. |
| `scripts/` | Python analysis, regression utilities and module registration. |
| `benchmarks/` | C++ performance benchmarks. |
| `.github/` | GitHub workflow configuration. |
| `CMakeLists.txt` | Build and test configuration. |
| `requirements.txt` | Python dependencies. |

The local virtual environment, build directories, generated results and Python caches are not part of the source distribution.

## Future development

- Profile and optimize larger continuum calculations and entanglement evaluation.
- Explore parallelization and efficient parameter sweeps.
- Develop compressed mixed-state and pairwise entanglement calculations for large subsystem dimensions.
- Extend physical models, including statistical ensembles and additional emission channels.
- Add structured persistence for simulation results and expand API documentation.
