# Essential state solver 

A C++ numerical solver for time dependent essential-state systems in atomic physics. 

## Goals

- Solve the time-dependent Schrödinger equation for coupled states.
- Support Hermitian and non-Hermitian Hamiltonians.
- Implement and compare numerical integration methods.
- Analyze and visualize simulation results using Python.

## Technologies

C++, CMake, Git, Python, and GitHub Actions.

## Requirements

The C++ solver requires:

- A C++17-compatible compiler (such as GCC or Clang)
- CMake
- Eigen3 (for complex vectors and matrices)

Python 3 and the packages in `requirements.txt` are needed for plotting and analysis.

### Installing dependencies on Ubuntu / WSL

```bash
sudo apt update
sudo apt install build-essential cmake libeigen3-dev
```

## Building and testing

From the project root:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

The test suite checks the numerical propagators,
Hamiltonian construction, laser pulses, and
coherent-control simulations.

## Dense and sparse Hamiltonians

The solver supports two Hamiltonian representations using Eigen:

- **Dense:** `Eigen::MatrixXcd`, suitable for small systems or Hamiltonians with many nonzero couplings.
- **Sparse:** `Eigen::SparseMatrix`, suitable for large systems with relatively few nonzero couplings.

Both representations support time-independent RK4 propagation through overloaded `rk4_step()` functions.

### Performance benchmarks

Benchmark executables are available in the `benchmarks/` directory.

Run the dense-versus-sparse benchmark using:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
./build-release/benchmark_sparse
```

For a tridiagonal Hamiltonian, the measured computational scaling was approximately:

- Dense RK4: \(O(N^2)\)
- Sparse RK4: \(O(N)\)

At 1,000 states, the sparse implementation was approximately 92 times faster in one benchmark run. Performance depends on hardware, compiler optimizations, and Hamiltonian structure.

The test suite also verifies agreement between the dense and sparse propagators. 

## Generalized time-dependent sparse Hamiltonians

The solver supports Hamiltonians of the form

\[
H(t)=H_0+\sum_j f_j(t)V_j+
\sum_k\left[\Omega_k(t)W_k+\Omega_k^*(t)W_k^\dagger\right].
\]

Here:

- \(H_0\) is the time-independent Hamiltonian.
- \(f_j(t)\) are real-valued time-dependent coefficients.
- \(V_j\) are fixed coupling matrices.
- \(\Omega_k(t)\) are complex-valued time-dependent coefficients.
- \(W_k\) are directional coupling matrices.

The `TimeDependentSparseHamiltonian` class evaluates \(H(t)|\psi\rangle\) without constructing the full time-dependent Hamiltonian at every integration step.

### Features

- Sparse time-dependent RK4 propagation.
- Multiple independently controlled laser couplings.
- Complex Rabi frequencies and phase-sensitive coherent control.
- Hermitian contributions from directional complex couplings.
- Three-state closed-loop coherent-control simulations.

The user must ensure that the static Hamiltonian and real-coefficient coupling matrices are Hermitian when unitary dynamics are intended.

### Numerical validation

The automated test suite verifies:

- Agreement between dense and sparse propagation.
- Analytical Rabi oscillations.
- Phase-sensitive coherent control.
- Probability conservation for Hermitian Hamiltonians.
- Invariance under arbitrary rephasing of basis states.

### Performance

For a tridiagonal sparse Hamiltonian with 1,000 states, the split-Hamiltonian approach was approximately 4.6 times faster than reconstructing the sparse matrix at every time step in our benchmark.

Performance depends on the system size, Hamiltonian structure, and hardware.

## Essential-state dynamics

The solver supports time-dependent quantum dynamics in discrete and continuum state spaces, including photoionization, resonant ionic transitions and spontaneous emission.

### Implemented functionality

- Dense and sparse Hamiltonian representations.
- Fourth-order Runge–Kutta time propagation.
- Time-dependent complex couplings.
- Hermitian and non-Hermitian Hamiltonians.
- Directional couplings and effective population depletion.
- Uniform, nonuniform and logarithmic continuum energy grids.
- Quadrature-weighted continuum amplitudes.
- Analytical field-free propagation.

### Physical helium example

The `helium_demo` example implements a five-channel essential-state model describing:

- Photoionization of neutral helium.
- Resonant Rabi coupling between the ionic ground and excited states.
- Spontaneous emission into a photon continuum.
- Correlations between the photoelectron, ion and fluorescence photon.

The model is based on Eq. (4) of [doi:10.1088/1361-6633/adf354](https://doi.org/10.1088/1361-6633/adf354).

The reference physical parameters are:

| Parameter | Value |
|---|---:|
| Laser photon energy | 1.5 a.u. |
| Peak intensity | 1.246759 × 10¹³ W/cm² |
| Intensity FWHM | 44 fs |
| Ionization dipole matrix element | 0.502 a.u. |
| Ionic transition dipole matrix element | 0.37323 a.u. |
| Spontaneous decay rate | 7.3135 × 10⁻⁷ a.u. |
| Spontaneous lifetime | 33.07 ps |

The propagation is divided into two stages:

1. Numerical RK4 propagation during the laser interaction.
2. Analytical field-free propagation during spontaneous decay.

This separation enables simulations covering both femtosecond laser interactions and picosecond spontaneous-emission dynamics without requiring prohibitively small time steps throughout the entire simulation.

### Observables and analysis

The solver exports:

- Time-dependent channel populations.
- Channel-resolved photoelectron spectra.
- Fluorescence spectra.
- Time-resolved fluorescence spectra.
- Joint electron–photon spectra.
- Complete complex wavefunctions at selected observation times.

Complex continuum amplitudes are stored with the square roots of their quadrature weights incorporated into the state vector. This allows normalization, scalar products and subsequent reduced density matrix calculations to use standard discrete linear algebra.

Python scripts for visualization and analysis are provided in the `scripts/` directory.

### Numerical validation

The automated test suite contains 28 tests covering propagation, Hamiltonian construction, laser fields, continuum discretization and analytical reference solutions.

The physical helium example has additionally been investigated with respect to time-step, continuum bandwidth and energy-grid resolution.

### Current approximations

The current electron–ion–photon model employs:

- A truncated essential-state basis.
- The rotating-wave approximation.
- Markovian ionization and spontaneous-emission depletion.
- A constant spontaneous-emission coupling evaluated at resonance.
- A photon Hilbert space restricted to vacuum and single-photon states.
- Finite electron and photon continuum bandwidths.
- Negligible recoil.

Population loss into omitted two-photon states is monitored separately.

Long-time continuum integration errors can arise from the finite resolution of rapidly oscillating spectral contributions. Convergence should be established for each observable of interest.