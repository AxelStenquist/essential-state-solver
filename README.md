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