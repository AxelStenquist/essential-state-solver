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