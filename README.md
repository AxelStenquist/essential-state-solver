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

