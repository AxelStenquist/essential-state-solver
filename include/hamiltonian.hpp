
#pragma once

#include <complex>
#include <vector>

using Complex = std::complex<double>;
using StateVector = std::vector<Complex>;

// A matrix represented as a vector of rows
using Hamiltonian = std::vector<StateVector>;

// Calculate H * psi
StateVector apply_hamiltonian(
    const Hamiltonian& H,
    const StateVector& psi
);
