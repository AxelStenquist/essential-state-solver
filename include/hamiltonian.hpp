#pragma once

#include <Eigen/Dense>
#include <complex>
#include <Eigen/Sparse>

// Complex number type
using Complex = std::complex<double>;

// Quantum state vector
using StateVector = Eigen::VectorXcd;

// Hamiltonian matrix
using Hamiltonian = Eigen::MatrixXcd;

// Sparse Hamiltonian matrix
using SparseHamiltonian = Eigen::SparseMatrix<Complex>;

// Calculate H * psi
StateVector apply_hamiltonian(
    const Hamiltonian& H,
    const StateVector& psi
);