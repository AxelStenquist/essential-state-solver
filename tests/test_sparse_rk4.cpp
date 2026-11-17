
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iostream>
#include <vector>
#include <iomanip>

int main()
{
    const int N = 32;
    const int steps = 500;
    const double dt = 0.01;
    const double state_tolerance = 1e-11;
    const double norm_tolerance = 1e-9;

    // Construct identical dense and sparse Hamiltonians
    Hamiltonian H_dense = Hamiltonian::Zero(N, N);

    std::vector<Eigen::Triplet<Complex>> entries;
    entries.reserve(3 * N - 2);

    const Complex coupling{0.15, 0.07};

    for (int i = 0; i < N; ++i) {

        const double energy = 0.04 * i;

        H_dense(i, i) = energy;
        entries.emplace_back(i, i, energy);

        if (i + 1 < N) {
            H_dense(i, i + 1) = coupling;
            H_dense(i + 1, i) = std::conj(coupling);

            entries.emplace_back(i, i + 1, coupling);
            entries.emplace_back(i + 1, i, std::conj(coupling));
        }
    }

    SparseHamiltonian H_sparse(N, N);
    H_sparse.setFromTriplets(
        entries.begin(), entries.end()
    );
    H_sparse.makeCompressed();

    // Normalized superposition involving every state
    StateVector psi_dense = StateVector::Ones(N);
    psi_dense.normalize();

    StateVector psi_sparse = psi_dense;

    // Propagate using both implementations
    for (int n = 0; n < steps; ++n) {
        psi_dense = rk4_step(psi_dense, H_dense, dt);
        psi_sparse = rk4_step(psi_sparse, H_sparse, dt);
    }

    // Compare final states
    const double difference =
        (psi_dense - psi_sparse).norm();

    const double norm_dense = psi_dense.squaredNorm();
    const double norm_sparse = psi_sparse.squaredNorm();
        
    std::cout << std::scientific << std::setprecision(16);

    std::cout << "State difference: " << difference << '\n';
    std::cout << "Dense norm - 1: " << norm_dense - 1.0 << '\n';
    std::cout << "Sparse norm - 1: " << norm_sparse - 1.0 << '\n';

    if (difference > state_tolerance ||
        std::abs(norm_dense - 1.0) > norm_tolerance ||
        std::abs(norm_sparse - 1.0) > norm_tolerance) {

        std::cerr << "Sparse RK4 test FAILED\n";
        return 1;
    }

    std::cout << "Sparse RK4 test PASSED\n";
    return 0;
}
