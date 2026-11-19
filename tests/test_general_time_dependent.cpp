
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <complex>
#include <functional>
#include <iostream>

int main()
{
    const int N = 3;
    const int steps = 800;
    const double dt = 0.01;
    const double tolerance = 1e-11;

    // Two independent Gaussian pulses
    const auto pulse1 = [](double t) {
        const double x = (t - 2.0) / 0.5;
        return 2.0 * std::exp(-0.5 * x * x);
    };

    const auto pulse2 = [](double t) {
        const double x = (t - 5.0) / 0.6;
        return 2.0 * std::exp(-0.5 * x * x);
    };

    // Static Hamiltonian
    SparseHamiltonian H0(N, N);
    H0.insert(1, 1) = 0.15;
    H0.insert(2, 2) = 0.35;
    H0.makeCompressed();

    // Coupling between states 0 and 1
    SparseHamiltonian V1(N, N);
    V1.insert(0, 1) = 0.5;
    V1.insert(1, 0) = 0.5;
    V1.makeCompressed();

    // Complex coupling between states 1 and 2
    const Complex coupling = std::polar(0.5, 0.4);

    SparseHamiltonian V2(N, N);
    V2.insert(1, 2) = coupling;
    V2.insert(2, 1) = std::conj(coupling);
    V2.makeCompressed();

    // Construct generalized sparse Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    H.add_term(V1, pulse1);
    H.add_term(V2, pulse2);

    // Equivalent dense Hamiltonian
    const Hamiltonian H0_dense = Hamiltonian(H0);
    const Hamiltonian V1_dense = Hamiltonian(V1);
    const Hamiltonian V2_dense = Hamiltonian(V2);

    std::function<Hamiltonian(double)> H_dense_of_t =
        [&](double t) -> Hamiltonian {
            return H0_dense
                + pulse1(t) * V1_dense
                + pulse2(t) * V2_dense;
        };

    // Initial state |0>
    StateVector psi_dense = StateVector::Zero(N);
    psi_dense(0) = 1.0;

    StateVector psi_sparse = psi_dense;

    // Propagate
    for (int n = 0; n < steps; ++n) {
        const double t = n * dt;

        psi_dense = rk4_step(
            psi_dense, t, dt, H_dense_of_t
        );

        psi_sparse = rk4_step(
            psi_sparse, t, dt, H
        );
    }

    // Compare results
    const double difference =
        (psi_dense - psi_sparse).norm();

    const double norm_error =
        std::abs(psi_sparse.squaredNorm() - 1.0);

    const double excited_population =
        std::norm(psi_sparse(2));

    std::cout << "State difference: "
              << difference << '\n';

    std::cout << "Norm error: "
              << norm_error << '\n';

    std::cout << "Population in state 2: "
              << excited_population << '\n';

    if (!std::isfinite(difference) ||
        !std::isfinite(norm_error) ||
        difference > tolerance ||
        norm_error > 1e-9 ||
        excited_population < 1e-3) {

        std::cerr << "General time-dependent test FAILED\n";
        return 1;
    }

    std::cout << "General time-dependent test PASSED\n";
    return 0;
}
