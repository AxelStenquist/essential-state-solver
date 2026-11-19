
#include "propagator.hpp"

#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
    const int N = 32;

    const double dt = 0.01;
    const int steps = 500;

    const double Omega0 = 0.8;
    const double t0 = 2.5;
    const double sigma = 0.6;

    const double state_tolerance = 1e-11;
    const double norm_tolerance = 1e-8;

    // Gaussian Rabi-frequency envelope
    const auto Omega = [=](double t) {
        const double x = (t - t0) / sigma;
        return Omega0 * std::exp(-0.5 * x * x);
    };

    // Time-dependent dense Hamiltonian
    std::function<Hamiltonian(double)> H_dense_of_t =
        [=](double t) {

            Hamiltonian H = Hamiltonian::Zero(N, N);

            const double coupling = Omega(t) / 2.0;

            for (int i = 0; i < N; ++i) {

                H(i, i) = 0.04 * i;

                if (i + 1 < N) {
                    H(i, i + 1) = coupling;
                    H(i + 1, i) = coupling;
                }
            }

            return H;
        };

    // Time-dependent sparse Hamiltonian
    std::function<SparseHamiltonian(double)> H_sparse_of_t =
        [=](double t) {

            std::vector<Eigen::Triplet<Complex>> entries;
            entries.reserve(3 * N - 2);

            const double coupling = Omega(t) / 2.0;

            for (int i = 0; i < N; ++i) {

                entries.emplace_back(i, i, 0.04 * i);

                if (i + 1 < N) {
                    entries.emplace_back(i, i + 1, coupling);
                    entries.emplace_back(i + 1, i, coupling);
                }
            }

            SparseHamiltonian H(N, N);

            H.setFromTriplets(
                entries.begin(), entries.end()
            );

            H.makeCompressed();

            return H;
        };

    
    // Construct the time-independent matrices H0 and V
    SparseHamiltonian H0(N, N);
    SparseHamiltonian V(N, N);

    std::vector<Eigen::Triplet<Complex>> energies;
    std::vector<Eigen::Triplet<Complex>> couplings;

    for (int i = 0; i < N; ++i) {

        energies.emplace_back(i, i, 0.04 * i);

        if (i + 1 < N) {
            couplings.emplace_back(i, i + 1, 0.5);
            couplings.emplace_back(i + 1, i, 0.5);
        }
    }

    H0.setFromTriplets(energies.begin(), energies.end());
    V.setFromTriplets(couplings.begin(), couplings.end());

    H0.makeCompressed();
    V.makeCompressed();


    // Normalized initial superposition
    StateVector psi_dense = StateVector::Ones(N);
    psi_dense.normalize();

    StateVector psi_sparse = psi_dense;
    StateVector psi_split = psi_dense;

    const std::function<double(double)> omega_of_t = Omega;

    // Propagate all three systems    
    for (int n = 0; n < steps; ++n) {

        const double t = n * dt;

        psi_dense = rk4_step(
            psi_dense, t, dt, H_dense_of_t
        );

        psi_sparse = rk4_step(
            psi_sparse, t, dt, H_sparse_of_t
        );

        psi_split = rk4_step_split_sparse(
            psi_split, t, dt, H0, V, omega_of_t
        );
    }

    // Compare results
    const double difference =
        (psi_dense - psi_sparse).norm();

    const double norm_dense = psi_dense.squaredNorm();
    const double norm_sparse = psi_sparse.squaredNorm();

    std::cout << std::scientific << std::setprecision(16);

    std::cout << "State difference: "
              << difference << '\n';

    std::cout << "Dense norm - 1: "
              << norm_dense - 1.0 << '\n';

    std::cout << "Sparse norm - 1: "
              << norm_sparse - 1.0 << '\n';

    const double split_difference =
        (psi_dense - psi_split).norm();

    const double norm_split = psi_split.squaredNorm();

    std::cout << "Split sparse state difference: "
            << split_difference << '\n';

    std::cout << "Split sparse norm - 1: "
            << norm_split - 1.0 << '\n';

    if (!std::isfinite(difference) ||
        !std::isfinite(norm_dense) ||
        !std::isfinite(norm_sparse) ||
        difference > state_tolerance ||
        std::abs(norm_dense - 1.0) > norm_tolerance ||
        std::abs(norm_sparse - 1.0) > norm_tolerance ||
        !std::isfinite(split_difference) ||
        !std::isfinite(norm_split) ||
        split_difference > state_tolerance ||
        std::abs(norm_split - 1.0) > norm_tolerance){

        std::cerr << "Time-dependent sparse RK4 test FAILED\n";
        return 1;
    }

    std::cout << "Time-dependent sparse RK4 test PASSED\n";

    return 0;
}
