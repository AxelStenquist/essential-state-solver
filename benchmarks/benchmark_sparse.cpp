
#include "hamiltonian.hpp"
#include "propagator.hpp"

#include <Eigen/Sparse>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
    const int steps = 1000;
    const double dt = 0.001;

    const std::vector<int> sizes = {
        5, 10, 20, 50, 100, 200, 500, 1000
    };

    std::cout << std::setprecision(12);
    std::cout << "N,dense_us,sparse_us,speedup,state_difference\n";

    for (const int N : sizes) {

        // Construct the same Hamiltonian in two formats
        Hamiltonian H_dense = Hamiltonian::Zero(N, N);

        std::vector<Eigen::Triplet<Complex>> entries;
        entries.reserve(3 * N - 2);

        for (int i = 0; i < N; ++i) {

            const double energy = static_cast<double>(i) / N;

            H_dense(i, i) = energy;
            entries.emplace_back(i, i, energy);

            if (i + 1 < N) {
                H_dense(i, i + 1) = 0.1;
                H_dense(i + 1, i) = 0.1;

                entries.emplace_back(i, i + 1, 0.1);
                entries.emplace_back(i + 1, i, 0.1);
            }
        }

        SparseHamiltonian H_sparse(N, N);
        H_sparse.setFromTriplets(
            entries.begin(), entries.end()
        );
        H_sparse.makeCompressed();

        // Identical initial states
        StateVector psi_dense = StateVector::Zero(N);
        psi_dense(0) = 1.0;

        StateVector psi_sparse = psi_dense;

        // Benchmark dense RK4
        const auto start_dense =
            std::chrono::steady_clock::now();

        for (int n = 0; n < steps; ++n) {
            psi_dense = rk4_step(psi_dense, H_dense, dt);
        }

        const auto end_dense =
            std::chrono::steady_clock::now();

        // Benchmark sparse RK4
        const auto start_sparse =
            std::chrono::steady_clock::now();

        for (int n = 0; n < steps; ++n) {
            psi_sparse = rk4_step(
                psi_sparse, H_sparse, dt
            );
        }

        const auto end_sparse =
            std::chrono::steady_clock::now();

        // Convert times to microseconds per step
        const double dense_us =
            std::chrono::duration<double>(
                end_dense - start_dense
            ).count() / steps * 1e6;

        const double sparse_us =
            std::chrono::duration<double>(
                end_sparse - start_sparse
            ).count() / steps * 1e6;

        // Verify that both solutions agree
        const double difference =
            (psi_dense - psi_sparse).norm();

        std::cout << N << ","
                  << dense_us << ","
                  << sparse_us << ","
                  << dense_us / sparse_us << ","
                  << difference << "\n";
    }

    return 0;
}
