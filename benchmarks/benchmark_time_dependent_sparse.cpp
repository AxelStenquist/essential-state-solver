
#include "propagator.hpp"

#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>

int main()
{
    const int steps = 500;
    const double dt = 0.01;

    const double Omega0 = 0.8;
    const double t0 = 2.5;
    const double sigma = 0.6;

    const std::vector<int> sizes = {
        20, 50, 100, 200, 500, 1000
    };

    const int repetitions = 7;

    // Return the median of an odd number of measurements
    const auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    std::cout << std::setprecision(12);
    std::cout << "N,rebuild_us,split_us,speedup,state_difference\n";

    for (const int N : sizes) {

        // Gaussian laser pulse
        const auto Omega = [=](double t) {
            const double x = (t - t0) / sigma;
            return Omega0 * std::exp(-0.5 * x * x);
        };

        // Method 1: Reconstruct the sparse Hamiltonian
        std::function<SparseHamiltonian(double)> H_of_t =
            [=](double t) {

                std::vector<Eigen::Triplet<Complex>> entries;
                entries.reserve(3 * N - 2);

                const double coupling = Omega(t) / 2.0;

                for (int i = 0; i < N; ++i) {
                    const double energy =
                        0.04 * static_cast<double>(i) / N;

                    entries.emplace_back(i, i, energy);

                    if (i + 1 < N) {
                        entries.emplace_back(i, i + 1, coupling);
                        entries.emplace_back(i + 1, i, coupling);
                    }
                }

                SparseHamiltonian H(N, N);
                H.setFromTriplets(entries.begin(), entries.end());
                H.makeCompressed();

                return H;
            };

        // Method 2: Construct H0 and V only once
        SparseHamiltonian H0(N, N);
        SparseHamiltonian V(N, N);

        std::vector<Eigen::Triplet<Complex>> energies;
        std::vector<Eigen::Triplet<Complex>> couplings;

        for (int i = 0; i < N; ++i) {
            const double energy =
                0.04 * static_cast<double>(i) / N;

            energies.emplace_back(i, i, energy);

            if (i + 1 < N) {
                couplings.emplace_back(i, i + 1, 0.5);
                couplings.emplace_back(i + 1, i, 0.5);
            }
        }

        H0.setFromTriplets(energies.begin(), energies.end());
        V.setFromTriplets(couplings.begin(), couplings.end());

        H0.makeCompressed();
        V.makeCompressed();

        const std::function<double(double)> omega_of_t = Omega;

        // Identical initial states
        StateVector initial = StateVector::Ones(N);
        initial.normalize();


        std::vector<double> rebuild_times;
        std::vector<double> split_times;

        rebuild_times.reserve(repetitions);
        split_times.reserve(repetitions);

        // Measure one complete propagation using rebuilt matrices
        const auto measure_rebuild = [&](StateVector& psi) {

            const auto start = std::chrono::steady_clock::now();

            for (int n = 0; n < steps; ++n) {
                const double t = n * dt;
                psi = rk4_step(psi, t, dt, H_of_t);
            }

            const auto end = std::chrono::steady_clock::now();

            return std::chrono::duration<double>(
                end - start
            ).count() / steps * 1e6;
        };

        // Measure one complete propagation using the split Hamiltonian
        const auto measure_split = [&](StateVector& psi) {

            const auto start = std::chrono::steady_clock::now();

            for (int n = 0; n < steps; ++n) {
                const double t = n * dt;
                psi = rk4_step_split_sparse(
                    psi, t, dt, H0, V, omega_of_t
                );
            }

            const auto end = std::chrono::steady_clock::now();

            return std::chrono::duration<double>(
                end - start
            ).count() / steps * 1e6;
        };

        double difference = 0.0;

        // First repetition is a warm-up; the following seven are measured
        for (int r = 0; r <= repetitions; ++r) {

            // Always start with identical initial states
            StateVector psi_rebuild = initial;
            StateVector psi_split = initial;

            double rebuild_us;
            double split_us;

            // Alternate execution order to reduce systematic bias
            if (r % 2 == 0) {
                rebuild_us = measure_rebuild(psi_rebuild);
                split_us = measure_split(psi_split);
            } else {
                split_us = measure_split(psi_split);
                rebuild_us = measure_rebuild(psi_rebuild);
            }

            difference = (psi_rebuild - psi_split).norm();

            if (!std::isfinite(difference) || difference > 1e-11) {
                std::cerr << "Dense/sparse solutions disagree\n";
                return 1;
            }

            // Discard the warm-up
            if (r > 0) {
                rebuild_times.push_back(rebuild_us);
                split_times.push_back(split_us);
            }
        }

        const double rebuild_us = median(rebuild_times);
        const double split_us = median(split_times);

        std::cout << N << ","
                << rebuild_us << ","
                << split_us << ","
                << rebuild_us / split_us << ","
                << difference << '\n';

    }

    return 0;
}
