
#include "continuum_grid.hpp"
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
    const std::size_t N = 401;
    const ContinuumGrid grid(-5.0, 5.0, N);

    const Eigen::Index dimension =
        static_cast<Eigen::Index>(N + 1);

    const double E0 = 0.1;
    const double d0 = 1.0;
    const double sigma = 2.0;
    const double pi = std::acos(-1.0);

    const double t_start = -10.0;
    const double dt = 0.01;
    const int steps = 2000;

    // Gaussian field
    const auto field = [E0, sigma](double t) {
        const double x = t / sigma;
        return E0 * std::exp(-0.5 * x * x);
    };

    // Static continuum Hamiltonian
    SparseHamiltonian H0(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> energies;
    energies.reserve(N);

    for (std::size_t k = 0; k < N; ++k) {
        const Eigen::Index index =
            static_cast<Eigen::Index>(k + 1);

        energies.emplace_back(
            index, index, grid.energy(k)
        );
    }

    H0.setFromTriplets(energies.begin(), energies.end());

    // Directional ground-to-continuum matrix
    SparseHamiltonian V(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> couplings;
    couplings.reserve(N);

    for (std::size_t k = 0; k < N; ++k) {
        const Eigen::Index index =
            static_cast<Eigen::Index>(k + 1);

        const double coupling =
            0.5 * d0 * std::sqrt(grid.weight(k));

        couplings.emplace_back(index, 0, coupling);
    }

    V.setFromTriplets(couplings.begin(), couplings.end());

    // Ground-state projector
    SparseHamiltonian P_ground(dimension, dimension);
    P_ground.insert(0, 0) = 1.0;
    P_ground.makeCompressed();

    // Hermitian Hamiltonian
    TimeDependentSparseHamiltonian H_herm(H0);

    H_herm.add_complex_term(
        V,
        [field](double t) -> Complex {
            return Complex{field(t), 0.0};
        }
    );

    // Effective non-Hermitian Hamiltonian
    TimeDependentSparseHamiltonian H_nonherm(H0);

    H_nonherm.add_directional_term(
        V,
        [field](double t) -> Complex {
            return Complex{field(t), 0.0};
        }
    );

    H_nonherm.add_directional_term(
        P_ground,
        [field, d0, pi](double t) -> Complex {
            const double E = field(t);
            const double Gamma =
                0.5 * pi * d0 * d0 * E * E;

            return Complex{0.0, -Gamma / 2.0};
        }
    );

    // Identical initial states
    StateVector psi_herm = StateVector::Zero(dimension);
    psi_herm(0) = 1.0;

    StateVector psi_nonherm = psi_herm;

    double max_herm_norm_error = 0.0;
    double max_nonherm_norm_error = 0.0;

    // Propagate both models
    for (int n = 0; n <= steps; ++n) {
        const double t = t_start + n * dt;

        max_herm_norm_error = std::max(
            max_herm_norm_error,
            std::abs(psi_herm.squaredNorm() - 1.0)
        );

        max_nonherm_norm_error = std::max(
            max_nonherm_norm_error,
            std::abs(psi_nonherm.squaredNorm() - 1.0)
        );

        if (n < steps) {
            psi_herm = rk4_step(
                psi_herm, t, dt, H_herm
            );

            psi_nonherm = rk4_step(
                psi_nonherm, t, dt, H_nonherm
            );
        }
    }

    // Final populations
    const double Pion_herm =
        psi_herm.tail(dimension - 1).squaredNorm();

    const double Pion_nonherm =
        psi_nonherm.tail(dimension - 1).squaredNorm();

    const double yield_difference =
        std::abs(Pion_herm - Pion_nonherm);

    // Compare energy-resolved spectra
    double max_spectral_difference = 0.0;

    // Integrated spectrum (trapezoidal weights)
    double integrated_herm = 0.0;
    double integrated_nonherm = 0.0;

    for (std::size_t k = 0; k < N; ++k) {
        const Eigen::Index index =
            static_cast<Eigen::Index>(k + 1);

        const double weight = grid.weight(k);

        const double spectrum_herm =
            std::norm(psi_herm(index)) / weight;

        const double spectrum_nonherm =
            std::norm(psi_nonherm(index)) / weight;

        max_spectral_difference = std::max(
            max_spectral_difference,
            std::abs(spectrum_herm - spectrum_nonherm)
        );

        integrated_herm += weight * spectrum_herm;
        integrated_nonherm += weight * spectrum_nonherm;
    }

    const double spectrum_integral_error =
        std::max(
            std::abs(integrated_herm - Pion_herm),
            std::abs(integrated_nonherm - Pion_nonherm)
        );

    std::cout << std::scientific
              << std::setprecision(12);

    std::cout << "Hermitian ionization yield: "
              << Pion_herm << '\n';

    std::cout << "Non-Hermitian ionization yield: "
              << Pion_nonherm << '\n';

    std::cout << "Yield difference: "
              << yield_difference << '\n';

    std::cout << "Maximum Hermitian norm error: "
              << max_herm_norm_error << '\n';

    std::cout << "Maximum non-Hermitian norm deviation: "
              << max_nonherm_norm_error << '\n';

    std::cout << "Maximum spectral difference: "
              << max_spectral_difference << '\n';

    std::cout << "Spectrum integration error: "
              << spectrum_integral_error << '\n';

    // Numerical and physical tolerances
    const double herm_norm_tolerance = 1e-8;
    const double yield_tolerance = 1e-4;
    const double spectrum_tolerance = 1e-4;
    const double integration_tolerance = 1e-12;

    const bool valid =
        std::isfinite(yield_difference) &&
        std::isfinite(max_herm_norm_error) &&
        std::isfinite(max_nonherm_norm_error) &&
        std::isfinite(max_spectral_difference) &&
        std::isfinite(spectrum_integral_error);

    if (!valid ||
        max_herm_norm_error > herm_norm_tolerance ||
        yield_difference > yield_tolerance ||
        max_spectral_difference > spectrum_tolerance ||
        spectrum_integral_error > integration_tolerance) {

        std::cerr << "Ionization model comparison FAILED\n";
        return 1;
    }

    std::cout << "Ionization model comparison PASSED\n";
    return 0;
}
