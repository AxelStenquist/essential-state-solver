
#include "continuum_grid.hpp"
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
    // Continuum grid
    const std::size_t N = 1601;
    const ContinuumGrid grid(-5.0, 5.0, N);

    const Eigen::Index dimension =
        static_cast<Eigen::Index>(N + 1);

    // Laser parameters
    const double E0 = 0.1;
    const double d0 = 1.0;
    const double sigma = 2.0;

    // Propagation parameters
    const double t_start = -10.0;
    const double t_end = 10.0;
    const double dt = 0.01;

    const int steps = static_cast<int>(
        std::round((t_end - t_start) / dt)
    );

    // Gaussian electric-field envelope
    const auto field = [E0, sigma](double t) {
        const double x = t / sigma;
        return E0 * std::exp(-0.5 * x * x);
    };

    // Static Hamiltonian:
    // continuum energies, ground-state energy = 0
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

    H0.setFromTriplets(
        energies.begin(), energies.end()
    );

    H0.makeCompressed();

    // Directional continuum source:
    // |g> -> |epsilon_k>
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

    V.setFromTriplets(
        couplings.begin(), couplings.end()
    );

    V.makeCompressed();

    // Ground-state depletion operator |g><g|
    SparseHamiltonian P_ground(dimension, dimension);

    P_ground.insert(0, 0) = 1.0;
    P_ground.makeCompressed();

    // Construct effective non-Hermitian Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    // One-way continuum source
    H.add_directional_term(
        V,
        [field](double t) -> Complex {
            return Complex{field(t), 0.0};
        }
    );

    // Effective ground-state depletion
    H.add_directional_term(
        P_ground,
        [field, d0](double t) -> Complex {

            const double E = field(t);

            const double Gamma =
                0.5 * std::acos(-1.0) * d0 * d0 * E * E;

            return Complex{0.0, -Gamma / 2.0};
        }
    );

    // Initial state |g>
    StateVector psi = StateVector::Zero(dimension);
    psi(0) = 1.0;

    // Output population dynamics
    std::ofstream populations(
        "results/nonhermitian_populations.csv"
    );

    if (!populations) {
        std::cerr << "Could not open population output\n";
        return 1;
    }

    populations << std::setprecision(16);
    populations << "time,Pg,Pion,Ptotal\n";

    // Propagate
    for (int n = 0; n <= steps; ++n) {

        const double t = t_start + n * dt;

        const double Pg = std::norm(psi(0));

        const double Pion =
            psi.tail(dimension - 1).squaredNorm();

        populations << t << ","
                    << Pg << ","
                    << Pion << ","
                    << Pg + Pion << '\n';

        if (n < steps) {
            psi = rk4_step(psi, t, dt, H);
        }
    }

    // Output photoelectron spectrum
    std::ofstream spectrum(
        "results/nonhermitian_spectrum.csv"
    );

    if (!spectrum) {
        std::cerr << "Could not open spectrum output\n";
        return 1;
    }

    spectrum << std::setprecision(16);
    spectrum << "energy,spectrum\n";

    for (std::size_t k = 0; k < N; ++k) {

        const double spectrum_value =
            std::norm(psi(static_cast<Eigen::Index>(k + 1)))
            / grid.weight(k);

        spectrum << grid.energy(k) << ","
                 << spectrum_value << '\n';
    }

    const double Pg = std::norm(psi(0));
    const double Pion =
        psi.tail(dimension - 1).squaredNorm();

    std::cout << std::setprecision(12);

    std::cout << "Non-Hermitian ionization completed\n";
    std::cout << "Ground population: " << Pg << '\n';
    std::cout << "Ionized population: " << Pion << '\n';
    std::cout << "Total population: " << Pg + Pion << '\n';
    std::cout << "Norm error: " << Pg + Pion - 1.0 << '\n';

    return 0;
}
