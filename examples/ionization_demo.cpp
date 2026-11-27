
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

    // Total number of states: ground + continuum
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

    // Static Hamiltonian: continuum detunings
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
    H0.makeCompressed();

    // Directional coupling matrix |epsilon_k><g|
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

    // Construct time-dependent Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    H.add_complex_term(
        V,
        [E0, sigma](double t) -> Complex {

            const double x = t / sigma;

            return Complex{
                E0 * std::exp(-0.5 * x * x),
                0.0
            };
        }
    );

    // Initial state |g>
    StateVector psi = StateVector::Zero(dimension);
    psi(0) = 1.0;

    // Output population dynamics
    std::ofstream populations(
        "results/ionization_populations.csv"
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
        "results/photoelectron_spectrum.csv"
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

    std::cout << "Ionization simulation completed\n";
    std::cout << "Final ground population: "
              << std::norm(psi(0)) << '\n';

    std::cout << "Final ionized population: "
              << psi.tail(dimension - 1).squaredNorm()
              << '\n';

    std::cout << "Total population: "
              << psi.squaredNorm() << '\n';

    return 0;
}
