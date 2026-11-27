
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
    const std::size_t N = 401;
    const ContinuumGrid grid(-2.0, 2.0, N);

    const Eigen::Index dimension =
        static_cast<Eigen::Index>(1 + 2 * N);

    const double pi = std::acos(-1.0);

    // Laser and atomic parameters
    const double E0 = 0.1;
    const double z_ag = 1.0;
    const double z_ba = 4.0;
    const double sigma = 20.0;

    // Propagation parameters
    const double t_start = -100.0;
    const double t_end = 100.0;
    const double dt = 0.01;

    const int steps = static_cast<int>(
        std::round((t_end - t_start) / dt)
    );

    // Shared Gaussian envelope
    const auto envelope = [sigma](double t) {
        const double x = t / sigma;
        return std::exp(-0.5 * x * x);
    };

    const double VI0 = z_ag * E0 / 2.0;
    const double Omega0 = z_ba * E0;

    // Static Hamiltonian: electron detunings
    SparseHamiltonian H0(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> energies;
    energies.reserve(2 * N);

    for (std::size_t k = 0; k < N; ++k) {

        const Eigen::Index ia =
            static_cast<Eigen::Index>(1 + k);

        const Eigen::Index ib =
            static_cast<Eigen::Index>(1 + N + k);

        const double epsilon = grid.energy(k);

        energies.emplace_back(ia, ia, epsilon);
        energies.emplace_back(ib, ib, epsilon);
    }

    H0.setFromTriplets(energies.begin(), energies.end());

    // Ionization source |g> -> |a,epsilon>
    SparseHamiltonian Vion(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> ion_entries;
    ion_entries.reserve(N);

    for (std::size_t k = 0; k < N; ++k) {
        const Eigen::Index ia =
            static_cast<Eigen::Index>(1 + k);

        ion_entries.emplace_back(
            ia, 0, std::sqrt(grid.weight(k))
        );
    }

    Vion.setFromTriplets(
        ion_entries.begin(), ion_entries.end()
    );

    // Ionic Rabi coupling |a,epsilon> <-> |b,epsilon>
    SparseHamiltonian Vrabi(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> rabi_entries;
    rabi_entries.reserve(2 * N);

    for (std::size_t k = 0; k < N; ++k) {

        const Eigen::Index ia =
            static_cast<Eigen::Index>(1 + k);

        const Eigen::Index ib =
            static_cast<Eigen::Index>(1 + N + k);

        rabi_entries.emplace_back(ia, ib, 0.5);
        rabi_entries.emplace_back(ib, ia, 0.5);
    }

    Vrabi.setFromTriplets(
        rabi_entries.begin(), rabi_entries.end()
    );

    // Ground-state projector
    SparseHamiltonian Pground(dimension, dimension);
    Pground.insert(0, 0) = 1.0;
    Pground.makeCompressed();

    // Construct essential-state Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    // Directional ionization
    H.add_directional_term(
        Vion,
        [VI0, envelope](double t) -> Complex {
            return Complex{VI0 * envelope(t), 0.0};
        }
    );

    // Hermitian ionic Rabi coupling
    H.add_term(
        Vrabi,
        [Omega0, envelope](double t) {
            return Omega0 * envelope(t);
        }
    );

    // Effective ground-state depletion
    H.add_directional_term(
        Pground,
        [VI0, pi, envelope](double t) -> Complex {

            const double VI = VI0 * envelope(t);
            const double Gamma = 2.0 * pi * VI * VI;

            return Complex{0.0, -Gamma / 2.0};
        }
    );

    // Initial state
    StateVector psi = StateVector::Zero(dimension);
    psi(0) = 1.0;

    std::ofstream populations(
        "results/electron_ion_populations.csv"
    );

    if (!populations) {
        std::cerr << "Could not open population output\n";
        return 1;
    }

    populations << std::setprecision(16);
    populations << "time,Pg,Pa,Pb,Ptotal\n";

    // Propagate and record populations
    for (int n = 0; n <= steps; ++n) {

        const double t = t_start + n * dt;

        const double Pg = std::norm(psi(0));

        const double Pa =
            psi.segment(1, N).squaredNorm();

        const double Pb =
            psi.segment(1 + N, N).squaredNorm();

        populations << t << ","
                    << Pg << ","
                    << Pa << ","
                    << Pb << ","
                    << Pg + Pa + Pb << '\n';

        if (n < steps) {
            psi = rk4_step(psi, t, dt, H);
        }
    }

    // Channel-resolved photoelectron spectra
    std::ofstream spectra(
        "results/electron_ion_spectra.csv"
    );

    if (!spectra) {
        std::cerr << "Could not open spectra output\n";
        return 1;
    }

    spectra << std::setprecision(16);
    spectra << "energy,Sa,Sb\n";

    for (std::size_t k = 0; k < N; ++k) {

        const Eigen::Index ia =
            static_cast<Eigen::Index>(1 + k);

        const Eigen::Index ib =
            static_cast<Eigen::Index>(1 + N + k);

        const double weight = grid.weight(k);

        spectra << grid.energy(k) << ","
                << std::norm(psi(ia)) / weight << ","
                << std::norm(psi(ib)) / weight << '\n';
    }

    // Export complex continuum amplitudes
    std::ofstream amplitudes(
        "results/electron_ion_amplitudes.csv"
    );

    if (!amplitudes) {
        std::cerr << "Could not open amplitude output\n";
        return 1;
    }

    amplitudes << std::setprecision(16);

    amplitudes << "energy,alpha_real,alpha_imag,"
               << "beta_real,beta_imag\n";

    for (std::size_t k = 0; k < N; ++k) {

        const Eigen::Index ia =
            static_cast<Eigen::Index>(1 + k);

        const Eigen::Index ib =
            static_cast<Eigen::Index>(1 + N + k);

        // Convert weighted discrete amplitudes
        // back to energy-normalized continuum amplitudes
        const double sqrt_weight =
            std::sqrt(grid.weight(k));

        const Complex alpha = psi(ia) / sqrt_weight;
        const Complex beta = psi(ib) / sqrt_weight;

        amplitudes << grid.energy(k) << ","
                   << alpha.real() << ","
                   << alpha.imag() << ","
                   << beta.real() << ","
                   << beta.imag() << '\n';
    }


    std::cout << std::scientific
              << std::setprecision(12);

    std::cout << "Electron-ion simulation completed\n";
    std::cout << "Ground population: "
              << std::norm(psi(0)) << '\n';

    std::cout << "Ionic ground population: "
              << psi.segment(1, N).squaredNorm() << '\n';

    std::cout << "Ionic excited population: "
              << psi.segment(1 + N, N).squaredNorm() << '\n';

    std::cout << "Total population: "
              << psi.squaredNorm() << '\n';

    return 0;
}
