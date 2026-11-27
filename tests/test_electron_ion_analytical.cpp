
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>

int main()
{
    const double pi = std::acos(-1.0);

    // Same parameters as electron_ion_demo.cpp
    const double E0 = 0.1;
    const double z_ag = 1.0;
    const double z_ba = 4.0;
    const double sigma = 20.0;

    const double VI0 = z_ag * E0 / 2.0;
    const double Omega0 = z_ba * E0;

    const double t_start = -100.0;
    const double t_end = 100.0;
    const double dt = 0.01;

    const int steps = static_cast<int>(
        std::round((t_end - t_start) / dt)
    );

    const double tolerance = 1e-8;

    const std::array<double, 3> energies = {
        -0.15, 0.0, 0.15
    };

    // Shared Gaussian envelope
    const auto envelope = [sigma](double t) {
        const double x = t / sigma;
        return std::exp(-0.5 * x * x);
    };

    // Analytical ground-state amplitude
    const auto ground = [&](double t) {

        const double exponent =
            -0.5 * std::pow(pi, 1.5)
            * VI0 * VI0 * sigma
            * (
                std::erf(t / sigma)
                - std::erf(t_start / sigma)
            );

        return std::exp(exponent);
    };

    // Pulse area from t to t_end
    const auto pulse_area = [&](double t) {

        return Omega0 * sigma * std::sqrt(pi / 2.0)
            * (
                std::erf(t_end / (std::sqrt(2.0) * sigma))
                - std::erf(t / (std::sqrt(2.0) * sigma))
            );
    };

    // Numerical Hamiltonian:
    // ground state + alpha/beta for three energies
    const Eigen::Index N = energies.size();
    const Eigen::Index dimension = 1 + 2 * N;

    SparseHamiltonian H0(dimension, dimension);
    SparseHamiltonian Vion(dimension, dimension);
    SparseHamiltonian Vrabi(dimension, dimension);
    SparseHamiltonian Pground(dimension, dimension);

    for (Eigen::Index k = 0; k < N; ++k) {

        const Eigen::Index ia = 1 + k;
        const Eigen::Index ib = 1 + N + k;

        H0.insert(ia, ia) = energies[k];
        H0.insert(ib, ib) = energies[k];

        Vion.insert(ia, 0) = 1.0;

        Vrabi.insert(ia, ib) = 0.5;
        Vrabi.insert(ib, ia) = 0.5;
    }

    Pground.insert(0, 0) = 1.0;

    H0.makeCompressed();
    Vion.makeCompressed();
    Vrabi.makeCompressed();
    Pground.makeCompressed();

    TimeDependentSparseHamiltonian H(H0);

    // Directional ionization
    H.add_directional_term(
        Vion,
        [VI0, envelope](double t) -> Complex {
            return Complex{VI0 * envelope(t), 0.0};
        }
    );

    // Ionic Rabi coupling
    H.add_term(
        Vrabi,
        [Omega0, envelope](double t) {
            return Omega0 * envelope(t);
        }
    );

    // Effective depletion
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

    // RK4 propagation
    for (int n = 0; n < steps; ++n) {
        const double t = t_start + n * dt;
        psi = rk4_step(psi, t, dt, H);
    }

    // Independent analytical quadrature
    double max_error = 0.0;

    for (Eigen::Index k = 0; k < N; ++k) {

        const double epsilon = energies[k];

        Complex alpha_exact = 0.0;
        Complex beta_exact = 0.0;

        // Trapezoidal integration
        for (int n = 0; n <= steps; ++n) {

            const double t = t_start + n * dt;

            const double weight =
                (n == 0 || n == steps) ? 0.5 : 1.0;

            const double VI = VI0 * envelope(t);
            const double g = ground(t);
            const double theta = pulse_area(t);

            const Complex phase = std::exp(
                Complex{0.0, -epsilon * (t_end - t)}
            );

            alpha_exact += weight * dt
                * Complex{0.0, -1.0}
                * VI * g * phase
                * std::cos(theta / 2.0);

            beta_exact += weight * dt
                * (-VI * g)
                * phase
                * std::sin(theta / 2.0);
        }

        const double error_alpha =
            std::abs(psi(1 + k) - alpha_exact);

        const double error_beta =
            std::abs(psi(1 + N + k) - beta_exact);

        max_error = std::max({
            max_error,
            error_alpha,
            error_beta
        });

        std::cout << "Energy: " << epsilon
                  << " alpha error: " << error_alpha
                  << " beta error: " << error_beta
                  << '\n';
    }

    std::cout << std::scientific
              << std::setprecision(16);

    std::cout << "Maximum amplitude error: "
              << max_error << '\n';

    if (!std::isfinite(max_error) ||
        max_error > tolerance) {

        std::cerr << "Electron-ion analytical test FAILED\n";
        return 1;
    }

    std::cout << "Electron-ion analytical test PASSED\n";
    return 0;
}
