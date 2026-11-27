
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <algorithm>

int main()
{
    const double pi = std::acos(-1.0);

    // Physical parameters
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

    const double tolerance = 1e-10;

    // Gaussian laser field
    const auto field = [E0, sigma](double t) {
        const double x = t / sigma;
        return E0 * std::exp(-0.5 * x * x);
    };

    // Static Hamiltonian
    SparseHamiltonian H0(1, 1);

    // Projector onto the ground state
    SparseHamiltonian P_ground(1, 1);
    P_ground.insert(0, 0) = 1.0;
    P_ground.makeCompressed();

    // Construct effective non-Hermitian Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    H.add_directional_term(
        P_ground,
        [field, d0, pi](double t) -> Complex {

            const double E = field(t);

            const double Gamma =
                0.5 * pi * d0 * d0 * E * E;

            return Complex{0.0, -Gamma / 2.0};
        }
    );

    // Initial state
    StateVector psi = StateVector::Zero(1);
    psi(0) = 1.0;

    double max_error = 0.0;

    // Propagate and compare at every time step
    for (int n = 0; n <= steps; ++n) {

        const double t = t_start + n * dt;

        // Numerical ground-state population
        const double P_numerical = std::norm(psi(0));

        // Analytical ground-state population
        const double exponent =
            -std::pow(pi, 1.5) / 4.0
            * d0 * d0 * E0 * E0 * sigma
            * (
                std::erf(t / sigma)
                - std::erf(t_start / sigma)
            );

        const double P_exact = std::exp(exponent);

        const double error =
            std::abs(P_numerical - P_exact);

        max_error = std::max(max_error, error);

        if (n < steps) {
            psi = rk4_step(psi, t, dt, H);
        }
    }

    std::cout << std::scientific
              << std::setprecision(16);

    std::cout << "Maximum population error: "
              << max_error << '\n';

    if (!std::isfinite(max_error) ||
        max_error > tolerance) {

        std::cerr << "Analytical depletion test FAILED\n";
        return 1;
    }

    std::cout << "Analytical depletion test PASSED\n";
    return 0;
}
