
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>

int main()
{
    const double Gamma = 0.4;
    const double g = 0.3;

    const double dt = 0.01;
    const int steps = 500;
    const double tolerance = 1e-9;

    // Static non-Hermitian Hamiltonian
    SparseHamiltonian H0(2, 2);

    H0.insert(0, 0) = Complex{0.0, -Gamma / 2.0};
    H0.makeCompressed();

    // Directional coupling |0> -> |1>
    SparseHamiltonian V(2, 2);

    V.insert(1, 0) = 1.0;
    V.makeCompressed();

    TimeDependentSparseHamiltonian H(H0);

    H.add_directional_term(
        V,
        [g](double) -> Complex {
            return Complex{g, 0.0};
        }
    );

    // Initial state |0>
    StateVector psi = StateVector::Zero(2);
    psi(0) = 1.0;

    // Propagate
    for (int n = 0; n < steps; ++n) {
        const double t = n * dt;
        psi = rk4_step(psi, t, dt, H);
    }

    // Analytical solution
    const double t_final = steps * dt;

    const Complex a_exact =
        std::exp(-Gamma * t_final / 2.0);

    const Complex b_exact =
        Complex{0.0, -2.0 * g / Gamma}
        * (1.0 - std::exp(-Gamma * t_final / 2.0));

    // Compare amplitudes
    const double error_a =
        std::abs(psi(0) - a_exact);

    const double error_b =
        std::abs(psi(1) - b_exact);

    std::cout << std::scientific
              << std::setprecision(16);

    std::cout << "Error a: " << error_a << '\n';
    std::cout << "Error b: " << error_b << '\n';

    std::cout << "Final population: "
              << psi.squaredNorm() << '\n';

    if (!std::isfinite(error_a) ||
        !std::isfinite(error_b) ||
        error_a > tolerance ||
        error_b > tolerance) {

        std::cerr << "Non-Hermitian test FAILED\n";
        return 1;
    }

    std::cout << "Non-Hermitian test PASSED\n";
    return 0;
}
