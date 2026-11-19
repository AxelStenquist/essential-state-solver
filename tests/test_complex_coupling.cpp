
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <complex>
#include <functional>
#include <iostream>

int main()
{
    const double pi = std::acos(-1.0);

    const double Omega0 = 0.8;
    const double phi = pi / 3.0;

    const double dt = 0.01;
    const int steps = 500;
    const double tolerance = 1e-9;

    // Static Hamiltonian
    SparseHamiltonian H0(2, 2);
    H0.setZero();

    // Directional coupling V = |1><0| / 2
    SparseHamiltonian V(2, 2);
    V.insert(1, 0) = 0.5;
    V.makeCompressed();

    // Complex Rabi frequency
    const Complex Omega = std::polar(Omega0, phi);

    std::function<Complex(double)> omega_of_t =
        [Omega](double) {
            return Omega;
        };

    // Construct Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    H.add_complex_term(V, omega_of_t);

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

    StateVector exact(2);

    exact(0) = std::cos(Omega0 * t_final / 2.0);

    exact(1) =
        Complex{0.0, -1.0}
        * std::polar(1.0, phi)
        * std::sin(Omega0 * t_final / 2.0);

    // Compare complex amplitudes
    const double error = (psi - exact).norm();

    const double norm_error =
        std::abs(psi.squaredNorm() - 1.0);

    std::cout << "State error: " << error << '\n';
    std::cout << "Norm error: " << norm_error << '\n';

    if (!std::isfinite(error) ||
        !std::isfinite(norm_error) ||
        error > tolerance ||
        norm_error > tolerance) {

        std::cerr << "Complex coupling test FAILED\n";
        return 1;
    }

    std::cout << "Complex coupling test PASSED\n";
    return 0;
}
