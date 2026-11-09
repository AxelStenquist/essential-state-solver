
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iostream>

int main()
{
    const double Omega = 1.0;
    const double dt = 0.01;
    const int steps = 1000;
    const double tolerance = 1e-8;

    State psi{{1.0, 0.0}, {0.0, 0.0}};

    for (int n = 0; n < steps; ++n) {
        psi = rk4_step(psi, Omega, dt);
    }

    const double t = steps * dt;

    // Analytical amplitudes
    const std::complex<double> a_exact(
        std::cos(Omega * t / 2.0), 0.0);

    const std::complex<double> b_exact(
        0.0, -std::sin(Omega * t / 2.0));

    // Numerical errors
    const double error_a = std::abs(psi.a - a_exact);
    const double error_b = std::abs(psi.b - b_exact);

    const double norm_error =
        std::abs(std::norm(psi.a) + std::norm(psi.b) - 1.0);

    std::cout << "RK4 error a: " << error_a << '\n';
    std::cout << "RK4 error b: " << error_b << '\n';
    std::cout << "RK4 norm error: " << norm_error << '\n';

    if (error_a > tolerance ||
        error_b > tolerance ||
        norm_error > tolerance)
    {
        std::cerr << "RK4 test FAILED\n";
        return 1;
    }

    std::cout << "RK4 test PASSED\n";
    return 0;
}
