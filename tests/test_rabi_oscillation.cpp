
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iostream>

int main()
{
    // Simulation parameters
    const double Omega = 1.0;
    const double dt = 0.0001;
    const int steps = 100000;
    const double tolerance = 5e-4;

    // Initial state
    State psi{{1.0, 0.0}, {0.0, 0.0}};

    // Numerical propagation
    for (int n = 0; n < steps; ++n) {
        psi = euler_step(psi, Omega, dt);
    }

    // Numerical populations
    const double Pa = std::norm(psi.a);
    const double Pb = std::norm(psi.b);

    // Analytical populations
    const double t = steps * dt;

    const double Pa_exact =
        std::pow(std::cos(Omega * t / 2.0), 2);

    const double Pb_exact =
        std::pow(std::sin(Omega * t / 2.0), 2);

    // Calculate numerical errors
    const double error_a = std::abs(Pa - Pa_exact);
    const double error_b = std::abs(Pb - Pb_exact);
    const double norm_error = std::abs(Pa + Pb - 1.0);

    // Print diagnostic information
    std::cout << "Error Pa: " << error_a << '\n';
    std::cout << "Error Pb: " << error_b << '\n';
    std::cout << "Norm error: " << norm_error << '\n';

    // Verify numerical accuracy
    if (error_a > tolerance ||
        error_b > tolerance ||
        norm_error > tolerance)
    {
        std::cerr << "Rabi oscillation test FAILED\n";
        return 1;
    }

    std::cout << "Rabi oscillation test PASSED\n";
    return 0;
}
