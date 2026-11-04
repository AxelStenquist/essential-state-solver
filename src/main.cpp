
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>

#include "propagator.hpp"

int main()
{
    // Simulation parameters
    const double Omega = 1.0;
    const double dt = 0.01;
    const int steps = 1000;

    // Initial state
    State psi{{1.0, 0.0}, {0.0, 0.0}};

    // Time propagation using Euler's method
    for (int n = 0; n < steps; ++n) {
        psi = euler_step(psi, Omega, dt);
    }

    // Calculate populations
    const double Pa = std::norm(psi.a);
    const double Pb = std::norm(psi.b);

    // Analytical solution
    const double t = steps * dt;
    const double Pb_exact = std::pow(std::sin(Omega * t / 2.0), 2);

    // Print results
    std::cout << std::fixed << std::setprecision(8);
    std::cout << "Time: " << t << '\n';
    std::cout << "Pa: " << Pa << '\n';
    std::cout << "Pb: " << Pb << '\n';
    std::cout << "Total population: " << Pa + Pb << '\n';
    std::cout << "Exact Pb: " << Pb_exact << '\n';

    return 0;
}
