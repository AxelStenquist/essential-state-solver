
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>

int main()
{
    // Simulation parameters
    const double omega = 1.0;
    const double dt = 0.005;
    const int steps = 2000;

    // Imaginary unit
    const std::complex<double> I(0.0, 1.0);

    // Initial state
    std::complex<double> a(1.0, 0.0);
    std::complex<double> b(0.0, 0.0);

    // Time propagation using Euler's method
    for (int n = 0; n < steps; ++n) {
        const auto da_dt = -I * (omega / 2.0) * b;
        const auto db_dt = -I * (omega / 2.0) * a;

        a += dt * da_dt;
        b += dt * db_dt;
    }

    // Calculate populations
    const double Pa = std::norm(a);
    const double Pb = std::norm(b);

    // Analytical solution
    const double t = steps * dt;
    const double Pb_exact = std::pow(std::sin(omega * t / 2.0), 2);

    // Print results
    std::cout << std::fixed << std::setprecision(8);
    std::cout << "Time: " << t << '\n';
    std::cout << "Pa: " << Pa << '\n';
    std::cout << "Pb: " << Pb << '\n';
    std::cout << "Total population: " << Pa + Pb << '\n';
    std::cout << "Exact Pb: " << Pb_exact << '\n';

    return 0;
}
