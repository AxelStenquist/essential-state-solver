
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iostream>

int main()
{
    const double Omega = 1.0;
    const double dt = 0.01;
    const double tolerance = 1e-12;

    // Initial state
    const State initial{{1.0, 0.0}, {0.0, 0.0}};

    // Perform one Euler step
    const State result = euler_step(initial, Omega, dt);

    // Expected numerical result
    const std::complex<double> expected_a(1.0, 0.0);
    const std::complex<double> expected_b(0.0, -0.005);

    // Compare calculated and expected amplitudes
    if (std::abs(result.a - expected_a) > tolerance ||
        std::abs(result.b - expected_b) > tolerance)
    {
        std::cerr << "Euler propagation test FAILED\n";
        std::cerr << "Expected a: " << expected_a
                << ", obtained: " << result.a << '\n';

        std::cerr << "Expected b: " << expected_b
                << ", obtained: " << result.b << '\n';

        return 1;
}
}