
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iostream>

int main()
{
    const double Omega = 1.0;
    const double Delta = 0.7;
    const double Gamma = 0.4;

    const double dt = 0.01;
    const int steps = 1000;
    const double tolerance = 1e-8;

    // Construct a 3x3 Hamiltonian
    Hamiltonian H(3, StateVector(3, Complex{0.0, 0.0}));

    H[0][1] = Omega / 2.0;
    H[1][0] = Omega / 2.0;
    H[2][2] = Complex{Delta, -Gamma / 2.0};

    // Initial state
    const double amplitude = 1.0 / std::sqrt(2.0);

    StateVector psi = {
        {amplitude, 0.0},
        {0.0, 0.0},
        {amplitude, 0.0}
    };

    // Propagate
    for (int n = 0; n < steps; ++n) {
        psi = rk4_step(psi, H, dt);
    }

    const double t = steps * dt;

    // Analytical solution
    StateVector exact = {
        {amplitude * std::cos(Omega * t / 2.0), 0.0},
        {0.0, -amplitude * std::sin(Omega * t / 2.0)},
        amplitude * std::exp(Complex{-Gamma * t / 2.0, -Delta * t})
    };

    // Compare amplitudes
    for (std::size_t i = 0; i < psi.size(); ++i) {
        const double error = std::abs(psi[i] - exact[i]);

        std::cout << "State " << i
                  << " error: " << error << '\n';

        if (error > tolerance) {
            std::cerr << "General RK4 test FAILED\n";
            return 1;
        }
    }

    std::cout << "General RK4 test PASSED\n";
    return 0;
}
