
#include "propagator.hpp"

#include <cmath>
#include <iostream>

int main()
{
    const double dt = 0.01;
    const int steps = 200;
    const double tolerance = 1e-8;

    // Define the time-dependent Hamiltonian
    const auto H_of_t = [](double t) {

        Hamiltonian H(2, StateVector(2, Complex{0.0, 0.0}));

        H[0][1] = t / 2.0;
        H[1][0] = t / 2.0;

        return H;
    };

    StateVector psi = {
        {1.0, 0.0},
        {0.0, 0.0}
    };

    // Numerical propagation
    for (int n = 0; n < steps; ++n) {

        const double t = n * dt;

        psi = rk4_step(psi, t, dt, H_of_t);
    }

    // Analytical solution
    const double T = steps * dt;

    const StateVector exact = {
        {std::cos(T * T / 4.0), 0.0},
        {0.0, -std::sin(T * T / 4.0)}
    };

    // Check errors
    for (std::size_t i = 0; i < psi.size(); ++i) {

        const double error = std::abs(psi[i] - exact[i]);

        std::cout << "State " << i
                  << " error: " << error << '\n';

        if (error > tolerance) {
            std::cerr << "Time-dependent RK4 test FAILED\n";
            return 1;
        }
    }

    std::cout << "Time-dependent RK4 test PASSED\n";
    return 0;
}
