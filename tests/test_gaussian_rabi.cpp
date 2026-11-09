
#include "hamiltonian_builder.hpp"
#include "laser_pulse.hpp"
#include "propagator.hpp"

#include <cmath>
#include <iostream>

int main()
{
    // Laser parameters
    const double E0 = 0.5;
    const double z_ab = 1.0;
    const double t0 = 0.0;
    const double tau = 4.0;

    LaserPulse pulse(PulseShape::Gaussian, E0, t0, tau);

    // Time-dependent Hamiltonian
    const auto H_of_t = [&pulse, z_ab](double t) {

        HamiltonianBuilder builder(2);

        const double Omega = z_ab * pulse.field_envelope(t);

        builder.add_rabi_coupling(0, 1, Omega);

        return builder.build();
    };

    // Initial state
    StateVector psi = {
        {1.0, 0.0},
        {0.0, 0.0}
    };

    // Propagation parameters
    const double t_start = -12.0;
    const double dt = 0.01;
    const int steps = 2400;

    for (int n = 0; n < steps; ++n) {

        const double t = t_start + n * dt;

        psi = rk4_step(psi, t, dt, H_of_t);
    }

    // Numerical results
    const double Pa = std::norm(psi[0]);
    const double Pb = std::norm(psi[1]);

    // Analytical result from Gaussian pulse area
    const double t_end = t_start + steps * dt;
    const double pi = std::acos(-1.0);

    const double k = std::sqrt(2.0 * std::log(2.0)) / tau;

    const double Theta = z_ab * E0 * std::sqrt(pi)
        / (2.0 * k)
        * (std::erf(k * (t_end - t0))
           - std::erf(k * (t_start - t0)));

    const double Pb_exact = std::pow(std::sin(Theta / 2.0), 2);

    // Check accuracy and norm conservation
    const double tolerance = 1e-8;

    if (!(std::abs(Pb - Pb_exact) < tolerance)) {
        std::cerr << "Gaussian Rabi test FAILED\n";
        std::cerr << "Numerical Pb = " << Pb << '\n';
        std::cerr << "Analytical Pb = " << Pb_exact << '\n';
        return 1;
    }

    if (!(std::abs(Pa + Pb - 1.0) < tolerance)) {
        std::cerr << "Norm conservation FAILED\n";
        return 1;
    }

    std::cout << "Gaussian Rabi test PASSED\n";
    return 0;
}
