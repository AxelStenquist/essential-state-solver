#include "hamiltonian_builder.hpp"
#include "laser_pulse.hpp"
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <fstream>

int main()
{
    // Laser parameters (atomic units)
    const double E0 = 0.5;
    const double z_ab = 1.0;
    const double t0 = 0.0;
    const double tau = 4.0;

    // Simulation parameters
    const double t_start = -12.0;
    const double dt = 0.01;
    const int steps = 2400;

    // Create the laser pulse
    LaserPulse pulse(PulseShape::Gaussian, E0, t0, tau);

    // Define the time-dependent Hamiltonian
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

    std::ofstream output("results/rabi_gaussian.csv");

    if (!output) {
        std::cerr << "Could not open output file\n";
        return 1;
    }

    output << std::setprecision(16);
    output << "time,Pa,Pb,envelope\n";


    // Save initial conditions
    output << t_start << ","
           << std::norm(psi[0]) << ","
           << std::norm(psi[1]) << ","
           << pulse.envelope(t_start) << '\n';

    // Numerical propagation
    for (int n = 0; n < steps; ++n) {

        const double t = t_start + n * dt;

        psi = rk4_step(psi, t, dt, H_of_t);

        // Time after the propagation step
        const double t_next = t_start + (n + 1) * dt;

        // Save results
        output << t_next << ","
               << std::norm(psi[0]) << ","
               << std::norm(psi[1]) << ","
               << pulse.envelope(t_next) << '\n';
    }

    output.close();

    // Final populations
    const double Pa = std::norm(psi[0]);
    const double Pb = std::norm(psi[1]);

    // Analytical Gaussian pulse area
    const double t_end = t_start + steps * dt;
    const double pi = std::acos(-1.0);
    const double k = std::sqrt(2.0 * std::log(2.0)) / tau;

    const double Theta = z_ab * E0 * std::sqrt(pi)
        / (2.0 * k)
        * (std::erf(k * (t_end - t0))
           - std::erf(k * (t_start - t0)));

    const double Pb_exact = std::pow(std::sin(Theta / 2.0), 2);

    // Print results
    std::cout << std::fixed << std::setprecision(8);

    std::cout << "Final time: " << t_end << '\n';
    std::cout << "Pulse area: " << Theta << '\n';
    std::cout << "Pa: " << Pa << '\n';
    std::cout << "Pb: " << Pb << '\n';
    std::cout << "Total population: " << Pa + Pb << '\n';
    std::cout << "Exact Pb: " << Pb_exact << '\n';

    return 0;
}

