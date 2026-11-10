
#include "hamiltonian_builder.hpp"
#include "pulse_sequence.hpp"
#include "propagator.hpp"

#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <cmath>

int main()
{

    const double Delta = 0.0; 
    const double pi = std::acos(-1.0);
    const double phi1 = 0.0;
    const double phi2 = pi / 2.0;

    // Define two Gaussian laser pulses
    PulseSequence pulses;
    
    pulses.add_pulse(
        LaserPulse(PulseShape::Gaussian, 0.25, -6.0, 4.0),
        phi1
    );

    pulses.add_pulse(
        LaserPulse(PulseShape::Gaussian, 0.25, 10.0, 4.0),
        phi2
    );

    // Time-dependent Hamiltonian
    const auto H_of_t = [&pulses, Delta](double t) {

        HamiltonianBuilder builder(2);

        builder.add_energy(1, Delta);
        const std::complex<double> Omega =
            pulses.complex_envelope(t);

        builder.add_complex_rabi_coupling(0, 1, Omega);

        return builder.build();
        
    };

    // Initial state
    StateVector psi = {
        {1.0, 0.0},
        {0.0, 0.0}
    };

    // Simulation parameters
    const double t_start = -18.0;
    const double dt = 0.01;
    const int steps = 4200; // to 24

    // Save results
    std::ofstream output("results/two_pulses.csv");

    if (!output) {
        std::cerr << "Could not open results file\n";
        return 1;
    }

    output << std::setprecision(16);
    output << "time,Pa,Pb,field_envelope\n";

    // Initial populations
    output << t_start << ","
           << std::norm(psi[0]) << ","
           << std::norm(psi[1]) << ","
           << pulses.field_envelope(t_start) << '\n';

    // Propagate
    for (int n = 0; n < steps; ++n) {

        const double t = t_start + n * dt;

        psi = rk4_step(psi, t, dt, H_of_t);

        const double t_next = t_start + (n + 1) * dt;

        output << t_next << ","
               << std::norm(psi[0]) << ","
               << std::norm(psi[1]) << ","
               << pulses.field_envelope(t_next) << '\n';
    }

    std::cout << std::fixed << std::setprecision(8);
    std::cout << "Final Pa: " << std::norm(psi[0]) << '\n';
    std::cout << "Final Pb: " << std::norm(psi[1]) << '\n';
    std::cout << "Norm: "
              << std::norm(psi[0]) + std::norm(psi[1])
              << '\n';

    return 0;
}
