
#include "hamiltonian_builder.hpp"
#include "pulse_sequence.hpp"
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>

// Calculate the final excited-state population
// for a given delay between two laser pulses.
double simulate_delay(double delay)
{
    const double E0 = 0.25;
    const double tau = 4.0;
    const double omega0 = 0.8;

    const double t1 = -6.0;
    const double t2 = t1 + delay;

    PulseSequence pulses;

    // Set the first pulse phase as our reference.
    pulses.add_pulse(
        LaserPulse(PulseShape::Gaussian, E0, t1, tau),
        0.0
    );

    // Relative phase from delaying the carrier
    const double phi2 = -omega0 * delay;

    pulses.add_pulse(
        LaserPulse(PulseShape::Gaussian, E0, t2, tau),
        phi2
    );

    // Construct the time-dependent Hamiltonian
    const auto H_of_t = [&pulses](double t) {

        HamiltonianBuilder builder(2);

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

    // Include both complete Gaussian pulses
    const double t_start = t1 - 12.0;
    const double t_end = t2 + 12.0;
    const double dt = 0.02;

    const int steps = static_cast<int>(
        std::round((t_end - t_start) / dt)
    );

    for (int n = 0; n < steps; ++n) {

        const double t = t_start + n * dt;

        psi = rk4_step(psi, t, dt, H_of_t);
    }

    return std::norm(psi[1]);
}

int main()
{
    const double pi = std::acos(-1.0);

    const double E0 = 0.25;
    const double tau = 4.0;
    const double omega0 = 0.8;

    // Analytical area of one Gaussian pulse
    const double k = std::sqrt(2.0 * std::log(2.0)) / tau;
    const double theta = E0 * std::sqrt(pi) / k;

    // Save the scan
    std::ofstream output("results/delay_scan.csv");

    if (!output) {
        std::cerr << "Could not open output file\n";
        return 1;
    }

    output << std::setprecision(16);
    output << "delay,Pb_numerical,Pb_analytical\n";

    // Scan delays from 12 to 44 a.u.
    for (int n = 0; n <= 128; ++n) {

        const double delay = 12.0 + n * 0.25;

        // Full numerical propagation
        const double Pb = simulate_delay(delay);

        // Analytical prediction
        const double Pb_exact =
            std::pow(std::sin(theta), 2)
            * std::pow(
                std::cos(omega0 * delay / 2.0), 2
            );

        output << delay << ","
               << Pb << ","
               << Pb_exact << '\n';
    }

    std::cout << "Delay scan completed\n";
    std::cout << "Results saved to results/delay_scan.csv\n";

    return 0;
}
