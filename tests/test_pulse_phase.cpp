
#include "hamiltonian_builder.hpp"
#include "pulse_sequence.hpp"
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iostream>
#include <vector>
#include <iomanip>

int main()
{
    const double pi = std::acos(-1.0);

    const double E0 = 0.25;
    const double tau = 4.0;

    const double t1 = -6.0;
    const double t2 = 14.0;

    const double t_start = -18.0;
    const double dt = 0.01;
    const int steps = 4600;

    // Gaussian pulse area
    const double k = std::sqrt(2.0 * std::log(2.0)) / tau;
    const double theta = E0 * std::sqrt(pi) / k;

    const std::vector<double> phases = {
        0.0, pi / 2.0, pi
    };

    for (double phi2 : phases) {

        PulseSequence pulses;

        pulses.add_pulse(
            LaserPulse(PulseShape::Gaussian, E0, t1, tau),
            0.0
        );

        pulses.add_pulse(
            LaserPulse(PulseShape::Gaussian, E0, t2, tau),
            phi2
        );

        const auto H_of_t = [&pulses](double t) {
            
            HamiltonianBuilder builder(2);

            const std::complex<double> Omega =
                pulses.complex_envelope(t);

            builder.add_complex_rabi_coupling(0, 1, Omega);

            return builder.build();
        
        };

        StateVector psi = {
            {1.0, 0.0},
            {0.0, 0.0}
        };

        for (int n = 0; n < steps; ++n) {
            const double t = t_start + n * dt;
            psi = rk4_step(psi, t, dt, H_of_t);
        }

        const double Pb = std::norm(psi[1]);

        const double Pb_exact =
            std::pow(std::sin(theta), 2)
            * std::pow(std::cos(phi2 / 2.0), 2);

        const double tolerance = 1e-6;

        if (!(std::abs(Pb - Pb_exact) < tolerance)) {
            std::cerr << std::setprecision(15);
            std::cerr << "Phase test FAILED\n";
            std::cerr << "Phase = " << phi2 << '\n';
            std::cerr << "Numerical Pb = " << Pb << '\n';
            std::cerr << "Analytical Pb = " << Pb_exact << '\n';
            std::cerr << "Difference = " << std::abs(Pb - Pb_exact) << '\n';
            return 1;
        }

        const double norm =
            std::norm(psi[0]) + std::norm(psi[1]);

        if (!(std::abs(norm - 1.0) < tolerance)) {
            std::cerr << "Norm conservation FAILED\n";
            return 1;
        }
    }

    std::cout << "Pulse phase tests PASSED\n";
    return 0;
}
