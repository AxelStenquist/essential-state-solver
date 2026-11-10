
#include "hamiltonian_builder.hpp"
#include "pulse_sequence.hpp"
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>

double simulate_delay(double delay)
{
    const double E0 = 0.25;
    const double tau = 4.0;
    const double omega0 = 0.8;

    const double t1 = -6.0;
    const double t2 = t1 + delay;

    PulseSequence pulses;

    pulses.add_pulse(
        LaserPulse(PulseShape::Gaussian, E0, t1, tau),
        0.0
    );

    pulses.add_pulse(
        LaserPulse(PulseShape::Gaussian, E0, t2, tau),
        -omega0 * delay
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
    const double omega0 = 0.8;

    const double E0 = 0.25;
    const double tau = 4.0;

    const double k = std::sqrt(2.0 * std::log(2.0)) / tau;
    const double theta = E0 * std::sqrt(pi) / k;

    // Test constructive and destructive interference
    const double delays[] = {
        6.0 * pi / omega0,
        7.0 * pi / omega0
    };

    const double tolerance = 1e-4;

    for (double delay : delays) {

        const double Pb = simulate_delay(delay);

        const double Pb_exact =
            std::pow(std::sin(theta), 2)
            * std::pow(
                std::cos(omega0 * delay / 2.0), 2
            );

        const double error = std::abs(Pb - Pb_exact);

        if (!(error < tolerance)) {
            std::cerr << std::setprecision(15);
            std::cerr << "Delay interference test FAILED\n";
            std::cerr << "Delay: " << delay << '\n';
            std::cerr << "Numerical Pb: " << Pb << '\n';
            std::cerr << "Analytical Pb: " << Pb_exact << '\n';
            std::cerr << "Error: " << error << '\n';
            return 1;
        }
    }

    std::cout << "Delay interference tests PASSED\n";
    return 0;
}
