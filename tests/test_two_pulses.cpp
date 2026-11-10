
#include "hamiltonian_builder.hpp"
#include "pulse_sequence.hpp"
#include "propagator.hpp"

#include <cmath>
#include <iostream>

int main()
{
    const double E0 = 0.25;
    const double tau = 4.0;
    const double t1 = -6.0;
    const double t2 = 6.0;

    PulseSequence pulses;

    pulses.add_pulse(
        LaserPulse(PulseShape::Gaussian, E0, t1, tau)
    );

    pulses.add_pulse(
        LaserPulse(PulseShape::Gaussian, E0, t2, tau)
    );

    const auto H_of_t = [&pulses](double t) {

        HamiltonianBuilder builder(2);

        builder.add_rabi_coupling(
            0, 1, pulses.field_envelope(t)
        );

        return builder.build();
    };

    StateVector psi = {
        {1.0, 0.0},
        {0.0, 0.0}
    };

    const double t_start = -18.0;
    const double dt = 0.01;
    const int steps = 3600;
    const double t_end = t_start + steps * dt;

    for (int n = 0; n < steps; ++n) {
        const double t = t_start + n * dt;
        psi = rk4_step(psi, t, dt, H_of_t);
    }

    const double Pa = std::norm(psi[0]);
    const double Pb = std::norm(psi[1]);

    // Analytical Gaussian pulse area
    const double pi = std::acos(-1.0);
    const double k = std::sqrt(2.0 * std::log(2.0)) / tau;

    const auto pulse_area = [=](double center) {
        return E0 * std::sqrt(pi) / (2.0 * k)
            * (std::erf(k * (t_end - center))
               - std::erf(k * (t_start - center)));
    };

    const double Theta = pulse_area(t1) + pulse_area(t2);
    const double Pb_exact = std::pow(std::sin(Theta / 2.0), 2);

    const double tolerance = 1e-8;

    if (!(std::abs(Pb - Pb_exact) < tolerance)) {
        std::cerr << "Two-pulse population test FAILED\n";
        std::cerr << "Numerical Pb: " << Pb << '\n';
        std::cerr << "Analytical Pb: " << Pb_exact << '\n';
        return 1;
    }

    if (!(std::abs(Pa + Pb - 1.0) < tolerance)) {
        std::cerr << "Norm conservation FAILED\n";
        return 1;
    }

    std::cout << "Two-pulse test PASSED\n";
    return 0;
}
