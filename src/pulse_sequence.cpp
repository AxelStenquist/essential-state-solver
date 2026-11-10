
#include "pulse_sequence.hpp"

#include <cmath>
#include <stdexcept>

void PulseSequence::add_pulse(
    const LaserPulse& pulse, double phase)
{
    if (!std::isfinite(phase)) {
        throw std::invalid_argument(
            "Pulse phase must be finite");
    }

    pulses_.push_back({pulse, phase});
}

double PulseSequence::field_envelope(double t) const
{
    double total = 0.0;

    for (const PulseComponent& component : pulses_) {
        total += component.pulse.field_envelope(t);
    }

    return total;
}

std::complex<double> PulseSequence::complex_envelope(
    double t) const
{
    std::complex<double> total = 0.0;

    for (const PulseComponent& component : pulses_) {

        const double amplitude = component.pulse.field_envelope(t);

        total += std::polar(amplitude, component.phase);
    }

    return total;
}
