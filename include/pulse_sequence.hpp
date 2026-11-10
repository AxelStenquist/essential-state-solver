
#pragma once

#include "laser_pulse.hpp"

#include <complex>
#include <vector>

class PulseSequence
{
public:
    void add_pulse(const LaserPulse& pulse,
                   double phase = 0.0);

    double field_envelope(double t) const;

    std::complex<double> complex_envelope(double t) const;

private:
    struct PulseComponent {
        LaserPulse pulse;
        double phase;
    };

    std::vector<PulseComponent> pulses_;
};
