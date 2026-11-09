
#include "laser_pulse.hpp"

#include <cmath>
#include <iostream>

int main()
{
    const double tolerance = 1e-12;

    // Flat-top pulse
    LaserPulse flat(PulseShape::FlatTop, 2.0, 0.0, 10.0);

    if (std::abs(flat.field_envelope(0.0) - 2.0) > tolerance ||
        std::abs(flat.field_envelope(6.0)) > tolerance) {
        std::cerr << "Flat-top test FAILED\n";
        return 1;
    }

    // Gaussian pulse
    LaserPulse gauss(PulseShape::Gaussian, 2.0, 0.0, 10.0);

    // At t = tau/2, the intensity should be half maximum
    const double expected = 2.0 / std::sqrt(2.0);

    if (std::abs(gauss.field_envelope(5.0) - expected)
        > tolerance) {
        std::cerr << "Gaussian test FAILED\n";
        return 1;
    }

    // Check the peak amplitude
    if (std::abs(gauss.field_envelope(0.0) - 2.0)
        > tolerance) {
        std::cerr << "Gaussian peak test FAILED\n";
        return 1;
    }

    std::cout << "Laser pulse tests PASSED\n";
    return 0;
}
