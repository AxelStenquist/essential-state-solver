
#include "laser_pulse.hpp"

#include <cmath>
#include <stdexcept>

LaserPulse::LaserPulse(
    PulseShape shape, double E0, double t0, double tau)
    : shape_(shape), E0_(E0), t0_(t0), tau_(tau)
{
    if (!std::isfinite(E0_) || !std::isfinite(t0_) ||
        !std::isfinite(tau_) || tau_ <= 0.0) {
        throw std::invalid_argument(
            "Invalid laser pulse parameters");
    }
}

double LaserPulse::envelope(double t) const
{
    const double x = t - t0_;

    if (shape_ == PulseShape::FlatTop) {
        return (std::abs(x) <= tau_ / 2.0) ? 1.0 : 0.0;
    }

    if (shape_ == PulseShape::Gaussian) {
        const double ratio = x / tau_;

        return std::exp(
            -2.0 * std::log(2.0) * ratio * ratio);
    }

    throw std::invalid_argument("Unknown pulse shape");
}

double LaserPulse::field_envelope(double t) const
{
    return E0_ * envelope(t);
}
