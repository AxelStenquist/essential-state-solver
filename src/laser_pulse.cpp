#include "laser_pulse.hpp"

#include <cmath>
#include <stdexcept>


LaserPulse::LaserPulse(
    PulseShape shape,
    double E0,
    double t0,
    double tau,
    double n)
    : shape_(shape),
      E0_(E0),
      t0_(t0),
      tau_(tau),
      n_(n)
{
    if (!std::isfinite(E0_) ||
        !std::isfinite(t0_) ||
        !std::isfinite(tau_) ||
        tau_ <= 0.0) {

        throw std::invalid_argument(
            "Invalid laser pulse parameters"
        );
    }

    if (shape_ == PulseShape::SuperGaussian) {

        if (!std::isfinite(n_) || n_ <= 0.0) {

            throw std::invalid_argument(
                "Super-Gaussian order must be "
                "finite and positive"
            );
        }
    }
}


double LaserPulse::envelope(double t) const
{
    const double x = t - t0_;


    // Flat-top pulse

    if (shape_ == PulseShape::FlatTop) {

        return (std::abs(x) <= tau_ / 2.0)
            ? 1.0 : 0.0;
    }


    // Gaussian pulse (including n = 2)

    if (shape_ == PulseShape::Gaussian ||
        (shape_ == PulseShape::SuperGaussian &&
         n_ == 2.0)) {

        const double ratio = x / tau_;

        return std::exp(
            -2.0 * std::log(2.0) * ratio * ratio
        );
    }


    // Super-Gaussian pulse

    if (shape_ == PulseShape::SuperGaussian) {

        const double ratio =
            2.0 * std::abs(x / tau_);

        return std::exp(
            -0.5 * std::log(2.0)
            * std::pow(ratio, n_)
        );
    }


    throw std::invalid_argument(
        "Unknown pulse shape"
    );
}


double LaserPulse::field_envelope(double t) const
{
    return E0_ * envelope(t);
}