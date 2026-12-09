#pragma once

enum class PulseShape {
    FlatTop,
    Gaussian,
    SuperGaussian
};


class LaserPulse
{
public:

    LaserPulse(
        PulseShape shape,
        double E0,
        double t0,
        double tau,
        double n = 2.0
    );

    double envelope(double t) const;

    double field_envelope(double t) const;

private:

    PulseShape shape_;

    double E0_;
    double t0_;
    double tau_;
    double n_;
};