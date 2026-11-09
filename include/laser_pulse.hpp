
#pragma once

enum class PulseShape {
    FlatTop,
    Gaussian
};

class LaserPulse
{
public:
    LaserPulse(PulseShape shape, double E0,
               double t0, double tau);

    double envelope(double t) const;

    double field_envelope(double t) const;

private:
    PulseShape shape_;
    double E0_;
    double t0_;
    double tau_;
};
