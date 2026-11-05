
#pragma once

#include <complex>

// Represents the amplitudes of a two-state system
struct State
{
    std::complex<double> a;
    std::complex<double> b;
};

// Propagate the state by one Euler time step
State euler_step(const State& state, double Omega, double dt);

State rk4_step(const State& state, double Omega, double dt);