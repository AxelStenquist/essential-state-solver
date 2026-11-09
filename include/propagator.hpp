
#pragma once

#include "hamiltonian.hpp"

#include <complex>
#include <functional>

// Represents the amplitudes of a two-state system
struct State
{
    std::complex<double> a;
    std::complex<double> b;
};

// Propagate the state by one Euler time step
State euler_step(const State& state, double Omega, double dt);

State rk4_step(const State& state, double Omega, double dt);

StateVector rk4_step(const StateVector& state, const Hamiltonian& H, double dt);

StateVector rk4_step(
    const StateVector& state,
    double t,
    double dt,
    const std::function<Hamiltonian(double)>& H_of_t
);