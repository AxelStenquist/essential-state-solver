
#include "propagator.hpp"

State euler_step(const State& state, double Omega, double dt)
{
    const std::complex<double> I(0.0, 1.0);

    // Calculate the derivatives
    const auto da_dt = -I * (Omega / 2.0) * state.b;
    const auto db_dt = -I * (Omega / 2.0) * state.a;

    // Calculate the updated state
    State next_state;

    next_state.a = state.a + dt * da_dt;
    next_state.b = state.b + dt * db_dt;

    return next_state;
}
