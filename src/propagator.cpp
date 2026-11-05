
#include "propagator.hpp"

namespace {

// Calculate dPsi/dt = -i H Psi
State derivative(const State& state, double Omega)
{
    const std::complex<double> I(0.0, 1.0);

    return {
        -I * (Omega / 2.0) * state.b,
        -I * (Omega / 2.0) * state.a
    };
}

// Return state + scale * increment
State add_scaled(const State& state, const State& increment,
                 double scale)
{
    return {
        state.a + scale * increment.a,
        state.b + scale * increment.b
    };
}

} // namespace

// Forward Euler propagation
State euler_step(const State& state, double Omega, double dt)
{
    const State k1 = derivative(state, Omega);

    return add_scaled(state, k1, dt);
}

// Fourth-order Runge-Kutta propagation
State rk4_step(const State& state, double Omega, double dt)
{
    const State k1 = derivative(state, Omega);

    const State k2 = derivative(
        add_scaled(state, k1, dt / 2.0), Omega);

    const State k3 = derivative(
        add_scaled(state, k2, dt / 2.0), Omega);

    const State k4 = derivative(
        add_scaled(state, k3, dt), Omega);

    State next_state;

    next_state.a = state.a + (dt / 6.0) *
        (k1.a + 2.0*k2.a + 2.0*k3.a + k4.a);

    next_state.b = state.b + (dt / 6.0) *
        (k1.b + 2.0*k2.b + 2.0*k3.b + k4.b);

    return next_state;
}
