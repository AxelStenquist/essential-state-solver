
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

namespace {

StateVector derivative(const StateVector& state, const Hamiltonian& H)
{
    StateVector result = apply_hamiltonian(H, state);

    const Complex minus_i{0.0, -1.0};

    for (auto& amplitude : result) {
        amplitude *= minus_i;
    }

    return result;
}

StateVector add_scaled_vector(
    const StateVector& state,
    const StateVector& increment,
    double scale)
{
    StateVector result = state;

    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] += scale * increment[i];
    }

    return result;
}

}


StateVector rk4_step(
    const StateVector& state,
    const Hamiltonian& H,
    double dt)
{
    const StateVector k1 = derivative(state, H);

    const StateVector k2 = derivative(
        add_scaled_vector(state, k1, dt / 2.0), H);

    const StateVector k3 = derivative(
        add_scaled_vector(state, k2, dt / 2.0), H);

    const StateVector k4 = derivative(
        add_scaled_vector(state, k3, dt), H);

    StateVector next_state = state;

    for (std::size_t i = 0; i < state.size(); ++i) {
        next_state[i] += (dt / 6.0) *
            (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
    }

    return next_state;
}


StateVector rk4_step(
    const StateVector& state,
    double t,
    double dt,
    const std::function<Hamiltonian(double)>& H_of_t)
{
    const StateVector k1 = derivative(
        state, H_of_t(t));

    const StateVector k2 = derivative(
        add_scaled_vector(state, k1, dt / 2.0),
        H_of_t(t + dt / 2.0));

    const StateVector k3 = derivative(
        add_scaled_vector(state, k2, dt / 2.0),
        H_of_t(t + dt / 2.0));

    const StateVector k4 = derivative(
        add_scaled_vector(state, k3, dt),
        H_of_t(t + dt));

    StateVector next_state = state;

    for (std::size_t i = 0; i < state.size(); ++i) {
        next_state[i] += (dt / 6.0) *
            (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
    }

    return next_state;
}


