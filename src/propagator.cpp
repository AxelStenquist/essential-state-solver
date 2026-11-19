
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <stdexcept>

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
    const StateVector& a,
    const StateVector& b,
    double scale)
{
    return a + scale * b;
}

}

// Propagation stationary dense
StateVector rk4_step(
    const StateVector& state,
    const Hamiltonian& H,
    double dt)
{
    const Complex minus_i{0.0, -1.0};

    const StateVector k1 = minus_i * apply_hamiltonian(H, state);

    const StateVector k2 = minus_i * apply_hamiltonian(
        H, state + (dt / 2.0) * k1
    );

    const StateVector k3 = minus_i * apply_hamiltonian(
        H, state + (dt / 2.0) * k2
    );

    const StateVector k4 = minus_i * apply_hamiltonian(
        H, state + dt * k3
    );

    return state + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4);
}

// Propagation stationary sparse
StateVector rk4_step(
    const StateVector& state,
    const SparseHamiltonian& H,
    double dt)
{
    if (H.rows() != H.cols() ||
        H.cols() != state.size()) {
        throw std::invalid_argument(
            "Sparse Hamiltonian and state dimensions do not match"
        );
    }

    const Complex minus_i{0.0, -1.0};

    const StateVector k1 =
        minus_i * (H * state);

    const StateVector k2 =
        minus_i * (H * (state + (dt / 2.0) * k1));

    const StateVector k3 =
        minus_i * (H * (state + (dt / 2.0) * k2));

    const StateVector k4 =
        minus_i * (H * (state + dt * k3));

    return state + (dt / 6.0) *
        (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

// Propagation time dependent dense
StateVector rk4_step(
    const StateVector& state,
    double t,
    double dt,
    const std::function<Hamiltonian(double)>& H_of_t)
{
    const Complex minus_i{0.0, -1.0};

    // Hamiltonian at the beginning of the step
    const Hamiltonian H1 = H_of_t(t);

    // Hamiltonian at the midpoint
    const Hamiltonian H2 = H_of_t(t + dt / 2.0);

    // Hamiltonian at the end of the step
    const Hamiltonian H4 = H_of_t(t + dt);

    // RK4 stages
    const StateVector k1 =
        minus_i * apply_hamiltonian(H1, state);

    const StateVector k2 =
        minus_i * apply_hamiltonian(
            H2, state + (dt / 2.0) * k1
        );

    const StateVector k3 =
        minus_i * apply_hamiltonian(
            H2, state + (dt / 2.0) * k2
        );

    const StateVector k4 =
        minus_i * apply_hamiltonian(
            H4, state + dt * k3
        );

    // Combine the four stages
    return state + (dt / 6.0)
        * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

// Propagation time dependent dense
StateVector rk4_step(
    const StateVector& state,
    double t,
    double dt,
    const std::function<SparseHamiltonian(double)>& H_of_t)
{
    const Complex minus_i{0.0, -1.0};

    // Evaluate the Hamiltonian at the RK4 time points
    const SparseHamiltonian H1 = H_of_t(t);
    const SparseHamiltonian H2 = H_of_t(t + dt / 2.0);
    const SparseHamiltonian H4 = H_of_t(t + dt);

    // Check matrix dimensions
    const auto check_dimensions = [&](const SparseHamiltonian& H) {
        if (H.rows() != state.size() ||
            H.cols() != state.size()) {
            throw std::invalid_argument(
                "Sparse Hamiltonian dimensions do not match state"
            );
        }
    };

    check_dimensions(H1);
    check_dimensions(H2);
    check_dimensions(H4);

    // RK4 stages
    const StateVector k1 =
        minus_i * (H1 * state);

    const StateVector k2 =
        minus_i * (H2 * (state + (dt / 2.0) * k1));

    const StateVector k3 =
        minus_i * (H2 * (state + (dt / 2.0) * k2));

    const StateVector k4 =
        minus_i * (H4 * (state + dt * k3));

    return state + (dt / 6.0) *
        (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

// Time dependent sparse, split matrix from coefficients
StateVector rk4_step_split_sparse(
    const StateVector& state,
    double t,
    double dt,
    const SparseHamiltonian& H0,
    const SparseHamiltonian& V,
    const std::function<double(double)>& omega_of_t)
{
    // Check dimensions once per step
    const auto N = state.size();

    if (H0.rows() != N || H0.cols() != N ||
        V.rows() != N || V.cols() != N) {
        throw std::invalid_argument(
            "Sparse Hamiltonian dimensions do not match state"
        );
    }

    const Complex minus_i{0.0, -1.0};

    // Right-hand side of the Schrodinger equation
    const auto rhs = [&](double time,
                         const StateVector& psi) -> StateVector {

        return minus_i * (
            H0 * psi + omega_of_t(time) * (V * psi)
        );
    };

    // RK4 stages
    const StateVector k1 = rhs(t, state);

    const StateVector k2 = rhs(
        t + dt / 2.0,
        state + (dt / 2.0) * k1
    );

    const StateVector k3 = rhs(
        t + dt / 2.0,
        state + (dt / 2.0) * k2
    );

    const StateVector k4 = rhs(
        t + dt,
        state + dt * k3
    );

    return state + (dt / 6.0) *
        (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}


StateVector rk4_step(
    const StateVector& state,
    double t,
    double dt,
    const TimeDependentSparseHamiltonian& H)
{
    if (state.size() != H.size()) {
        throw std::invalid_argument(
            "State dimension does not match Hamiltonian"
        );
    }

    const Complex minus_i{0.0, -1.0};

    // Right-hand side of the Schrodinger equation
    const auto rhs = [&](double time,
                         const StateVector& psi) -> StateVector {
        return minus_i * H.apply(time, psi);
    };

    // RK4 stages
    const StateVector k1 = rhs(t, state);

    const StateVector k2 = rhs(
        t + dt / 2.0,
        state + (dt / 2.0) * k1
    );

    const StateVector k3 = rhs(
        t + dt / 2.0,
        state + (dt / 2.0) * k2
    );

    const StateVector k4 = rhs(
        t + dt,
        state + dt * k3
    );

    return state + (dt / 6.0) *
        (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}
