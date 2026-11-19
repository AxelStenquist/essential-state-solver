
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <complex>
#include <iostream>

StateVector simulate_phase(double phi02)
{
    const int N = 3;

    const double dt = 0.01;
    const double t_start = -8.0;
    const int steps = 1600;

    const double Omega0 = 0.8;
    const double sigma = 2.0;

    // Gaussian laser envelope
    const auto envelope = [=](double t) {
        const double x = t / sigma;
        return Omega0 * std::exp(-0.5 * x * x);
    };

    // Static Hamiltonian
    SparseHamiltonian H0(N, N);

    // Directional coupling matrices
    SparseHamiltonian V01(N, N);
    SparseHamiltonian V12(N, N);
    SparseHamiltonian V02(N, N);

    V01.insert(1, 0) = 0.5;
    V12.insert(2, 1) = 0.5;
    V02.insert(2, 0) = 0.5;

    V01.makeCompressed();
    V12.makeCompressed();
    V02.makeCompressed();

    // Generalized time-dependent Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    H.add_complex_term(
        V01,
        [=](double t) -> Complex {
            return Complex{envelope(t), 0.0};
        }
    );

    H.add_complex_term(
        V12,
        [=](double t) -> Complex {
            return Complex{envelope(t), 0.0};
        }
    );

    H.add_complex_term(
        V02,
        [=](double t) -> Complex {
            return std::polar(envelope(t), phi02);
        }
    );

    // Initial state |0>
    StateVector psi = StateVector::Zero(N);
    psi(0) = 1.0;

    // RK4 propagation
    for (int n = 0; n < steps; ++n) {
        const double t = t_start + n * dt;
        psi = rk4_step(psi, t, dt, H);
    }

    return psi;
}

int main()
{
    const double pi = std::acos(-1.0);

    const double tolerance = 1e-9;

    // Four phases for testing
    const StateVector psi0 = simulate_phase(0.0);
    const StateVector psi2pi = simulate_phase(2.0 * pi);
    const StateVector psi_plus = simulate_phase(pi / 2.0);
    const StateVector psi_minus = simulate_phase(3.0 * pi / 2.0);

    // 1. Norm conservation
    for (const StateVector& psi :
         {psi0, psi2pi, psi_plus, psi_minus}) {

        const double norm_error =
            std::abs(psi.squaredNorm() - 1.0);

        if (!std::isfinite(norm_error) ||
            norm_error > tolerance) {

            std::cerr << "Norm conservation FAILED\n";
            return 1;
        }
    }

    // 2. Periodicity in phase
    const double periodicity_error =
        (psi0 - psi2pi).norm();

    if (!std::isfinite(periodicity_error) ||
        periodicity_error > tolerance) {

        std::cerr << "Phase periodicity FAILED\n";
        return 1;
    }

    // 3. Phase-sensitive population transfer
    const double P1_plus = std::norm(psi_plus(1));
    const double P2_plus = std::norm(psi_plus(2));

    const double P1_minus = std::norm(psi_minus(1));
    const double P2_minus = std::norm(psi_minus(2));

    std::cout << "P1(pi/2) = " << P1_plus << '\n';
    std::cout << "P2(pi/2) = " << P2_plus << '\n';

    std::cout << "P1(3pi/2) = " << P1_minus << '\n';
    std::cout << "P2(3pi/2) = " << P2_minus << '\n';

    // Check that the preferred excited state changes
    if (!(P2_plus > P1_plus &&
          P1_minus > P2_minus)) {

        std::cerr << "Phase-sensitive control FAILED\n";
        return 1;
    }

    std::cout << "Three-state phase test PASSED\n";
    return 0;
}
