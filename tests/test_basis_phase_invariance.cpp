
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <complex>
#include <functional>
#include <iomanip>
#include <iostream>
#include <algorithm>

int main()
{
    const int N = 3;

    const double dt = 0.01;
    const int steps = 1600;
    const double t_start = -8.0;

    const double tolerance = 1e-10;

    // Physical coupling phases
    const double phi01 = 0.0;
    const double phi12 = 0.0;
    const double phi02 = 0.7;

    // Arbitrary basis phases
    const double chi0 = 0.3;
    const double chi1 = -0.8;
    const double chi2 = 1.2;

    // Gaussian envelope
    const auto envelope = [](double t) {
        const double Omega0 = 0.8;
        const double sigma = 2.0;
        const double x = t / sigma;

        return Omega0 * std::exp(-0.5 * x * x);
    };

    // Construct directional coupling matrices
    SparseHamiltonian V01(N, N);
    SparseHamiltonian V12(N, N);
    SparseHamiltonian V02(N, N);

    V01.insert(1, 0) = 0.5;
    V12.insert(2, 1) = 0.5;
    V02.insert(2, 0) = 0.5;

    V01.makeCompressed();
    V12.makeCompressed();
    V02.makeCompressed();

    SparseHamiltonian H0(N, N);

    // Original Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    // Rephased Hamiltonian
    TimeDependentSparseHamiltonian H_rephased(H0);

    // Helper to add a phase-dependent coupling
    const auto add_coupling =
        [&](TimeDependentSparseHamiltonian& target,
            const SparseHamiltonian& V,
            double phase) {

            target.add_complex_term(
                V,
                [=](double t) -> Complex {
                    return std::polar(envelope(t), phase);
                }
            );
        };

    // Original coupling phases
    add_coupling(H, V01, phi01);
    add_coupling(H, V12, phi12);
    add_coupling(H, V02, phi02);

    // Transformed coupling phases
    add_coupling(
        H_rephased, V01,
        phi01 + chi0 - chi1
    );

    add_coupling(
        H_rephased, V12,
        phi12 + chi1 - chi2
    );

    add_coupling(
        H_rephased, V02,
        phi02 + chi0 - chi2
    );

    // Initial state in original basis
    StateVector psi = StateVector::Zero(N);
    psi(0) = 1.0;

    // Initial state in transformed basis
    StateVector psi_rephased = StateVector::Zero(N);
    psi_rephased(0) = std::polar(1.0, -chi0);

    // Propagate both representations
    for (int n = 0; n < steps; ++n) {

        const double t = t_start + n * dt;

        psi = rk4_step(psi, t, dt, H);

        psi_rephased = rk4_step(
            psi_rephased, t, dt, H_rephased
        );
    }

    // Transform the rephased state back
    StateVector psi_back = psi_rephased;

    psi_back(0) *= std::polar(1.0, chi0);
    psi_back(1) *= std::polar(1.0, chi1);
    psi_back(2) *= std::polar(1.0, chi2);

    // Compare complex amplitudes
    const double state_error =
        (psi - psi_back).norm();

    // Compare populations
    double population_error = 0.0;

    for (int i = 0; i < N; ++i) {

        const double error = std::abs(
            std::norm(psi(i)) -
            std::norm(psi_rephased(i))
        );

        population_error = std::max(
            population_error, error
        );
    }

    std::cout << std::scientific
              << std::setprecision(16);

    std::cout << "State error: "
              << state_error << '\n';

    std::cout << "Maximum population error: "
              << population_error << '\n';

    if (!std::isfinite(state_error) ||
        !std::isfinite(population_error) ||
        state_error > tolerance ||
        population_error > tolerance) {

        std::cerr << "Basis-phase invariance test FAILED\n";
        return 1;
    }

    std::cout << "Basis-phase invariance test PASSED\n";

    return 0;
}
