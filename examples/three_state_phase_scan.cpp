
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <complex>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>

int main()
{
    const int N = 3;

    const double pi = std::acos(-1.0);

    const double dt = 0.01;
    const double t_start = -8.0;
    const double t_end = 8.0;

    const int steps = static_cast<int>(
        std::round((t_end - t_start) / dt)
    );

    const double Omega0 = 0.8;
    const double sigma = 2.0;

    // Shared Gaussian envelope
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

    // Output file
    std::ofstream output("results/three_state_phase_scan.csv");

    if (!output) {
        std::cerr << "Could not open output file\n";
        return 1;
    }

    output << std::setprecision(16);
    output << "phase,P0,P1,P2\n";

    // Scan the phase of the direct 0 -> 2 coupling
    for (int n = 0; n <= 100; ++n) {

        const double phi02 = 2.0 * pi * n / 100.0;

        TimeDependentSparseHamiltonian H(H0);

        // 0 -> 1 coupling
        H.add_complex_term(
            V01,
            [=](double t) -> Complex {
                return Complex{envelope(t), 0.0};
            }
        );

        // 1 -> 2 coupling
        H.add_complex_term(
            V12,
            [=](double t) -> Complex {
                return Complex{envelope(t), 0.0};
            }
        );

        // Direct 0 -> 2 coupling with variable phase
        H.add_complex_term(
            V02,
            [=](double t) -> Complex {
                return std::polar(envelope(t), phi02);
            }
        );

        // Initial state |0>
        StateVector psi = StateVector::Zero(N);
        psi(0) = 1.0;

        // Propagate
        for (int step = 0; step < steps; ++step) {
            const double t = t_start + step * dt;

            psi = rk4_step(psi, t, dt, H);
        }

        output << phi02 << ","
               << std::norm(psi(0)) << ","
               << std::norm(psi(1)) << ","
               << std::norm(psi(2)) << '\n';
    }

    std::cout << "Three-state phase scan completed\n";
    std::cout << "Results saved to results/three_state_phase_scan.csv\n";

    return 0;
}
