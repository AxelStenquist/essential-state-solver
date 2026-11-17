
#include "hamiltonian.hpp"
#include "propagator.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include <iomanip>


int main()
{
    const int steps = 1000;
    const double dt = 0.001;

    const std::vector<int> sizes = {
        5, 10, 20, 50, 100, 200, 500, 1000
    };

    std::cout << std::setprecision(17);
    std::cout << "N,time_per_step_us,final_norm-1\n";

    for (const int N : sizes) {

        Hamiltonian H = Hamiltonian::Zero(N, N);

        for (int i = 0; i < N; ++i) {
            H(i, i) = static_cast<double>(i) / N;

            if (i + 1 < N) {
                H(i, i + 1) = 0.1;
                H(i + 1, i) = 0.1;
            }
        }

        StateVector psi = StateVector::Zero(N);
        psi(0) = 1.0;

        const auto start = std::chrono::steady_clock::now();

        for (int n = 0; n < steps; ++n) {
            psi = rk4_step(psi, H, dt);
        }

        const auto end = std::chrono::steady_clock::now();

        const std::chrono::duration<double> elapsed =
            end - start;

        std::cout << N << ","
                  << elapsed.count() / steps * 1e6 << ","
                  << psi.squaredNorm() - 1.0 << "\n";
    }

    return 0;
}
