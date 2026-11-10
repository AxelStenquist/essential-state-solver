
#include "hamiltonian_builder.hpp"

#include <cmath>
#include <complex>
#include <iostream>

int main()
{
    const double tolerance = 1e-12;

    HamiltonianBuilder builder(3);

    builder.add_energy(1, 1.2);
    builder.add_energy(2, 2.3);

    builder.add_rabi_coupling(0, 1, 0.4);
    builder.add_directional_coupling(1, 2, Complex{0.0, 0.3});
    builder.add_decay(1, 0.2);

    const Hamiltonian H = builder.build();

    // Expected Hamiltonian, calculated independently
    const Hamiltonian expected = {
        {{0.0, 0.0}, {0.2, 0.0},  {0.0, 0.0}},
        {{0.2, 0.0}, {1.2,-0.1},  {0.0, 0.0}},
        {{0.0, 0.0}, {0.0, 0.3},  {2.3, 0.0}}
    };

    for (std::size_t i = 0; i < H.size(); ++i) {
        for (std::size_t j = 0; j < H[i].size(); ++j) {

            const double error =
                std::abs(H[i][j] - expected[i][j]);

            if (error > tolerance) {
                std::cerr << "Hamiltonian builder test FAILED at ("
                          << i << ", " << j << ")\n";

                std::cerr << "Expected: " << expected[i][j]
                          << ", obtained: " << H[i][j] << '\n';

                return 1;
            }
        }
    }

    // Test complex Rabi coupling
    {
        HamiltonianBuilder builder(2);

        const std::complex<double> Omega(0.4, 0.6);

        builder.add_complex_rabi_coupling(0, 1, Omega);

        const Hamiltonian H = builder.build();

        const double tolerance = 1e-12;

        if (std::abs(H[0][1] - std::conj(Omega) / 2.0)
                > tolerance ||
            std::abs(H[1][0] - Omega / 2.0)
                > tolerance) {

            std::cerr << "Complex Rabi coupling test FAILED\n";
            return 1;
        }
    }

    std::cout << "Hamiltonian builder test PASSED\n";
    return 0;
}
