
#include "hamiltonian.hpp"

#include <cmath>
#include <iostream>

int main()
{
    const double tolerance = 1e-12;

    // Initialize a 3x3 Hamiltonian to zero
    Hamiltonian H = Hamiltonian::Zero(3, 3);

    // Define matrix elements
    H(0, 0) = Complex{0.0, -0.1};
    H(1, 0) = Complex{0.3, 0.0};
    H(1, 1) = Complex{1.0, 0.0};
    H(2, 1) = Complex{0.0, 0.4};

    // Initial state
    StateVector psi = StateVector::Zero(3);
    psi(0) = 1.0;
    psi(1) = Complex{0.0, 1.0};

    // Calculate H * psi
    const StateVector result = apply_hamiltonian(H, psi);

    // Analytical result
    StateVector expected = StateVector::Zero(3);
    expected << Complex{0.0, -0.1},
                Complex{0.3, 1.0},
                Complex{-0.4, 0.0};

    for (std::size_t i = 0; i < psi.size(); ++i) {
        if (std::abs(result[i] - expected[i]) > tolerance) {
            std::cerr << "Hamiltonian test FAILED at index "
                      << i << '\n';
            return 1;
        }
    }

    std::cout << "Hamiltonian test PASSED\n";
    return 0;
}
