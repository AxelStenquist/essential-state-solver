
#include "hamiltonian.hpp"

#include <stdexcept>

StateVector apply_hamiltonian(
    const Hamiltonian& H,
    const StateVector& psi)
{
    const std::size_t N = psi.size();

    // Check matrix dimensions
    if (H.size() != N) {
        throw std::invalid_argument(
            "Hamiltonian and state dimensions do not match");
    }

    // Initialize result to zero
    StateVector result(N, Complex{0.0, 0.0});

    // Matrix-vector multiplication
    for (std::size_t i = 0; i < N; ++i) {

        if (H[i].size() != N) {
            throw std::invalid_argument(
                "Hamiltonian must be a square matrix");
        }

        for (std::size_t j = 0; j < N; ++j) {
            result[i] += H[i][j] * psi[j];
        }
    }

    return result;
}
