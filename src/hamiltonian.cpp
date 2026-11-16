
#include "hamiltonian.hpp"

#include <stdexcept>

StateVector apply_hamiltonian(
    const Hamiltonian& H,
    const StateVector& psi)
{
    if (H.rows() != H.cols() || H.cols() != psi.size()) {
        throw std::invalid_argument(
            "Incompatible Hamiltonian and state dimensions"
        );
    }

    return H * psi;
}
