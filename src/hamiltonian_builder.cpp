
#include "hamiltonian_builder.hpp"

#include <stdexcept>

// Constructor: initialize an NxN zero matrix
HamiltonianBuilder::HamiltonianBuilder(std::size_t N)
    : H_(Hamiltonian::Zero(N, N))
{
    if (N == 0) {
        throw std::invalid_argument(
            "Number of states must be positive");
    }
}

// Check that a state index exists
void HamiltonianBuilder::check_state(std::size_t state) const
{
    if (state >= static_cast<std::size_t>(H_.rows())) {
        throw std::out_of_range("Invalid state index");
    }
}

// Add an energy to the diagonal
void HamiltonianBuilder::add_energy(
    std::size_t state, double energy)
{
    check_state(state);
    H_(state, state) += energy;
}

// Add bidirectional Hermitian Rabi coupling
void HamiltonianBuilder::add_rabi_coupling(
    std::size_t i, std::size_t j, double Omega)
{
    check_state(i);
    check_state(j);

    if (i == j) {
        throw std::invalid_argument(
            "Rabi coupling requires two different states");
    }

    H_(i, j) += Omega / 2.0;
    H_(j, i) += Omega / 2.0;
}

// Add complex Rabi coupling
void HamiltonianBuilder::add_complex_rabi_coupling(
    std::size_t a,
    std::size_t b,
    std::complex<double> Omega)
{
    if (a >= static_cast<std::size_t>(H_.rows()) ||
        b >= static_cast<std::size_t>(H_.rows()) ||
        a == b) {
        throw std::out_of_range(
            "Invalid state indices for Rabi coupling"
        );
    }

    H_(a, b) += std::conj(Omega) / 2.0;
    H_(b, a) += Omega / 2.0;
}

// Add directional coupling from one state to another
void HamiltonianBuilder::add_directional_coupling(
    std::size_t from, std::size_t to, Complex V)
{
    check_state(from);
    check_state(to);

    H_(to, from) += V;
}

// Add non-Hermitian decay
void HamiltonianBuilder::add_decay(
    std::size_t state, double Gamma)
{
    check_state(state);

    if (Gamma < 0.0) {
        throw std::invalid_argument(
            "Decay rate cannot be negative");
    }

    H_(state, state) -= Complex{0.0, Gamma / 2.0};
}

// Return the numerical Hamiltonian
Hamiltonian HamiltonianBuilder::build() const
{
    return H_;
}
