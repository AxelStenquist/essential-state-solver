
#include "time_dependent_sparse_hamiltonian.hpp"

#include <stdexcept>
#include <utility>

// Constructor
TimeDependentSparseHamiltonian::TimeDependentSparseHamiltonian(
    SparseHamiltonian H0
)
    : H0_(std::move(H0))
{
    if (H0_.rows() != H0_.cols()) {
        throw std::invalid_argument(
            "Static Hamiltonian must be square"
        );
    }
}

// Add one time-dependent coupling
void TimeDependentSparseHamiltonian::add_term(
    SparseHamiltonian V,
    std::function<double(double)> coefficient
)
{
    if (V.rows() != H0_.rows() ||
        V.cols() != H0_.cols()) {
        throw std::invalid_argument(
            "Coupling matrix dimensions do not match H0"
        );
    }

    if (!coefficient) {
        throw std::invalid_argument(
            "Time-dependent coefficient must be valid"
        );
    }

    terms_.push_back({
        std::move(V),
        std::move(coefficient)
    });
}

void TimeDependentSparseHamiltonian::add_complex_term(
    SparseHamiltonian V,
    std::function<Complex(double)> coefficient
)
{
    if (V.rows() != H0_.rows() ||
        V.cols() != H0_.cols()) {
        throw std::invalid_argument(
            "Complex coupling dimensions do not match H0"
        );
    }

    if (!coefficient) {
        throw std::invalid_argument(
            "Complex time-dependent coefficient must be valid"
        );
    }

    // Construct the Hermitian conjugate once
    SparseHamiltonian V_adjoint = V.adjoint();

    complex_terms_.push_back({
        std::move(V),
        std::move(V_adjoint),
        std::move(coefficient)
    });
}


void TimeDependentSparseHamiltonian::add_directional_term(
    SparseHamiltonian V,
    std::function<Complex(double)> coefficient
)
{
    if (V.rows() != H0_.rows() ||
        V.cols() != H0_.cols()) {
        throw std::invalid_argument(
            "Directional coupling dimensions do not match H0"
        );
    }

    if (!coefficient) {
        throw std::invalid_argument(
            "Directional coefficient must be valid"
        );
    }

    directional_terms_.push_back({
        std::move(V),
        std::move(coefficient)
    });
}


// Apply the Hamiltonian to a state
StateVector TimeDependentSparseHamiltonian::apply(
    double t,
    const StateVector& psi
) const
{
    if (psi.size() != H0_.cols()) {
        throw std::invalid_argument(
            "State dimension does not match Hamiltonian"
        );
    }

    // Static contribution
    StateVector result = H0_ * psi;

    // Time-dependent contributions
    for (const auto& term : terms_) {

        const double coefficient =
            term.coefficient(t);

        result += coefficient * (term.V * psi);
    }

    // Complex time-dependent contributions
    for (const auto& term : complex_terms_) {

        const Complex Omega = term.coefficient(t);

        result += Omega * (term.V * psi);
        result += std::conj(Omega) * (term.V_adjoint * psi);
    }

    // Directional, potentially non-Hermitian contributions
    for (const auto& term : directional_terms_) {

        const Complex coefficient = term.coefficient(t);

        result += coefficient * (term.V * psi);
    }

    return result;
}

// Number of quantum states
Eigen::Index TimeDependentSparseHamiltonian::size() const noexcept
{
    return H0_.rows();
}
