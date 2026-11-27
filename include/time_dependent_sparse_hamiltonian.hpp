
#pragma once

#include "hamiltonian.hpp"

#include <functional>
#include <vector>

class TimeDependentSparseHamiltonian {
public:

    // Constructor: provide the static Hamiltonian
    explicit TimeDependentSparseHamiltonian(
        SparseHamiltonian H0
    );

    // Add a time-dependent coupling f(t) * V
    void add_term(
        SparseHamiltonian V,
        std::function<double(double)> coefficient
    );

    // Add Omega(t) * V + conj(Omega(t)) * V.adjoint()
    void add_complex_term(
        SparseHamiltonian V,
        std::function<Complex(double)> coefficient
    );

    // Compute H(t) * psi without constructing H(t)
    StateVector apply(
        double t,
        const StateVector& psi
    ) const;

    Eigen::Index size() const noexcept;

    // Add a potentially non-Hermitian term f(t) * V
    void add_directional_term(
        SparseHamiltonian V,
        std::function<Complex(double)> coefficient
    );

private:

    struct Term {
        SparseHamiltonian V;
        std::function<double(double)> coefficient;
    };

    struct ComplexTerm {
        SparseHamiltonian V;
        SparseHamiltonian V_adjoint;
        std::function<Complex(double)> coefficient;
    };

    std::vector<ComplexTerm> complex_terms_;

    SparseHamiltonian H0_;
    std::vector<Term> terms_;

    struct DirectionalTerm {
        SparseHamiltonian V;
        std::function<Complex(double)> coefficient;
    };

    std::vector<DirectionalTerm> directional_terms_;

};
