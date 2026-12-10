#pragma once

#include "hamiltonian.hpp"

#include <vector>


class AnalyticalPropagator
{
public:

    explicit AnalyticalPropagator(
        const SparseHamiltonian& H
    );

    StateVector propagate(
        const StateVector& initial,
        double duration
    ) const;

    Eigen::Index size() const noexcept;

private:

    struct Transition {

        Eigen::Index source;
        Eigen::Index target;

        Complex coupling;
    };

    StateVector diagonal_;

    std::vector<Transition> transitions_;
};