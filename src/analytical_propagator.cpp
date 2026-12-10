#include "analytical_propagator.hpp"

#include <cmath>
#include <stdexcept>


namespace {

bool finite_complex(const Complex& z)
{
    return std::isfinite(z.real())
        && std::isfinite(z.imag());
}


// Numerically stable evaluation of (exp(z) - 1) / z

Complex phi1(const Complex& z)
{
    if (std::abs(z) < 1e-3) {

        return 1.0 + z * (
            0.5 + z * (
                1.0 / 6.0 + z * (
                    1.0 / 24.0
                    + z / 120.0
                )
            )
        );
    }

    return (std::exp(z) - 1.0) / z;
}


// Analytical contribution from a directional transition

Complex transition_factor(
    const Complex& source_energy,
    const Complex& target_energy,
    double duration)
{
    const Complex minus_i(0.0, -1.0);

    const Complex z =
        minus_i
        * (source_energy - target_energy)
        * duration;


    // Factor out the exponential with the larger
    // real exponent to avoid unnecessary overflow.

    if (z.real() <= 0.0) {

        return minus_i * duration
            * std::exp(
                minus_i * target_energy * duration
            )
            * phi1(z);
    }

    return minus_i * duration
        * std::exp(
            minus_i * source_energy * duration
        )
        * phi1(-z);
}

} // namespace

AnalyticalPropagator::AnalyticalPropagator(
    const SparseHamiltonian& H)
{
    // Validate the Hamiltonian dimensions

    if (H.rows() == 0 ||
        H.rows() != H.cols()) {

        throw std::invalid_argument(
            "Analytical propagation requires "
            "a nonempty square Hamiltonian"
        );
    }

    const Eigen::Index N = H.rows();

    diagonal_ = StateVector::Zero(N);


    // Track incoming and outgoing transitions

    std::vector<bool> has_incoming(N, false);
    std::vector<bool> has_outgoing(N, false);


    // Iterate over the nonzero matrix elements

    for (Eigen::Index k = 0;
         k < H.outerSize(); ++k) {

        for (SparseHamiltonian::InnerIterator
             it(H, k); it; ++it) {

            const Eigen::Index row = it.row();
            const Eigen::Index col = it.col();

            const Complex value = it.value();


            if (!finite_complex(value)) {

                throw std::invalid_argument(
                    "Non-finite Hamiltonian element"
                );
            }


            // Diagonal energy and depletion

            if (row == col) {

                diagonal_(row) = value;

                continue;
            }


            // Ignore explicitly stored zeros

            if (value == Complex(0.0, 0.0)) {

                continue;
            }


            // H(row, col) transfers population
            // amplitudes from col to row

            transitions_.push_back({
                col,
                row,
                value
            });

            has_outgoing[col] = true;
            has_incoming[row] = true;
        }
    }


    // Reject cascaded or bidirectional couplings

    for (Eigen::Index i = 0; i < N; ++i) {

        if (has_incoming[i] &&
            has_outgoing[i]) {

            throw std::invalid_argument(
                "Analytical propagation does not "
                "support cascaded or bidirectional "
                "transitions"
            );
        }
    }
}


Eigen::Index AnalyticalPropagator::size() const noexcept
{
    return diagonal_.size();
}

StateVector AnalyticalPropagator::propagate(
    const StateVector& initial,
    double duration) const
{
    // Validate the supplied wavefunction

    if (initial.size() != size()) {

        throw std::invalid_argument(
            "Analytical propagation state "
            "dimension mismatch"
        );
    }

    if (!initial.allFinite()) {

        throw std::invalid_argument(
            "Non-finite initial wavefunction"
        );
    }


    // Validate the propagation duration

    if (!std::isfinite(duration) ||
        duration < 0.0) {

        throw std::invalid_argument(
            "Propagation duration must be "
            "finite and nonnegative"
        );
    }


    if (duration == 0.0) {

        return initial;
    }


    const Complex minus_i(0.0, -1.0);

    StateVector result(size());


    // 1. Independent diagonal evolution

    for (Eigen::Index i = 0;
         i < size(); ++i) {

        result(i) =
            initial(i)
            * std::exp(
                minus_i
                * diagonal_(i)
                * duration
            );
    }


    // 2. Add all directional contributions

    for (const auto& transition : transitions_) {

        const auto source = transition.source;
        const auto target = transition.target;

        result(target) +=
            transition.coupling
            * initial(source)
            * transition_factor(
                diagonal_(source),
                diagonal_(target),
                duration
            );
    }


    // 3. Validate the final wavefunction

    if (!result.allFinite() ||
        !std::isfinite(result.squaredNorm())) {

        throw std::runtime_error(
            "Non-finite analytical propagation result"
        );
    }

    return result;
}