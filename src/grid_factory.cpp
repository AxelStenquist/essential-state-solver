
#include "grid_factory.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

ContinuumGrid make_symmetric_grid(
    double inner_boundary,
    double middle_boundary,
    double outer_boundary,
    std::size_t inner_intervals,
    std::size_t middle_intervals,
    std::size_t outer_intervals)
{
    // Validate boundaries and interval counts
    if (!std::isfinite(inner_boundary) ||
        !std::isfinite(middle_boundary) ||
        !std::isfinite(outer_boundary) ||
        inner_boundary <= 0.0 ||
        middle_boundary <= inner_boundary ||
        outer_boundary <= middle_boundary ||
        inner_intervals == 0 ||
        middle_intervals == 0 ||
        outer_intervals == 0) {

        throw std::invalid_argument(
            "Invalid symmetric grid parameters"
        );
    }

    // Construct positive half of the energy grid
    std::vector<double> positive;

    positive.reserve(
        inner_intervals +
        middle_intervals +
        outer_intervals
    );

    // Append a region, excluding its left endpoint
    const auto append_region =
        [&positive](
            double left,
            double right,
            std::size_t intervals)
        {
            for (std::size_t k = 1;
                 k <= intervals; ++k) {

                const double fraction =
                    static_cast<double>(k) /
                    static_cast<double>(intervals);

                positive.push_back(
                    left + (right - left) * fraction
                );
            }
        };

    append_region(
        0.0, inner_boundary, inner_intervals
    );

    append_region(
        inner_boundary,
        middle_boundary,
        middle_intervals
    );

    append_region(
        middle_boundary,
        outer_boundary,
        outer_intervals
    );

    // Construct the complete symmetric grid
    std::vector<double> energies;

    energies.reserve(2 * positive.size() + 1);

    // Negative energies in increasing order
    for (auto it = positive.rbegin();
         it != positive.rend(); ++it) {

        energies.push_back(-(*it));
    }

    // Central resonance
    energies.push_back(0.0);

    // Positive energies
    for (double energy : positive) {
        energies.push_back(energy);
    }

    return ContinuumGrid(std::move(energies));
}


ContinuumGrid make_symmetric_log_grid(
    double inner_boundary,
    double middle_boundary,
    double outer_boundary,
    std::size_t inner_intervals,
    std::size_t log_intervals,
    std::size_t outer_intervals)
{
    // Validate parameters
    if (!std::isfinite(inner_boundary) ||
        !std::isfinite(middle_boundary) ||
        !std::isfinite(outer_boundary) ||
        inner_boundary <= 0.0 ||
        middle_boundary <= inner_boundary ||
        outer_boundary <= middle_boundary ||
        inner_intervals == 0 ||
        log_intervals == 0 ||
        outer_intervals == 0) {

        throw std::invalid_argument(
            "Invalid logarithmic grid parameters"
        );
    }

    // Positive half of the energy grid
    std::vector<double> positive;

    positive.reserve(
        inner_intervals +
        log_intervals +
        outer_intervals
    );

    // Region 1: Linear central region
    for (std::size_t k = 1;
         k <= inner_intervals; ++k) {

        const double fraction =
            static_cast<double>(k)
            / static_cast<double>(inner_intervals);

        positive.push_back(
            inner_boundary * fraction
        );
    }

    // Region 2: Logarithmic intermediate region
    const double log_ratio =
        std::log(middle_boundary / inner_boundary);

    for (std::size_t k = 1;
         k <= log_intervals; ++k) {

        const double fraction =
            static_cast<double>(k)
            / static_cast<double>(log_intervals);

        positive.push_back(
            inner_boundary
            * std::exp(log_ratio * fraction)
        );
    }

    // Ensure exact region boundary
    positive.back() = middle_boundary;

    // Region 3: Linear outer region
    for (std::size_t k = 1;
         k <= outer_intervals; ++k) {

        const double fraction =
            static_cast<double>(k)
            / static_cast<double>(outer_intervals);

        positive.push_back(
            middle_boundary
            + (outer_boundary - middle_boundary)
            * fraction
        );
    }

    positive.back() = outer_boundary;

    // Construct complete symmetric grid
    std::vector<double> energies;

    energies.reserve(2 * positive.size() + 1);

    // Negative energies
    for (auto it = positive.rbegin();
         it != positive.rend(); ++it) {

        energies.push_back(-(*it));
    }

    // Central resonance
    energies.push_back(0.0);

    // Positive energies
    for (double energy : positive) {
        energies.push_back(energy);
    }

    return ContinuumGrid(std::move(energies));
}
