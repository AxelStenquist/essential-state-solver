
#include "continuum_grid.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

// Uniform grid constructor
ContinuumGrid::ContinuumGrid(
    double energy_min,
    double energy_max,
    std::size_t num_points)
{
    if (!std::isfinite(energy_min) ||
        !std::isfinite(energy_max) ||
        energy_max <= energy_min ||
        num_points < 2) {

        throw std::invalid_argument(
            "Invalid continuum energy grid"
        );
    }

    const double de =
        (energy_max - energy_min)
        / static_cast<double>(num_points - 1);

    energies_.resize(num_points);

    for (std::size_t k = 0; k < num_points; ++k) {
        energies_[k] = energy_min + k * de;
    }

    calculate_weights();
}

// Nonuniform grid constructor
ContinuumGrid::ContinuumGrid(
    std::vector<double> energies)
    : energies_(std::move(energies))
{
    calculate_weights();
}

// Calculate trapezoidal integration weights
void ContinuumGrid::calculate_weights()
{
    const std::size_t N = energies_.size();

    if (N < 2) {
        throw std::invalid_argument(
            "Continuum grid requires at least two points"
        );
    }

    // Validate energy values
    for (std::size_t k = 0; k < N; ++k) {

        if (!std::isfinite(energies_[k])) {
            throw std::invalid_argument(
                "Continuum energies must be finite"
            );
        }

        if (k > 0 &&
            energies_[k] <= energies_[k - 1]) {

            throw std::invalid_argument(
                "Continuum energies must be strictly increasing"
            );
        }
    }

    weights_.resize(N);

    // Left endpoint
    weights_.front() =
        0.5 * (energies_[1] - energies_[0]);

    // Interior points
    for (std::size_t k = 1; k < N - 1; ++k) {

        weights_[k] =
            0.5 * (
                energies_[k + 1]
                - energies_[k - 1]
            );
    }

    // Right endpoint
    weights_.back() =
        0.5 * (energies_[N - 1] - energies_[N - 2]);
}

std::size_t ContinuumGrid::size() const noexcept
{
    return energies_.size();
}

double ContinuumGrid::energy(std::size_t k) const
{
    return energies_.at(k);
}

double ContinuumGrid::weight(std::size_t k) const
{
    return weights_.at(k);
}
