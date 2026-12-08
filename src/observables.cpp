#include "observables.hpp"

#include <stdexcept>
#include <cmath>
#include <complex>

namespace {

void validate_state(
    const StateVector& psi,
    const StateLayout& layout)
{
    if (static_cast<std::size_t>(psi.size())
        != layout.size()) {

        throw std::invalid_argument(
            "State vector size does not match layout"
        );
    }
}

double population_of_channel(
    const StateVector& psi,
    const ChannelInfo& channel)
{
    return psi.segment(
        static_cast<Eigen::Index>(channel.offset),
        static_cast<Eigen::Index>(channel.size)
    ).squaredNorm();
}

}


double channel_population(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name)
{
    validate_state(psi, layout);

    return population_of_channel(
        psi, layout.channel(name)
    );
}


std::vector<ChannelPopulation> calculate_populations(
    const StateVector& psi,
    const StateLayout& layout)
{
    validate_state(psi, layout);

    std::vector<ChannelPopulation> populations;

    populations.reserve(layout.num_channels());

    for (const auto& channel : layout.channels()) {

        populations.push_back({
            channel.name,
            population_of_channel(psi, channel)
        });
    }

    return populations;
}


double total_population(
    const StateVector& psi)
{
    return psi.squaredNorm();
}



std::vector<double> channel_marginal(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name,
    std::size_t axis)
{
    validate_state(psi, layout);

    const auto& channel = layout.channel(name);

    if (axis >= channel.shape.size()) {
        throw std::out_of_range(
            "Invalid marginal axis"
        );
    }

    const std::size_t n = channel.shape[axis];

    // Number of consecutive amplitudes associated
    // with one index along the retained axis
    std::size_t stride = 1;

    for (std::size_t d = axis + 1;
         d < channel.shape.size(); ++d) {

        stride *= channel.shape[d];
    }

    const std::size_t block_size = n * stride;

    std::vector<double> marginal(n, 0.0);

    for (std::size_t base = 0;
         base < channel.size;
         base += block_size) {

        for (std::size_t i = 0; i < n; ++i) {

            const std::size_t offset =
                channel.offset + base + i * stride;

            marginal[i] += psi.segment(
                static_cast<Eigen::Index>(offset),
                static_cast<Eigen::Index>(stride)
            ).squaredNorm();
        }
    }

    return marginal;
}


std::vector<double> channel_spectrum(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name,
    std::size_t axis,
    const ContinuumGrid& grid)
{
    auto spectrum = channel_marginal(
        psi, layout, name, axis
    );

    if (spectrum.size() != grid.size()) {
        throw std::invalid_argument(
            "Grid size does not match channel axis"
        );
    }

    for (std::size_t i = 0;
         i < spectrum.size(); ++i) {

        const double weight = grid.weight(i);

        if (!std::isfinite(weight) || weight <= 0.0) {
            throw std::invalid_argument(
                "Invalid quadrature weight"
            );
        }

        spectrum[i] /= weight;
    }

    return spectrum;
}

ChannelDistribution channel_marginal_nd(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name,
    const std::vector<std::size_t>& axes)
{
    validate_state(psi, layout);

    const auto& channel = layout.channel(name);

    const std::size_t rank = channel.shape.size();

    ChannelDistribution result;

    std::vector<bool> used(rank, false);

    std::size_t result_size = 1;

    // Construct the output shape
    for (const auto axis : axes) {

        if (axis >= rank) {
            throw std::out_of_range(
                "Invalid marginal axis"
            );
        }

        if (used[axis]) {
            throw std::invalid_argument(
                "Duplicate marginal axis"
            );
        }

        used[axis] = true;

        result.shape.push_back(
            channel.shape[axis]
        );

        result_size *= channel.shape[axis];
    }

    result.values.resize(result_size, 0.0);

    // Calculate input strides
    std::vector<std::size_t> strides(rank, 1);

    for (std::size_t d = rank; d > 1; --d) {

        strides[d - 2] =
            strides[d - 1] * channel.shape[d - 1];
    }

    // Iterate over every amplitude in the channel
    for (std::size_t k = 0;
         k < channel.size; ++k) {

        std::size_t output_index = 0;

        for (const auto axis : axes) {

            const std::size_t index =
                (k / strides[axis])
                % channel.shape[axis];

            output_index =
                output_index * channel.shape[axis]
                + index;
        }

        result.values[output_index] += std::norm(
            psi(static_cast<Eigen::Index>(
                channel.offset + k
            ))
        );
    }

    return result;
}

ChannelDistribution channel_spectrum_nd(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name,
    const std::vector<std::size_t>& axes,
    const std::vector<
        std::reference_wrapper<const ContinuumGrid>
    >& grids)
{
    auto result = channel_marginal_nd(
        psi, layout, name, axes
    );

    if (grids.size() != axes.size()) {
        throw std::invalid_argument(
            "Incorrect number of continuum grids"
        );
    }

    // Validate the grids and weights
    for (std::size_t d = 0;
         d < grids.size(); ++d) {

        const auto& grid = grids[d].get();

        if (grid.size() != result.shape[d]) {
            throw std::invalid_argument(
                "Grid size does not match marginal axis"
            );
        }

        for (std::size_t i = 0;
             i < grid.size(); ++i) {

            const double w = grid.weight(i);

            if (!std::isfinite(w) || w <= 0.0) {
                throw std::invalid_argument(
                    "Invalid quadrature weight"
                );
            }
        }
    }

    // Calculate output strides
    const std::size_t rank = result.shape.size();

    std::vector<std::size_t> strides(rank, 1);

    for (std::size_t d = rank; d > 1; --d) {

        strides[d - 2] =
            strides[d - 1] * result.shape[d - 1];
    }

    // Convert probabilities into densities
    for (std::size_t k = 0;
         k < result.values.size(); ++k) {

        double weight = 1.0;

        for (std::size_t d = 0; d < rank; ++d) {

            const std::size_t index =
                (k / strides[d])
                % result.shape[d];

            weight *= grids[d].get().weight(index);
        }

        if (!std::isfinite(weight) || weight <= 0.0) {
            throw std::overflow_error(
                "Invalid combined quadrature weight"
            );
        }

        result.values[k] /= weight;
    }

    return result;
}