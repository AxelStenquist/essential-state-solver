#pragma once

#include "propagator.hpp"
#include "state_layout.hpp"
#include "continuum_grid.hpp"
#include <functional>

#include <string>
#include <vector>

struct ChannelPopulation {
    std::string name;
    double population;
};

double channel_population(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name
);

std::vector<ChannelPopulation> calculate_populations(
    const StateVector& psi,
    const StateLayout& layout
);

double total_population(
    const StateVector& psi
);

std::vector<double> channel_marginal(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name,
    std::size_t axis
);

std::vector<double> channel_spectrum(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name,
    std::size_t axis,
    const ContinuumGrid& grid
);

struct ChannelDistribution {
    std::vector<std::size_t> shape;
    std::vector<double> values;
};

ChannelDistribution channel_marginal_nd(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name,
    const std::vector<std::size_t>& axes
);

ChannelDistribution channel_spectrum_nd(
    const StateVector& psi,
    const StateLayout& layout,
    const std::string& name,
    const std::vector<std::size_t>& axes,
    const std::vector<
        std::reference_wrapper<const ContinuumGrid>
    >& grids
);