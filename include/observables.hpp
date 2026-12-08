#pragma once

#include "propagator.hpp"
#include "state_layout.hpp"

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