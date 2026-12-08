#include "observables.hpp"

#include <stdexcept>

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