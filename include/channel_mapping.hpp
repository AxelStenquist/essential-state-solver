#pragma once

#include "hamiltonian.hpp"
#include "state_layout.hpp"
#include "subsystem_layout.hpp"

#include <optional>
#include <vector>
#include <string>
#include <limits>


struct AxisMapping {

    std::optional<std::size_t> source_axis;

    std::size_t offset;


    static AxisMapping fixed(std::size_t index)
    {
        return {std::nullopt, index};
    }


    static AxisMapping continuum(
        std::size_t axis,
        std::size_t offset = 0)
    {
        return {axis, offset};
    }
};


class ChannelMapping
{
public:

    ChannelMapping(
        const StateLayout& source,
        const SubsystemLayout& target
    );

    void add_channel(
        const std::string& channel,
        const std::vector<AxisMapping>& axes
    );

    StateVector embed(
        const StateVector& psi
    ) const;

    const SubsystemLayout& target_layout() const;

    const StateLayout& source_layout() const
    {
        return source_;
    }

private:

    StateLayout source_;

    SubsystemLayout target_;


    static constexpr std::size_t unmapped =
        std::numeric_limits<std::size_t>::max();


    std::vector<std::size_t> source_to_target_;

    std::vector<bool> target_occupied_;
};