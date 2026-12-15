#include "state_layout.hpp"

#include <limits>
#include <stdexcept>


void StateLayout::add_channel(
    const std::string& name,
    const std::vector<std::size_t>& shape)
{
    if (name.empty()) {
        throw std::invalid_argument(
            "Channel name cannot be empty"
        );
    }

    // Verify that the name is unique
    for (const auto& c : channels_) {

        if (c.name == name) {
            throw std::invalid_argument(
                "Duplicate channel: " + name
            );
        }
    }

    // Calculate the number of amplitudes
    std::size_t channel_size = 1;

    const auto max_size =
        std::numeric_limits<std::size_t>::max();

    for (const auto dimension : shape) {

        if (dimension == 0) {
            throw std::invalid_argument(
                "Channel dimensions must be positive"
            );
        }

        if (channel_size > max_size / dimension) {
            throw std::overflow_error(
                "Channel size overflow"
            );
        }

        channel_size *= dimension;
    }

    if (channel_size > max_size - total_size_) {
        throw std::overflow_error(
            "State layout size overflow"
        );
    }

    channels_.push_back({
        name,
        shape,
        total_size_,
        channel_size
    });

    total_size_ += channel_size;
}


std::size_t StateLayout::size() const
{
    return total_size_;
}


std::size_t StateLayout::num_channels() const
{
    return channels_.size();
}


const ChannelInfo& StateLayout::channel(
    const std::string& name) const
{
    for (const auto& c : channels_) {

        if (c.name == name) {
            return c;
        }
    }

    throw std::out_of_range(
        "Unknown channel: " + name
    );
}


const std::vector<ChannelInfo>&
StateLayout::channels() const
{
    return channels_;
}


std::size_t StateLayout::index(
    const std::string& name,
    const std::vector<std::size_t>& indices) const
{
    const auto& c = channel(name);

    if (indices.size() != c.shape.size()) {
        throw std::invalid_argument(
            "Incorrect number of channel indices"
        );
    }

    std::size_t local_index = 0;

    for (std::size_t i = 0;
         i < indices.size(); ++i) {

        if (indices[i] >= c.shape[i]) {
            throw std::out_of_range(
                "Channel index out of bounds"
            );
        }

        local_index =
            local_index * c.shape[i] + indices[i];
    }

    return c.offset + local_index;
}