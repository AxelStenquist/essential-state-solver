#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct ChannelInfo {
    std::string name;
    std::vector<std::size_t> shape;

    std::size_t offset;
    std::size_t size;
};

class StateLayout {
public:

    void add_channel(
        const std::string& name,
        const std::vector<std::size_t>& shape
    );

    std::size_t size() const;

    std::size_t num_channels() const;

    const ChannelInfo& channel(
        const std::string& name
    ) const;

    const std::vector<ChannelInfo>& channels() const;

    std::size_t index(
        const std::string& name,
        const std::vector<std::size_t>& indices
    ) const;

private:

    std::vector<ChannelInfo> channels_;

    std::size_t total_size_ = 0;
};