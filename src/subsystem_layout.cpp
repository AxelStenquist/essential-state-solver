#include "subsystem_layout.hpp"

#include <limits>
#include <stdexcept>
#include <utility>
#include <unordered_set>


SubsystemLayout::SubsystemLayout(
    std::vector<Subsystem> subsystems)
    : subsystems_(std::move(subsystems))
{
    if (subsystems_.empty()) {

        throw std::invalid_argument(
            "At least one subsystem is required"
        );
    }

    std::unordered_set<std::string> names;

    for (const auto& subsystem : subsystems_) {

        if (subsystem.name.empty()) {

            throw std::invalid_argument(
                "Subsystem name cannot be empty"
            );
        }

        if (subsystem.dimension == 0) {

            throw std::invalid_argument(
                "Subsystem dimension must be positive"
            );
        }

        if (!names.insert(subsystem.name).second) {

            throw std::invalid_argument(
                "Duplicate subsystem name"
            );
        }

        if (total_size_ >
            std::numeric_limits<std::size_t>::max()
            / subsystem.dimension) {

            throw std::overflow_error(
                "Subsystem layout dimension overflow"
            );
        }

        total_size_ *= subsystem.dimension;
    }
}


std::size_t SubsystemLayout::size() const noexcept
{
    return total_size_;
}


std::size_t SubsystemLayout::num_subsystems() const noexcept
{
    return subsystems_.size();
}


const std::vector<Subsystem>&
SubsystemLayout::subsystems() const
{
    return subsystems_;
}


std::size_t SubsystemLayout::axis(
    const std::string& name) const
{
    for (std::size_t i = 0;
         i < subsystems_.size(); ++i) {

        if (subsystems_[i].name == name) {

            return i;
        }
    }

    throw std::out_of_range(
        "Unknown subsystem: " + name
    );
}


std::size_t SubsystemLayout::dimension(
    const std::string& name) const
{
    return subsystems_[axis(name)].dimension;
}


std::size_t SubsystemLayout::index(
    const std::vector<std::size_t>& indices) const
{
    if (indices.size() != subsystems_.size()) {

        throw std::invalid_argument(
            "Incorrect number of subsystem indices"
        );
    }

    std::size_t result = 0;

    for (std::size_t i = 0;
         i < subsystems_.size(); ++i) {

        const std::size_t dim =
            subsystems_[i].dimension;

        if (indices[i] >= dim) {

            throw std::out_of_range(
                "Subsystem index out of range"
            );
        }

        result = result * dim + indices[i];
    }

    return result;
}


std::vector<std::size_t>
SubsystemLayout::coordinates(
    std::size_t index) const
{
    if (index >= total_size_) {

        throw std::out_of_range(
            "Tensor index out of range"
        );
    }

    std::vector<std::size_t> indices(
        subsystems_.size()
    );

    for (std::size_t n = subsystems_.size();
         n > 0; --n) {

        const std::size_t i = n - 1;

        const std::size_t dim =
            subsystems_[i].dimension;

        indices[i] = index % dim;

        index /= dim;
    }

    return indices;
}