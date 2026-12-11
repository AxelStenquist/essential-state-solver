#pragma once

#include <cstddef>
#include <string>
#include <vector>


struct Subsystem {

    std::string name;

    std::size_t dimension;
};


class SubsystemLayout
{
public:

    explicit SubsystemLayout(
        std::vector<Subsystem> subsystems
    );

    std::size_t size() const noexcept;

    std::size_t num_subsystems() const noexcept;

    const std::vector<Subsystem>& subsystems() const;

    std::size_t axis(
        const std::string& name
    ) const;

    std::size_t dimension(
        const std::string& name
    ) const;

    std::size_t index(
        const std::vector<std::size_t>& indices
    ) const;

    std::vector<std::size_t> coordinates(
        std::size_t index
    ) const;

private:

    std::vector<Subsystem> subsystems_;

    std::size_t total_size_ = 1;
};