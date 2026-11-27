
#pragma once

#include <cstddef>
#include <vector>

class ContinuumGrid {
public:
    // Uniform energy grid
    ContinuumGrid(
        double energy_min,
        double energy_max,
        std::size_t num_points
    );

    // Nonuniform energy grid
    explicit ContinuumGrid(
        std::vector<double> energies
    );

    std::size_t size() const noexcept;

    double energy(std::size_t k) const;

    double weight(std::size_t k) const;

private:
    void calculate_weights();

    std::vector<double> energies_;
    std::vector<double> weights_;
};
