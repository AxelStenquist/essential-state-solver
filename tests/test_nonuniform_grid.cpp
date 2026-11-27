
#include "continuum_grid.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

int main()
{
    // Deliberately nonuniform and asymmetric grid
    const ContinuumGrid grid({
        -2.0,
        -1.2,
        -0.3,
        -0.01,
         0.0,
         0.02,
         0.1,
         0.7,
         2.0
    });

    double integral_constant = 0.0;
    double integral_linear = 0.0;

    for (std::size_t k = 0; k < grid.size(); ++k) {

        const double energy = grid.energy(k);
        const double weight = grid.weight(k);

        // All integration weights must be positive
        if (!std::isfinite(weight) || weight <= 0.0) {
            std::cerr << "Invalid integration weight\n";
            return 1;
        }

        integral_constant += weight;

        integral_linear +=
            weight * (2.0 + energy);
    }

    const double constant_error =
        std::abs(integral_constant - 4.0);

    const double linear_error =
        std::abs(integral_linear - 8.0);

    const double tolerance = 1e-12;

    std::cout << std::scientific
              << std::setprecision(16);

    std::cout << "Constant integration error: "
              << constant_error << '\n';

    std::cout << "Linear integration error: "
              << linear_error << '\n';

    if (!std::isfinite(constant_error) ||
        !std::isfinite(linear_error) ||
        constant_error > tolerance ||
        linear_error > tolerance) {

        std::cerr << "Nonuniform integration FAILED\n";
        return 1;
    }

    // Verify that invalid grids are rejected
    bool caught_exception = false;

    try {
        const ContinuumGrid invalid_grid({
            -1.0, 0.0, -0.5, 1.0
        });
    }
    catch (const std::invalid_argument&) {
        caught_exception = true;
    }

    if (!caught_exception) {
        std::cerr << "Grid validation FAILED\n";
        return 1;
    }

    std::cout << "Nonuniform grid test PASSED\n";

    return 0;
}
