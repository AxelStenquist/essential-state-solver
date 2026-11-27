
#include "grid_factory.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

int main()
{
    const double inner = 0.002;
    const double middle = 0.5;
    const double outer = 2.0;

    const std::size_t Ni = 40;
    const std::size_t Nlog = 100;
    const std::size_t No = 30;

    const double tolerance = 1e-12;

    const ContinuumGrid grid =
        make_symmetric_log_grid(
            inner,
            middle,
            outer,
            Ni,
            Nlog,
            No
        );

    const std::size_t expected_size =
        2 * (Ni + Nlog + No) + 1;

    if (grid.size() != expected_size) {
        std::cerr << "Incorrect grid size\n";
        return 1;
    }

    const std::size_t center = grid.size() / 2;

    if (grid.energy(center) != 0.0) {
        std::cerr << "Missing central grid point\n";
        return 1;
    }

    // Check symmetry and integration weights
    double integral_constant = 0.0;
    double integral_linear = 0.0;

    for (std::size_t k = 0; k < grid.size(); ++k) {

        const std::size_t mirror =
            grid.size() - 1 - k;

        if (std::abs(
                grid.energy(k) + grid.energy(mirror)
            ) > tolerance) {

            std::cerr << "Grid symmetry FAILED\n";
            return 1;
        }

        const double weight = grid.weight(k);

        if (!std::isfinite(weight) || weight <= 0.0) {
            std::cerr << "Invalid integration weight\n";
            return 1;
        }

        integral_constant += weight;

        integral_linear +=
            weight * grid.energy(k);
    }

    // Check logarithmic spacing
    const double expected_ratio =
        std::pow(
            middle / inner,
            1.0 / static_cast<double>(Nlog)
        );

    double max_ratio_error = 0.0;

    for (std::size_t k = 0; k < Nlog; ++k) {

        const std::size_t index =
            center + Ni + k;

        const double ratio =
            grid.energy(index + 1)
            / grid.energy(index);

        const double error =
            std::abs(ratio - expected_ratio);

        if (error > max_ratio_error) {
            max_ratio_error = error;
        }
    }

    const double constant_error =
        std::abs(integral_constant - 2.0 * outer);

    const double linear_error =
        std::abs(integral_linear);

    std::cout << std::scientific
              << std::setprecision(16);

    std::cout << "Grid points: "
              << grid.size() << '\n';

    std::cout << "Constant integration error: "
              << constant_error << '\n';

    std::cout << "Linear integration error: "
              << linear_error << '\n';

    std::cout << "Maximum logarithmic ratio error: "
              << max_ratio_error << '\n';

    if (constant_error > tolerance ||
        linear_error > tolerance ||
        max_ratio_error > tolerance) {

        std::cerr << "Logarithmic grid test FAILED\n";
        return 1;
    }

    std::cout << "Logarithmic grid test PASSED\n";

    return 0;
}
