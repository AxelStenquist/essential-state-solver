
#include "continuum_grid.hpp"

#include <cmath>
#include <iostream>

int main()
{
    ContinuumGrid grid(-1.0, 1.0, 101);

    double integral = 0.0;

    for (std::size_t k = 0; k < grid.size(); ++k) {
        integral += grid.weight(k);
    }

    const double error = std::abs(integral - 2.0);

    std::cout << "Integration error: "
              << error << '\n';

    if (error > 1e-12) {
        std::cerr << "Continuum grid test FAILED\n";
        return 1;
    }

    std::cout << "Continuum grid test PASSED\n";
    return 0;
}
