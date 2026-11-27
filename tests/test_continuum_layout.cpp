
#include "continuum_layout.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

int main()
{
    // Small test system
    const std::size_t Ne = 3;
    const std::size_t Np = 2;

    ContinuumLayout layout(Ne, Np);

    // Expected dimension:
    // 1 + 2*3 + 2*3*2 = 19
    if (layout.size() != 19) {
        std::cerr << "Incorrect state-vector dimension\n";
        return 1;
    }

    // Record all indices
    std::vector<bool> visited(
        static_cast<std::size_t>(layout.size()),
        false
    );

    const auto check_index = [&](Eigen::Index index) {

        if (index < 0 || index >= layout.size()) {
            throw std::runtime_error(
                "Index outside state vector"
            );
        }

        if (visited[static_cast<std::size_t>(index)]) {
            throw std::runtime_error(
                "Duplicate state index"
            );
        }

        visited[static_cast<std::size_t>(index)] = true;
    };

    // Ground state
    check_index(layout.ground());

    // Electron continuum
    for (std::size_t i = 0; i < Ne; ++i) {
        check_index(layout.alpha(i));
        check_index(layout.beta(i));
    }

    // Electron-photon continuum
    for (std::size_t i = 0; i < Ne; ++i) {
        for (std::size_t j = 0; j < Np; ++j) {
            check_index(layout.gamma(i, j));
            check_index(layout.delta(i, j));
        }
    }

    // Verify every index is used
    for (bool used : visited) {
        if (!used) {
            std::cerr << "Unused state-vector index\n";
            return 1;
        }
    }

    // Check bounds validation
    bool caught_exception = false;

    try {
        layout.gamma(Ne, 0);
    }
    catch (const std::out_of_range&) {
        caught_exception = true;
    }

    if (!caught_exception) {
        std::cerr << "Bounds checking FAILED\n";
        return 1;
    }

    std::cout << "Continuum layout test PASSED\n";
    return 0;
}
