#include "state_layout.hpp"
#include "continuum_layout.hpp"

#include <iostream>
#include <stdexcept>


void require(bool condition)
{
    if (!condition) {
        throw std::runtime_error(
            "State layout test failed"
        );
    }
}


int main()
{
    // Test 1: Discrete three-level system

    StateLayout discrete;

    discrete.add_channel("g", {});
    discrete.add_channel("a", {});
    discrete.add_channel("b", {});

    require(discrete.size() == 3);
    require(discrete.num_channels() == 3);

    require(discrete.index("g", {}) == 0);
    require(discrete.index("a", {}) == 1);
    require(discrete.index("b", {}) == 2);

    std::cout << "Discrete system: PASSED\n";


    // Test 2: Our helium system

    const std::size_t Ne = 3;
    const std::size_t Np = 4;

    StateLayout helium;

    helium.add_channel("g", {});
    helium.add_channel("alpha", {Ne});
    helium.add_channel("beta", {Ne});
    helium.add_channel("gamma", {Ne, Np});
    helium.add_channel("delta", {Ne, Np});

    require(
        helium.size() == 1 + 2*Ne + 2*Ne*Np
    );

    require(helium.num_channels() == 5);

    require(helium.channel("alpha").offset == 1);
    require(helium.channel("beta").offset == 4);
    require(helium.channel("gamma").offset == 7);
    require(helium.channel("delta").offset == 19);

    require(helium.index("gamma", {0, 0}) == 7);
    require(helium.index("gamma", {1, 2}) == 13);
    require(helium.index("delta", {2, 3}) == 30);

    std::cout << "Helium system: PASSED\n";


    // Test 3: Three continuum dimensions

    StateLayout multidimensional;

    multidimensional.add_channel(
        "continuum", {2, 3, 4}
    );

    require(multidimensional.size() == 24);

    require(
        multidimensional.index(
            "continuum", {1, 2, 3}
        ) == 23
    );

    std::cout << "Three-dimensional channel: PASSED\n";


    // Test 4: Invalid index

    bool rejected = false;

    try {
        helium.index("gamma", {3, 0});
    }
    catch (const std::out_of_range&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Bounds checking: PASSED\n";


    // Test 5: Duplicate channel

    rejected = false;

    try {
        helium.add_channel("alpha", {});
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Duplicate channel checking: PASSED\n";


    // Test 6: Compatibility with ContinuumLayout
{
    const std::size_t Ne = 5;
    const std::size_t Np = 7;

    ContinuumLayout legacy(Ne, Np);

    StateLayout general;

    general.add_channel("g", {});
    general.add_channel("alpha", {Ne});
    general.add_channel("beta", {Ne});
    general.add_channel("gamma", {Ne, Np});
    general.add_channel("delta", {Ne, Np});

    require(general.size() == legacy.size());

    require(general.index("g", {}) == 0);

    for (std::size_t i = 0; i < Ne; ++i) {

        require(
            general.index("alpha", {i})
            == legacy.alpha(i)
        );

        require(
            general.index("beta", {i})
            == legacy.beta(i)
        );

        for (std::size_t j = 0; j < Np; ++j) {

            require(
                general.index("gamma", {i, j})
                == legacy.gamma(i, j)
            );

            require(
                general.index("delta", {i, j})
                == legacy.delta(i, j)
            );
        }
    }

    std::cout << "Legacy layout compatibility: PASSED\n";
}


    std::cout << "\nAll state layout tests PASSED\n";

    return 0;
}