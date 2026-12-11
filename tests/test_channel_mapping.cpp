#include "channel_mapping.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>


void require(bool condition)
{
    if (!condition) {

        throw std::runtime_error(
            "Channel mapping test failed"
        );
    }
}


int main()
{
    using Axis = AxisMapping;

    const std::size_t Ne = 2;
    const std::size_t Np = 3;


    // Original propagation layout

    StateLayout source;

    source.add_channel("g", {});
    source.add_channel("alpha", {Ne});
    source.add_channel("beta", {Ne});
    source.add_channel("gamma", {Ne, Np});
    source.add_channel("delta", {Ne, Np});


    // Tensor-product layout

    const SubsystemLayout target({
        {"ion", 2},
        {"electron", Ne},
        {"photon", Np + 1}
    });


    // Test 1: Helium channel mapping

    ChannelMapping mapping(source, target);

    mapping.add_channel("alpha", {
        Axis::fixed(0),
        Axis::continuum(0),
        Axis::fixed(0)
    });

    mapping.add_channel("beta", {
        Axis::fixed(1),
        Axis::continuum(0),
        Axis::fixed(0)
    });

    mapping.add_channel("gamma", {
        Axis::fixed(0),
        Axis::continuum(0),
        Axis::continuum(1, 1)
    });

    mapping.add_channel("delta", {
        Axis::fixed(1),
        Axis::continuum(0),
        Axis::continuum(1, 1)
    });


    // Populate every amplitude with a
    // distinguishable complex value

    StateVector psi(source.size());

    for (Eigen::Index k = 0;
         k < psi.size(); ++k) {

        const double x = static_cast<double>(k);

        psi(k) = Complex(
            1.0 + x,
            0.5 - x
        );
    }

    psi.normalize();


    const StateVector embedded =
        mapping.embed(psi);

    require(embedded.size() == target.size());


    // Verify every individual complex amplitude

    for (std::size_t i = 0; i < Ne; ++i) {

        require(
            embedded(target.index({0, i, 0}))
            == psi(source.index("alpha", {i}))
        );

        require(
            embedded(target.index({1, i, 0}))
            == psi(source.index("beta", {i}))
        );


        for (std::size_t j = 0; j < Np; ++j) {

            require(
                embedded(target.index({0, i, j + 1}))
                == psi(source.index("gamma", {i, j}))
            );

            require(
                embedded(target.index({1, i, j + 1}))
                == psi(source.index("delta", {i, j}))
            );
        }
    }

    std::cout
        << "Helium channel mapping: PASSED\n";


    // Test 2: Projection and norm preservation

    const double Pg =
        std::norm(psi(source.index("g", {})));

    require(
        std::abs(
            embedded.squaredNorm() - (1.0 - Pg)
        ) < 1e-14
    );

    require(embedded.squaredNorm() < 1.0);

    std::cout
        << "Projection and norm preservation: PASSED\n";


    // Test 3: Arbitrary subsystem ordering

    const SubsystemLayout reordered({
        {"photon", Np + 1},
        {"electron", Ne},
        {"ion", 2}
    });

    ChannelMapping reordered_mapping(
        source, reordered
    );

    reordered_mapping.add_channel("gamma", {
        Axis::continuum(1, 1),
        Axis::continuum(0),
        Axis::fixed(0)
    });

    const StateVector reordered_state =
        reordered_mapping.embed(psi);

    for (std::size_t i = 0; i < Ne; ++i) {

        for (std::size_t j = 0; j < Np; ++j) {

            require(
                reordered_state(
                    reordered.index({j + 1, i, 0})
                )
                == psi(
                    source.index("gamma", {i, j})
                )
            );
        }
    }


    // Unmapped tensor elements remain zero

    require(
        reordered_state(
            reordered.index({0, 0, 0})
        ) == Complex(0.0, 0.0)
    );

    std::cout
        << "Arbitrary subsystem ordering: PASSED\n";


    // Test 4: Reject overlapping mappings

    {
        ChannelMapping invalid(source, target);

        invalid.add_channel("alpha", {
            Axis::fixed(0),
            Axis::continuum(0),
            Axis::fixed(0)
        });

        bool rejected = false;

        try {

            invalid.add_channel("beta", {
                Axis::fixed(0),
                Axis::continuum(0),
                Axis::fixed(0)
            });
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);


        // A correct mapping must still be accepted

        invalid.add_channel("beta", {
            Axis::fixed(1),
            Axis::continuum(0),
            Axis::fixed(0)
        });

        std::cout
            << "Overlapping mapping validation: PASSED\n";
    }


    // Test 5: Reject omitted continuum axes

    {
        ChannelMapping invalid(source, target);

        bool rejected = false;

        try {

            invalid.add_channel("gamma", {
                Axis::fixed(0),
                Axis::continuum(0),
                Axis::fixed(0)
            });
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);

        std::cout
            << "Continuum mapping validation: PASSED\n";
    }


    std::cout
        << "\nAll channel mapping tests PASSED\n";

    return 0;
}