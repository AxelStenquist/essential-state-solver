#include "physical_system.hpp"
#include "observables.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>


void require(bool condition)
{
    if (!condition) {
        throw std::runtime_error(
            "Physical system test failed"
        );
    }
}


void require_close(
    double actual,
    double expected,
    double tolerance = 1e-12)
{
    require(
        std::abs(actual - expected) < tolerance
    );
}


int main()
{
    PhysicalSystem system;

    // Illustrative energies in atomic units
    system.add_state("g", 0.0);
    system.add_state("a", 1.0);
    system.add_state("b", 2.5);

    ContinuumGrid electron1(
        std::vector<double>{0.0, 0.5, 1.0}
    );

    ContinuumGrid electron2(
        std::vector<double>{0.0, 0.2, 0.8, 1.5}
    );

    ContinuumGrid photon(
        std::vector<double>{0.0, 1.0}
    );

    system.add_continuum("electron_1", electron1);
    system.add_continuum("electron_2", electron2);
    system.add_continuum("photon", photon);


    // Test 1: Physical channel definitions

    system.add_channel("g", "g", {});

    system.add_channel(
        "alpha", "a", {"electron_1"}
    );

    system.add_channel(
        "beta", "b", {"electron_1"}
    );

    system.add_channel(
        "gamma", "a",
        {"electron_1", "photon"}
    );

    system.add_channel(
        "delta", "b",
        {"electron_1", "photon"}
    );

    // Double ionization
    system.add_channel(
        "eta",
        std::nullopt,
        {"electron_1", "electron_2"},
        3.0
    );

    require(system.channels().size() == 6);

    require(
        system.channel("alpha")
            .internal_state.has_value()
    );

    require(
        !system.channel("eta")
             .internal_state.has_value()
    );

    std::cout << "Physical channels: PASSED\n";


    // Test 2: Automatic state layout

    const StateLayout layout =
        system.build_layout();

    require(layout.num_channels() == 6);

    require(
        layout.size() ==
        1 + 3 + 3 + 6 + 6 + 12
    );

    require(
        layout.channel("eta").size == 12
    );

    require(
        layout.channel("eta").offset == 19
    );

    require(
        layout.index("eta", {2, 3}) == 30
    );

    std::cout << "Automatic layout: PASSED\n";


    // Test 3: Discrete and continuum energies

    require_close(
        system.channel_energy("g", {}),
        0.0
    );

    require_close(
        system.channel_energy("alpha", {1}),
        1.5
    );

    require_close(
        system.channel_energy("beta", {2}),
        3.5
    );

    require_close(
        system.channel_energy("gamma", {1, 1}),
        2.5
    );

    std::cout << "Channel energies: PASSED\n";


    // Test 4: Energy without an internal state

    require_close(
        system.channel_energy("eta", {1, 2}),
        4.3
    );

    require_close(
        system.channel_energy("eta", {0, 0}),
        3.0
    );

    std::cout << "Double-continuum energies: PASSED\n";


    // Test 5: Compatibility with observables

    StateVector psi =
        StateVector::Zero(layout.size());

    psi(layout.index("g", {})) =
        std::sqrt(0.4);

    psi(layout.index("alpha", {1})) =
        std::sqrt(0.2);

    psi(layout.index("eta", {1, 2})) =
        std::sqrt(0.3);

    psi(layout.index("eta", {2, 3})) =
        std::sqrt(0.1);

    require_close(
        total_population(psi),
        1.0
    );

    require_close(
        channel_population(psi, layout, "eta"),
        0.4
    );

    const auto marginal = channel_marginal(
        psi, layout, "eta", 0
    );

    require_close(marginal[0], 0.0);
    require_close(marginal[1], 0.3);
    require_close(marginal[2], 0.1);

    std::cout << "Generalized observables: PASSED\n";


    // Test 6: Joint electron-electron spectrum

    const auto joint = channel_spectrum_nd(
        psi,
        layout,
        "eta",
        {0, 1},
        {
            std::cref(system.continuum("electron_1")),
            std::cref(system.continuum("electron_2"))
        }
    );

    require(joint.shape[0] == 3);
    require(joint.shape[1] == 4);

    double integral = 0.0;

    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {

            integral +=
                joint.values[i*4 + j]
                * electron1.weight(i)
                * electron2.weight(j);
        }
    }

    require_close(integral, 0.4);

    std::cout << "Electron-electron spectrum: PASSED\n";


    // Test 7: Reject unknown internal states

    bool rejected = false;

    try {
        system.add_channel("invalid", "unknown", {});
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Internal state validation: PASSED\n";


    // Test 8: Reject unknown continua

    rejected = false;

    try {
        system.add_channel(
            "invalid",
            std::nullopt,
            {"unknown"}
        );
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Continuum validation: PASSED\n";


    // Test 9: Reject duplicate continuum axes

    rejected = false;

    try {
        system.add_channel(
            "invalid",
            std::nullopt,
            {"electron_1", "electron_1"}
        );
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Duplicate axis validation: PASSED\n";


    // Test 10: Reject invalid energy indices

    rejected = false;

    try {
        system.channel_energy("eta", {3, 0});
    }
    catch (const std::out_of_range&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Energy index validation: PASSED\n";


    // Failed insertions must not modify the system
    require(system.channels().size() == 6);

    std::cout
        << "\nAll physical system tests PASSED\n";

    return 0;
}