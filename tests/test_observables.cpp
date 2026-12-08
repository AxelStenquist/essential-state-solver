#include "observables.hpp"

#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>


void require(bool condition)
{
    if (!condition) {
        throw std::runtime_error(
            "Observables test failed"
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
    // Test 1: Discrete three-level system

    StateLayout discrete;

    discrete.add_channel("g", {});
    discrete.add_channel("a", {});
    discrete.add_channel("b", {});

    StateVector psi(3);

    psi(0) = std::sqrt(0.5);
    psi(1) = std::sqrt(0.3);
    psi(2) = std::sqrt(0.2);

    require_close(
        channel_population(psi, discrete, "g"),
        0.5
    );

    require_close(
        channel_population(psi, discrete, "a"),
        0.3
    );

    require_close(
        channel_population(psi, discrete, "b"),
        0.2
    );

    require_close(total_population(psi), 1.0);

    std::cout << "Discrete populations: PASSED\n";


    // Test 2: Arbitrary continuum system

    StateLayout continuum;

    continuum.add_channel("neutral", {});
    continuum.add_channel("single", {3});
    continuum.add_channel("double", {2, 4});

    StateVector phi =
        StateVector::Zero(continuum.size());

    phi(continuum.index("neutral", {})) =
        std::sqrt(0.4);

    phi(continuum.index("single", {0})) =
        std::sqrt(0.1);

    phi(continuum.index("single", {2})) =
        std::sqrt(0.2);

    phi(continuum.index("double", {0, 1})) =
        std::sqrt(0.2);

    phi(continuum.index("double", {1, 3})) =
        std::sqrt(0.1);

    const auto populations =
        calculate_populations(phi, continuum);

    require(populations.size() == 3);

    require(populations[0].name == "neutral");
    require(populations[1].name == "single");
    require(populations[2].name == "double");

    require_close(populations[0].population, 0.4);
    require_close(populations[1].population, 0.3);
    require_close(populations[2].population, 0.3);

    require_close(total_population(phi), 1.0);

    std::cout << "Continuum populations: PASSED\n";


    // Test 3: Phase invariance

    const auto original =
        calculate_populations(phi, continuum);

    for (Eigen::Index i = 0; i < phi.size(); ++i) {

        phi(i) *= std::polar(
            1.0, 0.37 * static_cast<double>(i)
        );
    }

    const auto rotated =
        calculate_populations(phi, continuum);

    for (std::size_t i = 0;
         i < original.size(); ++i) {

        require_close(
            original[i].population,
            rotated[i].population
        );
    }

    std::cout << "Phase invariance: PASSED\n";


    // Test 4: Non-normalized wavefunction

    phi *= std::sqrt(0.8);

    require_close(total_population(phi), 0.8);

    require_close(
        channel_population(phi, continuum, "neutral"),
        0.32
    );

    require_close(
        channel_population(phi, continuum, "single"),
        0.24
    );

    require_close(
        channel_population(phi, continuum, "double"),
        0.24
    );

    std::cout << "Non-normalized state: PASSED\n";


    // Test 5: Incorrect state vector size

    bool rejected = false;

    try {
        calculate_populations(psi, continuum);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Dimension checking: PASSED\n";


    // Test 6: Unknown channel

    rejected = false;

    try {
        channel_population(phi, continuum, "unknown");
    }
    catch (const std::out_of_range&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Unknown channel checking: PASSED\n";

    std::cout << "\nAll observables tests PASSED\n";

    return 0;
}