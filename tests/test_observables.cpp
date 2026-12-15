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

// Test 7: Marginal distributions

{
    StateLayout layout;

    layout.add_channel("neutral", {});
    layout.add_channel("continuum", {2, 3});

    StateVector state =
        StateVector::Zero(layout.size());

    state(0) = std::sqrt(0.2);

    const double probabilities[2][3] = {
        {0.05, 0.10, 0.15},
        {0.20, 0.10, 0.10}
    };

    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {

            state(layout.index(
                "continuum", {i, j}
            )) = std::sqrt(probabilities[i][j]);
        }
    }

    const auto p0 = channel_marginal(
        state, layout, "continuum", 0
    );

    const auto p1 = channel_marginal(
        state, layout, "continuum", 1
    );

    require(p0.size() == 2);
    require(p1.size() == 3);

    require_close(p0[0], 0.30);
    require_close(p0[1], 0.40);

    require_close(p1[0], 0.25);
    require_close(p1[1], 0.20);
    require_close(p1[2], 0.25);

    require_close(total_population(state), 0.9);

    std::cout << "Marginal distributions: PASSED\n";


    // Test 8: Spectrum on a nonuniform grid

    ContinuumGrid grid(
        std::vector<double>{0.0, 1.0, 3.0}
    );

    const auto spectrum = channel_spectrum(
        state, layout, "continuum", 1, grid
    );

    require_close(spectrum[0], 0.50);
    require_close(spectrum[1], 0.20 / 1.5);
    require_close(spectrum[2], 0.25);

    double integral = 0.0;

    for (std::size_t i = 0;
         i < grid.size(); ++i) {

        integral += spectrum[i] * grid.weight(i);
    }

    require_close(
        integral,
        channel_population(
            state, layout, "continuum"
        )
    );

    require_close(integral, 0.7);

    std::cout << "Nonuniform spectrum: PASSED\n";


    // Test 9: Invalid axis

    bool rejected = false;

    try {
        channel_marginal(
            state, layout, "continuum", 2
        );
    }
    catch (const std::out_of_range&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Invalid axis checking: PASSED\n";


    // Test 10: Incorrect grid size

    rejected = false;

    try {
        channel_spectrum(
            state, layout, "continuum", 0, grid
        );
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected);

    std::cout << "Grid dimension checking: PASSED\n";
}


    // Test 11: Three-dimensional marginal

    {
        StateLayout layout;

        layout.add_channel("continuum", {2, 3, 4});

        StateVector state =
            StateVector::Zero(layout.size());

        state(layout.index(
            "continuum", {0, 1, 2}
        )) = std::sqrt(0.4);

        state(layout.index(
            "continuum", {1, 1, 3}
        )) = std::sqrt(0.3);

        state(layout.index(
            "continuum", {1, 2, 0}
        )) = std::sqrt(0.2);

        const auto marginal = channel_marginal(
            state, layout, "continuum", 1
        );

        require(marginal.size() == 3);

        require_close(marginal[0], 0.0);
        require_close(marginal[1], 0.7);
        require_close(marginal[2], 0.2);

        std::cout << "Three-dimensional marginal: PASSED\n";
    }

    // Test 12: Multidimensional marginals

    {
        StateLayout layout;

        layout.add_channel("neutral", {});
        layout.add_channel("continuum", {2, 3, 4});

        StateVector state =
            StateVector::Zero(layout.size());

        state(0) = std::sqrt(0.1);

        state(layout.index(
            "continuum", {0, 1, 2}
        )) = std::sqrt(0.4);

        state(layout.index(
            "continuum", {1, 1, 3}
        )) = std::sqrt(0.3);

        state(layout.index(
            "continuum", {1, 2, 0}
        )) = std::sqrt(0.2);

        const auto joint = channel_marginal_nd(
            state, layout, "continuum", {0, 2}
        );

        require(joint.shape.size() == 2);
        require(joint.shape[0] == 2);
        require(joint.shape[1] == 4);

        const std::vector<double> expected = {
            0.0, 0.0, 0.4, 0.0,
            0.2, 0.0, 0.0, 0.3
        };

        require(joint.values.size() == expected.size());

        for (std::size_t k = 0;
            k < expected.size(); ++k) {

            require_close(
                joint.values[k], expected[k]
            );
        }

        std::cout << "Joint marginal: PASSED\n";


        // Test 13: Reordering axes

        const auto transposed = channel_marginal_nd(
            state, layout, "continuum", {2, 0}
        );

        require(transposed.shape[0] == 4);
        require(transposed.shape[1] == 2);

        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {

                require_close(
                    joint.values[i*4 + j],
                    transposed.values[j*2 + i]
                );
            }
        }

        std::cout << "Axis reordering: PASSED\n";


        // Test 14: Retain no axes

        const auto population = channel_marginal_nd(
            state, layout, "continuum", {}
        );

        require(population.shape.empty());
        require(population.values.size() == 1);

        require_close(population.values[0], 0.9);

        require_close(
            population.values[0],
            channel_population(
                state, layout, "continuum"
            )
        );

        std::cout << "Scalar marginal: PASSED\n";


        // Test 15: Compatibility with 1D marginals

        const auto p1 = channel_marginal(
            state, layout, "continuum", 1
        );

        const auto pnd = channel_marginal_nd(
            state, layout, "continuum", {1}
        );

        require(p1.size() == pnd.values.size());

        for (std::size_t i = 0;
            i < p1.size(); ++i) {

            require_close(p1[i], pnd.values[i]);
        }

        std::cout << "1D marginal compatibility: PASSED\n";


        // Test 16: Nonuniform joint spectrum

        ContinuumGrid grid0(
            std::vector<double>{0.0, 2.0}
        );

        ContinuumGrid grid2(
            std::vector<double>{0.0, 1.0, 3.0, 6.0}
        );

        const auto spectrum = channel_spectrum_nd(
            state,
            layout,
            "continuum",
            {0, 2},
            {std::cref(grid0), std::cref(grid2)}
        );

        require_close(spectrum.values[2], 0.4 / 2.5);
        require_close(spectrum.values[4], 0.2 / 0.5);
        require_close(spectrum.values[7], 0.3 / 1.5);

        double integral = 0.0;

        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {

                integral +=
                    spectrum.values[i*4 + j]
                    * grid0.weight(i)
                    * grid2.weight(j);
            }
        }

        require_close(integral, 0.9);

        std::cout << "Nonuniform joint spectrum: PASSED\n";


        // Test 17: Duplicate axes

        bool rejected = false;

        try {
            channel_marginal_nd(
                state, layout, "continuum", {0, 0}
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        std::cout << "Duplicate axis checking: PASSED\n";
    }

    std::cout << "\nAll observables tests PASSED\n";

    return 0;
}