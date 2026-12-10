#include "simulation.hpp"
#include "system_hamiltonian.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <algorithm>


void require(bool condition)
{
    if (!condition) {

        throw std::runtime_error(
            "Simulation test failed"
        );
    }
}


void require_close(
    double actual,
    double expected,
    double tolerance = 1e-8)
{
    if (!std::isfinite(actual) ||
        std::abs(actual - expected) > tolerance) {

        std::cerr
            << "Actual: " << actual
            << ", expected: " << expected
            << '\n';

        throw std::runtime_error(
            "Simulation numerical comparison failed"
        );
    }
}


int main()
{
    // Define a resonant two-level system

    PhysicalSystem system;

    system.add_state("g", 0.0);
    system.add_state("e", 0.0);

    system.add_channel("g", "g", {});
    system.add_channel("e", "e", {});


    // Test 1: Time-dependent Rabi oscillations

    {
        PhysicalSystem driven = system;

        const double Omega0 = 0.8;

        driven.add_field(
            "laser",
            [](double t) {
                return Complex(
                    1.0 + 0.2 * t, 0.0
                );
            }
        );

        driven.add_hermitian_interaction(
            "g", "e",
            Omega0 / 2.0,
            "laser"
        );


        // Configure the simulation

        Simulation simulation(driven);

        simulation.set_initial_state("g");

        const double start = -0.3;
        const double end = 2.37;

        simulation.set_time_interval(start, end);

        simulation.set_time_step(0.03);

        simulation.set_observation_times({
            -0.1, 0.21, 0.83, 1.77
        });

        simulation.set_store_wavefunctions(true);


        // Run the simulation

        const auto result = simulation.run();


        // Check the observation times

        const std::vector<double> expected_times = {
            start, -0.1, 0.21, 0.83, 1.77, end
        };

        require(result.times == expected_times);

        require(
            result.wavefunctions.size()
            == expected_times.size()
        );

        require(
            result.populations.size()
            == expected_times.size()
        );


        // Compare with the analytical solution

        const auto ig =
            result.layout.index("g", {});

        const auto ie =
            result.layout.index("e", {});

        double max_error = 0.0;

        for (std::size_t i = 0;
             i < result.times.size(); ++i) {

            const double t = result.times[i];

            const double theta =
                Omega0 * (
                    t - start
                    + 0.1 * (t*t - start*start)
                );

            StateVector expected(2);

            expected(ig) =
                std::cos(theta / 2.0);

            expected(ie) = Complex(
                0.0, -std::sin(theta / 2.0)
            );

            const double error =
                (result.wavefunctions[i]
                 - expected).norm();

            require_close(error, 0.0);

            max_error = std::max(max_error, error);


            // Check the recorded populations

            require(
                result.populations[i][0].name == "g"
            );

            require(
                result.populations[i][1].name == "e"
            );

            require_close(
                result.populations[i][0].population,
                std::norm(expected(ig))
            );

            require_close(
                result.populations[i][1].population,
                std::norm(expected(ie))
            );
        }

        require_close(
            (result.final_state
             - result.wavefunctions.back()).norm(),
            0.0
        );

        std::cout
            << "Time-dependent Rabi simulation: PASSED\n";

        std::cout
            << "Maximum wavefunction error: "
            << max_error << '\n';
    }


    // Test 2: Non-Hermitian evolution and storage

    {
        PhysicalSystem decaying = system;

        const double rate = 0.4;

        decaying.add_decay("e", rate);

        Simulation simulation(decaying);

        StateVector initial = StateVector::Zero(2);

        initial(1) = 0.5;

        simulation.set_initial_wavefunction(initial);

        simulation.set_time_interval(0.0, 2.3);

        simulation.set_time_step(0.04);

        simulation.set_observation_times({
            0.17, 0.83, 1.5
        });

        const auto result = simulation.run();


        // Wavefunction storage is disabled by default

        require(result.wavefunctions.empty());

        require(result.times.size() == 5);


        // The initial population is intentionally
        // not normalized to unity

        for (std::size_t i = 0;
            i < result.times.size(); ++i) {

            const double t = result.times[i];

            const double expected =
                0.25 * std::exp(-rate * t);

            require_close(
                result.populations[i][1].population,
                expected
            );

            require_close(
                result.populations[i][0].population,
                0.0
            );
        }

        require_close(
            result.final_state.squaredNorm(),
            0.25 * std::exp(-rate * 2.3)
        );

        std::cout
            << "Non-Hermitian simulation: PASSED\n";

        std::cout
            << "Optional wavefunction storage: PASSED\n";


        // Re-running starts from the original state

        const auto repeated = simulation.run();

        require_close(
            (result.final_state
            - repeated.final_state).norm(),
            0.0
        );

        std::cout
            << "Repeated simulation: PASSED\n";
    }

    // Test 3: Multiple simulation observers

    {
        PhysicalSystem driven = system;

        const double Omega = 0.8;

        driven.add_hermitian_interaction(
            "g", "e", Omega / 2.0
        );

        Simulation simulation(driven);

        simulation.set_initial_state("g");

        simulation.set_time_interval(0.0, 3.0);

        simulation.set_time_step(0.03);

        simulation.set_observation_times({
            0.17, 0.51, 1.3, 2.7
        });


        // Storage for custom observables

        std::vector<double> observed_times;

        std::vector<double> excited_populations;

        std::vector<Complex> coherences;


        // Observer 1: Excited-state population

        simulation.add_observer(
            [&](double t,
                const StateVector& psi,
                const StateLayout& layout)
            {
                observed_times.push_back(t);

                excited_populations.push_back(
                    channel_population(
                        psi, layout, "e"
                    )
                );
            }
        );


        // Observer 2: Ionic coherence

        simulation.add_observer(
            [&](double,
                const StateVector& psi,
                const StateLayout& layout)
            {
                const auto ig =
                    layout.index("g", {});

                const auto ie =
                    layout.index("e", {});

                coherences.push_back(
                    psi(ig) * std::conj(psi(ie))
                );
            }
        );


        const auto result = simulation.run();


        // Verify that no wavefunctions were stored

        require(result.wavefunctions.empty());


        // Verify observer execution times

        require(observed_times == result.times);

        require(
            excited_populations.size()
            == result.times.size()
        );

        require(
            coherences.size()
            == result.times.size()
        );


        // Compare with the analytical solution

        for (std::size_t i = 0;
            i < result.times.size(); ++i) {

            const double t = result.times[i];

            const double a =
                std::cos(Omega * t / 2.0);

            const Complex b(
                0.0,
                -std::sin(Omega * t / 2.0)
            );

            require_close(
                excited_populations[i],
                std::norm(b)
            );

            require_close(
                std::abs(
                    coherences[i]
                    - a * std::conj(b)
                ),
                0.0
            );
        }

        std::cout
            << "Multiple simulation observers: PASSED\n";


        // Remove observers and repeat simulation

        const auto count = observed_times.size();

        simulation.clear_observers();

        const auto repeated = simulation.run();

        require(observed_times.size() == count);

        require(coherences.size() == count);

        require_close(
            (result.final_state
            - repeated.final_state).norm(),
            0.0
        );

        std::cout
            << "Observer removal: PASSED\n";
    }

    // Test 4: Observer validation

    {
        Simulation simulation(system);

        bool rejected = false;

        try {

            simulation.add_observer(
                SimulationObserver{}
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        std::cout
            << "Observer validation: PASSED\n";
    }

    // Test 5: Continuum wave packet propagation

    {
        PhysicalSystem continuum_system;

        continuum_system.add_state("a", 0.0);

        const ContinuumGrid electron_grid(
            -0.5, 0.5, 21
        );

        continuum_system.add_continuum(
            "electron", electron_grid
        );

        continuum_system.add_channel(
            "alpha", "a", {"electron"}
        );


        // Configure the simulation

        Simulation simulation(continuum_system);

        const auto& layout = simulation.layout();

        StateVector initial = StateVector::Zero(
            layout.size()
        );


        // Construct a Gaussian continuum wave packet

        const double sigma = 0.15;

        for (std::size_t i = 0;
            i < electron_grid.size(); ++i) {

            const double epsilon =
                electron_grid.energy(i);

            const double x = epsilon / sigma;

            const auto index =
                layout.index("alpha", {i});

            initial(index) =
                std::exp(-0.5 * x * x)
                * std::sqrt(electron_grid.weight(i));
        }

        initial.normalize();

        simulation.set_initial_wavefunction(initial);

        simulation.set_time_interval(0.0, 4.0);

        simulation.set_time_step(0.02);

        simulation.set_observation_times({
            0.13, 0.71, 2.31
        });

        simulation.set_store_wavefunctions(true);


        const auto result = simulation.run();


        // Verify the exact free evolution

        for (std::size_t n = 0;
            n < result.times.size(); ++n) {

            const double t = result.times[n];

            const auto& psi =
                result.wavefunctions[n];

            for (std::size_t i = 0;
                i < electron_grid.size(); ++i) {

                const double epsilon =
                    electron_grid.energy(i);

                const auto index =
                    layout.index("alpha", {i});

                const Complex expected =
                    initial(index)
                    * std::polar(
                        1.0, -epsilon * t
                    );

                require_close(
                    std::abs(
                        psi(index) - expected
                    ),
                    0.0
                );
            }


            // Verify conservation of population

            require_close(
                psi.squaredNorm(),
                1.0
            );


            // Verify the spectrum is unchanged

            const auto spectrum =
                channel_spectrum(
                    psi, layout,
                    "alpha", 0,
                    electron_grid
                );

            for (std::size_t i = 0;
                i < spectrum.size(); ++i) {

                const auto index =
                    layout.index("alpha", {i});

                const double expected =
                    std::norm(initial(index))
                    / electron_grid.weight(i);

                require_close(
                    spectrum[i], expected
                );
            }
        }

        std::cout
            << "Continuum wave packet propagation: PASSED\n";
    }

    // Test 6: Multidimensional wave packet initialization

    {
        PhysicalSystem model;

        const ContinuumGrid grid1(
            std::vector<double>{
                0.0, 0.2, 0.5, 1.0
            }
        );

        const ContinuumGrid grid2(
            std::vector<double>{
                0.0, 0.1, 0.4
            }
        );

        model.add_continuum("electron1", grid1);
        model.add_continuum("electron2", grid2);

        model.add_channel(
            "double_ionized",
            std::nullopt,
            {"electron1", "electron2"}
        );

        Simulation simulation(model);


        const WavepacketFunction amplitude =
            [](const std::vector<double>& energies) {

                const double e1 = energies[0];
                const double e2 = energies[1];

                return Complex(
                    std::exp(-e1 - e2),
                    e1 * e2
                );
            };


        const double population = 0.6;

        const StateVector psi =
            simulation.make_channel_wavepacket(
                "double_ionized",
                amplitude,
                population
            );

        const auto& layout = simulation.layout();


        // Independently calculate the normalization

        double normalization = 0.0;

        for (std::size_t i = 0;
            i < grid1.size(); ++i) {

            for (std::size_t j = 0;
                j < grid2.size(); ++j) {

                const Complex value = amplitude({
                    grid1.energy(i),
                    grid2.energy(j)
                });

                normalization +=
                    std::norm(value)
                    * grid1.weight(i)
                    * grid2.weight(j);
            }
        }


        // Check every complex amplitude

        for (std::size_t i = 0;
            i < grid1.size(); ++i) {

            for (std::size_t j = 0;
                j < grid2.size(); ++j) {

                const auto index =
                    layout.index(
                        "double_ionized", {i, j}
                    );

                const Complex expected =
                    amplitude({
                        grid1.energy(i),
                        grid2.energy(j)
                    })
                    * std::sqrt(
                        population
                        * grid1.weight(i)
                        * grid2.weight(j)
                        / normalization
                    );

                require_close(
                    std::abs(psi(index) - expected),
                    0.0
                );
            }
        }


        // Check the requested total population

        require_close(
            psi.squaredNorm(),
            population
        );


        // Test the convenience initialization function

        simulation.set_initial_wavepacket(
            "double_ionized",
            amplitude,
            population
        );

        simulation.set_time_interval(0.0, 0.1);
        simulation.set_time_step(0.01);
        simulation.set_store_wavefunctions(true);

        const auto result = simulation.run();

        require_close(
            (result.wavefunctions.front() - psi).norm(),
            0.0
        );

        std::cout
            << "Multidimensional wave packet initialization: "
            << "PASSED\n";
    }

    // Test 7: Coherent channel superposition

    {
        PhysicalSystem model;

        model.add_state("g", 0.0);
        model.add_state("a", 0.0);

        const ContinuumGrid grid(
            -0.5, 0.5, 21
        );

        model.add_continuum("electron", grid);

        model.add_channel("g", "g", {});

        model.add_channel(
            "alpha", "a", {"electron"}
        );

        Simulation simulation(model);


        // Construct the discrete contribution

        const StateVector ground =
            simulation.make_channel_wavepacket(
                "g",

                [](const std::vector<double>& energies) {

                    require(energies.empty());

                    return Complex(1.0, 0.0);
                },

                0.4
            );


        // Construct the continuum contribution

        const StateVector electron =
            simulation.make_channel_wavepacket(
                "alpha",

                [](const std::vector<double>& energies) {

                    const double x =
                        energies[0] / 0.15;

                    return std::exp(-0.5 * x * x);
                },

                0.6
            );


        // Combine with a relative phase of pi/2

        const StateVector psi =
            ground + Complex(0.0, 1.0) * electron;

        simulation.set_initial_wavefunction(psi);


        // Verify the populations

        require_close(
            psi.squaredNorm(),
            1.0
        );

        require_close(
            channel_population(
                psi, simulation.layout(), "g"
            ),
            0.4
        );

        require_close(
            channel_population(
                psi, simulation.layout(), "alpha"
            ),
            0.6
        );


        // Verify the relative phase

        const auto index =
            simulation.layout().index("alpha", {10});

        require_close(
            psi(index).real(),
            0.0
        );

        require(psi(index).imag() > 0.0);

        std::cout
            << "Coherent channel superposition: PASSED\n";
    }

    // Test 8: Wave packet validation

    {
        Simulation simulation(system);

        bool rejected = false;

        try {

            simulation.make_channel_wavepacket(
                "g",
                WavepacketFunction{}
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);


        // A zero wave packet cannot be normalized

        rejected = false;

        try {

            simulation.make_channel_wavepacket(
                "g",

                [](const std::vector<double>&) {
                    return Complex(0.0, 0.0);
                }
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);


        // Negative populations must be rejected

        rejected = false;

        try {

            simulation.make_channel_wavepacket(
                "g",

                [](const std::vector<double>&) {
                    return Complex(1.0, 0.0);
                },

                -0.5
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        std::cout
            << "Wave packet validation: PASSED\n";
    }

    // Test 9: Multistage propagation

    {
        const double Omega = 0.8;
        const double rate = 0.4;

        const double t0 = 0.0;
        const double t1 = 1.1;
        const double t2 = 2.3;


        // Stage 1: Coherent Rabi oscillations

        PhysicalSystem driven = system;

        driven.add_hermitian_interaction(
            "g", "e", Omega / 2.0
        );


        // Stage 2: Time-dependent depletion

        PhysicalSystem decaying = system;

        decaying.add_field(
            "decay_envelope",

            [](double t) {
                return Complex(t, 0.0);
            }
        );

        decaying.add_decay(
            "e",
            rate,
            "decay_envelope"
        );


        // Configure the multistage simulation

        Simulation simulation(system);

        simulation.set_initial_state("g");

        simulation.add_stage(
            driven,
            t0, t1, 0.03
        );

        simulation.add_stage(
            decaying,
            t1, t2, 0.02
        );


        simulation.set_observation_times({
            0.17, 0.63, 1.1, 1.71
        });

        simulation.set_store_wavefunctions(true);


        // Record observer times

        std::vector<double> observed_times;

        simulation.add_observer(
            [&](double t,
                const StateVector&,
                const StateLayout&)
            {
                observed_times.push_back(t);
            }
        );


        // Run the simulation

        const auto result = simulation.run();


        // Verify the exact observation times

        const std::vector<double> expected_times = {
            t0, 0.17, 0.63, t1, 1.71, t2
        };

        require(result.times == expected_times);

        require(observed_times == expected_times);

        require(
            result.wavefunctions.size()
            == expected_times.size()
        );


        // Analytical wavefunction at the stage boundary

        const double a1 =
            std::cos(Omega * (t1 - t0) / 2.0);

        const Complex b1(
            0.0,
            -std::sin(Omega * (t1 - t0) / 2.0)
        );


        // Compare the entire multistage evolution

        double max_error = 0.0;

        for (std::size_t i = 0;
            i < result.times.size(); ++i) {

            const double t = result.times[i];

            StateVector expected(2);

            if (t <= t1) {

                expected(0) =
                    std::cos(
                        Omega * (t - t0) / 2.0
                    );

                expected(1) = Complex(
                    0.0,
                    -std::sin(
                        Omega * (t - t0) / 2.0
                    )
                );

            } else {

                expected(0) = a1;

                expected(1) =
                    b1 * std::exp(
                        -rate / 6.0
                        * (t*t*t - t1*t1*t1)
                    );
            }


            const double error =
                (
                    result.wavefunctions[i]
                    - expected
                ).norm();

            require_close(error, 0.0);

            max_error = std::max(max_error, error);


            require_close(
                result.wavefunctions[i].squaredNorm(),
                expected.squaredNorm()
            );
        }


        // Verify that depletion has not been normalized away

        require(result.final_state.squaredNorm() < 1.0);


        std::cout
            << "Multistage propagation: PASSED\n";

        std::cout
            << "Maximum multistage wavefunction error: "
            << max_error << '\n';


        // Test automatic inclusion of stage boundaries

        simulation.set_observation_times({});

        simulation.clear_observers();

        const auto endpoints = simulation.run();

        require(
            endpoints.times
            == std::vector<double>{t0, t1, t2}
        );

        std::cout
            << "Automatic stage boundary observations: PASSED\n";
    }

    // Test 10: Propagation stage basis validation

    {
        PhysicalSystem reference;

        reference.add_state("a", 0.0);

        reference.add_continuum(
            "electron",
            ContinuumGrid(-0.5, 0.5, 21)
        );

        reference.add_channel(
            "alpha", "a", {"electron"}
        );


        // Same dimension, but a different energy grid

        PhysicalSystem incompatible;

        incompatible.add_state("a", 0.0);

        incompatible.add_continuum(
            "electron",
            ContinuumGrid(-1.0, 1.0, 21)
        );

        incompatible.add_channel(
            "alpha", "a", {"electron"}
        );


        Simulation simulation(reference);

        bool rejected = false;

        try {

            simulation.add_stage(
                incompatible,
                0.0, 1.0, 0.01
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);


        // A compatible system must still be accepted

        simulation.add_stage(
            reference,
            0.0, 1.0, 0.01
        );

        simulation.set_initial_state(
            "alpha", {10}
        );

        const auto result = simulation.run();

        require_close(
            result.final_state.squaredNorm(),
            1.0
        );

        std::cout
            << "Propagation stage basis validation: PASSED\n";
    }

    // Test 11: Propagation stage time validation

    {
        Simulation simulation(system);

        simulation.add_stage(
            system, 0.0, 1.0, 0.01
        );


        // Reject a gap and an overlap

        for (const double start : {0.9, 1.1}) {

            bool rejected = false;

            try {

                simulation.add_stage(
                    system,
                    start, 2.0, 0.01
                );
            }
            catch (const std::invalid_argument&) {
                rejected = true;
            }

            require(rejected);
        }


        // Accept a consecutive stage

        simulation.add_stage(
            system, 1.0, 2.0, 0.01
        );

        simulation.set_initial_state("g");

        const auto result = simulation.run();

        require(
            result.times ==
            std::vector<double>{0.0, 1.0, 2.0}
        );

        require_close(
            result.final_state.squaredNorm(),
            1.0
        );

        std::cout
            << "Propagation stage time validation: PASSED\n";
    }

    // Test 12: Mixed RK4 and analytical propagation

    {
        PhysicalSystem base;

        base.add_state("g", 0.0);
        base.add_state("e", 0.0);
        base.add_state("f", 0.0);

        base.add_channel("g", "g", {});
        base.add_channel("e", "e", {});
        base.add_channel("f", "f", {});


        const double Omega = 0.8;

        const double rate = 0.001;

        const Complex V(0.0002, 0.0001);


        // Stage 1: Coherent excitation

        PhysicalSystem driven = base;

        driven.add_hermitian_interaction(
            "g", "e", Omega / 2.0
        );


        // Stage 2: Directional decay

        PhysicalSystem decaying = base;

        decaying.add_directional_interaction(
            "e", "f", V, rate
        );


        const double t0 = 0.0;
        const double t1 = 2.0;
        const double t2 = t1 + 5.0 / rate;


        // Configure the simulation

        Simulation simulation(base);

        simulation.set_initial_state("g");

        simulation.add_stage(
            driven,
            t0, t1,
            PropagationMethod::RK4,
            0.01
        );

        simulation.add_stage(
            decaying,
            t1, t2,
            PropagationMethod::Analytical
        );


        simulation.set_observation_times({
            0.3,
            1.7,
            t1 + 10.0,
            t1 + 100.0,
            t1 + 1000.0
        });

        simulation.set_store_wavefunctions(true);


        const auto result = simulation.run();


        // Expected observation times

        const std::vector<double> expected_times = {
            t0,
            0.3,
            1.7,
            t1,
            t1 + 10.0,
            t1 + 100.0,
            t1 + 1000.0,
            t2
        };

        require(result.times == expected_times);


        // State at the end of the driving pulse

        const double a1 =
            std::cos(Omega * t1 / 2.0);

        const Complex b1(
            0.0,
            -std::sin(Omega * t1 / 2.0)
        );


        double max_error = 0.0;

        for (std::size_t i = 0;
            i < result.times.size(); ++i) {

            const double t = result.times[i];

            StateVector expected =
                StateVector::Zero(3);


            if (t <= t1) {

                expected(0) =
                    std::cos(Omega * t / 2.0);

                expected(1) = Complex(
                    0.0,
                    -std::sin(Omega * t / 2.0)
                );

            } else {

                const double T = t - t1;

                const double decay =
                    std::exp(-rate * T / 2.0);

                expected(0) = a1;

                expected(1) = b1 * decay;

                expected(2) =
                    Complex(0.0, -1.0)
                    * V * b1
                    * (2.0 / rate)
                    * (-std::expm1(
                        -rate * T / 2.0
                    ));
            }


            const double error =
                (result.wavefunctions[i]
                - expected).norm();

            require_close(error, 0.0);

            max_error = std::max(
                max_error, error
            );
        }


        std::cout
            << "Mixed RK4 and analytical propagation: "
            << "PASSED\n";

        std::cout
            << "Maximum mixed-method error: "
            << max_error << '\n';


        // Check independence from the number of
        // analytical observations, retaining the
        // same RK4 observation schedule

        simulation.set_observation_times({
            0.3, 1.7
        });

        const auto endpoints = simulation.run();

        require_close(
            (result.final_state
            - endpoints.final_state).norm(),
            0.0,
            1e-14
        );

        std::cout
            << "Analytical observation independence: "
            << "PASSED\n";
    }

    // Test 13: Analytical stage field validation

    {
        PhysicalSystem driven = system;

        driven.add_field(
            "laser",

            [](double t) {
                return Complex(
                    std::exp(-t * t), 0.0
                );
            }
        );

        driven.add_hermitian_interaction(
            "g", "e", 0.5, "laser"
        );


        Simulation simulation(system);

        bool rejected = false;

        try {

            simulation.add_stage(
                driven,
                0.0, 1.0,
                PropagationMethod::Analytical
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);

        std::cout
            << "Analytical stage field validation: "
            << "PASSED\n";
    }

    // Test 14: Analytical stage structure validation

    {
        PhysicalSystem coupled = system;

        coupled.add_hermitian_interaction(
            "g", "e", 0.5
        );


        Simulation simulation(system);

        simulation.set_initial_state("g");

        simulation.add_stage(
            coupled,
            0.0, 1.0,
            PropagationMethod::Analytical
        );


        bool rejected = false;

        try {

            simulation.run();
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);

        std::cout
            << "Analytical stage structure validation: "
            << "PASSED\n";
    }

    // Test 15: Uniform RK4 propagation

    {
        PhysicalSystem model;

        model.add_state("g", 0.0);
        model.add_state("e", 0.0);
        model.add_state("f", 0.15);

        model.add_channel("g", "g", {});
        model.add_channel("e", "e", {});
        model.add_channel("f", "f", {});


        // Time-dependent coherent coupling

        model.add_field(
            "laser",
            [](double t) {
                return Complex(
                    std::exp(-t * t), 0.0
                );
            }
        );

        model.add_hermitian_interaction(
            "g", "e", 0.4, "laser"
        );


        // Simultaneous directional decay

        model.add_directional_interaction(
            "e", "f",
            Complex(0.1, 0.05),
            0.2
        );


        // Uniform integration parameters

        const double start = -0.31;
        const double end = 2.37;

        const std::size_t steps = 137;

        const double dt =
            (end - start)
            / static_cast<double>(steps);


        // Generalized simulation

        Simulation simulation(model);

        simulation.set_initial_state("g");

        simulation.add_uniform_rk4_stage(
            model, start, end, steps
        );

        simulation.set_store_wavefunctions(true);


        std::vector<double> observed_times;

        simulation.add_observer(
            [&](double t,
                const StateVector&,
                const StateLayout&)
            {
                observed_times.push_back(t);
            }
        );


        const auto result = simulation.run();


        // Verify the observation grid

        require(result.times.size() == steps + 1);

        require(
            result.wavefunctions.size() == steps + 1
        );

        require(observed_times == result.times);

        require(result.times.front() == start);

        require(result.times.back() == end);


        // Independent manual RK4 implementation

        const auto H =
            build_time_dependent_hamiltonian(model);

        StateVector manual = StateVector::Zero(3);

        manual(0) = 1.0;

        double max_error = 0.0;


        for (std::size_t n = 0; n <= steps; ++n) {

            const double time =
                start + static_cast<double>(n) * dt;


            const double observation_time =
                (n == steps) ? end : time;

            require(
                result.times[n] == observation_time
            );


            // Compare complex wavefunctions

            const double error =
                (
                    manual
                    - result.wavefunctions[n]
                ).norm();

            require_close(error, 0.0, 1e-14);

            max_error = std::max(max_error, error);


            // Original manual propagation convention

            if (n < steps) {

                manual = rk4_step(
                    manual, time, dt, H
                );
            }
        }


        // Verify that the directional transition
        // actually populated the target state

        require(
            channel_population(
                result.final_state,
                result.layout,
                "f"
            ) > 1e-6
        );


        std::cout
            << "Uniform RK4 propagation: PASSED\n";

        std::cout
            << "Simultaneous coherent and directional "
            << "interactions: PASSED\n";

        std::cout
            << "Maximum uniform RK4 difference: "
            << max_error << '\n';
    }

    // Test 16: Uniform RK4 validation

    {
        Simulation simulation(system);

        simulation.set_initial_state("g");


        // Reject zero integration steps

        bool rejected = false;

        try {

            simulation.add_uniform_rk4_stage(
                system, 0.0, 1.0, 0
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);


        // Construct a valid uniform stage

        simulation.add_uniform_rk4_stage(
            system, 0.0, 1.0, 4
        );


        // Reject an observation between grid points

        simulation.set_observation_times({0.37});

        rejected = false;

        try {

            simulation.run();
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);


        // Accept observations on the grid

        simulation.set_observation_times({
            0.25, 0.5
        });

        const auto result = simulation.run();

        require(
            result.times ==
            std::vector<double>{
                0.0, 0.25, 0.5, 0.75, 1.0
            }
        );


        // Wavefunction storage remains optional

        require(result.wavefunctions.empty());

        std::cout
            << "Uniform RK4 validation: PASSED\n";
    }

    std::cout << "\nAll simulation tests PASSED\n";

    return 0;
}