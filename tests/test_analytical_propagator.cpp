#include "analytical_propagator.hpp"
#include "propagator.hpp"
#include "physical_system.hpp"
#include "system_hamiltonian.hpp"
#include "continuum_layout.hpp"
#include "field_free_propagator.hpp"

#include <algorithm>
#include <vector>
#include <cmath>
#include <iostream>
#include <stdexcept>


void require(bool condition)
{
    if (!condition) {

        throw std::runtime_error(
            "Analytical propagation test failed"
        );
    }
}


void require_close(
    double actual,
    double expected,
    double tolerance = 1e-10)
{
    if (!std::isfinite(actual) ||
        std::abs(actual - expected) > tolerance) {

        std::cerr
            << "Actual: " << actual
            << ", expected: " << expected
            << '\n';

        throw std::runtime_error(
            "Analytical propagation comparison failed"
        );
    }
}


int main()
{
    const Complex minus_i(0.0, -1.0);


    // Test 1: Diagonal propagation

    {
        SparseHamiltonian H(3, 3);

        H.insert(0, 0) = Complex(0.2, 0.0);
        H.insert(1, 1) = Complex(0.4, -0.1);
        H.insert(2, 2) = Complex(-0.3, -0.2);

        H.makeCompressed();

        AnalyticalPropagator propagator(H);

        StateVector initial(3);

        initial << 0.5,
                   Complex(0.0, 0.3),
                   Complex(0.2, -0.1);

        const double T = 15.0;

        const auto result =
            propagator.propagate(initial, T);

        for (Eigen::Index i = 0; i < 3; ++i) {

            const Complex expected =
                initial(i)
                * std::exp(
                    minus_i * H.coeff(i, i) * T
                );

            require_close(
                std::abs(result(i) - expected),
                0.0
            );
        }

        std::cout
            << "Diagonal analytical propagation: PASSED\n";
    }


    // Test 2: Multiple directional transitions

    {
        SparseHamiltonian H(4, 4);

        H.insert(0, 0) = Complex(0.2, -0.1);
        H.insert(1, 1) = Complex(-0.3, -0.2);
        H.insert(2, 2) = Complex(0.4, 0.0);
        H.insert(3, 3) = Complex(0.1, -0.05);


        // Two sources feeding two targets

        H.insert(2, 0) = Complex(0.3, 0.1);
        H.insert(2, 1) = Complex(0.2, -0.4);
        H.insert(3, 0) = Complex(-0.1, 0.2);
        H.insert(3, 1) = Complex(0.1, 0.0);

        H.makeCompressed();


        StateVector initial(4);

        initial << Complex(0.4, 0.1),
                Complex(0.0, -0.3),
                Complex(0.2, 0.0),
                Complex(0.1, 0.2);


        const double T = 3.0;

        AnalyticalPropagator propagator(H);

        const StateVector analytical =
            propagator.propagate(initial, T);


        // Independent RK4 reference

        StateVector numerical = initial;

        const int steps = 3000;

        const double dt = T / steps;

        for (int n = 0; n < steps; ++n) {

            numerical = rk4_step(
                numerical, H, dt
            );
        }

        const double error =
            (analytical - numerical).norm();

        require_close(error, 0.0);


        std::cout
            << "Multiple directional transitions: PASSED\n";

        std::cout
            << "Analytical versus RK4 error: "
            << error << '\n';


        // Verify the semigroup property

        const StateVector intermediate =
            propagator.propagate(initial, 1.2);

        const StateVector sequential =
            propagator.propagate(intermediate, 1.8);

        require_close(
            (analytical - sequential).norm(),
            0.0
        );

        std::cout
            << "Analytical semigroup property: PASSED\n";
    }

    // Test 3: Degenerate and nearly degenerate energies

    {
        const Complex h(0.3, -0.05);
        const Complex V(0.2, 0.1);

        const double T = 5.0;

        StateVector initial(2);

        initial << 1.0, 0.0;


        for (const double detuning : {0.0, 1e-12}) {

            SparseHamiltonian H(2, 2);

            H.insert(0, 0) = h + detuning;
            H.insert(1, 1) = h;

            H.insert(1, 0) = V;

            H.makeCompressed();

            AnalyticalPropagator propagator(H);

            const auto result =
                propagator.propagate(initial, T);


            // Exact solution in the degenerate limit

            const Complex phase =
                std::exp(minus_i * h * T);

            const Complex expected_source = phase;

            const Complex expected_target =
                minus_i * V * T * phase;


            // For detuning = 1e-12, the difference
            // from the degenerate limit is negligible
            // at our chosen tolerance.

            require_close(
                std::abs(result(0) - expected_source),
                0.0
            );

            require_close(
                std::abs(result(1) - expected_target),
                0.0
            );
        }

        std::cout
            << "Degenerate and nearly degenerate energies: "
            << "PASSED\n";
    }

    // Test 4: Long-duration propagation

    {
        SparseHamiltonian H(2, 2);

        H.insert(1, 1) = Complex(0.0, -0.5);

        H.insert(1, 0) = 0.2;

        H.makeCompressed();

        StateVector initial(2);

        initial << 1.0, 0.0;

        AnalyticalPropagator propagator(H);

        const auto result =
            propagator.propagate(initial, 2000.0);


        // The source is stationary:
        // a(T) = 1
        //
        // The target approaches:
        // b(T) = -0.4i

        require_close(
            std::abs(result(0) - 1.0),
            0.0
        );

        require_close(
            std::abs(
                result(1) - Complex(0.0, -0.4)
            ),
            0.0
        );


        // Zero duration must preserve the state

        require_close(
            (
                propagator.propagate(initial, 0.0)
                - initial
            ).norm(),
            0.0
        );

        std::cout
            << "Long-duration analytical propagation: "
            << "PASSED\n";
    }

    // Test 5: Unsupported Hamiltonian structures

    {
        for (const bool bidirectional : {false, true}) {

            SparseHamiltonian H(3, 3);

            H.insert(1, 0) = 0.2;

            if (bidirectional) {

                // 0 <-> 1

                H.insert(0, 1) = 0.2;

            } else {

                // 0 -> 1 -> 2

                H.insert(2, 1) = 0.3;
            }

            H.makeCompressed();

            bool rejected = false;

            try {

                AnalyticalPropagator propagator(H);
            }
            catch (const std::invalid_argument&) {

                rejected = true;
            }

            require(rejected);
        }

        std::cout
            << "Unsupported Hamiltonian validation: "
            << "PASSED\n";
    }

    // Test 6: Generalized helium field-free propagation

    {
        const double kappa = 7.313498162835e-7;

        const double pi = std::acos(-1.0);

        const double Vsp =
            std::sqrt(kappa / (2.0 * pi));


        // Small nonuniform continuum grids

        const ContinuumGrid electron_grid(
            std::vector<double>{
                -0.02, 0.0, 0.03
            }
        );

        const ContinuumGrid photon_grid(
            std::vector<double>{
                -0.003,
                -2.0 * kappa,
                -kappa,
                0.0,
                kappa,
                2.0 * kappa,
                0.003
            }
        );


        // Construct the generalized helium system

        PhysicalSystem helium;

        helium.add_state("g", 0.0);
        helium.add_state("a", 0.0);
        helium.add_state("b", 0.0);

        helium.add_continuum(
            "electron", electron_grid
        );

        helium.add_continuum(
            "photon", photon_grid
        );


        helium.add_channel("g", "g", {});

        helium.add_channel(
            "alpha", "a", {"electron"}
        );

        helium.add_channel(
            "beta", "b", {"electron"}
        );

        helium.add_channel(
            "gamma", "a", {"electron", "photon"}
        );

        helium.add_channel(
            "delta", "b", {"electron", "photon"}
        );


        // Spontaneous emission and depletion

        helium.add_directional_interaction(
            "beta", "gamma", Vsp
        );

        helium.add_decay("delta", kappa);


        // Construct both numerical layouts

        const auto layout = helium.build_layout();

        const ContinuumLayout legacy_layout(
            electron_grid.size(),
            photon_grid.size()
        );

        require(
            layout.size()
            == legacy_layout.size()
        );


        // Verify that the basis states have
        // identical numerical indices

        require(
            layout.index("g", {})
            == legacy_layout.ground()
        );

        for (std::size_t i = 0;
            i < electron_grid.size(); ++i) {

            require(
                layout.index("alpha", {i})
                == legacy_layout.alpha(i)
            );

            require(
                layout.index("beta", {i})
                == legacy_layout.beta(i)
            );

            for (std::size_t j = 0;
                j < photon_grid.size(); ++j) {

                require(
                    layout.index("gamma", {i, j})
                    == legacy_layout.gamma(i, j)
                );

                require(
                    layout.index("delta", {i, j})
                    == legacy_layout.delta(i, j)
                );
            }
        }


        // Construct a complex initial wavefunction
        // with all channels populated

        StateVector initial(layout.size());

        for (Eigen::Index i = 0;
            i < initial.size(); ++i) {

            const double x =
                static_cast<double>(i);

            initial(i) = Complex(
                std::cos(0.3 * x),
                std::sin(0.7 * x)
            );
        }

        initial.normalize();


        // Construct the generalized propagator

        const auto H =
            build_static_hamiltonian(helium);

        AnalyticalPropagator propagator(H);


        // Compare over several physical timescales

        const std::vector<double> durations = {
            0.0,
            1.0,
            1000.0,
            0.01 / kappa,
            0.5 / kappa,
            1.0 / kappa,
            5.0 / kappa
        };

        double max_error = 0.0;

        for (const double T : durations) {

            // Original helium-specific implementation

            StateVector legacy = initial;

            propagate_field_free(
                legacy,
                legacy_layout,
                electron_grid,
                photon_grid,
                kappa,
                Vsp,
                T
            );


            // New generalized implementation

            const StateVector generalized =
                propagator.propagate(initial, T);


            // Compare the entire complex wavefunction

            const double error =
                (generalized - legacy).norm();

            const double relative_error =
                error / std::max(1.0, legacy.norm());

            require_close(
                relative_error, 0.0, 1e-10
            );

            max_error =
                std::max(max_error, relative_error);

            std::cout
                << "kappa*T = " << kappa * T
                << ", relative error = "
                << relative_error << '\n';
        }

        std::cout
            << "Generalized helium propagation: PASSED\n";

        std::cout
            << "Maximum helium propagation error: "
            << max_error << '\n';
    }

    std::cout
        << "\nAll analytical propagation tests PASSED\n";

    return 0;
}