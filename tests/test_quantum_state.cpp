#include "quantum_state.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>


void require(bool condition)
{
    if (!condition) {

        throw std::runtime_error(
            "Quantum state test failed"
        );
    }
}


void require_close(
    double actual,
    double expected,
    double tolerance = 1e-12)
{
    require(
        std::isfinite(actual) &&
        std::abs(actual - expected) < tolerance
    );
}


int main()
{
    const double s = 1.0 / std::sqrt(2.0);

    const Complex I(0.0, 1.0);


    const SubsystemLayout layout({
        {"A", 2},
        {"B", 2}
    });


    // Test 1: Conditional normalization

    {
        StateVector psi = StateVector::Zero(4);

        psi(0) = 0.3;
        psi(3) = 0.4 * I;

        const auto conditional =
            normalize_state(psi);

        require_close(
            conditional.retained_population,
            0.25
        );

        require_close(
            conditional.amplitudes.squaredNorm(),
            1.0
        );

        require_close(
            std::abs(
                conditional.amplitudes(0) - 0.6
            ),
            0.0
        );

        require_close(
            std::abs(
                conditional.amplitudes(3) - 0.8 * I
            ),
            0.0
        );

        std::cout
            << "Conditional normalization: PASSED\n";
    }


    // Test 2: Product state with complex coherence

    {
        StateVector psi = StateVector::Zero(4);

        psi(layout.index({0, 0})) = s;

        psi(layout.index({1, 0})) = I * s;

        const auto rho_A =
            reduced_density_matrix(
                psi, layout, {"A"}
            );

        const auto rho_B =
            reduced_density_matrix(
                psi, layout, {"B"}
            );


        Eigen::MatrixXcd expected_A(2, 2);

        expected_A <<
            0.5, -0.5 * I,
            0.5 * I, 0.5;


        Eigen::MatrixXcd expected_B(2, 2);

        expected_B <<
            1.0, 0.0,
            0.0, 0.0;


        require_close(
            (rho_A - expected_A).norm(), 0.0
        );

        require_close(
            (rho_B - expected_B).norm(), 0.0
        );

        std::cout
            << "Product-state partial trace: PASSED\n";
    }


    // Test 3: Bell state

    {
        StateVector psi = StateVector::Zero(4);

        psi(layout.index({0, 0})) = s;

        psi(layout.index({1, 1})) = I * s;


        const auto rho_A =
            reduced_density_matrix(
                psi, layout, {"A"}
            );

        const auto rho_B =
            reduced_density_matrix(
                psi, layout, {"B"}
            );


        const Eigen::MatrixXcd expected =
            0.5 * Eigen::MatrixXcd::Identity(2, 2);


        require_close(
            (rho_A - expected).norm(), 0.0
        );

        require_close(
            (rho_B - expected).norm(), 0.0
        );

        std::cout
            << "Bell-state partial trace: PASSED\n";
    }


    // Test 4: GHZ state

    {
        const SubsystemLayout tripartite({
            {"A", 2},
            {"B", 2},
            {"C", 2}
        });

        StateVector psi = StateVector::Zero(8);

        psi(tripartite.index({0, 0, 0})) = s;

        psi(tripartite.index({1, 1, 1})) = s;


        // Retain a single subsystem

        const auto rho_A =
            reduced_density_matrix(
                psi, tripartite, {"A"}
            );

        const Eigen::MatrixXcd expected_A =
            0.5 * Eigen::MatrixXcd::Identity(2, 2);

        require_close(
            (rho_A - expected_A).norm(),
            0.0
        );


        // Retain two non-adjacent subsystems

        const auto rho_AC =
            reduced_density_matrix(
                psi, tripartite, {"A", "C"}
            );

        Eigen::MatrixXcd expected_AC =
            Eigen::MatrixXcd::Zero(4, 4);

        expected_AC(0, 0) = 0.5;

        expected_AC(3, 3) = 0.5;

        require_close(
            (rho_AC - expected_AC).norm(),
            0.0
        );

        std::cout
            << "Multipartite partial trace: PASSED\n";
    }

    // Test 5: Arbitrary subsystem ordering

    {
        const SubsystemLayout tripartite({
            {"A", 2},
            {"B", 3},
            {"C", 4}
        });

        StateVector psi(24);

        for (Eigen::Index k = 0;
            k < psi.size(); ++k) {

            const double x =
                static_cast<double>(k);

            psi(k) = Complex(x + 1.0, -x);
        }


        const auto M =
            coefficient_matrix(
                psi, tripartite, {"C", "A"}
            );

        require(M.rows() == 8);

        require(M.cols() == 3);


        // Verify every complex amplitude

        for (std::size_t a = 0; a < 2; ++a) {

            for (std::size_t b = 0; b < 3; ++b) {

                for (std::size_t c = 0; c < 4; ++c) {

                    require(
                        M(c * 2 + a, b)
                        ==
                        psi(
                            tripartite.index({a, b, c})
                        )
                    );
                }
            }
        }

        std::cout
            << "Arbitrary coefficient matrix ordering: "
            << "PASSED\n";
    }

    // Test 6: Unnormalized state

    {
        StateVector psi = StateVector::Zero(4);

        psi(0) = 0.3;

        psi(3) = 0.4 * I;


        const auto rho =
            reduced_density_matrix(
                psi, layout, {"A"}
            );

        require_close(
            rho.trace().real(),
            0.25
        );

        require_close(
            rho.trace().imag(),
            0.0
        );


        // Trace out all subsystems

        const auto scalar =
            reduced_density_matrix(
                psi, layout, {}
            );

        require(scalar.rows() == 1);

        require(scalar.cols() == 1);

        require_close(
            scalar(0, 0).real(),
            0.25
        );


        // Retain all subsystems

        const auto full =
            reduced_density_matrix(
                psi, layout, {"A", "B"}
            );

        require_close(
            (full - psi * psi.adjoint()).norm(),
            0.0
        );

        std::cout
            << "Unnormalized density matrices: PASSED\n";

        std::cout
            << "Complete and empty partial traces: PASSED\n";
    }

    // Test 7: Input validation

    {
        bool rejected = false;

        try {

            normalize_state(
                StateVector::Zero(4)
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);


        StateVector psi = StateVector::Zero(4);

        psi(0) = 1.0;


        // Reject duplicate retained subsystems

        rejected = false;

        try {

            reduced_density_matrix(
                psi, layout, {"A", "A"}
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);


        // Reject unknown subsystems

        rejected = false;

        try {

            reduced_density_matrix(
                psi, layout, {"unknown"}
            );
        }
        catch (const std::out_of_range&) {

            rejected = true;
        }

        require(rejected);


        // Reject incompatible state dimensions

        rejected = false;

        try {

            reduced_density_matrix(
                StateVector::Zero(3),
                layout,
                {"A"}
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);

        std::cout
            << "Quantum state validation: PASSED\n";
    }

    std::cout
        << "\nAll quantum state tests PASSED\n";

    return 0;
}