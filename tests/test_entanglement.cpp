#include "entanglement.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>


void require(bool condition)
{
    if (!condition) {

        throw std::runtime_error(
            "Entanglement test failed"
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
    const SubsystemLayout layout({
        {"A", 2},
        {"B", 2}
    });

    const double s = 1.0 / std::sqrt(2.0);

    const Complex I(0.0, 1.0);


    // Test 1: Product state

    {
        StateVector psi(4);

        psi <<
            0.5,
            0.5 * I,
            0.5 * I,
            -0.5;


        const auto measures =
            bipartition_measures(
                psi, layout, {"A"}
            );

        require_close(measures.entropy, 0.0);

        require_close(measures.purity, 1.0);

        require_close(measures.negativity, 0.0);

        require_close(measures.log_negativity, 0.0);

        std::cout
            << "Product-state entanglement: PASSED\n";
    }


    // Test 2: Maximally entangled Bell state

    {
        StateVector psi = StateVector::Zero(4);

        psi(0) = s;

        psi(3) = I * s;


        const auto coefficients =
            schmidt_coefficients(
                psi, layout, {"A"}
            );

        require(coefficients.size() == 2);

        require_close(coefficients(0), s);

        require_close(coefficients(1), s);


        const auto measures =
            bipartition_measures(
                psi, layout, {"A"}
            );

        require_close(measures.entropy, 1.0);

        require_close(measures.purity, 0.5);

        require_close(measures.negativity, 0.5);

        require_close(measures.log_negativity, 1.0);


        // Compare with density matrix calculations

        const auto rho =
            reduced_density_matrix(
                psi, layout, {"A"}
            );

        require_close(
            von_neumann_entropy(rho),
            measures.entropy
        );

        require_close(
            purity(rho),
            measures.purity
        );

        std::cout
            << "Bell-state entanglement: PASSED\n";

        std::cout
            << "Schmidt and density matrix agreement: "
            << "PASSED\n";
    }


    // Test 3: Partially entangled state

    {
        const double p = 0.9;

        StateVector psi = StateVector::Zero(4);

        psi(0) = std::sqrt(p);

        psi(3) = I * std::sqrt(1.0 - p);


        const auto measures =
            bipartition_measures(
                psi, layout, {"A"}
            );


        const double expected_entropy =
            -p * std::log2(p)
            - (1.0 - p) * std::log2(1.0 - p);

        const double expected_purity =
            p * p + (1.0 - p) * (1.0 - p);

        const double expected_negativity =
            std::sqrt(p * (1.0 - p));

        const double expected_LN =
            std::log2(
                1.0 + 2.0 * expected_negativity
            );


        require_close(
            measures.entropy,
            expected_entropy
        );

        require_close(
            measures.purity,
            expected_purity
        );

        require_close(
            measures.negativity,
            expected_negativity
        );

        require_close(
            measures.log_negativity,
            expected_LN
        );

        std::cout
            << "Partial entanglement: PASSED\n";
    }


    // Test 4: Tripartite entanglement

    {
        const SubsystemLayout tripartite({
            {"A", 2},
            {"B", 2},
            {"C", 2}
        });


        // GHZ state

        StateVector ghz = StateVector::Zero(8);

        ghz(0) = s;

        ghz(7) = s;


        for (const auto& subsystem :
            tripartite.subsystems()) {

            const auto measures =
                bipartition_measures(
                    ghz,
                    tripartite,
                    {subsystem.name}
                );

            require_close(measures.entropy, 1.0);

            require_close(measures.purity, 0.5);

            require_close(measures.negativity, 0.5);

            require_close(measures.log_negativity, 1.0);
        }

        std::cout
            << "GHZ bipartition entanglement: PASSED\n";


        // W state

        StateVector w = StateVector::Zero(8);

        const double amplitude =
            1.0 / std::sqrt(3.0);

        w(1) = amplitude;

        w(2) = amplitude;

        w(4) = amplitude;


        const double expected_entropy =
            -(1.0 / 3.0) * std::log2(1.0 / 3.0)
            -(2.0 / 3.0) * std::log2(2.0 / 3.0);

        const double expected_negativity =
            std::sqrt(2.0) / 3.0;


        for (const auto& subsystem :
            tripartite.subsystems()) {

            const auto measures =
                bipartition_measures(
                    w,
                    tripartite,
                    {subsystem.name}
                );

            require_close(
                measures.entropy,
                expected_entropy
            );

            require_close(
                measures.purity,
                5.0 / 9.0
            );

            require_close(
                measures.negativity,
                expected_negativity
            );

            require_close(
                measures.log_negativity,
                std::log2(
                    1.0 + 2.0 * expected_negativity
                )
            );
        }

        std::cout
            << "W-state bipartition entanglement: PASSED\n";
    }

    // Test 5: Mixed-state entropy and purity

    {
        Eigen::MatrixXcd rho =
            Eigen::MatrixXcd::Zero(3, 3);

        rho(0, 0) = 0.5;

        rho(1, 1) = 0.25;

        rho(2, 2) = 0.25;


        require_close(
            von_neumann_entropy(rho),
            1.5
        );

        require_close(
            purity(rho),
            0.375
        );

        std::cout
            << "Mixed-state entropy and purity: PASSED\n";
    }

    // Test 6: Input validation

    {
        StateVector psi = StateVector::Zero(4);

        psi(0) = 0.5;

        bool rejected = false;

        try {

            bipartition_measures(
                psi, layout, {"A"}
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);


        // Reject a density matrix with
        // negative eigenvalues

        Eigen::MatrixXcd rho =
            Eigen::MatrixXcd::Zero(2, 2);

        rho(0, 0) = 1.1;

        rho(1, 1) = -0.1;

        rejected = false;

        try {

            von_neumann_entropy(rho);
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);


        // Reject non-Hermitian density matrices

        rho(0, 0) = 0.5;

        rho(1, 1) = 0.5;

        rho(0, 1) = 0.1;

        rejected = false;

        try {

            purity(rho);
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);

        std::cout
            << "Entanglement validation: PASSED\n";
    }

    // Test 7: Bell-state partial transpose

    {
        StateVector psi = StateVector::Zero(4);

        psi(0) = s;
        psi(3) = I * s;

        const Eigen::MatrixXcd rho =
            psi * psi.adjoint();


        const auto rho_PT =
            partial_transpose(
                rho, layout, {"A"}
            );


        Eigen::MatrixXcd expected =
            Eigen::MatrixXcd::Zero(4, 4);

        expected(0, 0) = 0.5;
        expected(3, 3) = 0.5;

        expected(1, 2) = 0.5 * I;
        expected(2, 1) = -0.5 * I;


        require_close(
            (rho_PT - expected).norm(),
            0.0
        );


        // A second partial transpose restores rho

        require_close(
            (
                partial_transpose(
                    rho_PT, layout, {"A"}
                ) - rho
            ).norm(),
            0.0
        );


        const auto measures =
            mixed_state_negativity(
                rho, layout, {"A"}
            );

        require_close(measures.negativity, 0.5);

        require_close(measures.log_negativity, 1.0);


        // Either subsystem can be transposed

        const auto measures_B =
            mixed_state_negativity(
                rho, layout, {"B"}
            );

        require_close(
            measures_B.negativity,
            measures.negativity
        );

        std::cout
            << "Bell-state partial transpose: PASSED\n";
    }

    // Test 8: Arbitrary subsystem partial transpose

    {
        const SubsystemLayout tripartite({
            {"A", 2},
            {"B", 3},
            {"C", 4}
        });

        StateVector psi(tripartite.size());

        for (Eigen::Index k = 0;
            k < psi.size(); ++k) {

            const double x =
                static_cast<double>(k);

            psi(k) = Complex(
                std::cos(x),
                std::sin(0.7 * x)
            );
        }

        psi.normalize();

        const Eigen::MatrixXcd rho =
            psi * psi.adjoint();


        const auto rho_PT =
            partial_transpose(
                rho, tripartite, {"A", "C"}
            );


        // Independently verify the tensor indices

        for (std::size_t i = 0;
            i < tripartite.size(); ++i) {

            for (std::size_t j = 0;
                j < tripartite.size(); ++j) {

                const auto a =
                    tripartite.coordinates(i);

                const auto b =
                    tripartite.coordinates(j);

                const auto row =
                    tripartite.index({
                        b[0], a[1], b[2]
                    });

                const auto col =
                    tripartite.index({
                        a[0], b[1], a[2]
                    });

                require(
                    rho_PT(i, j) == rho(row, col)
                );
            }
        }


        // Compare pure- and mixed-state algorithms

        const auto pure =
            bipartition_measures(
                psi, tripartite, {"A", "C"}
            );

        const auto mixed =
            mixed_state_negativity(
                rho, tripartite, {"A", "C"}
            );

        require_close(
            pure.negativity,
            mixed.negativity
        );

        require_close(
            pure.log_negativity,
            mixed.log_negativity
        );

        std::cout
            << "Arbitrary partial transpose: PASSED\n";

        std::cout
            << "Pure and mixed negativity agreement: "
            << "PASSED\n";
    }

    // Test 9: Classically correlated mixture

    {
        Eigen::MatrixXcd rho =
            Eigen::MatrixXcd::Zero(4, 4);

        rho(0, 0) = 0.5;
        rho(3, 3) = 0.5;


        const auto measures =
            mixed_state_negativity(
                rho, layout, {"A"}
            );

        require_close(measures.negativity, 0.0);

        require_close(measures.log_negativity, 0.0);

        require_close(
            von_neumann_entropy(rho),
            1.0
        );

        std::cout
            << "Classical mixture: PASSED\n";
    }

    // Test 10: GHZ and W state correlations

    {
        const SubsystemLayout tripartite({
            {"A", 2},
            {"B", 2},
            {"C", 2}
        });


        // GHZ state

        StateVector ghz = StateVector::Zero(8);

        ghz(0) = s;
        ghz(7) = s;


        const auto ghz_measures =
            multipartite_measures(
                ghz, tripartite
            );

        require(
            ghz_measures.bipartitions.size() == 3
        );

        require_close(
            ghz_measures.GME_entropy,
            1.0
        );

        require_close(
            ghz_measures.GME_negativity,
            0.5
        );

        require_close(
            ghz_measures.GME_log_negativity,
            1.0
        );


        // Trace out subsystem C

        const auto rho_AB_ghz =
            reduced_density_matrix(
                ghz, tripartite, {"A", "B"}
            );

        const auto ghz_pair =
            mixed_state_negativity(
                rho_AB_ghz, layout, {"A"}
            );

        require_close(
            ghz_pair.negativity, 0.0
        );


        // W state

        StateVector w = StateVector::Zero(8);

        w(1) = 1.0 / std::sqrt(3.0);
        w(2) = 1.0 / std::sqrt(3.0);
        w(4) = 1.0 / std::sqrt(3.0);


        const auto w_measures =
            multipartite_measures(
                w, tripartite
            );

        const double expected_entropy =
            -(1.0 / 3.0) * std::log2(1.0 / 3.0)
            -(2.0 / 3.0) * std::log2(2.0 / 3.0);

        require_close(
            w_measures.GME_entropy,
            expected_entropy
        );

        require_close(
            w_measures.GME_negativity,
            std::sqrt(2.0) / 3.0
        );

        require_close(
            w_measures.GME_log_negativity,
            std::log2(
                1.0 + 2.0 * std::sqrt(2.0) / 3.0
            )
        );


        // Trace out subsystem C

        const auto rho_AB_w =
            reduced_density_matrix(
                w, tripartite, {"A", "B"}
            );

        const auto w_pair =
            mixed_state_negativity(
                rho_AB_w, layout, {"A"}
            );

        const double expected_negativity =
            (std::sqrt(5.0) - 1.0) / 6.0;

        require_close(
            w_pair.negativity,
            expected_negativity
        );

        require_close(
            w_pair.log_negativity,
            std::log2(
                1.0 + 2.0 * expected_negativity
            )
        );

        std::cout
            << "GHZ and W multipartite entanglement: "
            << "PASSED\n";

        std::cout
            << "Reduced pairwise entanglement: PASSED\n";
    }

    // Test 11: Four-subsystem bipartitions

    {
        const SubsystemLayout four({
            {"A", 2},
            {"B", 2},
            {"C", 2},
            {"D", 2}
        });


        // Product of two Bell pairs

        StateVector psi = StateVector::Zero(16);

        psi(0) = 0.5;
        psi(3) = 0.5;
        psi(12) = 0.5;
        psi(15) = 0.5;


        // Every single-subsystem entropy is one

        for (const auto& subsystem :
            four.subsystems()) {

            const auto measures =
                bipartition_measures(
                    psi,
                    four,
                    {subsystem.name}
                );

            require_close(
                measures.entropy,
                1.0
            );
        }


        // Nevertheless, there is no genuine
        // four-partite entanglement

        const auto measures =
            multipartite_measures(
                psi, four
            );

        require(
            measures.bipartitions.size() == 7
        );

        require_close(
            measures.GME_entropy, 0.0
        );

        require_close(
            measures.GME_negativity, 0.0
        );

        require_close(
            measures.GME_log_negativity, 0.0
        );


        // Four-qubit GHZ state

        StateVector ghz = StateVector::Zero(16);

        ghz(0) = s;
        ghz(15) = s;

        const auto ghz_measures =
            multipartite_measures(
                ghz, four
            );

        require_close(
            ghz_measures.GME_entropy,
            1.0
        );

        require_close(
            ghz_measures.GME_log_negativity,
            1.0
        );

        std::cout
            << "Four-subsystem GME: PASSED\n";
    }

    // Test 12: Partial transpose validation

    {
        const Eigen::MatrixXcd rho =
            0.25 * Eigen::MatrixXcd::Identity(4, 4);

        bool rejected = false;

        try {

            partial_transpose(
                rho, layout, {"A", "A"}
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);


        rejected = false;

        try {

            partial_transpose(
                rho, layout, {"unknown"}
            );
        }
        catch (const std::out_of_range&) {

            rejected = true;
        }

        require(rejected);

        std::cout
            << "Partial transpose validation: PASSED\n";
    }

    

    std::cout
        << "\nAll entanglement tests PASSED\n";

    return 0;
}