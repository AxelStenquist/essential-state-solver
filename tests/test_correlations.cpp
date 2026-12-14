#include "correlations.hpp"
#include "entanglement.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>


void require(bool condition)
{
    if (!condition) {

        throw std::runtime_error(
            "Correlation test failed"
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


        const auto distribution =
            measurement_probabilities(
                psi, layout
            );


        require_close(
            shannon_entropy(
                distribution.probabilities
            ),
            2.0
        );

        require_close(
            classical_mutual_information(
                distribution, {"A"}, {"B"}
            ),
            0.0
        );

        std::cout
            << "Product-state classical correlations: PASSED\n";
    }


    // Test 2: Bell state and classical mixture

    {
        StateVector psi = StateVector::Zero(4);

        psi(0) = s;
        psi(3) = I * s;

        const auto bell =
            measurement_probabilities(
                psi, layout
            );


        Eigen::MatrixXcd rho =
            Eigen::MatrixXcd::Zero(4, 4);

        rho(0, 0) = 0.5;
        rho(3, 3) = 0.5;


        const auto mixture =
            mixed_measurement_probabilities(
                rho, layout
            );


        require_close(
            (
                bell.probabilities
                - mixture.probabilities
            ).norm(),
            0.0
        );


        require_close(
            classical_mutual_information(
                bell, {"A"}, {"B"}
            ),
            1.0
        );

        require_close(
            classical_mutual_information(
                mixture, {"A"}, {"B"}
            ),
            1.0
        );


        // But their entanglement is different

        require_close(
            bipartition_measures(
                psi, layout, {"A"}
            ).log_negativity,
            1.0
        );

        require_close(
            mixed_state_negativity(
                rho, layout, {"A"}
            ).log_negativity,
            0.0
        );

        std::cout
            << "Bell and classical mixture correlations: "
            << "PASSED\n";
    }


    // Test 3: Coarse-grained photon measurement

    {
        const SubsystemLayout model({
            {"ion", 2},
            {"photon", 3}
        });

        StateVector psi = StateVector::Zero(6);

        psi(model.index({0, 1})) = s;

        psi(model.index({1, 2})) = I * s;


        // Fully resolved photon measurement

        const auto resolved =
            measurement_probabilities(
                psi, model
            );

        require_close(
            classical_mutual_information(
                resolved, {"ion"}, {"photon"}
            ),
            1.0
        );


        // Only measure photon number

        const OutcomeGroups groups = {
            {},
            {0, 1, 1}
        };


        const auto coarse =
            measurement_probabilities(
                psi, model, groups
            );

        require(
            coarse.layout.dimension("photon") == 2
        );


        const auto P_photon =
            probability_marginal(
                coarse, {"photon"}
            );

        require_close(P_photon(0), 0.0);

        require_close(P_photon(1), 1.0);


        require_close(
            classical_mutual_information(
                coarse, {"ion"}, {"photon"}
            ),
            0.0
        );

        std::cout
            << "Coarse-grained photon measurement: PASSED\n";
    }

    // Test 4: Multipartite classical correlations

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

        const auto ghz_distribution =
            measurement_probabilities(
                ghz, tripartite
            );

        const auto ghz_correlations =
            classical_correlations(
                ghz_distribution
            );

        require(
            ghz_correlations.bipartitions.size() == 3
        );

        require_close(
            ghz_correlations.C_min,
            1.0
        );


        // W state

        StateVector w = StateVector::Zero(8);

        w(1) = 1.0 / std::sqrt(3.0);
        w(2) = 1.0 / std::sqrt(3.0);
        w(4) = 1.0 / std::sqrt(3.0);

        const auto w_distribution =
            measurement_probabilities(
                w, tripartite
            );

        const auto w_correlations =
            classical_correlations(
                w_distribution
            );

        const double h =
            -(1.0 / 3.0) * std::log2(1.0 / 3.0)
            -(2.0 / 3.0) * std::log2(2.0 / 3.0);


        require_close(
            w_correlations.C_min,
            h
        );


        // Pairwise classical mutual information

        require_close(
            classical_mutual_information(
                w_distribution, {"A"}, {"B"}
            ),
            2.0 * h - std::log2(3.0)
        );


        // Compare with genuine multipartite entanglement

        require_close(
            w_correlations.C_min,
            multipartite_measures(
                w, tripartite
            ).GME_entropy
        );

        std::cout
            << "GHZ and W classical correlations: PASSED\n";

        std::cout
            << "Pairwise marginal correlations: PASSED\n";
    }

    // Test 5: Four-subsystem correlations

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


        const auto distribution =
            measurement_probabilities(
                psi, four
            );

        const auto correlations =
            classical_correlations(
                distribution
            );

        require(
            correlations.bipartitions.size() == 7
        );

        require_close(
            correlations.C_min,
            0.0
        );

        require_close(
            classical_mutual_information(
                distribution, {"A"}, {"B"}
            ),
            1.0
        );

        require_close(
            classical_mutual_information(
                distribution, {"A", "B"}, {"C", "D"}
            ),
            0.0
        );

        std::cout
            << "Four-subsystem correlations: PASSED\n";
    }

    // Test 6: Input validation

    {
        StateVector psi = StateVector::Zero(4);

        psi(0) = 1.0;

        bool rejected = false;


        // Invalid grouping dimensions

        try {

            measurement_probabilities(
                psi, layout, {{}, {0}}
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);


        // Overlapping subsystem groups

        const auto distribution =
            measurement_probabilities(
                psi, layout
            );

        rejected = false;

        try {

            classical_mutual_information(
                distribution,
                {"A"}, {"A"}
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);


        // Unnormalized wavefunction

        psi(0) = 0.5;

        rejected = false;

        try {

            measurement_probabilities(
                psi, layout
            );
        }
        catch (const std::invalid_argument&) {

            rejected = true;
        }

        require(rejected);

        std::cout
            << "Classical correlation validation: PASSED\n";
    }

    std::cout
        << "\nAll correlation tests PASSED\n";

    return 0;
}