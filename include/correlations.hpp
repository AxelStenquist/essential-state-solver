#pragma once

#include "quantum_state.hpp"


using OutcomeGroups =
    std::vector<std::vector<std::size_t>>;


struct MeasurementDistribution {

    SubsystemLayout layout;

    Eigen::VectorXd probabilities;
};


struct BipartitionInformation {

    std::vector<std::string> keep;

    double mutual_information;
};


struct ClassicalCorrelations {

    std::vector<BipartitionInformation> bipartitions;

    double C_min;
};


MeasurementDistribution measurement_probabilities(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const OutcomeGroups& groups = {}
);


MeasurementDistribution mixed_measurement_probabilities(
    const Eigen::MatrixXcd& rho,
    const SubsystemLayout& layout,
    const OutcomeGroups& groups = {}
);


Eigen::VectorXd probability_marginal(
    const MeasurementDistribution& distribution,
    const std::vector<std::string>& keep
);


double shannon_entropy(
    const Eigen::VectorXd& probabilities
);


double classical_mutual_information(
    const MeasurementDistribution& distribution,
    const std::vector<std::string>& first,
    const std::vector<std::string>& second
);


ClassicalCorrelations classical_correlations(
    const MeasurementDistribution& distribution
);

