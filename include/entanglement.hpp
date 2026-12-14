#pragma once

#include "quantum_state.hpp"


struct BipartitionMeasures {

    double entropy;

    double purity;

    double negativity;

    double log_negativity;
};


Eigen::VectorXd schmidt_coefficients(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const std::vector<std::string>& keep
);


Eigen::VectorXd density_eigenvalues(
    const Eigen::MatrixXcd& rho
);


double von_neumann_entropy(
    const Eigen::MatrixXcd& rho
);


double purity(
    const Eigen::MatrixXcd& rho
);


BipartitionMeasures bipartition_measures(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const std::vector<std::string>& keep
);

struct NegativityMeasures {

    double negativity;

    double log_negativity;
};


Eigen::MatrixXcd partial_transpose(
    const Eigen::MatrixXcd& rho,
    const SubsystemLayout& layout,
    const std::vector<std::string>& transpose
);


NegativityMeasures mixed_state_negativity(
    const Eigen::MatrixXcd& rho,
    const SubsystemLayout& layout,
    const std::vector<std::string>& transpose
);

struct BipartitionResult {

    std::vector<std::string> keep;

    BipartitionMeasures measures;
};


struct MultipartiteMeasures {

    std::vector<BipartitionResult> bipartitions;

    double GME_entropy;

    double GME_negativity;

    double GME_log_negativity;
};


MultipartiteMeasures multipartite_measures(
    const StateVector& psi,
    const SubsystemLayout& layout
);