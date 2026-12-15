#pragma once

#include "hamiltonian.hpp"
#include "subsystem_layout.hpp"

#include <string>
#include <vector>


struct ConditionalState {

    StateVector amplitudes;

    double retained_population;
};


ConditionalState normalize_state(
    const StateVector& psi
);


Eigen::MatrixXcd coefficient_matrix(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const std::vector<std::string>& keep
);


Eigen::MatrixXcd reduced_density_matrix(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const std::vector<std::string>& keep
);