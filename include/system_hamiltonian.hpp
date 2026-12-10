#pragma once

#include <optional>

#include "physical_system.hpp"
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"

Eigen::VectorXd build_diagonal_energies(
    const PhysicalSystem& system
);

SparseHamiltonian build_free_hamiltonian(
    const PhysicalSystem& system
);

enum class CouplingDirection {
    Hermitian,
    Directional
};

SparseHamiltonian build_channel_coupling(
    const PhysicalSystem& system,
    const std::string& from,
    const std::string& to,
    Complex strength,
    CouplingDirection direction
);

SparseHamiltonian build_channel_decay(
    const PhysicalSystem& system,
    const std::string& name,
    double rate
);

SparseHamiltonian build_directional_interaction(
    const PhysicalSystem& system,
    const std::string& from,
    const std::optional<std::string>& to,
    Complex strength,
    std::optional<double> decay_rate = std::nullopt
);

SparseHamiltonian build_static_hamiltonian(
    const PhysicalSystem& system
);

SparseHamiltonian build_hamiltonian_at_time(
    const PhysicalSystem& system,
    double time
);

TimeDependentSparseHamiltonian
build_time_dependent_hamiltonian(
    const PhysicalSystem& system
);

SparseHamiltonian build_energy_dependent_channel_coupling(
    const PhysicalSystem& system,
    const std::string& from,
    const std::string& to,
    const EnergyDependentCoupling& coupling,
    CouplingDirection direction
);