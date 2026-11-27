
#pragma once

#include "continuum_grid.hpp"
#include "continuum_layout.hpp"
#include "hamiltonian.hpp"

void propagate_field_free(
    StateVector& psi,
    const ContinuumLayout& layout,
    const ContinuumGrid& electron_grid,
    const ContinuumGrid& photon_grid,
    double kappa,
    double Vsp,
    double duration
);
