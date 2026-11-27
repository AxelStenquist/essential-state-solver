
#pragma once

#include "continuum_grid.hpp"

#include <cstddef>

ContinuumGrid make_symmetric_grid(
    double inner_boundary,
    double middle_boundary,
    double outer_boundary,
    std::size_t inner_intervals,
    std::size_t middle_intervals,
    std::size_t outer_intervals
);

ContinuumGrid make_symmetric_log_grid(
    double inner_boundary,
    double middle_boundary,
    double outer_boundary,
    std::size_t inner_intervals,
    std::size_t log_intervals,
    std::size_t outer_intervals
);