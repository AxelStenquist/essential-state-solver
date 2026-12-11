#include "quantum_state.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>


ConditionalState normalize_state(
    const StateVector& psi)
{
    if (psi.size() == 0 || !psi.allFinite()) {

        throw std::invalid_argument(
            "Invalid quantum state"
        );
    }

    const double norm = psi.stableNorm();

    const double population = norm * norm;

    if (!std::isfinite(population) ||
        population <= 0.0) {

        throw std::invalid_argument(
            "Cannot normalize quantum state "
            "with invalid population"
        );
    }

    return {
        psi / norm,
        population
    };
}

Eigen::MatrixXcd coefficient_matrix(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const std::vector<std::string>& keep)
{
    // Validate the wavefunction

    if (layout.size() >
        static_cast<std::size_t>(
            std::numeric_limits<Eigen::Index>::max()
        ) ||

        psi.size() !=
        static_cast<Eigen::Index>(layout.size())) {

        throw std::invalid_argument(
            "Quantum state dimension mismatch"
        );
    }

    if (!psi.allFinite()) {

        throw std::invalid_argument(
            "Non-finite quantum state"
        );
    }


    const auto& subsystems =
        layout.subsystems();

    const std::size_t N =
        layout.num_subsystems();


    // Identify the retained subsystems

    std::vector<std::size_t> kept_axes;

    std::vector<bool> is_kept(N, false);

    std::size_t rows = 1;

    for (const auto& name : keep) {

        const std::size_t axis =
            layout.axis(name);

        if (is_kept[axis]) {

            throw std::invalid_argument(
                "Duplicate retained subsystem"
            );
        }

        kept_axes.push_back(axis);

        is_kept[axis] = true;

        rows *= subsystems[axis].dimension;
    }


    // Identify the traced-out subsystems

    std::vector<std::size_t> traced_axes;

    std::size_t cols = 1;

    for (std::size_t axis = 0;
         axis < N; ++axis) {

        if (!is_kept[axis]) {

            traced_axes.push_back(axis);

            cols *= subsystems[axis].dimension;
        }
    }


    // Allocate the coefficient matrix

    Eigen::MatrixXcd M(rows, cols);

    std::vector<std::size_t> indices(N);


    // Rearrange the tensor amplitudes

    for (std::size_t k = 0;
         k < layout.size(); ++k) {

        std::size_t remainder = k;


        // Decode the original tensor indices

        for (std::size_t n = N;
             n > 0; --n) {

            const std::size_t axis = n - 1;

            const std::size_t dim =
                subsystems[axis].dimension;

            indices[axis] = remainder % dim;

            remainder /= dim;
        }


        // Combine retained indices into a row

        std::size_t row = 0;

        for (const auto axis : kept_axes) {

            row =
                row * subsystems[axis].dimension
                + indices[axis];
        }


        // Combine traced indices into a column

        std::size_t col = 0;

        for (const auto axis : traced_axes) {

            col =
                col * subsystems[axis].dimension
                + indices[axis];
        }


        M(row, col) = psi(k);
    }

    return M;
}

Eigen::MatrixXcd reduced_density_matrix(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const std::vector<std::string>& keep)
{
    const Eigen::MatrixXcd M =
        coefficient_matrix(
            psi, layout, keep
        );

    if (M.rows() >
        std::numeric_limits<Eigen::Index>::max()
        / M.rows()) {

        throw std::overflow_error(
            "Reduced density matrix too large"
        );
    }

    Eigen::MatrixXcd rho =
        M * M.adjoint();

    if (!rho.allFinite()) {

        throw std::runtime_error(
            "Non-finite reduced density matrix"
        );
    }

    return rho;
}