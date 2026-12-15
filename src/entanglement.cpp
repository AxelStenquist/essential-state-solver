#include "entanglement.hpp"

#include <Eigen/SVD>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>


namespace {

constexpr double tolerance = 1e-10;


void validate_normalized_state(
    const StateVector& psi)
{
    if (psi.size() == 0 || !psi.allFinite()) {

        throw std::invalid_argument(
            "Invalid quantum state"
        );
    }

    const double population =
        psi.squaredNorm();

    if (!std::isfinite(population) ||
        std::abs(population - 1.0) > tolerance) {

        throw std::invalid_argument(
            "Entanglement requires a normalized state"
        );
    }
}


double entropy_from_probabilities(
    const Eigen::VectorXd& probabilities)
{
    double entropy = 0.0;

    for (Eigen::Index i = 0;
         i < probabilities.size(); ++i) {

        const double p = probabilities(i);

        if (p > 0.0) {

            entropy -= p * std::log2(p);
        }
    }

    return entropy;
}

}

Eigen::VectorXd schmidt_coefficients(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const std::vector<std::string>& keep)
{
    validate_normalized_state(psi);


    // Construct the bipartite coefficient matrix

    const Eigen::MatrixXcd M =
        coefficient_matrix(
            psi, layout, keep
        );


    // Calculate singular values

    Eigen::JacobiSVD<Eigen::MatrixXcd> svd(M);

    if (svd.info() != Eigen::Success) {

        throw std::runtime_error(
            "Schmidt decomposition failed"
        );
    }


    Eigen::VectorXd coefficients =
        svd.singularValues();


    // Correct negligible normalization errors

    coefficients /= coefficients.norm();

    return coefficients;
}

Eigen::VectorXd density_eigenvalues(
    const Eigen::MatrixXcd& rho)
{
    if (rho.rows() == 0 ||
        rho.rows() != rho.cols() ||
        !rho.allFinite()) {

        throw std::invalid_argument(
            "Invalid density matrix"
        );
    }


    // Require Hermiticity

    if ((rho - rho.adjoint()).norm()
        > tolerance) {

        throw std::invalid_argument(
            "Density matrix is not Hermitian"
        );
    }


    // Require unit trace

    if (std::abs(rho.trace() - Complex(1.0, 0.0))
        > tolerance) {

        throw std::invalid_argument(
            "Density matrix must have unit trace"
        );
    }


    // Remove negligible numerical asymmetry

    const Eigen::MatrixXcd hermitian =
        0.5 * (rho + rho.adjoint());


    // Diagonalize the Hermitian matrix

    Eigen::SelfAdjointEigenSolver<
        Eigen::MatrixXcd
    > solver(
        hermitian,
        Eigen::EigenvaluesOnly
    );


    if (solver.info() != Eigen::Success) {

        throw std::runtime_error(
            "Density matrix diagonalization failed"
        );
    }


    Eigen::VectorXd eigenvalues =
        solver.eigenvalues();


    // Require positive semidefiniteness

    if (!eigenvalues.allFinite() ||
        eigenvalues.minCoeff() < -tolerance) {

        throw std::invalid_argument(
            "Density matrix is not positive semidefinite"
        );
    }


    // Remove tiny negative numerical eigenvalues

    eigenvalues =
        eigenvalues.cwiseMax(0.0);


    // Correct negligible normalization errors

    eigenvalues /= eigenvalues.sum();

    return eigenvalues;
}


double von_neumann_entropy(
    const Eigen::MatrixXcd& rho)
{
    return entropy_from_probabilities(
        density_eigenvalues(rho)
    );
}


double purity(
    const Eigen::MatrixXcd& rho)
{
    return density_eigenvalues(rho).squaredNorm();
}

BipartitionMeasures bipartition_measures(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const std::vector<std::string>& keep)
{
    const Eigen::VectorXd coefficients =
        schmidt_coefficients(
            psi, layout, keep
        );


    const Eigen::VectorXd probabilities =
        coefficients.array().square().matrix();


    BipartitionMeasures result;


    // Von Neumann entropy

    result.entropy =
        entropy_from_probabilities(
            probabilities
        );


    // Purity of the reduced density matrix

    result.purity =
        probabilities.squaredNorm();


    // Pure-state negativity

    const double sum =
        std::max(
            1.0, coefficients.sum()
        );

    result.negativity =
        0.5 * (sum * sum - 1.0);


    // Pure-state logarithmic negativity

    result.log_negativity =
        2.0 * std::log2(sum);


    return result;
}

Eigen::MatrixXcd partial_transpose(
    const Eigen::MatrixXcd& rho,
    const SubsystemLayout& layout,
    const std::vector<std::string>& transpose)
{
    // Validate the matrix dimensions

    if (layout.size() >
        static_cast<std::size_t>(
            std::numeric_limits<Eigen::Index>::max()
        ) ||

        rho.rows() !=
        static_cast<Eigen::Index>(layout.size()) ||

        rho.cols() != rho.rows() ||
        !rho.allFinite()) {

        throw std::invalid_argument(
            "Partial transpose dimension mismatch "
            "or invalid matrix"
        );
    }


    const std::size_t N =
        layout.num_subsystems();

    const std::size_t D =
        layout.size();


    // Identify the transposed subsystems

    std::vector<bool> selected(N, false);

    for (const auto& name : transpose) {

        const std::size_t axis =
            layout.axis(name);

        if (selected[axis]) {

            throw std::invalid_argument(
                "Duplicate transposed subsystem"
            );
        }

        selected[axis] = true;
    }


    // Calculate tensor strides

    std::vector<std::size_t> strides(N, 1);

    for (std::size_t n = N; n > 1; --n) {

        const std::size_t axis = n - 1;

        strides[axis - 1] =
            strides[axis]
            * layout.subsystems()[axis].dimension;
    }


    // Precalculate the contribution from
    // the selected subsystem indices

    std::vector<std::size_t> contributions(D, 0);

    for (std::size_t k = 0; k < D; ++k) {

        for (std::size_t axis = 0;
             axis < N; ++axis) {

            if (selected[axis]) {

                const std::size_t coordinate =
                    (k / strides[axis])
                    % layout.subsystems()[axis].dimension;

                contributions[k] +=
                    coordinate * strides[axis];
            }
        }
    }


    // Exchange the selected row and column indices

    Eigen::MatrixXcd result(
        rho.rows(), rho.cols()
    );

    for (std::size_t j = 0; j < D; ++j) {

        for (std::size_t i = 0; i < D; ++i) {

            const std::size_t row =
                i - contributions[i]
                + contributions[j];

            const std::size_t col =
                j - contributions[j]
                + contributions[i];

            result(i, j) = rho(row, col);
        }
    }

    return result;
}

NegativityMeasures mixed_state_negativity(
    const Eigen::MatrixXcd& rho,
    const SubsystemLayout& layout,
    const std::vector<std::string>& transpose)
{
    // Validate that rho is a physical,
    // normalized density matrix

    density_eigenvalues(rho);


    // Perform the partial transpose

    const Eigen::MatrixXcd rho_PT =
        partial_transpose(
            rho, layout, transpose
        );


    // Remove negligible numerical asymmetry

    const Eigen::MatrixXcd hermitian =
        0.5 * (rho_PT + rho_PT.adjoint());


    // Diagonalize without calculating eigenvectors

    Eigen::SelfAdjointEigenSolver<
        Eigen::MatrixXcd
    > solver(
        hermitian,
        Eigen::EigenvaluesOnly
    );

    if (solver.info() != Eigen::Success ||
        !solver.eigenvalues().allFinite()) {

        throw std::runtime_error(
            "Partial transpose diagonalization failed"
        );
    }


    double negativity = 0.0;

    for (Eigen::Index k = 0;
         k < solver.eigenvalues().size(); ++k) {

        const double lambda =
            solver.eigenvalues()(k);

        if (lambda < 0.0) {

            negativity -= lambda;
        }
    }


    return {
        negativity,
        std::log1p(2.0 * negativity)
            / std::log(2.0)
    };
}

MultipartiteMeasures multipartite_measures(
    const StateVector& psi,
    const SubsystemLayout& layout)
{
    validate_normalized_state(psi);

    const auto& subsystems =
        layout.subsystems();

    const std::size_t N =
        subsystems.size();

    if (N < 2) {

        throw std::invalid_argument(
            "At least two subsystems are required"
        );
    }


    MultipartiteMeasures result;

    result.GME_entropy =
        std::numeric_limits<double>::infinity();

    result.GME_negativity =
        std::numeric_limits<double>::infinity();

    result.GME_log_negativity =
        std::numeric_limits<double>::infinity();


    // Keep the first subsystem in every partition.
    // This avoids counting complementary cuts twice.

    std::vector<std::string> keep = {
        subsystems[0].name
    };


    // Recursively generate all unique bipartitions

    const auto enumerate =
        [&](const auto& self, std::size_t axis)
        -> void
    {
        if (axis == N) {

            // Exclude the complete system

            if (keep.size() == N) {
                return;
            }


            const auto measures =
                bipartition_measures(
                    psi, layout, keep
                );


            result.bipartitions.push_back({
                keep,
                measures
            });


            result.GME_entropy =
                std::min(
                    result.GME_entropy,
                    measures.entropy
                );

            result.GME_negativity =
                std::min(
                    result.GME_negativity,
                    measures.negativity
                );

            result.GME_log_negativity =
                std::min(
                    result.GME_log_negativity,
                    measures.log_negativity
                );

            return;
        }


        // Exclude the current subsystem

        self(self, axis + 1);


        // Include the current subsystem

        keep.push_back(
            subsystems[axis].name
        );

        self(self, axis + 1);

        keep.pop_back();
    };


    enumerate(enumerate, 1);

    return result;
}


