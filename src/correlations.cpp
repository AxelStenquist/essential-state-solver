#include "correlations.hpp"
#include "entanglement.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>


namespace {

constexpr double tolerance = 1e-10;


double validate_probabilities(
    const Eigen::VectorXd& probabilities)
{
    if (probabilities.size() == 0 ||
        !probabilities.allFinite() ||
        probabilities.minCoeff() < 0.0) {

        throw std::invalid_argument(
            "Invalid probability distribution"
        );
    }

    const double total = probabilities.sum();

    if (!std::isfinite(total) ||
        std::abs(total - 1.0) > tolerance) {

        throw std::invalid_argument(
            "Probabilities must sum to one"
        );
    }

    return total;
}


void validate_distribution(
    const MeasurementDistribution& distribution)
{
    if (static_cast<std::size_t>(
            distribution.probabilities.size()
        ) != distribution.layout.size()) {

        throw std::invalid_argument(
            "Probability distribution dimension mismatch"
        );
    }

    validate_probabilities(
        distribution.probabilities
    );
}


std::vector<std::size_t> tensor_strides(
    const SubsystemLayout& layout)
{
    const std::size_t N =
        layout.num_subsystems();

    std::vector<std::size_t> strides(N, 1);

    for (std::size_t n = N; n > 1; --n) {

        const std::size_t axis = n - 1;

        strides[axis - 1] =
            strides[axis]
            * layout.subsystems()[axis].dimension;
    }

    return strides;
}

}

namespace {

MeasurementDistribution coarse_grain(
    Eigen::VectorXd probabilities,
    const SubsystemLayout& layout,
    const OutcomeGroups& groups)
{
    if (static_cast<std::size_t>(
            probabilities.size()
        ) != layout.size()) {

        throw std::invalid_argument(
            "Probability dimension mismatch"
        );
    }


    // Correct negligible normalization errors

    probabilities /=
        validate_probabilities(probabilities);


    // No coarse-graining requested

    if (groups.empty()) {

        return {
            layout,
            std::move(probabilities)
        };
    }


    const std::size_t N =
        layout.num_subsystems();

    if (groups.size() != N) {

        throw std::invalid_argument(
            "Incorrect number of outcome groups"
        );
    }


    // Construct the measurement subsystem dimensions

    auto measured_subsystems =
        layout.subsystems();


    for (std::size_t axis = 0;
         axis < N; ++axis) {

        const auto& group = groups[axis];

        if (group.empty()) {
            continue;
        }

        const std::size_t dim =
            layout.subsystems()[axis].dimension;

        if (group.size() != dim) {

            throw std::invalid_argument(
                "Incorrect outcome grouping size"
            );
        }


        // Require contiguous outcome labels

        std::vector<bool> used(dim, false);

        std::size_t outcomes = 0;

        for (const auto label : group) {

            if (label >= dim) {

                throw std::invalid_argument(
                    "Measurement outcome out of range"
                );
            }

            used[label] = true;

            outcomes = std::max(
                outcomes, label + 1
            );
        }

        for (std::size_t i = 0;
             i < outcomes; ++i) {

            if (!used[i]) {

                throw std::invalid_argument(
                    "Measurement outcomes must be contiguous"
                );
            }
        }

        measured_subsystems[axis].dimension =
            outcomes;
    }


    const SubsystemLayout measured_layout(
        measured_subsystems
    );

    Eigen::VectorXd result =
        Eigen::VectorXd::Zero(
            measured_layout.size()
        );


    const auto strides =
        tensor_strides(layout);


    // Map each probability onto its measured outcome

    for (std::size_t k = 0;
         k < layout.size(); ++k) {

        std::size_t destination = 0;

        for (std::size_t axis = 0;
             axis < N; ++axis) {

            const std::size_t coordinate =
                (k / strides[axis])
                % layout.subsystems()[axis].dimension;


            const std::size_t outcome =
                groups[axis].empty()
                ? coordinate
                : groups[axis][coordinate];


            destination =
                destination
                * measured_subsystems[axis].dimension
                + outcome;
        }


        // Sum probabilities, not amplitudes

        result(destination) += probabilities(k);
    }

    return {
        measured_layout,
        std::move(result)
    };
}

}

MeasurementDistribution measurement_probabilities(
    const StateVector& psi,
    const SubsystemLayout& layout,
    const OutcomeGroups& groups)
{
    if (static_cast<std::size_t>(psi.size())
        != layout.size() ||
        !psi.allFinite()) {

        throw std::invalid_argument(
            "Invalid measurement wavefunction"
        );
    }

    Eigen::VectorXd probabilities =
        psi.cwiseAbs2();

    return coarse_grain(
        std::move(probabilities),
        layout,
        groups
    );
}


MeasurementDistribution mixed_measurement_probabilities(
    const Eigen::MatrixXcd& rho,
    const SubsystemLayout& layout,
    const OutcomeGroups& groups)
{
    if (static_cast<std::size_t>(rho.rows())
        != layout.size() ||
        rho.rows() != rho.cols()) {

        throw std::invalid_argument(
            "Measurement density dimension mismatch"
        );
    }


    // Validate the density matrix

    density_eigenvalues(rho);


    // Born probabilities are the diagonal elements

    Eigen::VectorXd probabilities =
        rho.diagonal().real();


    // Correct negligible negative numerical values

    probabilities =
        probabilities.cwiseMax(0.0);

    probabilities /= probabilities.sum();

    return coarse_grain(
        std::move(probabilities),
        layout,
        groups
    );
}

double shannon_entropy(
    const Eigen::VectorXd& probabilities)
{
    const double total =
        validate_probabilities(probabilities);

    double entropy = 0.0;

    for (Eigen::Index k = 0;
         k < probabilities.size(); ++k) {

        const double p =
            probabilities(k) / total;

        if (p > 0.0) {

            entropy -= p * std::log2(p);
        }
    }

    return entropy;
}

Eigen::VectorXd probability_marginal(
    const MeasurementDistribution& distribution,
    const std::vector<std::string>& keep)
{
    validate_distribution(distribution);

    const auto& layout =
        distribution.layout;

    const auto& probabilities =
        distribution.probabilities;


    std::vector<std::size_t> axes;

    std::vector<bool> selected(
        layout.num_subsystems(), false
    );

    std::size_t dimension = 1;


    // Identify the retained subsystems

    for (const auto& name : keep) {

        const std::size_t axis =
            layout.axis(name);

        if (selected[axis]) {

            throw std::invalid_argument(
                "Duplicate retained subsystem"
            );
        }

        selected[axis] = true;

        axes.push_back(axis);

        dimension *=
            layout.subsystems()[axis].dimension;
    }


    Eigen::VectorXd marginal =
        Eigen::VectorXd::Zero(dimension);


    const auto strides =
        tensor_strides(layout);


    // Sum over all omitted subsystems

    for (std::size_t k = 0;
         k < layout.size(); ++k) {

        std::size_t destination = 0;

        for (const auto axis : axes) {

            const std::size_t dim =
                layout.subsystems()[axis].dimension;

            const std::size_t coordinate =
                (k / strides[axis]) % dim;

            destination =
                destination * dim + coordinate;
        }

        marginal(destination) +=
            probabilities(k);
    }

    return marginal;
}

double classical_mutual_information(
    const MeasurementDistribution& distribution,
    const std::vector<std::string>& first,
    const std::vector<std::string>& second)
{
    if (first.empty() || second.empty()) {

        throw std::invalid_argument(
            "Mutual information requires two nonempty groups"
        );
    }


    // Construct the combined subsystem ordering

    std::vector<std::string> joint_axes = first;

    joint_axes.insert(
        joint_axes.end(),
        second.begin(),
        second.end()
    );


    // Duplicate or overlapping subsystem names
    // are rejected by probability_marginal()

    Eigen::VectorXd joint =
        probability_marginal(
            distribution, joint_axes
        );

    joint /= validate_probabilities(joint);


    std::size_t rows = 1;
    std::size_t cols = 1;

    for (const auto& name : first) {

        rows *=
            distribution.layout.dimension(name);
    }

    for (const auto& name : second) {

        cols *=
            distribution.layout.dimension(name);
    }


    // Construct the two marginal distributions

    Eigen::VectorXd P_A =
        Eigen::VectorXd::Zero(rows);

    Eigen::VectorXd P_B =
        Eigen::VectorXd::Zero(cols);


    for (std::size_t i = 0; i < rows; ++i) {

        for (std::size_t j = 0; j < cols; ++j) {

            const double p =
                joint(i * cols + j);

            P_A(i) += p;
            P_B(j) += p;
        }
    }


    // Evaluate the mutual information

    double information = 0.0;

    for (std::size_t i = 0; i < rows; ++i) {

        for (std::size_t j = 0; j < cols; ++j) {

            const double p =
                joint(i * cols + j);

            if (p > 0.0) {

                information += p * (
                    std::log2(p)
                    - std::log2(P_A(i))
                    - std::log2(P_B(j))
                );
            }
        }
    }


    // Correct negligible negative roundoff

    return std::max(0.0, information);
}

ClassicalCorrelations classical_correlations(
    const MeasurementDistribution& distribution)
{
    validate_distribution(distribution);

    const auto& subsystems =
        distribution.layout.subsystems();

    const std::size_t N =
        subsystems.size();

    if (N < 2) {

        throw std::invalid_argument(
            "At least two subsystems are required"
        );
    }


    ClassicalCorrelations result;

    result.C_min =
        std::numeric_limits<double>::infinity();


    // Fix the first subsystem to avoid
    // counting complementary cuts twice

    std::vector<std::string> first = {
        subsystems[0].name
    };

    std::vector<std::string> second;


    const auto enumerate =
        [&](const auto& self, std::size_t axis)
        -> void
    {
        if (axis == N) {

            if (second.empty()) {
                return;
            }


            const double information =
                classical_mutual_information(
                    distribution,
                    first,
                    second
                );


            result.bipartitions.push_back({
                first,
                information
            });


            result.C_min =
                std::min(
                    result.C_min,
                    information
                );

            return;
        }


        // Assign subsystem to the second group

        second.push_back(
            subsystems[axis].name
        );

        self(self, axis + 1);

        second.pop_back();


        // Assign subsystem to the first group

        first.push_back(
            subsystems[axis].name
        );

        self(self, axis + 1);

        first.pop_back();
    };


    enumerate(enumerate, 1);

    return result;
}