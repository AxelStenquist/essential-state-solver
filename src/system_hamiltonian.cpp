#include "system_hamiltonian.hpp"

#include <limits>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <utility>

Eigen::VectorXd build_diagonal_energies(
    const PhysicalSystem& system)
{
    const StateLayout layout =
        system.build_layout();

    if (layout.size() == 0) {
        throw std::invalid_argument(
            "Cannot construct Hamiltonian for an empty system"
        );
    }

    if (layout.size() >
        static_cast<std::size_t>(
            std::numeric_limits<Eigen::Index>::max()
        )) {

        throw std::overflow_error(
            "State layout exceeds Eigen index range"
        );
    }

    Eigen::VectorXd energies(
        static_cast<Eigen::Index>(layout.size())
    );

    for (const auto& channel : layout.channels()) {

        const std::size_t rank =
            channel.shape.size();

        std::vector<std::size_t> indices(rank, 0);

        for (std::size_t k = 0;
             k < channel.size; ++k) {

            // Recover multidimensional indices
            std::size_t remainder = k;

            for (std::size_t d = rank; d > 0; --d) {

                indices[d - 1] =
                    remainder % channel.shape[d - 1];

                remainder /= channel.shape[d - 1];
            }

            // Determine the physical energy
            energies(
                static_cast<Eigen::Index>(
                    channel.offset + k
                )
            ) = system.channel_energy(
                channel.name, indices
            );
        }
    }

    return energies;
}


SparseHamiltonian build_free_hamiltonian(
    const PhysicalSystem& system)
{
    const StateLayout layout =
        system.build_layout();

    if (layout.size() >
        static_cast<std::size_t>(
            std::numeric_limits<
                SparseHamiltonian::StorageIndex
            >::max()
        )) {

        throw std::overflow_error(
            "State layout exceeds sparse index range"
        );
    }

    const auto energies =
        build_diagonal_energies(system);

    const Eigen::Index dimension =
        energies.size();

    SparseHamiltonian H0(
        dimension, dimension
    );

    std::vector<Eigen::Triplet<Complex>> entries;

    entries.reserve(
        static_cast<std::size_t>(dimension)
    );

    for (Eigen::Index k = 0;
         k < dimension; ++k) {

        if (energies(k) != 0.0) {

            entries.emplace_back(
                k, k, Complex(energies(k), 0.0)
            );
        }
    }

    H0.setFromTriplets(
        entries.begin(), entries.end()
    );

    H0.makeCompressed();

    return H0;
}

static SparseHamiltonian build_channel_coupling_impl(
    const PhysicalSystem& system,
    const std::string& from,
    const std::string& to,
    Complex strength,
    CouplingDirection direction,
    const EnergyDependentCoupling* coupling)
{
    if (from == to) {
        throw std::invalid_argument(
            "Coupling requires distinct channels"
        );
    }

    if (!std::isfinite(strength.real()) ||
        !std::isfinite(strength.imag())) {

        throw std::invalid_argument(
            "Coupling strength must be finite"
        );
    }

    const auto layout = system.build_layout();

    const auto& source = system.channel(from);
    const auto& target = system.channel(to);

    const auto& source_layout = layout.channel(from);
    const auto& target_layout = layout.channel(to);

    const bool hermitian =
        direction == CouplingDirection::Hermitian;

    using StorageIndex =
        SparseHamiltonian::StorageIndex;

    const auto max_index =
        static_cast<std::size_t>(
            std::numeric_limits<StorageIndex>::max()
        );

    if (layout.size() > max_index) {
        throw std::overflow_error(
            "State layout exceeds sparse index range"
        );
    }

    // 1. Construct the union of continuum axes

    std::vector<std::string> axes = source.continua;

    for (const auto& axis : target.continua) {

        if (std::find(
            axes.begin(), axes.end(), axis
        ) == axes.end()) {

            axes.push_back(axis);
        }
    }


    // 2. Determine dimensions and quadrature rules

    std::vector<std::size_t> shape;
    std::vector<bool> weighted_axes;

    const std::size_t max_connections =
        max_index / (hermitian ? 2 : 1);

    std::size_t num_connections = 1;

    for (const auto& axis : axes) {

        const auto n = system.continuum(axis).size();

        shape.push_back(n);

        if (num_connections > max_connections / n) {
            throw std::overflow_error(
                "Too many coupling matrix elements"
            );
        }

        num_connections *= n;

        const bool in_source =
            std::find(
                source.continua.begin(),
                source.continua.end(),
                axis
            ) != source.continua.end();

        const bool in_target =
            std::find(
                target.continua.begin(),
                target.continua.end(),
                axis
            ) != target.continua.end();

        weighted_axes.push_back(
            in_source != in_target
        );
    }


    // 3. Map channel axes onto the combined axes

    auto axis_positions =
        [&](const std::vector<std::string>& names)
    {
        std::vector<std::size_t> positions;

        for (const auto& name : names) {

            const auto it = std::find(
                axes.begin(), axes.end(), name
            );

            positions.push_back(
                static_cast<std::size_t>(
                    it - axes.begin()
                )
            );
        }

        return positions;
    };

    const auto source_positions =
        axis_positions(source.continua);

    const auto target_positions =
        axis_positions(target.continua);


    // 4. Prepare sparse matrix entries

    std::vector<
        Eigen::Triplet<Complex, StorageIndex>
    > entries;

    entries.reserve(
        num_connections * (hermitian ? 2 : 1)
    );

    std::vector<std::size_t> indices(
        axes.size(), 0
    );

    std::vector<double> source_energies(
        source_positions.size()
    );

    std::vector<double> target_energies(
        target_positions.size()
    );

    // 5. Iterate over all allowed connections

    for (std::size_t k = 0;
         k < num_connections; ++k) {

        // Recover multidimensional indices

        std::size_t remainder = k;

        for (std::size_t d = axes.size();
             d > 0; --d) {

            indices[d - 1] =
                remainder % shape[d - 1];

            remainder /= shape[d - 1];
        }


        // Calculate source index

        std::size_t source_index = 0;

        for (const auto p : source_positions) {

            source_index =
                source_index * shape[p]
                + indices[p];
        }

        source_index += source_layout.offset;


        // Calculate target index

        std::size_t target_index = 0;

        for (const auto p : target_positions) {

            target_index =
                target_index * shape[p]
                + indices[p];
        }

        target_index += target_layout.offset;


        // Include continuum quadrature factors

        double factor = 1.0;

        for (std::size_t d = 0;
             d < axes.size(); ++d) {

            if (weighted_axes[d]) {

                const double w =
                    system.continuum(axes[d])
                          .weight(indices[d]);

                if (!std::isfinite(w) || w <= 0.0) {
                    throw std::invalid_argument(
                        "Invalid quadrature weight"
                    );
                }

                factor *= std::sqrt(w);
            }
        }

        // Determine the physical coupling strength

        Complex matrix_element = strength;


        // Evaluate an energy-dependent coupling if supplied

        if (coupling != nullptr) {

            // Source continuum energies

            for (std::size_t d = 0;
                d < source_positions.size(); ++d) {

                const auto p = source_positions[d];

                source_energies[d] =
                    system.continuum(axes[p]).energy(
                        indices[p]
                    );
            }


            // Target continuum energies

            for (std::size_t d = 0;
                d < target_positions.size(); ++d) {

                const auto p = target_positions[d];

                target_energies[d] =
                    system.continuum(axes[p]).energy(
                        indices[p]
                    );
            }


            // Evaluate the user-defined matrix element

            matrix_element = (*coupling)(
                source_energies,
                target_energies
            );

            if (!std::isfinite(matrix_element.real()) ||
                !std::isfinite(matrix_element.imag())) {

                throw std::invalid_argument(
                    "Energy-dependent coupling must be finite"
                );
            }
        }


        // Apply the continuum quadrature factors

        const Complex value = matrix_element * factor;

        if (!std::isfinite(value.real()) ||
            !std::isfinite(value.imag())) {

            throw std::overflow_error(
                "Invalid discretized coupling"
            );
        }

        if (value == Complex(0.0, 0.0)) {
            continue;
        }


        // Forward coupling

        entries.emplace_back(
            static_cast<StorageIndex>(target_index),
            static_cast<StorageIndex>(source_index),
            value
        );


        // Reverse coupling, if Hermitian

        if (hermitian) {

            entries.emplace_back(
                static_cast<StorageIndex>(source_index),
                static_cast<StorageIndex>(target_index),
                std::conj(value)
            );
        }
    }

    // 6. Construct the sparse matrix

    const auto dimension =
        static_cast<Eigen::Index>(layout.size());

    SparseHamiltonian V(dimension, dimension);

    V.setFromTriplets(
        entries.begin(), entries.end()
    );

    V.makeCompressed();

    return V;
}

SparseHamiltonian build_channel_coupling(
    const PhysicalSystem& system,
    const std::string& from,
    const std::string& to,
    Complex strength,
    CouplingDirection direction)
{
    return build_channel_coupling_impl(
        system,
        from,
        to,
        strength,
        direction,
        nullptr
    );
}


SparseHamiltonian build_energy_dependent_channel_coupling(
    const PhysicalSystem& system,
    const std::string& from,
    const std::string& to,
    const EnergyDependentCoupling& coupling,
    CouplingDirection direction)
{
    if (!coupling) {

        throw std::invalid_argument(
            "Coupling function cannot be empty"
        );
    }

    return build_channel_coupling_impl(
        system,
        from,
        to,
        Complex(0.0, 0.0),
        direction,
        &coupling
    );
}

SparseHamiltonian build_channel_decay(
    const PhysicalSystem& system,
    const std::string& name,
    double rate)
{
    if (!std::isfinite(rate) || rate < 0.0) {
        throw std::invalid_argument(
            "Decay rate must be finite and non-negative"
        );
    }

    const auto layout = system.build_layout();

    const auto& channel = layout.channel(name);

    using StorageIndex =
        SparseHamiltonian::StorageIndex;

    const auto max_index =
        static_cast<std::size_t>(
            std::numeric_limits<StorageIndex>::max()
        );

    if (layout.size() > max_index) {
        throw std::overflow_error(
            "State layout exceeds sparse index range"
        );
    }

    const auto dimension =
        static_cast<Eigen::Index>(layout.size());

    SparseHamiltonian D(dimension, dimension);

    std::vector<
        Eigen::Triplet<Complex, StorageIndex>
    > entries;

    if (rate != 0.0) {

        entries.reserve(channel.size);

        const Complex value(0.0, -0.5 * rate);

        for (std::size_t k = 0;
             k < channel.size; ++k) {

            const auto index =
                static_cast<StorageIndex>(
                    channel.offset + k
                );

            entries.emplace_back(
                index, index, value
            );
        }
    }

    D.setFromTriplets(
        entries.begin(), entries.end()
    );

    D.makeCompressed();

    return D;
}

SparseHamiltonian build_directional_interaction(
    const PhysicalSystem& system,
    const std::string& from,
    const std::optional<std::string>& to,
    Complex strength,
    std::optional<double> decay_rate)
{
    const double rate =
        system.resolve_directional_decay_rate(
            from, to, strength, decay_rate
        );

    SparseHamiltonian H = build_channel_decay(
        system, from, rate
    );

    if (to.has_value()) {

        const auto V = build_channel_coupling(
            system,
            from,
            to.value(),
            strength,
            CouplingDirection::Directional
        );

        using StorageIndex =
            SparseHamiltonian::StorageIndex;

        const auto max_entries =
            static_cast<std::size_t>(
                std::numeric_limits<StorageIndex>::max()
            );

        if (static_cast<std::size_t>(H.nonZeros())
            > max_entries
            - static_cast<std::size_t>(V.nonZeros())) {

            throw std::overflow_error(
                "Too many interaction matrix elements"
            );
        }

        H += V;
    }

    H.makeCompressed();

    return H;
}

namespace {

SparseHamiltonian build_registered_channel_coupling(
    const PhysicalSystem& system,
    const PhysicalInteraction& interaction,
    CouplingDirection direction,
    Complex field_factor = Complex(1.0, 0.0))
{
    if (interaction.energy_coupling) {

        return build_energy_dependent_channel_coupling(
            system,
            interaction.from,
            interaction.to.value(),

            [&interaction, field_factor](
                const std::vector<double>& source,
                const std::vector<double>& target)
            {
                return interaction.energy_coupling(
                    source, target
                ) * field_factor;
            },

            direction
        );
    }

    return build_channel_coupling(
        system,
        interaction.from,
        interaction.to.value(),
        interaction.strength * field_factor,
        direction
    );
}

SparseHamiltonian assemble_hamiltonian(
    const PhysicalSystem& system,
    std::optional<double> time,
    bool static_only = false)
{
    SparseHamiltonian H =
        build_free_hamiltonian(system);

    using StorageIndex =
        SparseHamiltonian::StorageIndex;

    const auto max_entries =
        static_cast<std::size_t>(
            std::numeric_limits<StorageIndex>::max()
        );

    auto add_contribution =
        [&](const SparseHamiltonian& contribution)
    {
        if (static_cast<std::size_t>(H.nonZeros())
            > max_entries
            - static_cast<std::size_t>(
                contribution.nonZeros()
            )) {

            throw std::overflow_error(
                "Too many Hamiltonian matrix elements"
            );
        }

        H += contribution;
    };


    // Cache field values at the current time

    std::map<std::string, Complex> field_values;


    // Construct all physical interactions

    for (const auto& interaction :
         system.interactions()) {

        if (static_only &&
            interaction.field_name.has_value()) {

            continue;
        }

        Complex strength = interaction.strength;

        auto rate = interaction.decay_rate;

        Complex field_factor(1.0, 0.0);


        // Evaluate the time-dependent field

        if (interaction.field_name.has_value()) {

            if (!time.has_value()) {
                throw std::invalid_argument(
                    "Cannot build static Hamiltonian "
                    "with time-dependent interactions"
                );
            }

            const auto& name =
                interaction.field_name.value();

            auto it = field_values.find(name);

            if (it == field_values.end()) {

                const Complex value =
                    system.field(name)(time.value());

                if (!std::isfinite(value.real()) ||
                    !std::isfinite(value.imag())) {

                    throw std::invalid_argument(
                        "Field value must be finite"
                    );
                }

                it = field_values.emplace(
                    name, value
                ).first;
            }

            const Complex F = it->second;

            strength *= F;

            field_factor = F;

            if (rate.has_value()) {
                rate.value() *= std::norm(F);
            }
        }

        // Handle energy-dependent interactions

        if (interaction.energy_coupling) {

            const bool hermitian =
                interaction.kind == InteractionKind::Hermitian;

            add_contribution(
                build_registered_channel_coupling(
                    system,
                    interaction,
                    hermitian
                        ? CouplingDirection::Hermitian
                        : CouplingDirection::Directional,
                    field_factor
                )
            );

            if (!hermitian) {

                add_contribution(
                    build_channel_decay(
                        system,
                        interaction.from,
                        rate.value()
                    )
                );
            }

            continue;
        }


        // Construct the interaction matrix

        switch (interaction.kind) {

        case InteractionKind::Hermitian:

            add_contribution(
                build_channel_coupling(
                    system,
                    interaction.from,
                    interaction.to.value(),
                    strength,
                    CouplingDirection::Hermitian
                )
            );

            break;


        case InteractionKind::Directional:

            add_contribution(
                build_directional_interaction(
                    system,
                    interaction.from,
                    interaction.to,
                    strength,
                    rate
                )
            );

            break;
        }
    }

    H.makeCompressed();

    return H;
}

} // namespace


SparseHamiltonian build_static_hamiltonian(
    const PhysicalSystem& system)
{
    return assemble_hamiltonian(
        system, std::nullopt
    );
}


SparseHamiltonian build_hamiltonian_at_time(
    const PhysicalSystem& system,
    double time)
{
    if (!std::isfinite(time)) {
        throw std::invalid_argument(
            "Time must be finite"
        );
    }

    return assemble_hamiltonian(
        system, time
    );
}

TimeDependentSparseHamiltonian
build_time_dependent_hamiltonian(
    const PhysicalSystem& system)
{
    // 1. Construct all static contributions

    auto H0 = assemble_hamiltonian(
        system, std::nullopt, true
    );

    const Eigen::Index dimension = H0.rows();

    TimeDependentSparseHamiltonian H(
        std::move(H0)
    );


    // 2. Define the operators associated
    //    with a single field

    struct FieldOperators {

        SparseHamiltonian hermitian;
        SparseHamiltonian directional;
        SparseHamiltonian decay;

        explicit FieldOperators(
            Eigen::Index dimension)
            : hermitian(dimension, dimension),
              directional(dimension, dimension),
              decay(dimension, dimension)
        {
        }
    };


    // 3. Group operators by field name

    std::map<std::string, FieldOperators>
        operators;


    // Helper for adding sparse contributions

    auto add_contribution =
        [](SparseHamiltonian& target,
           const SparseHamiltonian& contribution)
    {
        using StorageIndex =
            SparseHamiltonian::StorageIndex;

        const auto max_entries =
            static_cast<std::size_t>(
                std::numeric_limits<
                    StorageIndex
                >::max()
            );

        if (static_cast<std::size_t>(
                target.nonZeros()
            ) > max_entries
            - static_cast<std::size_t>(
                contribution.nonZeros()
            )) {

            throw std::overflow_error(
                "Too many Hamiltonian matrix elements"
            );
        }

        target += contribution;
    };


    // 4. Construct all field-dependent operators

    for (const auto& interaction :
         system.interactions()) {

        // Static interactions are already included

        if (!interaction.field_name.has_value()) {
            continue;
        }

        const auto& name =
            interaction.field_name.value();

        auto& group = operators.try_emplace(
            name, dimension
        ).first->second;


        switch (interaction.kind) {

            case InteractionKind::Hermitian:

                add_contribution(
                    group.hermitian,

                    build_registered_channel_coupling(
                        system,
                        interaction,
                        CouplingDirection::Directional
                    )
                );

                break;


            case InteractionKind::Directional:

                // Forward transition

                if (interaction.to.has_value()) {

                    add_contribution(
                        group.directional,

                        build_registered_channel_coupling(
                            system,
                            interaction,
                            CouplingDirection::Directional
                        )
                    );
                }


                // Associated diagonal decay

                const double rate =
                    system.resolve_directional_decay_rate(
                        interaction.from,
                        interaction.to,
                        interaction.strength,
                        interaction.decay_rate
                    );

                add_contribution(
                    group.decay,

                    build_channel_decay(
                        system,
                        interaction.from,
                        rate
                    )
                );

                break;
            }
    }


    // 5. Register the operators with our
    //    existing time-dependent Hamiltonian

    for (auto& [name, group] : operators) {

        // Copy the field function into the lambda

        auto coefficient =
            [envelope = system.field(name)]
            (double t) -> Complex
        {
            if (!std::isfinite(t)) {
                throw std::invalid_argument(
                    "Time must be finite"
                );
            }

            const Complex F = envelope(t);

            if (!std::isfinite(F.real()) ||
                !std::isfinite(F.imag())) {

                throw std::invalid_argument(
                    "Field value must be finite"
                );
            }

            return F;
        };


        // Hermitian interaction:
        // F(t) V + conj(F(t)) V.adjoint()

        if (group.hermitian.nonZeros() != 0) {

            group.hermitian.makeCompressed();

            H.add_complex_term(
                std::move(group.hermitian),
                coefficient
            );
        }


        // Directional interaction:
        // F(t) V

        if (group.directional.nonZeros() != 0) {

            group.directional.makeCompressed();

            H.add_directional_term(
                std::move(group.directional),
                coefficient
            );
        }


        // Depletion:
        // |F(t)|^2 D

        if (group.decay.nonZeros() != 0) {

            group.decay.makeCompressed();

            H.add_term(
                std::move(group.decay),

                [coefficient](double t) {

                    const double intensity =
                        std::norm(coefficient(t));

                    if (!std::isfinite(intensity)) {
                        throw std::overflow_error(
                            "Invalid field intensity"
                        );
                    }

                    return intensity;
                }
            );
        }
    }

    return H;
}