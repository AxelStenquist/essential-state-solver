#include "system_hamiltonian.hpp"

#include <limits>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <complex>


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

SparseHamiltonian build_channel_coupling(
    const PhysicalSystem& system,
    const std::string& from,
    const std::string& to,
    Complex strength,
    CouplingDirection direction)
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

        const Complex value = strength * factor;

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

SparseHamiltonian build_static_hamiltonian(
    const PhysicalSystem& system)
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

    for (const auto& interaction :
         system.interactions()) {

        switch (interaction.kind) {

        case InteractionKind::Hermitian:

            add_contribution(
                build_channel_coupling(
                    system,
                    interaction.from,
                    interaction.to.value(),
                    interaction.strength,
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
                    interaction.strength,
                    interaction.decay_rate
                )
            );

            break;
        }
    }

    H.makeCompressed();

    return H;
}

