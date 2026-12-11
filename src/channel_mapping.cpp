#include "channel_mapping.hpp"

#include <stdexcept>


ChannelMapping::ChannelMapping(
    const StateLayout& source,
    const SubsystemLayout& target)
    : source_(source),
      target_(target)
{
    const auto max_dimension =
        static_cast<std::size_t>(
            std::numeric_limits<Eigen::Index>::max()
        );

    if (source_.size() == 0 ||
        source_.size() > max_dimension ||
        target_.size() > max_dimension) {

        throw std::invalid_argument(
            "Invalid channel mapping dimensions"
        );
    }

    source_to_target_.assign(
        source_.size(),
        unmapped
    );

    target_occupied_.assign(
        target_.size(),
        false
    );
}


const SubsystemLayout&
ChannelMapping::target_layout() const
{
    return target_;
}

void ChannelMapping::add_channel(
    const std::string& channel,
    const std::vector<AxisMapping>& axes)
{
    const auto& info =
        source_.channel(channel);


    // One mapping per target subsystem

    if (axes.size() != target_.num_subsystems()) {

        throw std::invalid_argument(
            "Incorrect number of mapped axes"
        );
    }


    // Reject channels that are already mapped

    if (source_to_target_[info.offset] != unmapped) {

        throw std::invalid_argument(
            "Channel is already mapped"
        );
    }


    // Track the original continuum axes

    std::vector<bool> used(
        info.shape.size(), false
    );


    // Validate the mapping

    for (std::size_t d = 0;
         d < axes.size(); ++d) {

        const auto& axis = axes[d];

        const std::size_t dim =
            target_.subsystems()[d].dimension;


        if (axis.offset >= dim) {

            throw std::out_of_range(
                "Subsystem offset out of range"
            );
        }


        if (axis.source_axis.has_value()) {

            const std::size_t a =
                axis.source_axis.value();

            if (a >= info.shape.size()) {

                throw std::out_of_range(
                    "Source continuum axis out of range"
                );
            }

            if (used[a]) {

                throw std::invalid_argument(
                    "Source axis mapped more than once"
                );
            }

            if (info.shape[a] > dim - axis.offset) {

                throw std::invalid_argument(
                    "Continuum does not fit "
                    "inside subsystem"
                );
            }

            used[a] = true;
        }
    }


    // Every source continuum must be represented

    for (const bool mapped : used) {

        if (!mapped) {

            throw std::invalid_argument(
                "Unmapped source continuum axis"
            );
        }
    }


    // Construct the numerical mapping

    std::vector<std::size_t> destinations(
        info.size
    );

    std::vector<std::size_t> source_indices(
        info.shape.size()
    );

    std::vector<std::size_t> target_indices(
        axes.size()
    );


    for (std::size_t k = 0; k < info.size; ++k) {

        std::size_t remainder = k;


        // Decode the original channel index

        for (std::size_t n = info.shape.size();
             n > 0; --n) {

            const std::size_t a = n - 1;

            source_indices[a] =
                remainder % info.shape[a];

            remainder /= info.shape[a];
        }


        // Construct the subsystem indices

        for (std::size_t d = 0;
             d < axes.size(); ++d) {

            target_indices[d] = axes[d].offset;

            if (axes[d].source_axis.has_value()) {

                target_indices[d] +=
                    source_indices[
                        axes[d].source_axis.value()
                    ];
            }
        }


        const std::size_t destination =
            target_.index(target_indices);


        // Prevent different channels from
        // representing the same tensor basis state

        if (target_occupied_[destination]) {

            throw std::invalid_argument(
                "Overlapping channel mappings"
            );
        }

        destinations[k] = destination;
    }


    // Commit the validated mapping

    for (std::size_t k = 0; k < info.size; ++k) {

        const std::size_t destination =
            destinations[k];

        source_to_target_[info.offset + k] =
            destination;

        target_occupied_[destination] = true;
    }
}

StateVector ChannelMapping::embed(
    const StateVector& psi) const
{
    if (psi.size() !=
        static_cast<Eigen::Index>(source_.size())) {

        throw std::invalid_argument(
            "Channel mapping dimension mismatch"
        );
    }

    if (!psi.allFinite()) {

        throw std::invalid_argument(
            "Non-finite source wavefunction"
        );
    }


    StateVector result = StateVector::Zero(
        static_cast<Eigen::Index>(target_.size())
    );


    for (std::size_t k = 0;
         k < source_.size(); ++k) {

        const std::size_t destination =
            source_to_target_[k];

        if (destination != unmapped) {

            result(destination) = psi(k);
        }
    }

    return result;
}