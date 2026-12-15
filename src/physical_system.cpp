#include "physical_system.hpp"
#include "laser_pulse.hpp"
#include "pulse_sequence.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>


void PhysicalSystem::add_state(
    const std::string& name,
    double energy)
{
    if (name.empty()) {
        throw std::invalid_argument(
            "State name cannot be empty"
        );
    }

    if (!std::isfinite(energy)) {
        throw std::invalid_argument(
            "State energy must be finite"
        );
    }

    if (states_.count(name) != 0) {
        throw std::invalid_argument(
            "Duplicate state: " + name
        );
    }

    states_.emplace(name, energy);
}


void PhysicalSystem::add_continuum(
    const std::string& name,
    const ContinuumGrid& grid)
{
    if (name.empty()) {
        throw std::invalid_argument(
            "Continuum name cannot be empty"
        );
    }

    if (continua_.count(name) != 0) {
        throw std::invalid_argument(
            "Duplicate continuum: " + name
        );
    }

    if (grid.size() == 0) {
        throw std::invalid_argument(
            "Continuum grid cannot be empty"
        );
    }

    continua_.emplace(name, grid);
}


void PhysicalSystem::add_channel(
    const std::string& name,
    const std::optional<std::string>& internal_state,
    const std::vector<std::string>& continua,
    double energy_offset)
{
    if (name.empty()) {
        throw std::invalid_argument(
            "Channel name cannot be empty"
        );
    }

    if (!std::isfinite(energy_offset)) {
        throw std::invalid_argument(
            "Channel energy offset must be finite"
        );
    }

    // Check that the channel name is unique
    for (const auto& c : channels_) {

        if (c.name == name) {
            throw std::invalid_argument(
                "Duplicate channel: " + name
            );
        }
    }

    // Check the optional internal state
    if (internal_state.has_value()) {

        if (states_.count(
            internal_state.value()
        ) == 0) {

            throw std::invalid_argument(
                "Unknown internal state: "
                + internal_state.value()
            );
        }
    }

    // Check continuum names
    std::set<std::string> used_continua;

    for (const auto& axis : continua) {

        if (continua_.count(axis) == 0) {
            throw std::invalid_argument(
                "Unknown continuum: " + axis
            );
        }

        if (!used_continua.insert(axis).second) {
            throw std::invalid_argument(
                "Duplicate continuum axis: " + axis
            );
        }
    }

    channels_.push_back({
        name,
        internal_state,
        continua,
        energy_offset
    });
}


double PhysicalSystem::state_energy(
    const std::string& name) const
{
    return states_.at(name);
}


const ContinuumGrid& PhysicalSystem::continuum(
    const std::string& name) const
{
    return continua_.at(name);
}


const PhysicalChannel& PhysicalSystem::channel(
    const std::string& name) const
{
    for (const auto& c : channels_) {

        if (c.name == name) {
            return c;
        }
    }

    throw std::out_of_range(
        "Unknown physical channel: " + name
    );
}


const std::vector<PhysicalChannel>&
PhysicalSystem::channels() const
{
    return channels_;
}


StateLayout PhysicalSystem::build_layout() const
{
    StateLayout layout;

    for (const auto& c : channels_) {

        std::vector<std::size_t> shape;

        shape.reserve(c.continua.size());

        for (const auto& axis : c.continua) {

            shape.push_back(
                continuum(axis).size()
            );
        }

        layout.add_channel(c.name, shape);
    }

    return layout;
}


double PhysicalSystem::channel_energy(
    const std::string& name,
    const std::vector<std::size_t>& indices) const
{
    const auto& c = channel(name);

    if (indices.size() != c.continua.size()) {
        throw std::invalid_argument(
            "Incorrect number of continuum indices"
        );
    }

    double energy = c.energy_offset;

    if (c.internal_state.has_value()) {

        energy += state_energy(
            c.internal_state.value()
        );
    }

    for (std::size_t d = 0;
         d < indices.size(); ++d) {

        const auto& grid =
            continuum(c.continua[d]);

        if (indices[d] >= grid.size()) {
            throw std::out_of_range(
                "Continuum index out of bounds"
            );
        }

        energy += grid.energy(indices[d]);
    }

    if (!std::isfinite(energy)) {
        throw std::overflow_error(
            "Invalid total channel energy"
        );
    }

    return energy;
}

double PhysicalSystem::resolve_directional_decay_rate(
    const std::string& from,
    const std::optional<std::string>& to,
    std::complex<double> strength,
    std::optional<double> decay_rate) const
{
    if (!std::isfinite(strength.real()) ||
        !std::isfinite(strength.imag())) {

        throw std::invalid_argument(
            "Interaction strength must be finite"
        );
    }

    const auto& source = channel(from);

    if (to.has_value()) {

        if (from == to.value()) {
            throw std::invalid_argument(
                "Interaction requires distinct channels"
            );
        }

        const auto& target = channel(to.value());

        if (!decay_rate.has_value()) {

            std::size_t introduced = 0;
            std::size_t removed = 0;

            for (const auto& axis : target.continua) {

                if (std::find(
                    source.continua.begin(),
                    source.continua.end(),
                    axis
                ) == source.continua.end()) {

                    ++introduced;
                }
            }

            for (const auto& axis : source.continua) {

                if (std::find(
                    target.continua.begin(),
                    target.continua.end(),
                    axis
                ) == target.continua.end()) {

                    ++removed;
                }
            }

            if (introduced != 1 || removed != 0) {

                throw std::invalid_argument(
                    "Automatic decay requires exactly "
                    "one new continuum and no removed "
                    "continua"
                );
            }
        }
    }

    const double pi = std::acos(-1.0);

    const double rate =
        decay_rate.has_value()
        ? decay_rate.value()
        : 2.0 * pi * std::norm(strength);

    if (!std::isfinite(rate) || rate < 0.0) {

        throw std::invalid_argument(
            "Decay rate must be finite and non-negative"
        );
    }

    return rate;
}

void PhysicalSystem::add_hermitian_interaction(
    const std::string& from,
    const std::string& to,
    std::complex<double> strength,
    const std::optional<std::string>& field_name)
{
    channel(from);
    channel(to);

    if (from == to) {
        throw std::invalid_argument(
            "Interaction requires distinct channels"
        );
    }

    if (!std::isfinite(strength.real()) ||
        !std::isfinite(strength.imag())) {

        throw std::invalid_argument(
            "Interaction strength must be finite"
        );
    }

    // Validate the field if one is specified

    if (field_name.has_value()) {
        field(field_name.value());
    }

    interactions_.push_back({
        InteractionKind::Hermitian,
        from,
        to,
        strength,
        std::nullopt,
        field_name
    });
}

void PhysicalSystem::add_directional_interaction(
    const std::string& from,
    const std::optional<std::string>& to,
    std::complex<double> strength,
    std::optional<double> decay_rate,
    const std::optional<std::string>& field_name)
{
    resolve_directional_decay_rate(
        from, to, strength, decay_rate
    );

    if (field_name.has_value()) {
        field(field_name.value());
    }

    interactions_.push_back({
        InteractionKind::Directional,
        from,
        to,
        strength,
        decay_rate,
        field_name
    });
}

void PhysicalSystem::add_decay(
    const std::string& from,
    double rate,
    const std::optional<std::string>& field_name)
{
    add_directional_interaction(
        from,
        std::nullopt,
        std::complex<double>(0.0, 0.0),
        rate,
        field_name
    );
}

const std::vector<PhysicalInteraction>&
PhysicalSystem::interactions() const
{
    return interactions_;
}

void PhysicalSystem::add_field(
    const std::string& name,
    FieldEnvelope envelope)
{
    if (name.empty()) {
        throw std::invalid_argument(
            "Field name cannot be empty"
        );
    }

    if (!envelope) {
        throw std::invalid_argument(
            "Field function cannot be empty"
        );
    }

    if (fields_.count(name) != 0) {
        throw std::invalid_argument(
            "Duplicate field: " + name
        );
    }

    fields_.emplace(
        name, std::move(envelope)
    );
}


const FieldEnvelope& PhysicalSystem::field(
    const std::string& name) const
{
    return fields_.at(name);
}

void PhysicalSystem::add_field(
    const std::string& name,
    const LaserPulse& pulse)
{
    add_field(
        name,
        [pulse](double t) {
            return std::complex<double>(
                pulse.field_envelope(t),
                0.0
            );
        }
    );
}


void PhysicalSystem::add_field(
    const std::string& name,
    const PulseSequence& sequence)
{
    add_field(
        name,
        [sequence](double t) {
            return sequence.complex_envelope(t);
        }
    );
}

void PhysicalSystem::add_energy_dependent_hermitian_interaction(
    const std::string& from,
    const std::string& to,
    EnergyDependentCoupling coupling,
    const std::optional<std::string>& field_name)
{
    if (!coupling) {

        throw std::invalid_argument(
            "Coupling function cannot be empty"
        );
    }

    add_hermitian_interaction(
        from,
        to,
        std::complex<double>(0.0, 0.0),
        field_name
    );

    interactions_.back().energy_coupling =
        std::move(coupling);
}


void PhysicalSystem::add_energy_dependent_directional_interaction(
    const std::string& from,
    const std::string& to,
    EnergyDependentCoupling coupling,
    double decay_rate,
    const std::optional<std::string>& field_name)
{
    if (!coupling) {

        throw std::invalid_argument(
            "Coupling function cannot be empty"
        );
    }

    add_directional_interaction(
        from,
        to,
        std::complex<double>(0.0, 0.0),
        decay_rate,
        field_name
    );

    interactions_.back().energy_coupling =
        std::move(coupling);
}