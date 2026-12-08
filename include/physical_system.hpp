#pragma once

#include "state_layout.hpp"
#include "continuum_grid.hpp"

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include <complex>


struct PhysicalChannel {
    std::string name;

    std::optional<std::string> internal_state;

    std::vector<std::string> continua;

    double energy_offset = 0.0;
};

enum class InteractionKind {
    Hermitian,
    Directional
};


struct PhysicalInteraction {
    InteractionKind kind;

    std::string from;

    std::optional<std::string> to;

    std::complex<double> strength;

    std::optional<double> decay_rate;
};

class PhysicalSystem {
public:

    void add_state(
        const std::string& name,
        double energy
    );

    void add_continuum(
        const std::string& name,
        const ContinuumGrid& grid
    );

    void add_channel(
        const std::string& name,
        const std::optional<std::string>& internal_state,
        const std::vector<std::string>& continua,
        double energy_offset = 0.0
    );

    double state_energy(
        const std::string& name
    ) const;

    const ContinuumGrid& continuum(
        const std::string& name
    ) const;

    const PhysicalChannel& channel(
        const std::string& name
    ) const;

    const std::vector<PhysicalChannel>&
    channels() const;

    StateLayout build_layout() const;

    double channel_energy(
        const std::string& name,
        const std::vector<std::size_t>& indices
    ) const;

    void add_hermitian_interaction(
        const std::string& from,
        const std::string& to,
        std::complex<double> strength
    );

    void add_directional_interaction(
        const std::string& from,
        const std::optional<std::string>& to,
        std::complex<double> strength,
        std::optional<double> decay_rate = std::nullopt
    );

    void add_decay(
        const std::string& from,
        double rate
    );

    const std::vector<PhysicalInteraction>&
    interactions() const;

    double resolve_directional_decay_rate(
        const std::string& from,
        const std::optional<std::string>& to,
        std::complex<double> strength,
        std::optional<double> decay_rate
    ) const;

private:

    std::map<std::string, double> states_;

    std::map<std::string, ContinuumGrid> continua_;

    std::vector<PhysicalChannel> channels_;

    std::vector<PhysicalInteraction> interactions_;
};