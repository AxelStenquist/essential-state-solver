#pragma once

#include "physical_system.hpp"
#include "state_layout.hpp"
#include "propagator.hpp"
#include "observables.hpp"
#include "channel_mapping.hpp"
#include "correlations.hpp"

#include <string>
#include <vector>
#include <functional>
#include <map>

using SimulationObserver =
    std::function<void(
        double,
        const StateVector&,
        const StateLayout&
    )>;

using WavepacketFunction =
    std::function<Complex(
        const std::vector<double>&
    )>;

enum class PropagationMethod {

    RK4,
    Analytical
};

struct PropagationStage {

    PhysicalSystem system;

    double start;
    double end;
    double dt;

    PropagationMethod method =
        PropagationMethod::RK4;

    std::size_t uniform_steps = 0;
};

// ======================================================
// Simulation observables
// ======================================================

using ObservableFunction =
    std::function<Eigen::VectorXd(
        double,
        const StateVector&,
        const StateLayout&
    )>;

using ObservableValidator =
    std::function<void(const PhysicalSystem&)>;

struct SimulationObservable
{
    std::string name;

    ObservableFunction evaluate;

    std::size_t stride = 1;

    std::vector<std::string> columns;

    bool include_boundaries = true;

    ObservableValidator validate = {};
};

SimulationObservable make_channel_spectrum_observable(
    const std::string& name,
    const std::string& channel,
    std::size_t axis,
    const ContinuumGrid& grid,
    std::size_t stride = 1
);

SimulationObservable make_entanglement_observable(
    const ChannelMapping& mapping,
    std::size_t stride = 1,
    double min_population = 1e-15,
    const std::string& name = "entanglement"
);


SimulationObservable make_classical_correlation_observable(
    const ChannelMapping& mapping,
    const OutcomeGroups& groups = {},
    std::size_t stride = 1,
    double min_population = 1e-15,
    const std::string& name = "classical_correlations"
);

SimulationObservable make_continuum_spectrum_observable(
    const PhysicalSystem& system,
    const std::string& continuum,
    std::size_t stride = 1,
    const std::string& name = ""
);

struct ObservableResult
{
    std::vector<double> times;

    std::vector<Eigen::VectorXd> values;

    std::vector<std::string> columns;
};

struct SimulationResult {

    StateLayout layout;

    std::vector<double> times;

    std::vector<std::vector<ChannelPopulation>>
        populations;

    std::vector<StateVector> wavefunctions;

    StateVector final_state;

    std::map<std::string, ObservableResult> observables;
};


class Simulation
{
public:

    explicit Simulation(PhysicalSystem system);

    void set_initial_state(
        const std::string& channel,
        const std::vector<std::size_t>& indices = {}
    );

    void set_initial_wavefunction(
        const StateVector& psi
    );

    void set_time_interval(
        double start, double end
    );

    void set_time_step(double dt);

    void set_observation_times(
        const std::vector<double>& times
    );

    void set_store_wavefunctions(bool enabled);

    const StateLayout& layout() const;

    SimulationResult run() const;

    void add_observer(
        SimulationObserver observer
    );

    void clear_observers();

    StateVector make_channel_wavepacket(
        const std::string& channel,
        const WavepacketFunction& amplitude,
        double population = 1.0
    ) const;

    void set_initial_wavepacket(
        const std::string& channel,
        const WavepacketFunction& amplitude,
        double population = 1.0
    );

    void add_stage(
        PhysicalSystem system,
        double start,
        double end,
        double dt
    );
    
    void add_stage(
        PhysicalSystem system,
        double start,
        double end,
        PropagationMethod method,
        double dt = 0.0
    );

    void add_uniform_rk4_stage(
        PhysicalSystem system,
        double start,
        double end,
        std::size_t steps
    );

    void add_observable(
        SimulationObservable observable
    );

    void clear_observables();

private:

    PhysicalSystem system_;

    StateLayout layout_;

    StateVector initial_state_;

    double t_start_ = 0.0;
    double t_end_ = 0.0;
    double dt_ = 0.0;

    std::vector<double> observation_times_;

    bool store_wavefunctions_ = false;

    std::vector<SimulationObserver> observers_;

    std::vector<PropagationStage> stages_;

    void validate_stage_system(
        const PhysicalSystem& system
    ) const;

    std::vector<SimulationObservable> observables_;

};