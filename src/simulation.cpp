#include "simulation.hpp"
#include "system_hamiltonian.hpp"
#include "analytical_propagator.hpp"
#include "quantum_state.hpp"
#include "entanglement.hpp"
#include "correlations.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace
{

struct ObservableCut
{
    std::vector<std::string> keep;

    std::string label;
};


std::vector<ObservableCut> make_observable_cuts(
    const SubsystemLayout& layout)
{
    std::vector<std::string> names;

    for (const auto& subsystem : layout.subsystems()) {

        names.push_back(subsystem.name);
    }


    if (names.size() < 2) {

        throw std::invalid_argument(
            "Correlation observables require "
            "at least two subsystems"
        );
    }


    std::vector<ObservableCut> cuts;

    std::vector<std::string> keep = {
        names.front()
    };


    // Generate unique complementary bipartitions

    std::function<void(std::size_t)> enumerate;


    enumerate = [&](std::size_t axis)
    {
        if (axis == names.size()) {

            if (keep.size() == names.size()) {
                return;
            }


            std::vector<std::string> complement;

            for (const auto& name : names) {

                if (std::find(
                        keep.begin(),
                        keep.end(),
                        name
                    ) == keep.end()) {

                    complement.push_back(name);
                }
            }


            std::string label;


            // Prefer a single-subsystem label

            if (keep.size() == 1) {

                label = keep.front();

            } else if (complement.size() == 1) {

                label = complement.front();

            } else {

                label = "cut_"
                    + std::to_string(cuts.size());
            }


            cuts.push_back({
                keep,
                label
            });

            return;
        }


        enumerate(axis + 1);


        keep.push_back(names[axis]);

        enumerate(axis + 1);

        keep.pop_back();
    };


    enumerate(1);

    return cuts;
}


// Find the corresponding calculated bipartition

template<typename Results>
const auto& find_observable_cut(
    const Results& results,
    const std::vector<std::string>& keep)
{
    const auto it = std::find_if(
        results.begin(),
        results.end(),

        [&](const auto& result) {

            return result.keep == keep;
        }
    );


    if (it == results.end()) {

        throw std::logic_error(
            "Observable bipartition not found"
        );
    }

    return *it;
}


void validate_population_threshold(
    double min_population)
{
    if (!std::isfinite(min_population) ||
        min_population < 0.0) {

        throw std::invalid_argument(
            "Invalid observable population threshold"
        );
    }
}

void validate_observable_layout(
    const StateLayout& expected,
    const StateLayout& actual)
{
    if (expected.size() != actual.size() ||
        expected.num_channels() != actual.num_channels()) {

        throw std::invalid_argument(
            "Observable state layout dimension mismatch"
        );
    }


    const auto& expected_channels =
        expected.channels();

    const auto& actual_channels =
        actual.channels();


    for (std::size_t i = 0;
         i < expected_channels.size();
         ++i) {

        const auto& a = expected_channels[i];

        const auto& b = actual_channels[i];


        if (a.name != b.name ||
            a.shape != b.shape ||
            a.offset != b.offset ||
            a.size != b.size) {

            throw std::invalid_argument(
                "Observable state layout mismatch: "
                + a.name
            );
        }
    }
}

void validate_observable_grid(
    const ContinuumGrid& expected,
    const ContinuumGrid& actual)
{
    if (expected.size() != actual.size()) {

        throw std::invalid_argument(
            "Observable continuum grid size mismatch"
        );
    }


    for (std::size_t i = 0;
         i < expected.size();
         ++i) {

        if (expected.energy(i) != actual.energy(i) ||
            expected.weight(i) != actual.weight(i)) {

            throw std::invalid_argument(
                "Observable continuum grid mismatch"
            );
        }
    }
}

void validate_spectrum_channel(
    const PhysicalSystem& system,
    const std::string& channel,
    std::size_t axis,
    const ContinuumGrid& grid)
{
    const auto& channels = system.channels();


    const auto it = std::find_if(
        channels.begin(),
        channels.end(),

        [&](const auto& entry) {

            return entry.name == channel;
        }
    );


    if (it == channels.end()) {

        throw std::invalid_argument(
            "Unknown spectrum channel: " + channel
        );
    }


    if (axis >= it->continua.size()) {

        throw std::invalid_argument(
            "Invalid spectrum continuum axis"
        );
    }


    validate_observable_grid(
        grid,
        system.continuum(it->continua[axis])
    );
}

}

Simulation::Simulation(PhysicalSystem system)
    : system_(std::move(system)),
      layout_(system_.build_layout())
{
    if (layout_.size() == 0) {

        throw std::invalid_argument(
            "Cannot simulate an empty physical system"
        );
    }

    if (layout_.size() >
        static_cast<std::size_t>(
            std::numeric_limits<Eigen::Index>::max()
        )) {

        throw std::overflow_error(
            "Simulation state dimension is too large"
        );
    }
}


const StateLayout& Simulation::layout() const
{
    return layout_;
}


void Simulation::set_initial_state(
    const std::string& channel,
    const std::vector<std::size_t>& indices)
{
    const auto index =
        layout_.index(channel, indices);

    initial_state_ = StateVector::Zero(
        static_cast<Eigen::Index>(layout_.size())
    );

    initial_state_(index) = 1.0;
}


void Simulation::set_initial_wavefunction(
    const StateVector& psi)
{
    if (psi.size() !=
        static_cast<Eigen::Index>(layout_.size())) {

        throw std::invalid_argument(
            "Initial wavefunction dimension mismatch"
        );
    }

    const double population = psi.squaredNorm();

    if (!psi.allFinite() ||
        !std::isfinite(population) ||
        population <= 0.0) {

        throw std::invalid_argument(
            "Invalid initial wavefunction"
        );
    }

    initial_state_ = psi;
}

StateVector Simulation::make_channel_wavepacket(
    const std::string& channel,
    const WavepacketFunction& amplitude,
    double population) const
{
    // Validate input

    if (!amplitude) {

        throw std::invalid_argument(
            "Wave packet function cannot be empty"
        );
    }

    if (!std::isfinite(population) ||
        population <= 0.0) {

        throw std::invalid_argument(
            "Wave packet population must be "
            "finite and positive"
        );
    }


    // Obtain physical and numerical channel information

    const auto& physical_channel =
        system_.channel(channel);

    const auto& numerical_channel =
        layout_.channel(channel);


    // Retrieve the continuum grids

    std::vector<const ContinuumGrid*> grids;

    for (const auto& name :
         physical_channel.continua) {

        grids.push_back(
            &system_.continuum(name)
        );
    }


    // Prepare the full wavefunction

    StateVector psi = StateVector::Zero(
        static_cast<Eigen::Index>(layout_.size())
    );

    std::vector<double> energies(grids.size());


    // Iterate over the selected channel

    for (std::size_t k = 0;
         k < numerical_channel.size; ++k) {

        std::size_t remainder = k;

        double factor = 1.0;


        // Decode the multidimensional continuum indices

        for (std::size_t d = grids.size();
             d > 0; --d) {

            const std::size_t axis = d - 1;

            const std::size_t index =
                remainder
                % numerical_channel.shape[axis];

            remainder /=
                numerical_channel.shape[axis];


            // Retrieve energy and quadrature weight

            energies[axis] =
                grids[axis]->energy(index);

            const double weight =
                grids[axis]->weight(index);

            if (!std::isfinite(weight) ||
                weight <= 0.0) {

                throw std::invalid_argument(
                    "Invalid continuum weight"
                );
            }

            factor *= std::sqrt(weight);
        }


        // Evaluate the physical wave packet

        const Complex value =
            amplitude(energies) * factor;

        if (!std::isfinite(value.real()) ||
            !std::isfinite(value.imag())) {

            throw std::invalid_argument(
                "Non-finite wave packet amplitude"
            );
        }

        psi(numerical_channel.offset + k) = value;
    }


    // Normalize to the requested population

    const double norm = psi.stableNorm();

    if (!std::isfinite(norm) || norm <= 0.0) {

        throw std::invalid_argument(
            "Wave packet has invalid norm"
        );
    }

    psi /= norm;
    psi *= std::sqrt(population);

    if (!psi.allFinite() ||
        !std::isfinite(psi.squaredNorm()) ||
        psi.squaredNorm() <= 0.0) {

        throw std::invalid_argument(
            "Invalid normalized wave packet"
        );
    }

    return psi;
}


void Simulation::set_initial_wavepacket(
    const std::string& channel,
    const WavepacketFunction& amplitude,
    double population)
{
    set_initial_wavefunction(
        make_channel_wavepacket(
            channel, amplitude, population
        )
    );
}

void Simulation::set_time_interval(
    double start, double end)
{
    if (!std::isfinite(start) ||
        !std::isfinite(end) ||
        !std::isfinite(end - start) ||
        end <= start) {

        throw std::invalid_argument(
            "Invalid simulation time interval"
        );
    }

    if (!stages_.empty()) {

        throw std::logic_error(
            "Cannot configure a single-stage interval "
            "after adding propagation stages"
        );
    }

    t_start_ = start;
    t_end_ = end;
}


void Simulation::set_time_step(double dt)
{
    if (!std::isfinite(dt) || dt <= 0.0) {

        throw std::invalid_argument(
            "Time step must be finite and positive"
        );
    }

    if (!stages_.empty()) {

        throw std::logic_error(
            "Cannot configure a single-stage interval "
            "after adding propagation stages"
        );
    }

    dt_ = dt;
}


void Simulation::set_observation_times(
    const std::vector<double>& times)
{
    for (std::size_t i = 0; i < times.size(); ++i) {

        if (!std::isfinite(times[i])) {

            throw std::invalid_argument(
                "Observation times must be finite"
            );
        }

        if (i > 0 && times[i] <= times[i - 1]) {

            throw std::invalid_argument(
                "Observation times must be "
                "strictly increasing"
            );
        }
    }

    observation_times_ = times;
}


void Simulation::set_store_wavefunctions(
    bool enabled)
{
    store_wavefunctions_ = enabled;
}

void Simulation::add_observer(
    SimulationObserver observer)
{
    if (!observer) {

        throw std::invalid_argument(
            "Simulation observer cannot be empty"
        );
    }

    observers_.push_back(
        std::move(observer)
    );
}


void Simulation::clear_observers()
{
    observers_.clear();
}

void Simulation::validate_stage_system(
    const PhysicalSystem& system) const
{
    const auto& reference_channels =
        system_.channels();

    const auto& stage_channels =
        system.channels();


    // Check the number of channels

    if (reference_channels.size() !=
        stage_channels.size()) {

        throw std::invalid_argument(
            "Propagation stage has incompatible channels"
        );
    }


    // Compare every physical channel

    for (std::size_t i = 0;
         i < reference_channels.size(); ++i) {

        const auto& reference =
            reference_channels[i];

        const auto& candidate =
            stage_channels[i];


        // Check the physical basis and ordering

        if (reference.name != candidate.name ||
            reference.internal_state !=
                candidate.internal_state ||
            reference.continua !=
                candidate.continua) {

            throw std::invalid_argument(
                "Propagation stage has incompatible "
                "channel definitions"
            );
        }


        // Compare all continuum grids

        for (const auto& name :
             reference.continua) {

            const auto& grid1 =
                system_.continuum(name);

            const auto& grid2 =
                system.continuum(name);

            if (grid1.size() != grid2.size()) {

                throw std::invalid_argument(
                    "Propagation stage has incompatible "
                    "continuum dimensions"
                );
            }


            // Compare energies and quadrature weights

            for (std::size_t k = 0;
                 k < grid1.size(); ++k) {

                if (grid1.energy(k) != grid2.energy(k) ||
                    grid1.weight(k) != grid2.weight(k)) {

                    throw std::invalid_argument(
                        "Propagation stage has incompatible "
                        "continuum grids"
                    );
                }
            }
        }
    }
}

void Simulation::add_stage(
    PhysicalSystem system,
    double start,
    double end,
    double dt)
{
    add_stage(
        std::move(system),
        start,
        end,
        PropagationMethod::RK4,
        dt
    );
}

void Simulation::add_stage(
    PhysicalSystem system,
    double start,
    double end,
    PropagationMethod method,
    double dt)
{
    // Do not mix single-stage and multistage
    // configurations

    if (t_end_ > t_start_ || dt_ > 0.0) {

        throw std::logic_error(
            "Cannot add stages to a configured "
            "single-stage simulation"
        );
    }


    // Validate the interval

    if (!std::isfinite(start) ||
        !std::isfinite(end) ||
        !std::isfinite(end - start) ||
        end <= start) {

        throw std::invalid_argument(
            "Invalid propagation stage interval"
        );
    }


    // Validate the propagation method

    switch (method) {

        case PropagationMethod::RK4:

            if (!std::isfinite(dt) || dt <= 0.0) {

                throw std::invalid_argument(
                    "RK4 requires a finite "
                    "positive time step"
                );
            }

            break;


        case PropagationMethod::Analytical:

            if (dt != 0.0) {

                throw std::invalid_argument(
                    "Analytical propagation "
                    "does not require a time step"
                );
            }


            // Reject time-dependent interactions

            for (const auto& interaction :
                 system.interactions()) {

                if (interaction.field_name.has_value()) {

                    throw std::invalid_argument(
                        "Analytical propagation "
                        "requires static interactions"
                    );
                }
            }

            break;


        default:

            throw std::invalid_argument(
                "Unknown propagation method"
            );
    }


    // Require consecutive stages

    if (!stages_.empty() &&
        start != stages_.back().end) {

        throw std::invalid_argument(
            "Propagation stages must be consecutive"
        );
    }


    // Require compatible physical bases

    validate_stage_system(system);


    // Store the stage

    stages_.push_back({
        std::move(system),
        start,
        end,
        dt,
        method
    });
}

void Simulation::add_uniform_rk4_stage(
    PhysicalSystem system,
    double start,
    double end,
    std::size_t steps)
{
    if (steps == 0) {

        throw std::invalid_argument(
            "Uniform RK4 requires at least one step"
        );
    }

    const double dt =
        (end - start)
        / static_cast<double>(steps);


    // Reuse the existing stage validation

    add_stage(
        std::move(system),
        start,
        end,
        PropagationMethod::RK4,
        dt
    );


    // Mark this as a uniform integration stage

    stages_.back().uniform_steps = steps;
}

SimulationResult Simulation::run() const
{
    // 1. Validate the initial state

    if (initial_state_.size() == 0) {

        throw std::logic_error(
            "Initial state has not been specified"
        );
    }


    // 2. Determine the total simulation interval

    double start;
    double end;

    if (stages_.empty()) {

        if (t_end_ <= t_start_) {

            throw std::logic_error(
                "Time interval has not been specified"
            );
        }

        if (dt_ <= 0.0) {

            throw std::logic_error(
                "Time step has not been specified"
            );
        }

        start = t_start_;
        end = t_end_;

    } else {

        start = stages_.front().start;
        end = stages_.back().end;
    }


    // 3. Prepare the observation times

    std::vector<double> boundary_times;

    std::vector<double> times =
        observation_times_;

    for (const double time : times) {

        if (time < start || time > end) {

            throw std::invalid_argument(
                "Observation time outside "
                "simulation interval"
            );
        }
    }


    // Always include initial and final times

    times.push_back(start);
    times.push_back(end);

    boundary_times.push_back(start);
    boundary_times.push_back(end);


    // Include all propagation stage boundaries
    // and uniform integration grids

    for (const auto& stage : stages_) {

        times.push_back(stage.start);
        times.push_back(stage.end);

        boundary_times.push_back(stage.start);
        boundary_times.push_back(stage.end);


        if (stage.uniform_steps == 0) {
            continue;
        }


        // Construct the uniform integration grid

        std::vector<double> grid;

        grid.push_back(stage.start);

        for (std::size_t n = 1;
            n < stage.uniform_steps; ++n) {

            const double time =
                stage.start
                + static_cast<double>(n) * stage.dt;

            if (time <= grid.back() ||
                time >= stage.end) {

                throw std::runtime_error(
                    "Uniform integration grid "
                    "cannot be represented"
                );
            }

            grid.push_back(time);
        }

        grid.push_back(stage.end);


        // Reject requested observations that do not
        // coincide with the uniform integration grid

        for (const double time : observation_times_) {

            if (time >= stage.start &&
                time <= stage.end) {

                if (!std::binary_search(
                        grid.begin(),
                        grid.end(),
                        time)) {

                    throw std::invalid_argument(
                        "Observation time is outside "
                        "the uniform integration grid"
                    );
                }
            }
        }


        // Include all integration times as observations

        times.insert(
            times.end(),
            grid.begin(),
            grid.end()
        );
    }


    // Sort and remove duplicate observations

    std::sort(times.begin(), times.end());

    times.erase(
        std::unique(times.begin(), times.end()),
        times.end()
    );


    // 4. Initialize the simulation

    StateVector psi = initial_state_;

    double t = start;

    SimulationResult result;

    result.layout = layout_;

    result.times.reserve(times.size());

    result.populations.reserve(times.size());

    if (store_wavefunctions_) {

        result.wavefunctions.reserve(times.size());
    }


    // 5. Record an observation

    const auto observe = [&]() {

        if (!psi.allFinite()) {

            throw std::runtime_error(
                "Non-finite propagated wavefunction"
            );
        }

        if (!std::isfinite(psi.squaredNorm())) {

            throw std::runtime_error(
                "Non-finite propagated population"
            );
        }

        result.times.push_back(t);

        // ======================================================
        // Evaluate registered observables
        // ======================================================

        const std::size_t observation_index =
            result.times.size() - 1;

        const bool is_boundary =
            std::find(
                boundary_times.begin(),
                boundary_times.end(),
                t
            ) != boundary_times.end();

        for (const auto& observable : observables_) {

            const bool regular_sample =
                observation_index % observable.stride == 0;

            const bool boundary_sample =
                observable.include_boundaries && is_boundary;


            if (!regular_sample && !boundary_sample) {

                continue;
            }


            Eigen::VectorXd values =
                observable.evaluate(
                    t,
                    psi,
                    layout_
                );


            auto& series =
                result.observables[observable.name];

            if (series.values.empty()) {

                series.columns = observable.columns;
            }


            if (!series.columns.empty() &&
                series.columns.size() !=
                    static_cast<std::size_t>(values.size())) {

                throw std::runtime_error(
                    "Observable column count mismatch: "
                    + observable.name
                );
            }

            // Ensure consistent observable dimensions

            if (!series.values.empty() &&
                values.size() != series.values.front().size()) {

                throw std::runtime_error(
                    "Observable changed dimension: "
                    + observable.name
                );
            }


            series.times.push_back(t);

            series.values.push_back(
                std::move(values)
            );
        }

        result.populations.push_back(
            calculate_populations(psi, layout_)
        );

        if (store_wavefunctions_) {

            result.wavefunctions.push_back(psi);
        }

        for (const auto& observer : observers_) {

            observer(t, psi, layout_);
        }
    };


    // Record the initial state exactly once

    observe();

    std::size_t next_observation = 1;


    // 6. Propagate through one stage

    const auto propagate_stage =
        [&](const PhysicalSystem& system,
            double stage_end,
            double max_step,
            PropagationMethod method,
            std::size_t uniform_steps)
    {
        // Shared observation machinery

        const auto propagate_observations =
            [&](const auto& advance_to)
        {
            while (next_observation < times.size() &&
                times[next_observation] <= stage_end) {

                const double target =
                    times[next_observation];

                advance_to(target);

                observe();

                ++next_observation;
            }
        };


        // Select the propagation method

        switch (method) {

            case PropagationMethod::RK4:
            {
                const auto H =
                    build_time_dependent_hamiltonian(system);


                // Uniform RK4 propagation

                if (uniform_steps > 0) {

                    const double stage_start = t;

                    std::size_t completed_steps = 0;

                    propagate_observations(
                        [&](double target)
                        {
                            const double step_time =
                                stage_start
                                + static_cast<double>(
                                    completed_steps
                                ) * max_step;


                            psi = rk4_step(
                                psi,
                                step_time,
                                max_step,
                                H
                            );

                            ++completed_steps;

                            t = target;
                        }
                    );

                    if (completed_steps != uniform_steps) {

                        throw std::logic_error(
                            "Incorrect number of uniform "
                            "RK4 steps"
                        );
                    }

                    break;
                }


                // Original flexible RK4 propagation

                propagate_observations(
                    [&](double target)
                    {
                        while (t < target) {

                            const double next_time =
                                std::min(
                                    t + max_step,
                                    target
                                );

                            const double step =
                                next_time - t;

                            if (step <= 0.0) {

                                throw std::runtime_error(
                                    "Time step too small "
                                    "to advance time"
                                );
                            }

                            psi = rk4_step(
                                psi, t, step, H
                            );

                            t = next_time;
                        }
                    }
                );

                break;
            }


            case PropagationMethod::Analytical:
            {
                const auto H =
                    build_static_hamiltonian(system);

                const AnalyticalPropagator propagator(H);


                // Retain the state at the stage boundary

                const StateVector stage_initial = psi;

                const double stage_start = t;


                // Evaluate each observation directly
                // from the beginning of the stage

                propagate_observations(
                    [&](double target)
                    {
                        psi = propagator.propagate(
                            stage_initial,
                            target - stage_start
                        );

                        t = target;
                    }
                );

                break;
            }


            default:

                throw std::logic_error(
                    "Unknown propagation method"
                );
        }
    };


    // 7. Execute the simulation

    if (stages_.empty()) {

        propagate_stage(
            system_,
            end,
            dt_,
            PropagationMethod::RK4,
            0
        );

    } else {

        for (const auto& stage : stages_) {

            propagate_stage(
                stage.system,
                stage.end,
                stage.dt,
                stage.method,
                stage.uniform_steps
            );
        }
    }


    // 8. Retain the final wavefunction

    result.final_state = std::move(psi);

    return result;
}

void Simulation::add_observable(
    SimulationObservable observable)
{
    if (observable.name.empty()) {

        throw std::invalid_argument(
            "Observable name cannot be empty"
        );
    }

    if (!observable.evaluate) {

        throw std::invalid_argument(
            "Observable evaluator cannot be empty"
        );
    }

    if (observable.stride == 0) {

        throw std::invalid_argument(
            "Observable stride must be positive"
        );
    }


    for (const auto& existing : observables_) {

        if (existing.name == observable.name) {

            throw std::invalid_argument(
                "Duplicate observable name: "
                + observable.name
            );
        }
    }

    // Validate compatibility with the physical system

    if (observable.validate) {

        observable.validate(system_);
    }

    // Observable column names must be unique

    for (std::size_t i = 0;
        i < observable.columns.size();
        ++i) {

        const auto& name = observable.columns[i];


        if (name.empty()) {

            throw std::invalid_argument(
                "Observable column name cannot be empty"
            );
        }


        if (std::find(
                observable.columns.begin(),
                observable.columns.begin() + i,
                name
            ) != observable.columns.begin() + i) {

            throw std::invalid_argument(
                "Duplicate observable column: " + name
            );
        }
    }

    observables_.push_back(
        std::move(observable)
    );
}


void Simulation::clear_observables()
{
    observables_.clear();
}

SimulationObservable make_channel_spectrum_observable(
    const std::string& name,
    const std::string& channel,
    std::size_t axis,
    const ContinuumGrid& grid,
    std::size_t stride)
{
    return SimulationObservable{

        name,

        [channel, axis, grid](
            double,
            const StateVector& state,
            const StateLayout& layout)
        {
            const auto spectrum =
                channel_spectrum(
                    state,
                    layout,
                    channel,
                    axis,
                    grid
                );


            Eigen::VectorXd values(
                static_cast<Eigen::Index>(
                    spectrum.size()
                )
            );

            for (Eigen::Index i = 0;
                 i < values.size();
                 ++i) {

                values(i) = spectrum[i];
            }

            return values;
        },

        stride,

        {},

        true,

        [channel, axis, grid](
            const PhysicalSystem& system)
        {
            validate_spectrum_channel(
                system,
                channel,
                axis,
                grid
            );
        }
    };
}

SimulationObservable make_entanglement_observable(
    const ChannelMapping& mapping,
    std::size_t stride,
    double min_population,
    const std::string& name)
{
    validate_population_threshold(
        min_population
    );


    const auto cuts = make_observable_cuts(
        mapping.target_layout()
    );


    // Global entanglement measures

    std::vector<std::string> columns = {

        "population",

        "GME_entropy",

        "GME_negativity",

        "GME_LN"
    };


    // Individual bipartition measures

    for (const auto& cut : cuts) {

        columns.push_back("S_" + cut.label);

        columns.push_back("purity_" + cut.label);

        columns.push_back("N_" + cut.label);

        columns.push_back("LN_" + cut.label);
    }


    const auto dimension =
        static_cast<Eigen::Index>(
            columns.size()
        );


    return SimulationObservable{

        name,

        [mapping, cuts, min_population, dimension](
            double,
            const StateVector& state,
            const StateLayout&)
        {
            Eigen::VectorXd values =
                Eigen::VectorXd::Constant(
                    dimension,
                    std::numeric_limits<double>::quiet_NaN()
                );


            // Embed the physical wavefunction

            const StateVector embedded =
                mapping.embed(state);


            const double population =
                embedded.squaredNorm();

            values(0) = population;


            // Conditional state is undefined

            if (population == 0.0 ||
                population < min_population) {

                return values;
            }


            // Normalize the retained wavefunction

            const auto conditional =
                normalize_state(embedded);

            values(0) =
                conditional.retained_population;


            // Calculate all entanglement measures

            const auto quantum =
                multipartite_measures(
                    conditional.amplitudes,
                    mapping.target_layout()
                );


            values(1) = quantum.GME_entropy;

            values(2) = quantum.GME_negativity;

            values(3) = quantum.GME_log_negativity;


            Eigen::Index i = 4;


            for (const auto& cut : cuts) {

                const auto& q =
                    find_observable_cut(
                        quantum.bipartitions,
                        cut.keep
                    );


                values(i++) = q.measures.entropy;

                values(i++) = q.measures.purity;

                values(i++) = q.measures.negativity;

                values(i++) = q.measures.log_negativity;
            }


            return values;
        },

        stride,

        columns,

        true,

        [expected = mapping.source_layout()](
            const PhysicalSystem& system)
        {
            validate_observable_layout(
                expected,
                system.build_layout()
            );
        }
    };
}

SimulationObservable make_classical_correlation_observable(
    const ChannelMapping& mapping,
    const OutcomeGroups& groups,
    std::size_t stride,
    double min_population,
    const std::string& name)
{
    validate_population_threshold(
        min_population
    );


    const auto cuts = make_observable_cuts(
        mapping.target_layout()
    );


    std::vector<std::string> columns = {

        "population",

        "C_min"
    };


    for (const auto& cut : cuts) {

        columns.push_back(
            "C_" + cut.label
        );
    }


    const auto dimension =
        static_cast<Eigen::Index>(
            columns.size()
        );


    return SimulationObservable{

        name,

        [mapping, groups, cuts,
         min_population, dimension](
            double,
            const StateVector& state,
            const StateLayout&)
        {
            Eigen::VectorXd values =
                Eigen::VectorXd::Constant(
                    dimension,
                    std::numeric_limits<double>::quiet_NaN()
                );


            const StateVector embedded =
                mapping.embed(state);


            const double population =
                embedded.squaredNorm();

            values(0) = population;


            if (population == 0.0 ||
                population < min_population) {

                return values;
            }


            const auto conditional =
                normalize_state(embedded);

            values(0) =
                conditional.retained_population;


            // Construct the measured distribution

            const auto distribution =
                measurement_probabilities(
                    conditional.amplitudes,
                    mapping.target_layout(),
                    groups
                );


            // Calculate classical correlations

            const auto classical =
                classical_correlations(
                    distribution
                );


            values(1) = classical.C_min;


            Eigen::Index i = 2;


            for (const auto& cut : cuts) {

                const auto& c =
                    find_observable_cut(
                        classical.bipartitions,
                        cut.keep
                    );

                values(i++) =
                    c.mutual_information;
            }


            return values;
        },

        stride,

        columns,

        true,

        [expected = mapping.source_layout()](
            const PhysicalSystem& system)
        {
            validate_observable_layout(
                expected,
                system.build_layout()
            );
        }
    };
}

SimulationObservable make_continuum_spectrum_observable(
    const PhysicalSystem& system,
    const std::string& continuum,
    std::size_t stride,
    const std::string& name)
{
    // Retrieve the continuum grid

    const ContinuumGrid grid =
        system.continuum(continuum);


    // Identify every channel containing this continuum

    std::vector<std::pair<
        std::string, std::size_t
    >> contributions;


    for (const auto& channel : system.channels()) {

        const auto it = std::find(
            channel.continua.begin(),
            channel.continua.end(),
            continuum
        );


        if (it == channel.continua.end()) {

            continue;
        }


        const std::size_t axis =
            static_cast<std::size_t>(
                it - channel.continua.begin()
            );


        contributions.emplace_back(
            channel.name,
            axis
        );
    }


    if (contributions.empty()) {

        throw std::invalid_argument(
            "No channels contain continuum: "
            + continuum
        );
    }


    // Automatic observable name

    const std::string observable_name =
        name.empty()
        ? continuum + "_spectrum"
        : name;


    return SimulationObservable{

        observable_name,

        [grid, contributions](
            double,
            const StateVector& state,
            const StateLayout& layout)
        {
            Eigen::VectorXd total =
                Eigen::VectorXd::Zero(
                    static_cast<Eigen::Index>(
                        grid.size()
                    )
                );


            for (const auto& contribution :
                 contributions) {

                const auto& channel =
                    contribution.first;

                const auto axis =
                    contribution.second;


                const auto spectrum =
                    channel_spectrum(
                        state,
                        layout,
                        channel,
                        axis,
                        grid
                    );


                for (Eigen::Index i = 0;
                     i < total.size();
                     ++i) {

                    total(i) += spectrum[i];
                }
            }


            return total;
        },

        stride,

        {},

        true,

        [continuum, grid, contributions](
            const PhysicalSystem& system)
        {
            // Validate every contributing channel

            std::vector<std::pair<
                std::string, std::size_t
            >> actual_contributions;


            for (const auto& channel :
                 system.channels()) {

                const auto it = std::find(
                    channel.continua.begin(),
                    channel.continua.end(),
                    continuum
                );


                if (it == channel.continua.end()) {

                    continue;
                }


                const std::size_t axis =
                    static_cast<std::size_t>(
                        it - channel.continua.begin()
                    );


                actual_contributions.emplace_back(
                    channel.name,
                    axis
                );
            }


            if (actual_contributions != contributions) {

                throw std::invalid_argument(
                    "Observable continuum channel mismatch: "
                    + continuum
                );
            }


            validate_observable_grid(
                grid,
                system.continuum(continuum)
            );
        }
    };
}