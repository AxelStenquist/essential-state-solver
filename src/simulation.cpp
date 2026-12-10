#include "simulation.hpp"
#include "system_hamiltonian.hpp"
#include "analytical_propagator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>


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


    // Include all propagation stage boundaries
    // and uniform integration grids

    for (const auto& stage : stages_) {

        times.push_back(stage.start);
        times.push_back(stage.end);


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