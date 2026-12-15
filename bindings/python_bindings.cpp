#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>

#include "continuum_grid.hpp"
#include "grid_factory.hpp"
#include "physical_system.hpp"
#include "observables.hpp"
#include "state_layout.hpp"
#include "subsystem_layout.hpp"
#include "channel_mapping.hpp"
#include "quantum_state.hpp"
#include "entanglement.hpp"
#include "correlations.hpp"
#include "simulation.hpp"
#include "units.hpp"
#include "laser_pulse.hpp"
#include "pulse_sequence.hpp"

#include <functional>
#include <optional>
#include <utility>
#include <algorithm>


namespace py = pybind11;


PYBIND11_MODULE(essential_state, m)
{
    m.doc() =
        "Generalized essential-state solver";

    // ======================================================
    // State layout
    // ======================================================

    py::class_<StateLayout>(m, "StateLayout")

        .def(py::init<>())

        .def("add_channel",
            &StateLayout::add_channel,
            py::arg("name"),
            py::arg("shape"))

        .def("size",
            &StateLayout::size)

        .def("num_channels",
            &StateLayout::num_channels)

        .def("index",
            &StateLayout::index,
            py::arg("channel"),
            py::arg("indices"));

    // ======================================================
    // Subsystem layout
    // ======================================================

    py::class_<SubsystemLayout>(m, "SubsystemLayout")

        .def(py::init(
            [](const std::vector<
                std::pair<std::string, std::size_t>
            >& definitions)
            {
                std::vector<Subsystem> subsystems;

                for (const auto& entry : definitions) {

                    subsystems.push_back({
                        entry.first,
                        entry.second
                    });
                }

                return SubsystemLayout(
                    std::move(subsystems)
                );
            }
        ))

        .def("size",
            &SubsystemLayout::size)

        .def("num_subsystems",
            &SubsystemLayout::num_subsystems)

        .def("axis",
            &SubsystemLayout::axis)

        .def("dimension",
            &SubsystemLayout::dimension)

        .def("index",
            &SubsystemLayout::index)

        .def("coordinates",
            &SubsystemLayout::coordinates)

        .def("subsystems",
            [](const SubsystemLayout& layout)
            {
                std::vector<
                    std::pair<std::string, std::size_t>
                > result;

                for (const auto& subsystem :
                    layout.subsystems()) {

                    result.emplace_back(
                        subsystem.name,
                        subsystem.dimension
                    );
                }

                return result;
            });

    // ======================================================
// Channel mapping
// ======================================================

py::class_<AxisMapping>(m, "AxisMapping")

    .def_static(
        "fixed",
        &AxisMapping::fixed,
        py::arg("index")
    )

    .def_static(
        "continuum",
        &AxisMapping::continuum,
        py::arg("axis"),
        py::arg("offset") = 0
    );


py::class_<ChannelMapping>(m, "ChannelMapping")

    .def(py::init<
        const StateLayout&,
        const SubsystemLayout&
    >())

    .def("add_channel",
         &ChannelMapping::add_channel,
         py::arg("channel"),
         py::arg("axes"))

    .def("embed",
         &ChannelMapping::embed,
         py::arg("psi"))

    .def("target_layout",
         &ChannelMapping::target_layout,
         py::return_value_policy::copy);

    // ======================================================
    // Quantum states
    // ======================================================

    py::class_<ConditionalState>(m, "ConditionalState")

        .def_readonly(
            "amplitudes",
            &ConditionalState::amplitudes
        )

        .def_readonly(
            "retained_population",
            &ConditionalState::retained_population
        );


    m.def(
        "normalize_state",
        &normalize_state,
        py::arg("psi")
    );


    m.def(
        "coefficient_matrix",
        &coefficient_matrix,
        py::arg("psi"),
        py::arg("layout"),
        py::arg("keep")
    );


    m.def(
        "reduced_density_matrix",
        &reduced_density_matrix,
        py::arg("psi"),
        py::arg("layout"),
        py::arg("keep")
    );

    // ======================================================
    // Entanglement result structures
    // ======================================================

    py::class_<BipartitionMeasures>(
        m, "BipartitionMeasures"
    )

        .def_readonly(
            "entropy",
            &BipartitionMeasures::entropy
        )

        .def_readonly(
            "purity",
            &BipartitionMeasures::purity
        )

        .def_readonly(
            "negativity",
            &BipartitionMeasures::negativity
        )

        .def_readonly(
            "log_negativity",
            &BipartitionMeasures::log_negativity
        );


    py::class_<NegativityMeasures>(
        m, "NegativityMeasures"
    )

        .def_readonly(
            "negativity",
            &NegativityMeasures::negativity
        )

        .def_readonly(
            "log_negativity",
            &NegativityMeasures::log_negativity
        );


    py::class_<BipartitionResult>(
        m, "BipartitionResult"
    )

        .def_readonly(
            "keep",
            &BipartitionResult::keep
        )

        .def_readonly(
            "measures",
            &BipartitionResult::measures
        );


    py::class_<MultipartiteMeasures>(
        m, "MultipartiteMeasures"
    )

        .def_readonly(
            "bipartitions",
            &MultipartiteMeasures::bipartitions
        )

        .def_readonly(
            "GME_entropy",
            &MultipartiteMeasures::GME_entropy
        )

        .def_readonly(
            "GME_negativity",
            &MultipartiteMeasures::GME_negativity
        )

        .def_readonly(
            "GME_log_negativity",
            &MultipartiteMeasures::GME_log_negativity
        );

    // ======================================================
    // Entanglement functions
    // ======================================================

    m.def(
        "schmidt_coefficients",
        &schmidt_coefficients,
        py::arg("psi"),
        py::arg("layout"),
        py::arg("keep")
    );

    m.def(
        "density_eigenvalues",
        &density_eigenvalues,
        py::arg("rho")
    );

    m.def(
        "von_neumann_entropy",
        &von_neumann_entropy,
        py::arg("rho")
    );

    m.def(
        "purity",
        &purity,
        py::arg("rho")
    );

    m.def(
        "bipartition_measures",
        &bipartition_measures,
        py::arg("psi"),
        py::arg("layout"),
        py::arg("keep")
    );

    m.def(
        "partial_transpose",
        &partial_transpose,
        py::arg("rho"),
        py::arg("layout"),
        py::arg("transpose")
    );

    m.def(
        "mixed_state_negativity",
        &mixed_state_negativity,
        py::arg("rho"),
        py::arg("layout"),
        py::arg("transpose")
    );

    m.def(
        "multipartite_measures",
        &multipartite_measures,
        py::arg("psi"),
        py::arg("layout")
    );

    // ======================================================
    // Classical correlation result structures
    // ======================================================

    py::class_<MeasurementDistribution>(
        m, "MeasurementDistribution"
    )

        .def_readonly(
            "layout",
            &MeasurementDistribution::layout
        )

        .def_readonly(
            "probabilities",
            &MeasurementDistribution::probabilities
        );


    py::class_<BipartitionInformation>(
        m, "BipartitionInformation"
    )

        .def_readonly(
            "keep",
            &BipartitionInformation::keep
        )

        .def_readonly(
            "mutual_information",
            &BipartitionInformation::mutual_information
        );


    py::class_<ClassicalCorrelations>(
        m, "ClassicalCorrelations"
    )

        .def_readonly(
            "bipartitions",
            &ClassicalCorrelations::bipartitions
        )

        .def_readonly(
            "C_min",
            &ClassicalCorrelations::C_min
        );

    // ======================================================
    // Classical correlation functions
    // ======================================================

    m.def(
        "measurement_probabilities",
        &measurement_probabilities,
        py::arg("psi"),
        py::arg("layout"),
        py::arg("groups") = OutcomeGroups{}
    );

    m.def(
        "mixed_measurement_probabilities",
        &mixed_measurement_probabilities,
        py::arg("rho"),
        py::arg("layout"),
        py::arg("groups") = OutcomeGroups{}
    );

    m.def(
        "probability_marginal",
        &probability_marginal,
        py::arg("distribution"),
        py::arg("keep")
    );

    m.def(
        "shannon_entropy",
        &shannon_entropy,
        py::arg("probabilities")
    );

    m.def(
        "classical_mutual_information",
        &classical_mutual_information,
        py::arg("distribution"),
        py::arg("first"),
        py::arg("second")
    );

    m.def(
        "classical_correlations",
        &classical_correlations,
        py::arg("distribution")
    );
    
    // ======================================================
    // Continuum grids
    // ======================================================

    py::class_<ContinuumGrid>(m, "ContinuumGrid")

        .def(py::init<double, double, std::size_t>(),
            py::arg("minimum"),
            py::arg("maximum"),
            py::arg("points"))

        .def(py::init<std::vector<double>>(),
            py::arg("energies"))

        .def("size",
            &ContinuumGrid::size)

        .def("energy",
            &ContinuumGrid::energy)

        .def("weight",
            &ContinuumGrid::weight)

        .def("energies",
            [](const ContinuumGrid& grid)
            {
                Eigen::VectorXd result(grid.size());

                for (std::size_t i = 0;
                    i < grid.size(); ++i) {

                    result(i) = grid.energy(i);
                }

                return result;
            })

        .def("weights",
            [](const ContinuumGrid& grid)
            {
                Eigen::VectorXd result(grid.size());

                for (std::size_t i = 0;
                    i < grid.size(); ++i) {

                    result(i) = grid.weight(i);
                }

                return result;
            });

    m.def(
        "make_symmetric_log_grid",
        &make_symmetric_log_grid
    );

    // ======================================================
    // Physical system
    // ======================================================

    py::class_<PhysicalSystem>(m, "PhysicalSystem")

        .def(py::init<>())

        .def(py::init<const PhysicalSystem&>())


        // Internal states

        .def("add_state",
            &PhysicalSystem::add_state,
            py::arg("name"),
            py::arg("energy"))

        .def("state_energy",
            &PhysicalSystem::state_energy,
            py::arg("name"))


        // Continua

        .def("add_continuum",
            &PhysicalSystem::add_continuum,
            py::arg("name"),
            py::arg("grid"))

        .def("continuum",
            &PhysicalSystem::continuum,
            py::arg("name"),
            py::return_value_policy::copy)


        // Physical channels

        .def("add_channel",
            &PhysicalSystem::add_channel,
            py::arg("name"),
            py::arg("internal_state") = std::nullopt,
            py::arg("continua") =
                std::vector<std::string>{},
            py::arg("energy_offset") = 0.0)

        .def("build_layout",
            &PhysicalSystem::build_layout)


        // Time-dependent fields

        .def("add_field",
            [](PhysicalSystem& system,
                const std::string& name,
                std::function<Complex(double)> field)
            {
                system.add_field(
                    name,
                    std::move(field)
                );
            },
            py::arg("name"),
            py::arg("field"))

        .def("add_field",
            [](PhysicalSystem& system,
                const std::string& name,
                const LaserPulse& pulse)
            {
                system.add_field(name, pulse);
            },
            py::arg("name"),
            py::arg("pulse"))


        .def("add_field",
            [](PhysicalSystem& system,
                const std::string& name,
                const PulseSequence& sequence)
            {
                system.add_field(name, sequence);
            },
            py::arg("name"),
        py::arg("sequence"))

        // Hermitian interactions

        .def("add_hermitian_interaction",
            &PhysicalSystem::add_hermitian_interaction,
            py::arg("from"),
            py::arg("to"),
            py::arg("strength"),
            py::arg("field_name") = std::nullopt)


        // Directional interactions

        .def("add_directional_interaction",
            &PhysicalSystem::add_directional_interaction,
            py::arg("from"),
            py::arg("to"),
            py::arg("strength"),
            py::arg("decay_rate") = std::nullopt,
            py::arg("field_name") = std::nullopt)


        // Population loss

        .def("add_decay",
            &PhysicalSystem::add_decay,
            py::arg("from"),
            py::arg("rate"),
            py::arg("field_name") = std::nullopt)


        // Energy-dependent Hermitian interactions

        .def(
            "add_energy_dependent_hermitian_interaction",
            &PhysicalSystem::
                add_energy_dependent_hermitian_interaction,
            py::arg("from"),
            py::arg("to"),
            py::arg("coupling"),
            py::arg("field_name") = std::nullopt
        )


        // Energy-dependent directional interactions

        .def(
            "add_energy_dependent_directional_interaction",
            &PhysicalSystem::
                add_energy_dependent_directional_interaction,
            py::arg("from"),
            py::arg("to"),
            py::arg("coupling"),
            py::arg("decay_rate"),
            py::arg("field_name") = std::nullopt
        );

    // ======================================================
    // Populations and spectra
    // ======================================================

    py::class_<ChannelPopulation>(
        m, "ChannelPopulation"
    )

        .def_readonly(
            "name",
            &ChannelPopulation::name
        )

        .def_readonly(
            "population",
            &ChannelPopulation::population
        );


    m.def(
        "channel_population",
        &channel_population,
        py::arg("psi"),
        py::arg("layout"),
        py::arg("channel")
    );


    m.def(
        "calculate_populations",
        &calculate_populations,
        py::arg("psi"),
        py::arg("layout")
    );


    m.def(
        "channel_spectrum",
        &channel_spectrum,
        py::arg("psi"),
        py::arg("layout"),
        py::arg("channel"),
        py::arg("axis"),
        py::arg("grid")
    );

    // ======================================================
    // Propagation methods
    // ======================================================

    py::enum_<PropagationMethod>(m, "PropagationMethod")

        .value("RK4",
            PropagationMethod::RK4)

        .value("Analytical",
            PropagationMethod::Analytical);

    // ======================================================
    // Simulation observables
    // ======================================================

    py::class_<SimulationObservable>(
        m, "SimulationObservable"
    )

        .def_readonly(
            "name",
            &SimulationObservable::name
        )

        .def_readonly(
            "stride",
            &SimulationObservable::stride
        )

        .def_readonly(
            "columns",
            &SimulationObservable::columns
        )

        .def_readwrite(
            "include_boundaries",
            &SimulationObservable::include_boundaries
        );


    py::class_<ObservableResult>(
        m, "ObservableResult"
    )

        .def_readonly(
            "times",
            &ObservableResult::times
        )

        .def_readonly(
            "values",
            &ObservableResult::values
        )

        .def_readonly(
            "columns",
            &ObservableResult::columns
        )

        .def(
            "column",
            [](const ObservableResult& result,
            const std::string& name)
            {
                const auto it = std::find(
                    result.columns.begin(),
                    result.columns.end(),
                    name
                );

                if (it == result.columns.end()) {

                    throw py::key_error(name);
                }

                const auto index =
                    static_cast<Eigen::Index>(
                        it - result.columns.begin()
                    );

                Eigen::VectorXd values(
                    result.values.size()
                );

                for (std::size_t i = 0;
                    i < result.values.size();
                    ++i) {

                    values(i) =
                        result.values[i](index);
                }

                return values;
            },
            py::arg("name")
        );

    m.def(
        "ChannelSpectrumObservable",
        &make_channel_spectrum_observable,
        py::arg("name"),
        py::arg("channel"),
        py::arg("axis"),
        py::arg("grid"),
        py::arg("stride") = 1
    );


    m.def(
        "EntanglementObservable",
        &make_entanglement_observable,
        py::arg("mapping"),
        py::arg("stride") = 1,
        py::arg("min_population") = 1e-15,
        py::arg("name") = "entanglement"
    );


    m.def(
        "ClassicalCorrelationObservable",
        &make_classical_correlation_observable,
        py::arg("mapping"),
        py::arg("groups") = OutcomeGroups{},
        py::arg("stride") = 1,
        py::arg("min_population") = 1e-15,
        py::arg("name") = "classical_correlations"
    );

    m.def(
        "ContinuumSpectrumObservable",
        &make_continuum_spectrum_observable,
        py::arg("system"),
        py::arg("continuum"),
        py::arg("stride") = 1,
        py::arg("name") = ""
    );

    // ======================================================
    // Custom Python observables
    // ======================================================

    m.def(
        "CustomObservable",

        [](const std::string& name,
        py::function callback,
        std::vector<std::string> columns,
        std::size_t stride,
        bool include_boundaries)
        {
            return SimulationObservable{

                name,

                [callback = std::move(callback)](
                    double t,
                    const StateVector& state,
                    const StateLayout& layout)
                    -> Eigen::VectorXd
                {
                    py::object result = callback(
                        t,

                        py::cast(
                            StateVector(state),
                            py::return_value_policy::move
                        ),

                        py::cast(
                            StateLayout(layout),
                            py::return_value_policy::move
                        )
                    );

                    return result.cast<Eigen::VectorXd>();
                },

                stride,

                std::move(columns),

                include_boundaries,

                {}
            };
        },

        py::arg("name"),

        py::arg("callback"),

        py::arg("columns") =
            std::vector<std::string>{},

        py::arg("stride") = 1,

        py::arg("include_boundaries") = true
    );

    // ======================================================
    // Simulation results
    // ======================================================

    py::class_<SimulationResult>(m, "SimulationResult")

        .def_readonly(
            "layout",
            &SimulationResult::layout
        )

        .def_readonly(
            "times",
            &SimulationResult::times
        )

        .def_readonly(
            "populations",
            &SimulationResult::populations
        )

        .def_readonly(
            "wavefunctions",
            &SimulationResult::wavefunctions
        )

        .def_readonly(
            "final_state",
            &SimulationResult::final_state
        )

        .def_readonly(
            "observables",
            &SimulationResult::observables
        )

        .def(
            "observable",
            [](const SimulationResult& result,
            const std::string& name)
            -> const ObservableResult&
            {
                return result.observables.at(name);
            },
            py::arg("name"),
            py::return_value_policy::reference_internal
        );

    // ======================================================
    // Simulation
    // ======================================================

    py::class_<Simulation>(m, "Simulation")

        .def(py::init<PhysicalSystem>(),
            py::arg("system"))


        // Initial states

        .def("set_initial_state",
            &Simulation::set_initial_state,
            py::arg("channel"),
            py::arg("indices") =
                std::vector<std::size_t>{})

        .def("set_initial_wavefunction",
            &Simulation::set_initial_wavefunction,
            py::arg("psi"))


        // Initial continuum wave packets

        .def("make_channel_wavepacket",
            &Simulation::make_channel_wavepacket,
            py::arg("channel"),
            py::arg("amplitude"),
            py::arg("population") = 1.0)

        .def("set_initial_wavepacket",
            &Simulation::set_initial_wavepacket,
            py::arg("channel"),
            py::arg("amplitude"),
            py::arg("population") = 1.0)


        // Single-stage propagation

        .def("set_time_interval",
            &Simulation::set_time_interval,
            py::arg("start"),
            py::arg("end"))

        .def("set_time_step",
            &Simulation::set_time_step,
            py::arg("dt"))


        // Multistage propagation

        .def("add_stage",
            [](Simulation& simulation,
                PhysicalSystem system,
                double start,
                double end,
                PropagationMethod method,
                double dt)
            {
                simulation.add_stage(
                    std::move(system),
                    start,
                    end,
                    method,
                    dt
                );
            },
            py::arg("system"),
            py::arg("start"),
            py::arg("end"),
            py::arg("method"),
            py::arg("dt") = 0.0)

        .def("add_uniform_rk4_stage",
            &Simulation::add_uniform_rk4_stage,
            py::arg("system"),
            py::arg("start"),
            py::arg("end"),
            py::arg("steps"))


        // Observations

        .def("set_observation_times",
            &Simulation::set_observation_times,
            py::arg("times"))

        .def("set_store_wavefunctions",
            &Simulation::set_store_wavefunctions,
            py::arg("enabled"))


        // Python observers

        .def("add_observer",
            [](Simulation& simulation,
                py::function callback)
            {
                simulation.add_observer(
                    [callback = std::move(callback)](
                        double t,
                        const StateVector& state,
                        const StateLayout& layout)
                    {
                        callback(
                            t,
                            py::cast(
                                StateVector(state),
                                py::return_value_policy::move
                            ),
                            py::cast(
                                StateLayout(layout),
                                py::return_value_policy::move
                            )
                        );
                    }
                );
            },
            py::arg("callback"))

        .def("clear_observers",
            &Simulation::clear_observers)

        .def(
            "add_observable",
            &Simulation::add_observable,
            py::arg("observable")
        )

        .def(
            "clear_observables",
            &Simulation::clear_observables
        )


        // Execute simulation

        .def("run",
            &Simulation::run);

    // ======================================================
    // Physical units
    // ======================================================

    auto units_module = m.def_submodule(
        "units",
        "Physical constants and unit conversions"
    );

    units_module.attr("atomic_time_to_fs") =
        units::atomic_time_to_fs;

    units_module.def(
        "fs_to_au",
        &units::fs_to_au,
        py::arg("time_fs")
    );

    units_module.def(
        "au_to_fs",
        &units::au_to_fs,
        py::arg("time_au")
    );

    // ======================================================
    // Laser pulses
    // ======================================================

    py::enum_<PulseShape>(m, "PulseShape")

        .value("FlatTop",
            PulseShape::FlatTop)

        .value("Gaussian",
            PulseShape::Gaussian)

        .value("SuperGaussian",
            PulseShape::SuperGaussian);
 
    py::class_<LaserPulse>(m, "LaserPulse")

    .def(
        py::init<PulseShape, double, double, double>(),
        py::arg("shape"),
        py::arg("E0"),
        py::arg("t0"),
        py::arg("tau")
    )

    .def(
        py::init<PulseShape, double, double, double, double>(),
        py::arg("shape"),
        py::arg("E0"),
        py::arg("t0"),
        py::arg("tau"),
        py::arg("order")
    )

    .def("envelope",
         &LaserPulse::envelope,
         py::arg("t"))

    .def("field_envelope",
         &LaserPulse::field_envelope,
         py::arg("t"));
    
    // ======================================================
    // Pulse sequences
    // ======================================================

    py::class_<PulseSequence>(m, "PulseSequence")

        .def(py::init<>())

        .def("add_pulse",
            &PulseSequence::add_pulse,
            py::arg("pulse"),
            py::arg("phase") = 0.0)

        .def("field_envelope",
            &PulseSequence::field_envelope,
            py::arg("t"))

        .def("complex_envelope",
            &PulseSequence::complex_envelope,
            py::arg("t"));

    
        
}