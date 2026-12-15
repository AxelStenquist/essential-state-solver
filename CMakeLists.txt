cmake_minimum_required(VERSION 3.20)

project(EssentialStateSolver VERSION 1.0.0 LANGUAGES CXX)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Reusable numerical library
add_library(essential_state_core
    src/propagator.cpp
    src/hamiltonian.cpp
    src/hamiltonian_builder.cpp
    src/laser_pulse.cpp
    src/pulse_sequence.cpp
    src/state_layout.cpp
    src/observables.cpp
    src/physical_system.cpp
    src/system_hamiltonian.cpp
    src/simulation.cpp
    src/analytical_propagator.cpp
    src/subsystem_layout.cpp
    src/channel_mapping.cpp
    src/quantum_state.cpp
    src/entanglement.cpp
    src/correlations.cpp
)

target_sources(essential_state_core
    PRIVATE
        src/time_dependent_sparse_hamiltonian.cpp
)

target_sources(essential_state_core
    PRIVATE src/continuum_grid.cpp
)

target_sources(essential_state_core
    PRIVATE src/field_free_propagator.cpp
)

target_sources(essential_state_core
    PRIVATE src/grid_factory.cpp
)

target_link_libraries(essential_state_core
    PUBLIC Eigen3::Eigen
)



target_include_directories(essential_state_core PUBLIC include)

target_compile_features(essential_state_core PUBLIC cxx_std_17)

target_compile_options(essential_state_core PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# Main simulation executable 
add_executable(solver src/main.cpp) 

target_link_libraries(solver PRIVATE essential_state_core)

target_compile_options(solver PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

### BENCHMARK EXECUTABLES

add_executable(benchmark_rk4
    benchmarks/benchmark_rk4.cpp
)

target_link_libraries(benchmark_rk4
    PRIVATE essential_state_core
)

add_executable(benchmark_sparse
    benchmarks/benchmark_sparse.cpp
)

target_link_libraries(benchmark_sparse
    PRIVATE essential_state_core
)

add_executable(benchmark_time_dependent_sparse
    benchmarks/benchmark_time_dependent_sparse.cpp
)

target_link_libraries(benchmark_time_dependent_sparse
    PRIVATE essential_state_core
)

### EXAMPLE EXECUTABLES

# Executable two pulse example
add_executable(two_pulse_demo examples/two_pulse.cpp)

target_link_libraries(two_pulse_demo PRIVATE essential_state_core)

# Executable delay (phase) scan example
add_executable(delay_scan examples/delay_scan.cpp)

target_link_libraries(delay_scan PRIVATE essential_state_core)

# Executable eigen example
add_executable(eigen_demo examples/eigen_demo.cpp)

target_link_libraries(eigen_demo
    PRIVATE Eigen3::Eigen
)

# Three state coupling with phase
add_executable(three_state_phase_scan
    examples/three_state_phase_scan.cpp
)

target_link_libraries(three_state_phase_scan
    PRIVATE essential_state_core
)

# Hermitian ionization
add_executable(ionization_demo
    examples/ionization_demo.cpp
)

target_link_libraries(ionization_demo
    PRIVATE essential_state_core
)

# Non-hermithian ionization example 
add_executable(nonhermitian_ionization
    examples/nonhermitian_ionization.cpp
)

target_link_libraries(nonhermitian_ionization
    PRIVATE essential_state_core
)

# Example: ionisation followed by strong coupling
add_executable(electron_ion_demo
    examples/electron_ion_demo.cpp
)

target_link_libraries(electron_ion_demo
    PRIVATE essential_state_core
)

# Example ionisation Rabi Sp. Rabi 5x5 Hamiltonian
add_executable(electron_ion_photon_demo
    examples/electron_ion_photon_demo.cpp
)

target_link_libraries(electron_ion_photon_demo
    PRIVATE essential_state_core
)

# Helium implementation 5x5 
add_executable(helium_demo
    examples/helium_demo.cpp
)

target_link_libraries(helium_demo
    PRIVATE essential_state_core
)

# Automated testing 
include(CTest)

if(BUILD_TESTING)

    # Test one Euler step
    add_executable(test_propagator tests/test_propagator.cpp)

    target_link_libraries(test_propagator PRIVATE essential_state_core)

    add_test(NAME euler_one_step COMMAND test_propagator)

    # Test final Rabi populations
    add_executable(test_rabi_oscillation tests/test_rabi_oscillation.cpp)

    target_link_libraries(test_rabi_oscillation PRIVATE essential_state_core)

    add_test(NAME rabi_oscillation COMMAND test_rabi_oscillation)

    # Test rk4 final Rabi amplitudes
    add_executable(test_rk4 tests/test_rk4.cpp)

    target_link_libraries(test_rk4 PRIVATE essential_state_core)

    add_test(NAME rk4_rabi_oscillation COMMAND test_rk4)

    # Test Hamiltonian
    add_executable(test_hamiltonian tests/test_hamiltonian.cpp)

    target_link_libraries(test_hamiltonian PRIVATE essential_state_core)

    add_test(NAME hamiltonian_multiplication COMMAND test_hamiltonian)

    # Test general rk4 
    add_executable(test_general_rk4 tests/test_general_rk4.cpp)

    target_link_libraries(test_general_rk4 PRIVATE essential_state_core)
    
    add_test(NAME general_rk4 COMMAND test_general_rk4)

    # Test time dependent hamiltonian RK4
    add_executable(test_time_dependent tests/test_time_dependent.cpp)

    target_link_libraries(test_time_dependent PRIVATE essential_state_core)

    add_test(NAME time_dependent_rk4 COMMAND test_time_dependent)

    # Test hamiltonian builder inputs vs constructed expected
    add_executable(test_hamiltonian_builder tests/test_hamiltonian_builder.cpp)

    target_link_libraries(test_hamiltonian_builder PRIVATE essential_state_core)

    add_test(NAME hamiltonian_builder COMMAND test_hamiltonian_builder)

    # Test laser pulse 
    add_executable(test_laser_pulse tests/test_laser_pulse.cpp)

    target_link_libraries(test_laser_pulse
        PRIVATE essential_state_core
    )

    add_test(NAME laser_pulse COMMAND test_laser_pulse)

    # Test Gaussian pulse propagation of the two level system
    add_executable(test_gaussian_rabi
    tests/test_gaussian_rabi.cpp
    )

    target_link_libraries(test_gaussian_rabi
        PRIVATE essential_state_core
    )

    add_test(
        NAME gaussian_rabi
        COMMAND test_gaussian_rabi
    )

    # Two pulse test 
    add_executable(test_two_pulses
        tests/test_two_pulses.cpp
    )

    target_link_libraries(test_two_pulses
        PRIVATE essential_state_core
    )

    add_test(
        NAME two_pulses
        COMMAND test_two_pulses
    )

    # Test two pulses with three phase differences 
    add_executable(test_pulse_phase
        tests/test_pulse_phase.cpp
    )

    target_link_libraries(test_pulse_phase
        PRIVATE essential_state_core
    )

    add_test(
        NAME pulse_phase
        COMMAND test_pulse_phase
    )

    # Test delay scan Ramsey population at two phases
    add_executable(test_delay_scan
        tests/test_delay_scan.cpp
    )

    target_link_libraries(test_delay_scan
        PRIVATE essential_state_core
    )

    add_test(
        NAME delay_interference
        COMMAND test_delay_scan
    )

    # Test that dense vs sparce matrix gives the same state after propagation 
    add_executable(test_sparse_rk4
        tests/test_sparse_rk4.cpp
    )

    target_link_libraries(test_sparse_rk4
        PRIVATE essential_state_core
    )

    add_test(
        NAME sparse_rk4
        COMMAND test_sparse_rk4
    )

    # Test that dense vs sparce matrix gives the same state after propagation for a time dependent Hamiltonian
    add_executable(test_sparse_time_dependent
        tests/test_sparse_time_dependent.cpp
    )

    target_link_libraries(test_sparse_time_dependent
        PRIVATE essential_state_core
    )

    add_test(
        NAME sparse_time_dependent
        COMMAND test_sparse_time_dependent
    )

    # Test time dependent multipulse sparse hamiltonian setup for 3 level system
    add_executable(test_general_time_dependent
        tests/test_general_time_dependent.cpp
    )

    target_link_libraries(test_general_time_dependent
        PRIVATE essential_state_core
    )

    add_test(
        NAME general_time_dependent
        COMMAND test_general_time_dependent
    )

    # Test complex rabi coupling 
    add_executable(test_complex_coupling
        tests/test_complex_coupling.cpp
    )

    target_link_libraries(test_complex_coupling
        PRIVATE essential_state_core
    )

    add_test(
        NAME complex_coupling
        COMMAND test_complex_coupling
    )

    # Test three state phase scan
    add_executable(test_three_state_phase
        tests/test_three_state_phase.cpp
    )

    target_link_libraries(test_three_state_phase
        PRIVATE essential_state_core
    )

    add_test(
        NAME three_state_phase
        COMMAND test_three_state_phase
    )

    # Test invariance under phase transfromation
    add_executable(test_basis_phase_invariance
        tests/test_basis_phase_invariance.cpp
    )

    target_link_libraries(test_basis_phase_invariance
        PRIVATE essential_state_core
    )

    add_test(
        NAME basis_phase_invariance
        COMMAND test_basis_phase_invariance
    )

    # Test non-hermitian directional coupling 
    add_executable(test_nonhermitian
        tests/test_nonhermitian.cpp
    )

    target_link_libraries(test_nonhermitian
        PRIVATE essential_state_core
    )

    add_test(
        NAME nonhermitian_dynamics
        COMMAND test_nonhermitian
    )

    # Test continuum grid by integral of a constant
    add_executable(test_continuum_grid
        tests/test_continuum_grid.cpp
    )

    target_link_libraries(test_continuum_grid
        PRIVATE essential_state_core
    )

    add_test(
        NAME continuum_grid
        COMMAND test_continuum_grid
    )

    # Test depeltion in time-dependent ionization
    add_executable(test_analytical_depletion
        tests/test_analytical_depletion.cpp
    )

    target_link_libraries(test_analytical_depletion
        PRIVATE essential_state_core
    )

    add_test(
        NAME analytical_depletion
        COMMAND test_analytical_depletion
    )

    # Test comparison of ionization methods
    add_executable(test_ionization_models
        tests/test_ionization_models.cpp
    )

    target_link_libraries(test_ionization_models
        PRIVATE essential_state_core
    )

    add_test(
        NAME ionization_models
        COMMAND test_ionization_models
    )

    # Test ionization + Rabi against analytical
    add_executable(test_electron_ion_analytical
        tests/test_electron_ion_analytical.cpp
    )

    target_link_libraries(test_electron_ion_analytical
        PRIVATE essential_state_core
    )

    add_test(
        NAME electron_ion_analytical
        COMMAND test_electron_ion_analytical
    )

    # Test continuum structure construction
    add_executable(test_continuum_layout
        tests/test_continuum_layout.cpp
    )

    target_link_libraries(test_continuum_layout
        PRIVATE essential_state_core
    )

    add_test(
        NAME continuum_layout
        COMMAND test_continuum_layout
    )
    
    # Test field free propagation of an initially populated 5 state system
    add_executable(test_field_free_propagator
        tests/test_field_free_propagator.cpp
    )

    target_link_libraries(test_field_free_propagator
        PRIVATE essential_state_core
    )

    add_test(
        NAME field_free_propagator
        COMMAND test_field_free_propagator
    )

    # Test nonuniform grid integration
    add_executable(test_nonuniform_grid
        tests/test_nonuniform_grid.cpp
    )

    target_link_libraries(test_nonuniform_grid
        PRIVATE essential_state_core
    )

    add_test(
        NAME nonuniform_grid
        COMMAND test_nonuniform_grid
    )

    # Test logarithmic stepwise grid
    add_executable(test_logarithmic_grid
        tests/test_logarithmic_grid.cpp
    )

    target_link_libraries(test_logarithmic_grid
        PRIVATE essential_state_core
    )

    add_test(
        NAME logarithmic_grid
        COMMAND test_logarithmic_grid
    )

    # Analytical fluoresence test, initialize in excited state
    add_executable(test_analytical_fluorescence
        tests/test_analytical_fluorescence.cpp
    )

    target_link_libraries(test_analytical_fluorescence
        PRIVATE essential_state_core
    )

    add_test(
        NAME analytical_fluorescence
        COMMAND test_analytical_fluorescence
    )

    # Test state layout through the construction of several example states
    add_executable(
        test_state_layout
        tests/test_state_layout.cpp
    )

    target_link_libraries(
        test_state_layout
        PRIVATE essential_state_core
    )

    add_test(
        NAME state_layout
        COMMAND test_state_layout
    )

    # Test observables as the population of different states
    add_executable(
        test_observables
        tests/test_observables.cpp
    )

    target_link_libraries(
        test_observables
        PRIVATE essential_state_core
    )

    add_test(
        NAME observables
        COMMAND test_observables
    )

    # Test physical system class 
    add_executable(
        test_physical_system
        tests/test_physical_system.cpp
    )

    target_link_libraries(
        test_physical_system
        PRIVATE essential_state_core
    )

    add_test(
        NAME physical_system
        COMMAND test_physical_system
    )

    # Test automatic free Hamiltonian construction from physical system
    add_executable(
        test_system_hamiltonian
        tests/test_system_hamiltonian.cpp
    )

    target_link_libraries(
        test_system_hamiltonian
        PRIVATE essential_state_core
    )

    add_test(
        NAME system_hamiltonian
        COMMAND test_system_hamiltonian
    )

    # Test simulation implementation with example cases
    add_executable(
        test_simulation
        tests/test_simulation.cpp
    )

    target_link_libraries(
        test_simulation
        PRIVATE essential_state_core
    )

    add_test(
        NAME simulation
        COMMAND test_simulation
    )

    # Test analytical propagation simulation implementation
    add_executable(
        test_analytical_propagator
        tests/test_analytical_propagator.cpp
    )

    target_link_libraries(
        test_analytical_propagator
        PRIVATE essential_state_core
    )

    add_test(
        NAME analytical_propagator
        COMMAND test_analytical_propagator
    )

    # Test subsystem structuring 
    add_executable(
        test_subsystem_layout
        tests/test_subsystem_layout.cpp
    )

    target_link_libraries(
        test_subsystem_layout
        PRIVATE essential_state_core
    )

    add_test(
        NAME subsystem_layout
        COMMAND test_subsystem_layout
    )

    # Test channel mapping into subsystem layout
    add_executable(
        test_channel_mapping
        tests/test_channel_mapping.cpp
    )

    target_link_libraries(
        test_channel_mapping
        PRIVATE essential_state_core
    )

    add_test(
        NAME channel_mapping
        COMMAND test_channel_mapping
    )

    # Test quantum state normaisation and reduced density matrix formation
    add_executable(
        test_quantum_state
        tests/test_quantum_state.cpp
    )

    target_link_libraries(
        test_quantum_state
        PRIVATE essential_state_core
    )

    add_test(
        NAME quantum_state
        COMMAND test_quantum_state
    )

    # Test C++ entanglement implementation
    add_executable(
        test_entanglement
        tests/test_entanglement.cpp
    )

    target_link_libraries(
        test_entanglement
        PRIVATE essential_state_core
    )

    add_test(
        NAME entanglement
        COMMAND test_entanglement
    )

    # Test classical correlation C++ implementation
    add_executable(
        test_correlations
        tests/test_correlations.cpp
    )

    target_link_libraries(
        test_correlations
        PRIVATE essential_state_core
    )

    add_test(
        NAME correlations
        COMMAND test_correlations
    )

endif()

# ======================================================
# Optional Python interface
# ======================================================

option(
    BUILD_PYTHON_BINDINGS
    "Build the Python interface"
    OFF
)

if(BUILD_PYTHON_BINDINGS)

    set(PYBIND11_FINDPYTHON ON)

    find_package(
        Python
        COMPONENTS Interpreter Development.Module
        REQUIRED
    )

    find_package(pybind11 CONFIG REQUIRED)


    set_target_properties(
        essential_state_core
        PROPERTIES
        POSITION_INDEPENDENT_CODE ON
    )


    pybind11_add_module(
        essential_state
        NO_EXTRAS
        bindings/python_bindings.cpp
    )


    target_link_libraries(
        essential_state
        PRIVATE essential_state_core
    )

    add_test(
        NAME python_bindings
        COMMAND
            ${CMAKE_COMMAND} -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:essential_state>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_bindings.py"
    )

endif()