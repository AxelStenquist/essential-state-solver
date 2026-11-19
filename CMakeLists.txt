cmake_minimum_required(VERSION 3.20)

project(EssentialStateSolver VERSION 0.1.0 LANGUAGES CXX)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Reusable numerical library
add_library(essential_state_core
    src/propagator.cpp
    src/hamiltonian.cpp
    src/hamiltonian_builder.cpp
    src/laser_pulse.cpp
    src/pulse_sequence.cpp
)

target_sources(essential_state_core
    PRIVATE
        src/time_dependent_sparse_hamiltonian.cpp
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

endif()