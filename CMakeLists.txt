cmake_minimum_required(VERSION 3.20)

project(EssentialStateSolver VERSION 0.1.0 LANGUAGES CXX)

# Reusable numerical library
add_library(essential_state_core
    src/propagator.cpp
    src/hamiltonian.cpp
    src/hamiltonian_builder.cpp
    src/laser_pulse.cpp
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

endif()