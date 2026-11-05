cmake_minimum_required(VERSION 3.20)

project(EssentialStateSolver VERSION 0.1.0 LANGUAGES CXX)

# Reusable numerical library
add_library(essential_state_core
    src/propagator.cpp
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
    add_executable(test_propagator tests/test_propagator.cpp)

    target_link_libraries(test_propagator PRIVATE essential_state_core)

    add_test(NAME euler_one_step COMMAND test_propagator)
endif()