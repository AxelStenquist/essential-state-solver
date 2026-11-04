cmake_minimum_required(VERSION 3.20)

project(EssentialStateSolver VERSION 0.1.0 LANGUAGES CXX)

add_executable(solver 
    src/main.cpp
    src/propagator.cpp
)

target_include_directories(solver PRIVATE include)

target_compile_features(solver PRIVATE cxx_std_17)

target_compile_options(solver PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)
