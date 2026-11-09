
#pragma once

#include "hamiltonian.hpp"

#include <cstddef>

class HamiltonianBuilder
{
public:
    // Constructor
    explicit HamiltonianBuilder(std::size_t N);

    // Add an energy to a diagonal element
    void add_energy(std::size_t state, double energy);

    // Add a Hermitian Rabi coupling
    void add_rabi_coupling(
        std::size_t i, std::size_t j, double Omega);

    // Add a directional coupling: from -> to
    void add_directional_coupling(
        std::size_t from, std::size_t to, Complex V);

    // Add a non-Hermitian decay term -i Gamma/2
    void add_decay(std::size_t state, double Gamma);

    // Return the constructed Hamiltonian
    Hamiltonian build() const;

private:
    Hamiltonian H_;

    void check_state(std::size_t state) const;
};
