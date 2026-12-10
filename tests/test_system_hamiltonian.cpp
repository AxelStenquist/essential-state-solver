#include "system_hamiltonian.hpp"
#include "laser_pulse.hpp"
#include "pulse_sequence.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <limits>


void require(bool condition)
{
    if (!condition) {
        throw std::runtime_error(
            "System Hamiltonian test failed"
        );
    }
}


void require_close(
    double actual,
    double expected,
    double tolerance = 1e-12)
{
    require(
        std::abs(actual - expected) < tolerance
    );
}


int main()
{
    PhysicalSystem system;

    system.add_state("g", 0.0);
    system.add_state("a", 1.0);
    system.add_state("b", 2.5);

    ContinuumGrid electron1(
        std::vector<double>{0.0, 0.5, 1.0}
    );

    ContinuumGrid electron2(
        std::vector<double>{0.0, 0.2, 0.8, 1.5}
    );

    system.add_continuum("electron_1", electron1);
    system.add_continuum("electron_2", electron2);

    system.add_channel("g", "g", {});

    system.add_channel(
        "alpha", "a", {"electron_1"}
    );

    system.add_channel(
        "beta", "b", {"electron_1"}
    );

    system.add_channel(
        "eta",
        std::nullopt,
        {"electron_1", "electron_2"},
        3.0
    );

    const auto layout = system.build_layout();


    // Test 1: Automatic diagonal energies

    const auto energies =
        build_diagonal_energies(system);

    require(energies.size() == 19);

    const std::vector<double> expected = {

        // Neutral
        0.0,

        // Alpha
        1.0, 1.5, 2.0,

        // Beta
        2.5, 3.0, 3.5,

        // Eta
        3.0, 3.2, 3.8, 4.5,
        3.5, 3.7, 4.3, 5.0,
        4.0, 4.2, 4.8, 5.5
    };

    for (std::size_t k = 0;
         k < expected.size(); ++k) {

        require_close(
            energies(k), expected[k]
        );
    }

    std::cout << "Diagonal energies: PASSED\n";


    // Test 2: Sparse Hamiltonian construction

    const auto H0 =
        build_free_hamiltonian(system);

    require(H0.rows() == 19);
    require(H0.cols() == 19);

    // One diagonal energy is zero
    require(H0.nonZeros() == 18);

    require(H0.isCompressed());

    std::cout
        << "Sparse Hamiltonian construction: PASSED\n";


    // Test 3: Verify every matrix element

    for (Eigen::Index i = 0;
         i < H0.rows(); ++i) {

        for (Eigen::Index j = 0;
             j < H0.cols(); ++j) {

            const double expected_value =
                (i == j) ? energies(i) : 0.0;

            require_close(
                H0.coeff(i, j).real(),
                expected_value
            );

            require_close(
                H0.coeff(i, j).imag(),
                0.0
            );
        }
    }

    std::cout
        << "Hamiltonian matrix elements: PASSED\n";


    // Test 4: Action on a complex wavefunction

    StateVector psi =
        StateVector::Zero(layout.size());

    const auto ia =
        layout.index("alpha", {1});

    const auto ie =
        layout.index("eta", {1, 2});

    psi(ia) = Complex(0.3, 0.4);
    psi(ie) = Complex(0.1, -0.2);

    const StateVector result = H0 * psi;

    StateVector reference =
        StateVector::Zero(layout.size());

    reference(ia) = 1.5 * psi(ia);
    reference(ie) = 4.3 * psi(ie);

    require_close(
        (result - reference).norm(),
        0.0
    );

    std::cout
        << "Hamiltonian-vector multiplication: PASSED\n";


    // Test 5: Reject an empty physical system

    bool rejected = false;

    try {
        PhysicalSystem empty;
        build_free_hamiltonian(empty);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected);

    std::cout
        << "Empty system validation: PASSED\n";


    // Test 6: Photoionization

    {
        const Complex z(0.4, 0.2);

        const auto V = build_channel_coupling(
            system,
            "g", "alpha",
            z,
            CouplingDirection::Directional
        );

        const auto ig = layout.index("g", {});

        require(V.nonZeros() == 3);

        for (std::size_t i = 0; i < 3; ++i) {

            const auto ia =
                layout.index("alpha", {i});

            const Complex expected =
                z * std::sqrt(electron1.weight(i));

            require_close(
                std::abs(V.coeff(ia, ig) - expected),
                0.0
            );

            require_close(
                std::abs(V.coeff(ig, ia)),
                0.0
            );
        }

        // No decay at this low level
        require_close(
            std::abs(V.coeff(ig, ig)),
            0.0
        );

        std::cout << "Photoionization coupling: PASSED\n";
    }    

    // Test 7: Ionic excitation

    {
        const Complex z(0.3, -0.2);

        const auto V = build_channel_coupling(
            system,
            "alpha", "beta",
            z,
            CouplingDirection::Hermitian
        );

        require(V.nonZeros() == 6);

        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {

                const auto ia =
                    layout.index("alpha", {i});

                const auto ib =
                    layout.index("beta", {j});

                const Complex expected =
                    (i == j) ? z : Complex(0.0, 0.0);

                require_close(
                    std::abs(
                        V.coeff(ib, ia) - expected
                    ),
                    0.0
                );

                require_close(
                    std::abs(
                        V.coeff(ia, ib)
                        - std::conj(expected)
                    ),
                    0.0
                );
            }
        }

        std::cout << "Ionic excitation coupling: PASSED\n";
    }

    // Test 8: Sequential double ionization

    {
        const Complex z(0.5, 0.1);

        const auto V = build_channel_coupling(
            system,
            "alpha", "eta",
            z,
            CouplingDirection::Directional
        );

        require(V.nonZeros() == 12);

        for (std::size_t k = 0; k < 3; ++k) {

            const auto ia =
                layout.index("alpha", {k});

            for (std::size_t i = 0; i < 3; ++i) {
                for (std::size_t j = 0; j < 4; ++j) {

                    const auto ie =
                        layout.index("eta", {i, j});

                    const Complex expected =
                        (i == k)
                        ? z * std::sqrt(electron2.weight(j))
                        : Complex(0.0, 0.0);

                    require_close(
                        std::abs(
                            V.coeff(ie, ia) - expected
                        ),
                        0.0
                    );

                    require_close(
                        std::abs(V.coeff(ia, ie)),
                        0.0
                    );
                }
            }
        }

        std::cout
            << "Sequential double ionization: PASSED\n";
    }

    // Test 9: Direct double ionization

    {
        const Complex z(0.2, 0.1);

        const auto V = build_channel_coupling(
            system,
            "g", "eta",
            z,
            CouplingDirection::Hermitian
        );

        require(V.nonZeros() == 24);

        const auto ig = layout.index("g", {});

        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {

                const auto ie =
                    layout.index("eta", {i, j});

                const Complex expected =
                    z * std::sqrt(
                        electron1.weight(i)
                        * electron2.weight(j)
                    );

                require_close(
                    std::abs(
                        V.coeff(ie, ig) - expected
                    ),
                    0.0
                );

                require_close(
                    std::abs(
                        V.coeff(ig, ie)
                        - std::conj(expected)
                    ),
                    0.0
                );
            }
        }

        std::cout
            << "Direct double ionization: PASSED\n";
    }

    // Test 10: Continuum removal

    {
        const Complex z(0.3, 0.2);

        const auto V = build_channel_coupling(
            system,
            "eta", "alpha",
            z,
            CouplingDirection::Directional
        );

        require(V.nonZeros() == 12);

        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {

                const auto ia =
                    layout.index("alpha", {i});

                const auto ie =
                    layout.index("eta", {i, j});

                const Complex expected =
                    z * std::sqrt(electron2.weight(j));

                require_close(
                    std::abs(
                        V.coeff(ia, ie) - expected
                    ),
                    0.0
                );

                require_close(
                    std::abs(V.coeff(ie, ia)),
                    0.0
                );
            }
        }

        std::cout << "Continuum removal: PASSED\n";
    }

    // Test 11: Reordered continuum axes

    {
        PhysicalSystem reordered = system;

        reordered.add_channel(
            "eta_reversed",
            std::nullopt,
            {"electron_2", "electron_1"},
            3.0
        );

        const auto new_layout =
            reordered.build_layout();

        const auto V = build_channel_coupling(
            reordered,
            "eta", "eta_reversed",
            Complex(0.5, 0.0),
            CouplingDirection::Hermitian
        );

        require(V.nonZeros() == 24);

        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {

                const auto source =
                    new_layout.index("eta", {i, j});

                const auto target =
                    new_layout.index(
                        "eta_reversed", {j, i}
                    );

                require_close(
                    std::abs(
                        V.coeff(target, source) - 0.5
                    ),
                    0.0
                );

                require_close(
                    std::abs(
                        V.coeff(source, target) - 0.5
                    ),
                    0.0
                );
            }
        }

        std::cout << "Reordered continuum axes: PASSED\n";
    }

    // Test 12: Discrete excitation

    {
        PhysicalSystem discrete;

        discrete.add_state("g", 0.0);
        discrete.add_state("e", 1.5);

        discrete.add_channel("g", "g", {});
        discrete.add_channel("e", "e", {});

        const Complex z(0.4, 0.2);

        const auto V = build_channel_coupling(
            discrete,
            "g", "e",
            z,
            CouplingDirection::Hermitian
        );

        require(V.rows() == 2);
        require(V.cols() == 2);
        require(V.nonZeros() == 2);

        require_close(
            std::abs(V.coeff(1, 0) - z),
            0.0
        );

        require_close(
            std::abs(V.coeff(0, 1) - std::conj(z)),
            0.0
        );

        std::cout << "Discrete excitation: PASSED\n";
    }

    // Test 13: Channel decay

    {
        const double rate = 0.04;

        const auto D = build_channel_decay(
            system, "eta", rate
        );

        require(D.nonZeros() == 12);

        const auto& channel =
            layout.channel("eta");

        for (Eigen::Index k = 0;
            k < D.rows(); ++k) {

            const auto index =
                static_cast<std::size_t>(k);

            const bool in_channel =
                index >= channel.offset &&
                index < channel.offset + channel.size;

            const Complex expected =
                in_channel
                ? Complex(0.0, -rate / 2.0)
                : Complex(0.0, 0.0);

            require_close(
                std::abs(D.coeff(k, k) - expected),
                0.0
            );
        }

        std::cout << "Channel decay: PASSED\n";
    }

    // Test 14: Automatic directional interaction

    {
        const Complex z(0.4, 0.2);

        const double pi = std::acos(-1.0);

        const double rate =
            2.0 * pi * std::norm(z);

        const auto H =
            build_directional_interaction(
                system,
                "g", "alpha",
                z
            );

        const auto ig = layout.index("g", {});

        require(H.nonZeros() == 4);

        require_close(
            std::abs(
                H.coeff(ig, ig)
                - Complex(0.0, -rate / 2.0)
            ),
            0.0
        );

        for (std::size_t i = 0; i < 3; ++i) {

            const auto ia =
                layout.index("alpha", {i});

            const Complex expected =
                z * std::sqrt(electron1.weight(i));

            require_close(
                std::abs(H.coeff(ia, ig) - expected),
                0.0
            );

            require_close(
                std::abs(H.coeff(ig, ia)),
                0.0
            );
        }

        std::cout
            << "Automatic directional interaction: PASSED\n";
    }

    // Test 15: Directional interaction into omitted continuum

    {
        const double pi = std::acos(-1.0);

        const double kappa = 0.02;

        const double V_sp =
            std::sqrt(kappa / (2.0 * pi));

        const auto H =
            build_directional_interaction(
                system,
                "eta",
                std::nullopt,
                V_sp
            );

        require(H.nonZeros() == 12);

        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {

                const auto k =
                    layout.index("eta", {i, j});

                require_close(
                    std::abs(
                        H.coeff(k, k)
                        - Complex(0.0, -kappa / 2.0)
                    ),
                    0.0
                );
            }
        }

        std::cout << "Omitted continuum decay: PASSED\n";
    }

    // Test 16: Explicit decay rate

    {
        const Complex z(0.2, 0.1);

        const double rate = 0.07;

        const auto H =
            build_directional_interaction(
                system,
                "g", "eta",
                z,
                rate
            );

        require(H.nonZeros() == 13);

        const auto ig = layout.index("g", {});

        require_close(
            std::abs(
                H.coeff(ig, ig)
                - Complex(0.0, -rate / 2.0)
            ),
            0.0
        );

        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {

                const auto k =
                    layout.index("eta", {i, j});

                const Complex expected =
                    z * std::sqrt(
                        electron1.weight(i)
                        * electron2.weight(j)
                    );

                require_close(
                    std::abs(H.coeff(k, ig) - expected),
                    0.0
                );
            }
        }

        std::cout << "Explicit decay rate: PASSED\n";
    }

    // Test 17: Invalid automatic decay models

    {
        bool rejected = false;

        try {
            build_directional_interaction(
                system,
                "g", "eta",
                0.2
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        rejected = false;

        try {
            build_directional_interaction(
                system,
                "alpha", "g",
                0.2
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        std::cout
            << "Automatic decay validation: PASSED\n";
    }

    // Test 18: Decay rate validation

    {
        const auto D = build_channel_decay(
            system, "alpha", 0.0
        );

        require(D.nonZeros() == 0);

        require(D.rows() == layout.size());
        require(D.cols() == layout.size());

        bool rejected = false;

        try {
            build_channel_decay(
                system, "alpha", -0.1
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        std::cout << "Decay rate validation: PASSED\n";
    }

    // Test 19: Complete helium-like Hamiltonian

    {
        PhysicalSystem helium;

        // Resonant rotating-frame energies
        helium.add_state("g", 0.0);
        helium.add_state("a", 0.0);
        helium.add_state("b", 0.0);

        ContinuumGrid eg(
            std::vector<double>{-0.2, 0.0, 0.2}
        );

        ContinuumGrid pg(
            std::vector<double>{-0.1, 0.1}
        );

        helium.add_continuum("electron", eg);
        helium.add_continuum("photon", pg);

        helium.add_channel("g", "g", {});

        helium.add_channel(
            "alpha", "a", {"electron"}
        );

        helium.add_channel(
            "beta", "b", {"electron"}
        );

        helium.add_channel(
            "gamma", "a", {"electron", "photon"}
        );

        helium.add_channel(
            "delta", "b", {"electron", "photon"}
        );


        // Artificial interaction strengths

        const Complex VI(0.03, 0.01);
        const Complex Omega(0.04, -0.02);

        const double kappa = 0.01;

        const double pi = std::acos(-1.0);

        const double Vsp =
            std::sqrt(kappa / (2.0 * pi));

        const double GammaI =
            2.0 * pi * std::norm(VI);


        // Define the physical interactions

        helium.add_directional_interaction(
            "g", "alpha", VI
        );

        helium.add_hermitian_interaction(
            "alpha", "beta", Omega / 2.0
        );

        helium.add_directional_interaction(
            "beta", "gamma", Vsp
        );

        helium.add_hermitian_interaction(
            "gamma", "delta", Omega / 2.0
        );

        helium.add_directional_interaction(
            "delta", std::nullopt, Vsp
        );

        require(helium.interactions().size() == 5);


        // Automatically construct the Hamiltonian

        const auto L = helium.build_layout();

        const auto H =
            build_static_hamiltonian(helium);

        require(H.rows() == 19);
        require(H.cols() == 19);


        // Independently construct a reference matrix

        Eigen::MatrixXcd reference =
            Eigen::MatrixXcd::Zero(
                L.size(), L.size()
            );

        const auto ig = L.index("g", {});

        reference(ig, ig) =
            Complex(0.0, -GammaI / 2.0);

        for (std::size_t i = 0; i < eg.size(); ++i) {

            const auto ia = L.index("alpha", {i});
            const auto ib = L.index("beta", {i});

            const double eps = eg.energy(i);

            reference(ia, ia) =
                Complex(eps, 0.0);

            reference(ib, ib) =
                Complex(eps, -kappa / 2.0);

            reference(ia, ig) =
                VI * std::sqrt(eg.weight(i));

            reference(ib, ia) = Omega / 2.0;

            reference(ia, ib) =
                std::conj(Omega) / 2.0;

            for (std::size_t j = 0;
                j < pg.size(); ++j) {

                const auto iy =
                    L.index("gamma", {i, j});

                const auto id =
                    L.index("delta", {i, j});

                const double energy =
                    eps + pg.energy(j);

                reference(iy, iy) =
                    Complex(energy, 0.0);

                reference(id, id) =
                    Complex(energy, -kappa / 2.0);

                reference(iy, ib) =
                    Vsp * std::sqrt(pg.weight(j));

                reference(id, iy) =
                    Omega / 2.0;

                reference(iy, id) =
                    std::conj(Omega) / 2.0;
            }
        }


        // Compare every matrix element

        for (Eigen::Index i = 0; i < H.rows(); ++i) {
            for (Eigen::Index j = 0; j < H.cols(); ++j) {

                require_close(
                    std::abs(
                        H.coeff(i, j) - reference(i, j)
                    ),
                    0.0
                );
            }
        }

        std::cout
            << "Complete helium Hamiltonian: PASSED\n";
    }

    // Test 20: Multiple independent decay processes

    {
        PhysicalSystem decay_system;

        decay_system.add_state("e", 1.0);

        decay_system.add_channel("e", "e", {});

        decay_system.add_decay("e", 0.03);
        decay_system.add_decay("e", 0.02);

        const auto H =
            build_static_hamiltonian(decay_system);

        require(H.rows() == 1);
        require(H.cols() == 1);
        require(H.nonZeros() == 1);

        require_close(
            std::abs(
                H.coeff(0, 0)
                - Complex(1.0, -0.025)
            ),
            0.0
        );

        std::cout
            << "Multiple decay processes: PASSED\n";
    }

    // Test 21: Physical interaction validation

    {
        PhysicalSystem invalid = system;

        const auto initial_size =
            invalid.interactions().size();

        bool rejected = false;

        try {
            invalid.add_directional_interaction(
                "g", "eta", 0.2
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);


        rejected = false;

        try {
            invalid.add_hermitian_interaction(
                "g", "unknown", 0.1
            );
        }
        catch (const std::out_of_range&) {
            rejected = true;
        }

        require(rejected);


        rejected = false;

        try {
            invalid.add_decay("alpha", -0.1);
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        // Failed interactions must not be stored
        require(
            invalid.interactions().size()
            == initial_size
        );

        std::cout
            << "Physical interaction validation: PASSED\n";
    }

    // Test 22: Time-dependent Hamiltonian

    {
        PhysicalSystem driven = system;

        // Artificial complex field for testing
        driven.add_field(
            "laser",
            [](double t) {
                return Complex(t, -0.5 * t);
            }
        );

        const Complex VI(0.03, 0.01);
        const Complex z(0.04, -0.02);

        driven.add_directional_interaction(
            "g", "alpha", VI,
            std::nullopt, "laser"
        );

        driven.add_hermitian_interaction(
            "alpha", "beta", z,
            "laser"
        );

        // A time-independent decay process
        driven.add_decay("beta", 0.02);


        const double t = 2.0;

        const Complex F(2.0, -1.0);

        const auto H =
            build_hamiltonian_at_time(driven, t);

        const Complex VI_t = VI * F;
        const Complex z_t = z * F;

        const double pi = std::acos(-1.0);

        const double Gamma =
            2.0 * pi * std::norm(VI_t);

        const auto ig = layout.index("g", {});

        require_close(
            std::abs(
                H.coeff(ig, ig)
                - Complex(0.0, -Gamma / 2.0)
            ),
            0.0
        );

        for (std::size_t i = 0; i < 3; ++i) {

            const auto ia =
                layout.index("alpha", {i});

            const auto ib =
                layout.index("beta", {i});


            // Forward ionization

            require_close(
                std::abs(
                    H.coeff(ia, ig)
                    - VI_t * std::sqrt(
                        electron1.weight(i)
                    )
                ),
                0.0
            );


            // No recombination

            require_close(
                std::abs(H.coeff(ig, ia)),
                0.0
            );


            // Complex Rabi coupling

            require_close(
                std::abs(
                    H.coeff(ib, ia) - z_t
                ),
                0.0
            );

            require_close(
                std::abs(
                    H.coeff(ia, ib)
                    - std::conj(z_t)
                ),
                0.0
            );


            // Constant decay of beta

            require_close(
                H.coeff(ib, ib).imag(),
                -0.01
            );
        }

        std::cout
            << "Time-dependent Hamiltonian: PASSED\n";
    }

    // Test 23: Zero field

    {
        PhysicalSystem driven = system;

        driven.add_field(
            "laser",
            [](double t) {
                return Complex(t, 0.0);
            }
        );

        driven.add_directional_interaction(
            "g", "alpha", 0.03,
            std::nullopt, "laser"
        );

        driven.add_hermitian_interaction(
            "alpha", "beta", 0.04,
            "laser"
        );

        driven.add_decay("beta", 0.02);


        const auto H =
            build_hamiltonian_at_time(driven, 0.0);

        auto reference =
            build_free_hamiltonian(system);

        reference += build_channel_decay(
            system, "beta", 0.02
        );

        for (Eigen::Index i = 0; i < H.rows(); ++i) {
            for (Eigen::Index j = 0; j < H.cols(); ++j) {

                require_close(
                    std::abs(
                        H.coeff(i, j)
                        - reference.coeff(i, j)
                    ),
                    0.0
                );
            }
        }

        std::cout
            << "Zero-field Hamiltonian: PASSED\n";
    }

    // Test 24: Field-dependent explicit decay

    {
        PhysicalSystem driven = system;

        driven.add_field(
            "laser",
            [](double t) {
                return Complex(t, t);
            }
        );

        const double rate = 0.04;

        driven.add_decay(
            "eta", rate, "laser"
        );

        const auto H =
            build_hamiltonian_at_time(driven, 2.0);

        // |2 + 2i|^2 = 8

        const double expected_rate =
            rate * 8.0;

        const auto& channel =
            layout.channel("eta");

        for (std::size_t k = 0;
            k < channel.size; ++k) {

            const auto index =
                channel.offset + k;

            require_close(
                H.coeff(index, index).imag(),
                -expected_rate / 2.0
            );
        }

        std::cout
            << "Field-dependent explicit decay: PASSED\n";
    }

    // Test 25: Field validation

    {
        PhysicalSystem driven = system;

        driven.add_field(
            "laser",
            [](double t) {
                return Complex(t, 0.0);
            }
        );

        bool rejected = false;

        try {
            driven.add_hermitian_interaction(
                "alpha", "beta", 0.04,
                "unknown_field"
            );
        }
        catch (const std::out_of_range&) {
            rejected = true;
        }

        require(rejected);
        require(driven.interactions().empty());


        rejected = false;

        try {
            driven.add_field(
                "laser",
                [](double t) {
                    return Complex(t, 0.0);
                }
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);


        driven.add_hermitian_interaction(
            "alpha", "beta", 0.04,
            "laser"
        );


        // A driven system cannot be treated as static

        rejected = false;

        try {
            build_static_hamiltonian(driven);
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        std::cout
            << "Field validation: PASSED\n";
    }

    // Test 26: Efficient time-dependent helium Hamiltonian

    {
        PhysicalSystem helium;

        helium.add_state("g", 0.0);
        helium.add_state("a", 0.0);
        helium.add_state("b", 0.0);

        ContinuumGrid eg(
            std::vector<double>{-0.2, 0.0, 0.2}
        );

        ContinuumGrid pg(
            std::vector<double>{-0.1, 0.1}
        );

        helium.add_continuum("electron", eg);
        helium.add_continuum("photon", pg);

        helium.add_channel("g", "g", {});

        helium.add_channel(
            "alpha", "a", {"electron"}
        );

        helium.add_channel(
            "beta", "b", {"electron"}
        );

        helium.add_channel(
            "gamma", "a", {"electron", "photon"}
        );

        helium.add_channel(
            "delta", "b", {"electron", "photon"}
        );


        // Artificial complex fields

        helium.add_field(
            "laser",
            [](double t) {
                return Complex(t, -0.5 * t);
            }
        );

        helium.add_field(
            "probe",
            [](double t) {
                return Complex(
                    std::sin(t), std::cos(t)
                );
            }
        );


        // Physical parameters

        const Complex VI(0.03, 0.01);
        const Complex z(0.04, -0.02);

        const double kappa = 0.01;
        const double pi = std::acos(-1.0);

        const double Vsp =
            std::sqrt(kappa / (2.0 * pi));


        // Define all physical interactions

        helium.add_directional_interaction(
            "g", "alpha", VI,
            std::nullopt, "laser"
        );

        helium.add_hermitian_interaction(
            "alpha", "beta", z,
            "laser"
        );

        helium.add_directional_interaction(
            "beta", "gamma", Vsp
        );

        helium.add_hermitian_interaction(
            "gamma", "delta", z,
            "laser"
        );

        helium.add_directional_interaction(
            "delta", std::nullopt, Vsp
        );


        // Additional artificial probe-induced loss
        // to test multiple independent fields

        helium.add_decay(
            "delta", 0.003, "probe"
        );


        // Build the efficient Hamiltonian

        const auto L = helium.build_layout();

        const auto H =
            build_time_dependent_hamiltonian(
                helium
            );

        require(H.size() == L.size());


        // Compare the two Hamiltonian representations
        // at several different times

        const std::vector<double> times = {
            -2.0, -0.5, 0.0, 0.5, 2.0
        };

        for (const double t : times) {

            const auto reference =
                build_hamiltonian_at_time(
                    helium, t
                );

            // Compare action on every basis vector

            for (Eigen::Index k = 0;
                k < H.size(); ++k) {

                StateVector psi =
                    StateVector::Zero(H.size());

                psi(k) = Complex(1.0, 0.0);

                const StateVector actual =
                    H.apply(t, psi);

                const StateVector expected =
                    reference * psi;

                require_close(
                    (actual - expected).norm(),
                    0.0
                );
            }


            // Compare action on a complex superposition

            StateVector psi(H.size());

            for (Eigen::Index k = 0;
                k < psi.size(); ++k) {

                psi(k) = std::polar(
                    1.0, 0.37 * k
                );
            }

            psi.normalize();

            const StateVector actual =
                H.apply(t, psi);

            const StateVector expected =
                reference * psi;

            require_close(
                (actual - expected).norm(),
                0.0
            );
        }

        std::cout
            << "Efficient helium Hamiltonian: PASSED\n";
    }

    // Test 27: Static limit

    {
        PhysicalSystem model = system;

        model.add_hermitian_interaction(
            "alpha", "beta",
            Complex(0.03, 0.02)
        );

        model.add_directional_interaction(
            "alpha", "eta", 0.01
        );

        model.add_decay("eta", 0.02);

        const auto H =
            build_time_dependent_hamiltonian(model);

        const auto reference =
            build_static_hamiltonian(model);

        StateVector psi =
            StateVector::Ones(H.size());

        psi.normalize();

        const StateVector expected =
            reference * psi;

        require_close(
            (H.apply(0.0, psi) - expected).norm(),
            0.0
        );

        require_close(
            (H.apply(10.0, psi) - expected).norm(),
            0.0
        );

        std::cout
            << "Time-dependent builder static limit: PASSED\n";
    }

    // Test 28: Hamiltonian ownership

    {
        const auto H = []() {

            PhysicalSystem model;

            model.add_state("g", 0.0);
            model.add_state("e", 0.0);

            model.add_channel("g", "g", {});
            model.add_channel("e", "e", {});

            const double amplitude = 0.2;

            model.add_field(
                "laser",
                [amplitude](double t) {

                    return amplitude
                        * std::polar(1.0, t);
                }
            );

            model.add_hermitian_interaction(
                "g", "e", 0.5, "laser"
            );

            return build_time_dependent_hamiltonian(
                model
            );
        }();


        // The original PhysicalSystem no longer exists

        StateVector psi = StateVector::Zero(2);

        psi(0) = 1.0;

        const double t = 0.7;

        const StateVector result =
            H.apply(t, psi);

        const Complex expected =
            0.1 * std::polar(1.0, t);

        require_close(
            std::abs(result(0)),
            0.0
        );

        require_close(
            std::abs(result(1) - expected),
            0.0
        );

        std::cout
            << "Hamiltonian ownership: PASSED\n";
    }

    // Test 29: LaserPulse integration

    {
        PhysicalSystem driven = system;

        const LaserPulse pulse(
            PulseShape::Gaussian,
            0.2, 0.0, 10.0
        );

        driven.add_field("laser", pulse);

        const auto& F = driven.field("laser");

        const std::vector<double> times = {
            -20.0, -5.0, 0.0, 5.0, 20.0
        };

        for (const double t : times) {

            require_close(
                F(t).real(),
                pulse.field_envelope(t)
            );

            require_close(
                F(t).imag(),
                0.0
            );
        }

        std::cout
            << "LaserPulse integration: PASSED\n";
    }

    // Test 30: PulseSequence integration

    {
        PhysicalSystem driven = system;

        const double pi = std::acos(-1.0);

        const LaserPulse pulse1(
            PulseShape::Gaussian,
            0.2, -5.0, 10.0
        );

        const LaserPulse pulse2(
            PulseShape::Gaussian,
            0.1, 5.0, 10.0
        );

        PulseSequence sequence;

        sequence.add_pulse(pulse1, 0.0);
        sequence.add_pulse(pulse2, pi / 2.0);

        driven.add_field("laser", sequence);

        const auto& F = driven.field("laser");

        const std::vector<double> times = {
            -20.0, -5.0, 0.0, 5.0, 20.0
        };

        for (const double t : times) {

            const Complex expected =
                sequence.complex_envelope(t);

            require_close(
                std::abs(F(t) - expected),
                0.0
            );
        }


        // Verify that the registered field owns
        // an independent copy of the sequence

        const Complex before = F(0.0);

        sequence.add_pulse(pulse1, 0.0);

        require_close(
            std::abs(F(0.0) - before),
            0.0
        );

        std::cout
            << "PulseSequence integration: PASSED\n";
    }

    // Test 31: Coherent pulse interference

    {
        const double pi = std::acos(-1.0);

        const LaserPulse pulse(
            PulseShape::Gaussian,
            0.2, 0.0, 10.0
        );

        const Complex z(0.03, 0.01);


        // Constructive and destructive interference

        for (const double phase : {0.0, pi}) {

            PhysicalSystem driven = system;

            PulseSequence sequence;

            sequence.add_pulse(pulse, 0.0);
            sequence.add_pulse(pulse, phase);

            driven.add_field("laser", sequence);

            driven.add_directional_interaction(
                "g", "alpha", z,
                std::nullopt, "laser"
            );


            // Construct the efficient Hamiltonian

            const auto H =
                build_time_dependent_hamiltonian(
                    driven
                );

            const double t = 0.0;

            const auto ig = layout.index("g", {});

            StateVector psi =
                StateVector::Zero(H.size());

            psi(ig) = 1.0;

            const StateVector result =
                H.apply(t, psi);


            // Independently calculate the expected field

            const Complex F =
                pulse.field_envelope(t)
                * (Complex(1.0, 0.0)
                + std::polar(1.0, phase));

            const Complex V = z * F;

            const double rate =
                2.0 * pi * std::norm(V);


            // Check neutral ground-state depletion

            const Complex expected_ground(
                0.0, -rate / 2.0
            );

            require_close(
                std::abs(
                    result(ig) - expected_ground
                ),
                0.0
            );


            // Check photoionization amplitudes

            for (std::size_t i = 0;
                i < electron1.size(); ++i) {

                const auto ia =
                    layout.index("alpha", {i});

                const Complex expected =
                    V * std::sqrt(
                        electron1.weight(i)
                    );

                require_close(
                    std::abs(
                        result(ia) - expected
                    ),
                    0.0
                );
            }


            // Complete destructive interference

            if (phase == pi) {

                require_close(
                    result.norm(),
                    0.0
                );
            }
        }

        std::cout
            << "Coherent pulse interference: PASSED\n";
    }

    // Test 32: Super-Gaussian envelope

    {
        const double E0 = 0.2;
        const double t0 = 3.0;
        const double tau = 10.0;

        const LaserPulse gaussian(
            PulseShape::Gaussian,
            E0, t0, tau
        );

        const LaserPulse supergaussian2(
            PulseShape::SuperGaussian,
            E0, t0, tau, 2.0
        );


        // n = 2 must reproduce the Gaussian

        for (double t = -20.0;
            t <= 20.0; t += 0.5) {

            require(
                gaussian.envelope(t) ==
                supergaussian2.envelope(t)
            );
        }


        // Test several different orders

        for (const double n :
            {1.0, 2.0, 3.5, 4.0, 6.0, 10.0, 20.0}) {

            const LaserPulse pulse(
                PulseShape::SuperGaussian,
                E0, t0, tau, n
            );


            // Peak field amplitude

            require_close(
                pulse.field_envelope(t0),
                E0
            );


            // Correct intensity FWHM

            const double left =
                pulse.envelope(t0 - tau / 2.0);

            const double right =
                pulse.envelope(t0 + tau / 2.0);

            require_close(left * left, 0.5);
            require_close(right * right, 0.5);


            // Symmetry around the pulse centre

            require_close(
                pulse.envelope(t0 - 0.3 * tau),
                pulse.envelope(t0 + 0.3 * tau)
            );
        }


        // Higher orders produce a flatter central
        // region and steeper edges

        const LaserPulse supergaussian6(
            PulseShape::SuperGaussian,
            E0, t0, tau, 6.0
        );

        require(
            supergaussian6.envelope(t0 + tau / 4.0)
            >
            gaussian.envelope(t0 + tau / 4.0)
        );

        require(
            supergaussian6.envelope(t0 + tau)
            <
            gaussian.envelope(t0 + tau)
        );


        // Reject invalid super-Gaussian orders

        for (const double n : {
            0.0,
            -2.0,
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::quiet_NaN()
        }) {

            bool rejected = false;

            try {

                LaserPulse invalid(
                    PulseShape::SuperGaussian,
                    E0, t0, tau, n
                );
            }
            catch (const std::invalid_argument&) {
                rejected = true;
            }

            require(rejected);
        }

        std::cout
            << "Super-Gaussian envelope: PASSED\n";
    }

    // Test 33: Super-Gaussian Hamiltonian

    {
        PhysicalSystem driven = system;

        const double E0 = 0.2;
        const double tau = 10.0;
        const double n = 6.0;

        const LaserPulse pulse(
            PulseShape::SuperGaussian,
            E0, 0.0, tau, n
        );

        driven.add_field("laser", pulse);

        const Complex z(0.03, 0.01);

        driven.add_directional_interaction(
            "g", "alpha", z,
            std::nullopt, "laser"
        );

        const auto H =
            build_time_dependent_hamiltonian(driven);

        const auto ig = layout.index("g", {});

        StateVector psi =
            StateVector::Zero(H.size());

        psi(ig) = 1.0;

        const double pi = std::acos(-1.0);


        // Evaluate the Hamiltonian at several times

        for (const double t :
            {-10.0, -5.0, 0.0, 5.0, 10.0}) {

            const StateVector result =
                H.apply(t, psi);


            // Independent analytical reference

            const double F =
                E0 * std::exp(
                    -0.5 * std::log(2.0)
                    * std::pow(
                        2.0 * std::abs(t / tau),
                        n
                    )
                );

            const Complex V = z * F;

            const double rate =
                2.0 * pi * std::norm(V);


            // Ground-state depletion

            require_close(
                std::abs(
                    result(ig)
                    - Complex(0.0, -rate / 2.0)
                ),
                0.0
            );


            // Continuum coupling

            for (std::size_t i = 0;
                i < electron1.size(); ++i) {

                const auto ia =
                    layout.index("alpha", {i});

                const Complex expected =
                    V * std::sqrt(
                        electron1.weight(i)
                    );

                require_close(
                    std::abs(
                        result(ia) - expected
                    ),
                    0.0
                );
            }
        }

        std::cout
            << "Super-Gaussian Hamiltonian: PASSED\n";
    }

    // Test 34: Energy-dependent photoionization

    {
        const auto V =
            build_energy_dependent_channel_coupling(
                system,
                "g", "alpha",

                [](const std::vector<double>& source,
                const std::vector<double>& target) {

                    require(source.empty());
                    require(target.size() == 1);

                    const double epsilon = target[0];

                    return Complex(
                        0.3 + 0.2 * epsilon,
                        0.1 * epsilon
                    );
                },

                CouplingDirection::Directional
            );

        const auto ig = layout.index("g", {});

        for (std::size_t i = 0;
            i < electron1.size(); ++i) {

            const double epsilon =
                electron1.energy(i);

            const auto ia =
                layout.index("alpha", {i});

            const Complex expected =
                Complex(
                    0.3 + 0.2 * epsilon,
                    0.1 * epsilon
                )
                * std::sqrt(electron1.weight(i));

            require_close(
                std::abs(V.coeff(ia, ig) - expected),
                0.0
            );

            require_close(
                std::abs(V.coeff(ig, ia)),
                0.0
            );
        }

        std::cout
            << "Energy-dependent photoionization: PASSED\n";
    }

    // Test 35: Energy-dependent Hermitian coupling

    {
        const auto V =
            build_energy_dependent_channel_coupling(
                system,
                "alpha", "beta",

                [](const std::vector<double>& source,
                const std::vector<double>& target) {

                    require(source.size() == 1);
                    require(target.size() == 1);

                    require_close(
                        source[0], target[0]
                    );

                    return Complex(
                        0.4,
                        0.2 * source[0]
                    );
                },

                CouplingDirection::Hermitian
            );

        for (std::size_t i = 0;
            i < electron1.size(); ++i) {

            const auto ia =
                layout.index("alpha", {i});

            const auto ib =
                layout.index("beta", {i});

            const Complex expected(
                0.4, 0.2 * electron1.energy(i)
            );

            require_close(
                std::abs(V.coeff(ib, ia) - expected),
                0.0
            );

            require_close(
                std::abs(
                    V.coeff(ia, ib)
                    - std::conj(expected)
                ),
                0.0
            );
        }

        require(
            V.nonZeros() == 2 * electron1.size()
        );

        std::cout
            << "Energy-dependent Hermitian coupling: PASSED\n";
    }

    // Test 36: Multidimensional energy-dependent coupling

    {
        const auto V =
            build_energy_dependent_channel_coupling(
                system,
                "alpha", "eta",

                [](const std::vector<double>& source,
                const std::vector<double>& target) {

                    require(source.size() == 1);
                    require(target.size() == 2);

                    require_close(
                        source[0], target[0]
                    );

                    return Complex(
                        0.2 + source[0],
                        0.1 * target[1]
                    );
                },

                CouplingDirection::Directional
            );

        for (std::size_t i = 0;
            i < electron1.size(); ++i) {

            const auto ia =
                layout.index("alpha", {i});

            for (std::size_t j = 0;
                j < electron2.size(); ++j) {

                const auto ie =
                    layout.index("eta", {i, j});

                const Complex expected =
                    Complex(
                        0.2 + electron1.energy(i),
                        0.1 * electron2.energy(j)
                    )
                    * std::sqrt(electron2.weight(j));

                require_close(
                    std::abs(V.coeff(ie, ia) - expected),
                    0.0
                );
            }
        }

        require(
            V.nonZeros()
            == electron1.size() * electron2.size()
        );

        std::cout
            << "Multidimensional energy-dependent coupling: PASSED\n";
    }

    // Test 37: Constant coupling equivalence

    {
        const Complex z(0.3, 0.1);

        const auto V_constant =
            build_channel_coupling(
                system,
                "alpha", "eta",
                z,
                CouplingDirection::Hermitian
            );

        const auto V_function =
            build_energy_dependent_channel_coupling(
                system,
                "alpha", "eta",

                [z](const std::vector<double>&,
                    const std::vector<double>&) {
                    return z;
                },

                CouplingDirection::Hermitian
            );

        require(
            V_constant.nonZeros()
            == V_function.nonZeros()
        );

        for (Eigen::Index i = 0;
            i < V_constant.rows(); ++i) {

            for (Eigen::Index j = 0;
                j < V_constant.cols(); ++j) {

                require(
                    V_constant.coeff(i, j)
                    == V_function.coeff(i, j)
                );
            }
        }

        std::cout
            << "Constant coupling equivalence: PASSED\n";
    }

    // Test 38: Registered static energy-dependent coupling

    {
        PhysicalSystem model = system;

        const EnergyDependentCoupling z =
            [](const std::vector<double>& source,
            const std::vector<double>& target) {

                return Complex(
                    0.3 + source[0],
                    0.1 * target[0]
                );
            };

        model.add_energy_dependent_hermitian_interaction(
            "alpha", "beta", z
        );

        const auto H =
            build_static_hamiltonian(model);

        const auto V =
            build_energy_dependent_channel_coupling(
                system,
                "alpha", "beta", z,
                CouplingDirection::Hermitian
            );

        SparseHamiltonian expected =
            build_free_hamiltonian(system);

        expected += V;

        require_close(
            (H - expected).norm(),
            0.0
        );

        std::cout
            << "Registered static energy-dependent coupling: PASSED\n";
    }

    // Test 39: Driven energy-dependent interactions

    {
        PhysicalSystem model = system;

        std::size_t evaluations = 0;

        model.add_field(
            "laser",
            [](double t) {
                return Complex(t, -0.5 * t);
            }
        );

        model.add_energy_dependent_directional_interaction(
            "g", "alpha",

            [&evaluations](
                const std::vector<double>&,
                const std::vector<double>& target)
            {
                ++evaluations;

                return Complex(
                    0.3 + 0.2 * target[0],
                    0.1 * target[0]
                );
            },

            0.04,
            "laser"
        );

        model.add_energy_dependent_hermitian_interaction(
            "alpha", "beta",

            [](const std::vector<double>& source,
            const std::vector<double>&) {

                return Complex(
                    0.2,
                    0.1 * source[0]
                );
            },

            "laser"
        );

        const auto H =
            build_time_dependent_hamiltonian(model);

        require(evaluations == electron1.size());

        const auto ig = layout.index("g", {});

        StateVector psi =
            StateVector::Zero(H.size());

        psi(ig) = 1.0;

        for (const double t :
            {-2.0, -0.5, 0.0, 0.5, 2.0}) {

            const Complex F(t, -0.5 * t);

            const StateVector result =
                H.apply(t, psi);

            // Explicit field-dependent decay

            require_close(
                std::abs(
                    result(ig)
                    - Complex(
                        0.0,
                        -0.5 * 0.04 * std::norm(F)
                    )
                ),
                0.0
            );

            // Energy-dependent ionization amplitudes

            for (std::size_t i = 0;
                i < electron1.size(); ++i) {

                const double epsilon =
                    electron1.energy(i);

                const auto ia =
                    layout.index("alpha", {i});

                const Complex expected =
                    Complex(
                        0.3 + 0.2 * epsilon,
                        0.1 * epsilon
                    )
                    * F
                    * std::sqrt(electron1.weight(i));

                require_close(
                    std::abs(result(ia) - expected),
                    0.0
                );
            }
        }

        // No energy-dependent function evaluations
        // should occur during H.apply()

        require(evaluations == electron1.size());


        // Compare with the explicit reference builder

        StateVector probe(H.size());

        for (Eigen::Index k = 0;
            k < probe.size(); ++k) {

            probe(k) = std::polar(1.0, 0.37 * k);
        }

        probe.normalize();

        for (const double t :
            {-2.0, -0.5, 0.0, 0.5, 2.0}) {

            const auto reference =
                build_hamiltonian_at_time(model, t);

            require_close(
                (
                    H.apply(t, probe)
                    - reference * probe
                ).norm(),
                0.0
            );
        }

        std::cout
            << "Driven energy-dependent interactions: PASSED\n";
    }

    // Test 40: Energy-dependent coupling validation

    {
        PhysicalSystem model = system;

        const auto initial_count =
            model.interactions().size();

        bool rejected = false;

        try {

            model.add_energy_dependent_hermitian_interaction(
                "alpha",
                "beta",
                EnergyDependentCoupling{}
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        require(
            model.interactions().size() == initial_count
        );


        rejected = false;

        try {

            model.add_energy_dependent_directional_interaction(
                "g", "alpha",

                [](const std::vector<double>&,
                const std::vector<double>&) {
                    return Complex(0.1, 0.0);
                },

                -0.04
            );
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected);

        require(
            model.interactions().size() == initial_count
        );

        std::cout
            << "Energy-dependent coupling validation: PASSED\n";
    }

    std::cout
        << "\nAll system Hamiltonian tests PASSED\n";

    return 0;
}

