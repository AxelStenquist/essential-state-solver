#include "system_hamiltonian.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>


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

    std::cout
        << "\nAll system Hamiltonian tests PASSED\n";

    return 0;
}

