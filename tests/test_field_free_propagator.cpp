
#include "field_free_propagator.hpp"
#include "propagator.hpp"

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
    // Small electron and photon grids
    const ContinuumGrid electron_grid(-0.5, 0.5, 5);
    const ContinuumGrid photon_grid(-1.0, 1.0, 11);

    const ContinuumLayout layout(
        electron_grid.size(),
        photon_grid.size()
    );

    const Eigen::Index dimension = layout.size();

    const double pi = std::acos(-1.0);

    const double kappa = 0.1;
    const double Vsp = std::sqrt(kappa / (2.0 * pi));

    const double duration = 20.0;
    const double dt = 0.005;

    const int steps = static_cast<int>(
        std::round(duration / dt)
    );

    const double tolerance = 1e-8;

    // Construct the field-free Hamiltonian
    SparseHamiltonian H(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> entries;

    for (std::size_t i = 0;
         i < layout.num_electron(); ++i) {

        const double epsilon = electron_grid.energy(i);

        const Eigen::Index ia = layout.alpha(i);
        const Eigen::Index ib = layout.beta(i);

        entries.emplace_back(ia, ia, epsilon);

        entries.emplace_back(
            ib, ib,
            Complex{epsilon, -kappa / 2.0}
        );

        for (std::size_t j = 0;
             j < layout.num_photon(); ++j) {

            const double total_energy =
                epsilon + photon_grid.energy(j);

            const Eigen::Index ig = layout.gamma(i, j);
            const Eigen::Index id = layout.delta(i, j);

            // Diagonal energies
            entries.emplace_back(
                ig, ig, total_energy
            );

            entries.emplace_back(
                id, id,
                Complex{total_energy, -kappa / 2.0}
            );

            // Directional spontaneous emission
            entries.emplace_back(
                ig, ib,
                Vsp * std::sqrt(photon_grid.weight(j))
            );
        }
    }

    H.setFromTriplets(entries.begin(), entries.end());

    // Initial state with nonzero complex amplitudes
    // in all five channels
    StateVector initial(dimension);

    for (Eigen::Index k = 0; k < dimension; ++k) {

        const double x = static_cast<double>(k);

        initial(k) = Complex{
            std::cos(0.3 * x),
            std::sin(0.7 * x)
        };
    }

    initial.normalize();

    // RK4 reference solution
    StateVector psi_rk4 = initial;

    for (int n = 0; n < steps; ++n) {
        psi_rk4 = rk4_step(psi_rk4, H, dt);
    }

    // Analytical field-free solution
    StateVector psi_exact = initial;

    propagate_field_free(
        psi_exact,
        layout,
        electron_grid,
        photon_grid,
        kappa,
        Vsp,
        duration
    );

    // Compare the complete complex state vectors
    const double state_error =
        (psi_rk4 - psi_exact).norm();

    const double max_amplitude_error =
        (psi_rk4 - psi_exact).cwiseAbs().maxCoeff();

    const double norm_difference =
        std::abs(
            psi_rk4.squaredNorm()
            - psi_exact.squaredNorm()
        );

    std::cout << std::scientific
              << std::setprecision(16);

    std::cout << "State error: "
              << state_error << '\n';

    std::cout << "Maximum amplitude error: "
              << max_amplitude_error << '\n';

    std::cout << "Population difference: "
              << norm_difference << '\n';

    if (!psi_rk4.allFinite() ||
        !psi_exact.allFinite() ||
        !std::isfinite(state_error) ||
        state_error > tolerance) {

        std::cerr << "Field-free propagator test FAILED\n";
        return 1;
    }

    std::cout << "Field-free propagator test PASSED\n";

    return 0;
}
