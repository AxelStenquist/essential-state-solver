
#include "field_free_propagator.hpp"
#include "grid_factory.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

int main()
{
    const double pi = std::acos(-1.0);

    // Small spontaneous decay rate
    const double kappa = 1e-6;
    const double Vsp = std::sqrt(kappa / (2.0 * pi));

    // Propagate for five spontaneous lifetimes
    const double tau = 5.0;
    const double duration = tau / kappa;

    // Continuum grids
    const ContinuumGrid electron_grid(-0.5, 0.5, 3);

    const ContinuumGrid photon_grid =
        make_symmetric_log_grid(
            2.0 * kappa,
            0.65,
            2.0,
            160,
            504,
            72
        );

    const ContinuumLayout layout(
        electron_grid.size(),
        photon_grid.size()
    );

    // Initialize one excited ionic channel
    StateVector psi = StateVector::Zero(layout.size());

    const std::size_t electron_index = 1;

    psi(layout.beta(electron_index)) = 1.0;

    // Analytical field-free propagation
    propagate_field_free(
        psi,
        layout,
        electron_grid,
        photon_grid,
        kappa,
        Vsp,
        duration
    );

    // Check excited-state population
    const double Pb =
        std::norm(psi(layout.beta(electron_index)));

    const double Pb_exact = std::exp(-tau);

    const double beta_error =
        std::abs(Pb - Pb_exact);

    // Check fluorescence spectrum
    double Pgamma = 0.0;
    double max_spectral_error = 0.0;

    for (std::size_t j = 0;
         j < photon_grid.size(); ++j) {

        const double energy = photon_grid.energy(j);
        const double weight = photon_grid.weight(j);

        const double population =
            std::norm(
                psi(layout.gamma(electron_index, j))
            );

        Pgamma += population;

        // Numerical spectral density
        const double S_num = population / weight;

        // Dimensionless photon detuning
        const double x = energy / kappa;

        // Analytical rescaled spectral density
        const double S_exact_scaled =
            (
                1.0 + std::exp(-tau)
                - 2.0 * std::exp(-tau / 2.0)
                * std::cos(x * tau)
            )
            / (2.0 * pi * (x * x + 0.25));

        const double error =
            std::abs(
                kappa * S_num - S_exact_scaled
            );

        max_spectral_error =
            std::max(max_spectral_error, error);
    }

    // Integrated analytical fluorescence probability
    const double Pgamma_exact =
        -std::expm1(-tau);

    const double fluorescence_error =
        std::abs(Pgamma - Pgamma_exact);

    const double norm_error =
        std::abs(psi.squaredNorm() - 1.0);

    std::cout << std::scientific
              << std::setprecision(16);

    std::cout << "Excited population error: "
              << beta_error << '\n';

    std::cout << "Maximum rescaled spectral error: "
              << max_spectral_error << '\n';

    std::cout << "Integrated fluorescence error: "
              << fluorescence_error << '\n';

    std::cout << "Total population error: "
              << norm_error << '\n';

    // Separate tolerances for propagation and quadrature
    const double population_tolerance = 1e-12;
    const double spectral_tolerance = 1e-10;
    const double integration_tolerance = 5e-4;

    if (!psi.allFinite() ||
        !std::isfinite(max_spectral_error) ||
        !std::isfinite(fluorescence_error) ||
        beta_error > population_tolerance ||
        max_spectral_error > spectral_tolerance ||
        fluorescence_error > integration_tolerance ||
        norm_error > integration_tolerance) {

        std::cerr << "Analytical fluorescence test FAILED\n";
        return 1;
    }

    std::cout << "Analytical fluorescence test PASSED\n";

    return 0;
}
