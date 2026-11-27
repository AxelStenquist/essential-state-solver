
#include "field_free_propagator.hpp"

#include <cmath>
#include <complex>
#include <stdexcept>

void propagate_field_free(
    StateVector& psi,
    const ContinuumLayout& layout,
    const ContinuumGrid& electron_grid,
    const ContinuumGrid& photon_grid,
    double kappa,
    double Vsp,
    double duration)
{
    if (duration < 0.0 || kappa < 0.0) {
        throw std::invalid_argument(
            "Duration and kappa must be nonnegative"
        );
    }

    if (psi.size() != layout.size() ||
        electron_grid.size() != layout.num_electron() ||
        photon_grid.size() != layout.num_photon()) {
        throw std::invalid_argument(
            "Field-free propagation dimension mismatch"
        );
    }

    if (duration == 0.0) {
        return;
    }

    const Complex minus_i{0.0, -1.0};

    for (std::size_t i = 0;
         i < layout.num_electron(); ++i) {

        const double epsilon = electron_grid.energy(i);

        // Save beta before modifying it
        const Complex beta_initial = psi(layout.beta(i));

        const Complex electron_phase = std::exp(
            Complex{0.0, -epsilon * duration}
        );

        const double decay =
            std::exp(-kappa * duration / 2.0);

        // Ground ionic channel
        psi(layout.alpha(i)) *= electron_phase;

        // Excited ionic channel
        psi(layout.beta(i)) *= electron_phase * decay;

        for (std::size_t j = 0;
             j < layout.num_photon(); ++j) {

            const double photon_energy =
                photon_grid.energy(j);

            const Complex total_phase = std::exp(
                Complex{
                    0.0,
                    -(epsilon + photon_energy) * duration
                }
            );

            const Complex denominator{
                kappa / 2.0,
                -photon_energy
            };

            // Integral of the fluorescence source
            Complex integral;

            if (std::abs(denominator) < 1e-14) {
                integral = Complex{duration, 0.0};
            }
            else {
                integral =
                    (Complex{1.0, 0.0}
                     - std::exp(-denominator * duration))
                    / denominator;
            }

            const double coupling =
                Vsp * std::sqrt(photon_grid.weight(j));

            // Fluorescence channel
            psi(layout.gamma(i, j)) =
                total_phase *
                (
                    psi(layout.gamma(i, j))
                    + minus_i * coupling
                    * beta_initial * integral
                );

            // Excited ion with one emitted photon
            psi(layout.delta(i, j)) *=
                total_phase * decay;
        }
    }

    // The neutral ground state remains unchanged.
}
