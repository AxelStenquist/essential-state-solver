
#include "continuum_grid.hpp"
#include "continuum_layout.hpp"
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"
#include "field_free_propagator.hpp"
#include "grid_factory.hpp"

#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <string>

void save_fluorescence_spectrum(
    const StateVector& psi,
    const ContinuumLayout& layout,
    const ContinuumGrid& photon_grid,
    const std::string& filename)
{
    std::ofstream spectrum(filename);

    if (!spectrum) {
        throw std::runtime_error(
            "Could not open fluorescence spectrum file"
        );
    }

    spectrum << std::setprecision(16);
    spectrum << "photon_energy,Sgamma,Sdelta,Stotal\n";

    for (std::size_t j = 0;
         j < layout.num_photon(); ++j) {

        double Sgamma = 0.0;
        double Sdelta = 0.0;

        for (std::size_t i = 0;
             i < layout.num_electron(); ++i) {

            Sgamma += std::norm(
                psi(layout.gamma(i, j))
            );

            Sdelta += std::norm(
                psi(layout.delta(i, j))
            );
        }

        const double weight = photon_grid.weight(j);

        Sgamma /= weight;
        Sdelta /= weight;

        spectrum << photon_grid.energy(j) << ","
                 << Sgamma << ","
                 << Sdelta << ","
                 << Sgamma + Sdelta << '\n';
    }
}


struct Populations {
    double Pg = 0.0;
    double Pa = 0.0;
    double Pb = 0.0;
    double Pgamma = 0.0;
    double Pdelta = 0.0;

    double total() const
    {
        return Pg + Pa + Pb + Pgamma + Pdelta;
    }
};

Populations calculate_populations(
    const StateVector& psi,
    const ContinuumLayout& layout)
{
    Populations P;

    P.Pg = std::norm(psi(layout.ground()));

    for (std::size_t i = 0;
         i < layout.num_electron(); ++i) {

        P.Pa += std::norm(psi(layout.alpha(i)));
        P.Pb += std::norm(psi(layout.beta(i)));

        for (std::size_t j = 0;
             j < layout.num_photon(); ++j) {

            P.Pgamma += std::norm(
                psi(layout.gamma(i, j))
            );

            P.Pdelta += std::norm(
                psi(layout.delta(i, j))
            );
        }
    }

    return P;
}

void write_populations(
    std::ostream& output,
    double t,
    const Populations& P)
{
    output << t << ","
           << P.Pg << ","
           << P.Pa << ","
           << P.Pb << ","
           << P.Pgamma << ","
           << P.Pdelta << ","
           << P.total() << '\n';
}

int main(int argc, char* argv[])
{

    const double pi = std::acos(-1.0);

    // Laser parameters
    const double E0 = 0.1;
    const double z_ag = 1.0;
    const double z_ba = 4.0;
    const double sigma = 5.0;

    const double VI0 = z_ag * E0 / 2.0;
    const double Omega0 = z_ba * E0;

    // Spontaneous emission
    const double kappa =
        (argc > 1) ? std::stod(argv[1]) : 0.01;

    if (!std::isfinite(kappa) || kappa <= 0.0) {
        std::cerr << "Kappa must be finite and positive\n";
        return 1;
    }

    const double Vsp = std::sqrt(kappa / (2.0 * pi));

    // Laser-driven propagation
    const double t_start = -5.0 * sigma;
    const double t_pulse_end = 5.0 * sigma;

    const double dt = 0.02;

    const int pulse_steps = static_cast<int>(
        std::round((t_pulse_end - t_start) / dt)
    );

    const int refinement =
        (argc > 2) ? std::stoi(argv[2]) : 1;

    if (refinement < 1) {
        std::cerr << "Refinement must be positive\n";
        return 1;
    }

    // Continuum grids
    const ContinuumGrid electron_grid(-1.0, 1.0, 41);

    const ContinuumGrid photon_grid =
    make_symmetric_log_grid(
        2.0 * kappa,
        0.65,
        2.0,
        40 * refinement,
        126 * refinement,
        18 * refinement
    );
    
    const std::size_t Ne = electron_grid.size();
    const std::size_t Np = photon_grid.size();

    const ContinuumLayout layout(Ne, Np);
    const Eigen::Index dimension = layout.size();

    // Field-free propagation
    const double post_pulse_duration = 5.0 / kappa;

    const int post_pulse_samples = 200;

    const auto envelope = [sigma, t_pulse_end](double t) {

        if (t > t_pulse_end) {
            return 0.0;
        }

        const double x = t / sigma;

        return std::exp(-0.5 * x * x);
    };

    // Static Hamiltonian
    SparseHamiltonian H0(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> static_entries;

    for (std::size_t i = 0; i < Ne; ++i) {

        const double epsilon = electron_grid.energy(i);

        static_entries.emplace_back(
            layout.alpha(i), layout.alpha(i), epsilon
        );

        static_entries.emplace_back(
            layout.beta(i), layout.beta(i),
            Complex{epsilon, -kappa / 2.0}
        );

        for (std::size_t j = 0; j < Np; ++j) {

            const double photon_energy =
                photon_grid.energy(j);

            const double total_energy =
                epsilon + photon_energy;

            static_entries.emplace_back(
                layout.gamma(i, j),
                layout.gamma(i, j),
                total_energy
            );

            static_entries.emplace_back(
                layout.delta(i, j),
                layout.delta(i, j),
                Complex{total_energy, -kappa / 2.0}
            );
        }
    }

    H0.setFromTriplets(
        static_entries.begin(),
        static_entries.end()
    );

    // Ionization source
    SparseHamiltonian Vion(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> ion_entries;

    for (std::size_t i = 0; i < Ne; ++i) {
        ion_entries.emplace_back(
            layout.alpha(i),
            layout.ground(),
            std::sqrt(electron_grid.weight(i))
        );
    }

    Vion.setFromTriplets(
        ion_entries.begin(),
        ion_entries.end()
    );

    // Ionic Rabi coupling
    SparseHamiltonian Vrabi(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> rabi_entries;

    for (std::size_t i = 0; i < Ne; ++i) {

        rabi_entries.emplace_back(
            layout.alpha(i), layout.beta(i), 0.5
        );

        rabi_entries.emplace_back(
            layout.beta(i), layout.alpha(i), 0.5
        );

        for (std::size_t j = 0; j < Np; ++j) {

            rabi_entries.emplace_back(
                layout.gamma(i, j),
                layout.delta(i, j), 0.5
            );

            rabi_entries.emplace_back(
                layout.delta(i, j),
                layout.gamma(i, j), 0.5
            );
        }
    }

    Vrabi.setFromTriplets(
        rabi_entries.begin(),
        rabi_entries.end()
    );

    // Directional spontaneous emission
    SparseHamiltonian Vfluorescence(dimension, dimension);

    std::vector<Eigen::Triplet<Complex>> fluorescence_entries;

    for (std::size_t i = 0; i < Ne; ++i) {
        for (std::size_t j = 0; j < Np; ++j) {

            const double coupling =
                std::sqrt(photon_grid.weight(j));

            fluorescence_entries.emplace_back(
                layout.gamma(i, j),
                layout.beta(i),
                coupling
            );
        }
    }

    Vfluorescence.setFromTriplets(
        fluorescence_entries.begin(),
        fluorescence_entries.end()
    );

    // Ground-state projector
    SparseHamiltonian Pground(dimension, dimension);
    Pground.insert(0, 0) = 1.0;
    Pground.makeCompressed();

    // Construct time-dependent Hamiltonian
    TimeDependentSparseHamiltonian H(H0);

    // Ionization
    H.add_directional_term(
        Vion,
        [VI0, envelope](double t) -> Complex {
            return Complex{VI0 * envelope(t), 0.0};
        }
    );

    // Ionic Rabi coupling
    H.add_term(
        Vrabi,
        [Omega0, envelope](double t) {
            return Omega0 * envelope(t);
        }
    );

    // Fluorescence
    H.add_directional_term(
        Vfluorescence,
        [Vsp](double) -> Complex {
            return Complex{Vsp, 0.0};
        }
    );

    // Ground-state depletion
    H.add_directional_term(
        Pground,
        [VI0, pi, envelope](double t) -> Complex {

            const double VI = VI0 * envelope(t);
            const double Gamma = 2.0 * pi * VI * VI;

            return Complex{0.0, -Gamma / 2.0};
        }
    );

    // Initial state
    StateVector psi = StateVector::Zero(dimension);
    psi(layout.ground()) = 1.0;

    // Output populations
    std::ofstream output(
        "results/electron_ion_photon_populations.csv"
    );

    if (!output) {
        std::cerr << "Could not open output file\n";
        return 1;
    }

    output << std::setprecision(16);
    output << "time,Pg,Pa,Pb,Pgamma,Pdelta,Ptotal\n";

    // =================================================================

    // Accumulated loss into omitted two-photon states
    double accumulated_delta_loss = 0.0;
    double previous_Pdelta = 0.0;

    // Stage 1: Laser-driven RK4 propagation
    for (int n = 0; n <= pulse_steps; ++n) {

        const double t = t_start + n * dt;

        const Populations P =
            calculate_populations(psi, layout);

        write_populations(output, t, P);

        // Integrate population loss from delta
        if (n > 0) {
            accumulated_delta_loss +=
                0.5 * kappa * dt
                * (previous_Pdelta + P.Pdelta);
        }

        previous_Pdelta = P.Pdelta;

        if (n < pulse_steps) {
            psi = rk4_step(psi, t, dt, H);
        }
    }

    // Save the complete pulse-end state
    const StateVector psi_pulse_end = psi;

    const Populations P_pulse_end =
        calculate_populations(psi_pulse_end, layout);



    // Stage 2: Analytical field-free propagation
    for (int n = 1; n <= post_pulse_samples; ++n) {

        const double duration =
            post_pulse_duration
            * static_cast<double>(n)
            / post_pulse_samples;

        const double t = t_pulse_end + duration;

        // Always start from the pulse-end state
        psi = psi_pulse_end;

        propagate_field_free(
            psi,
            layout,
            electron_grid,
            photon_grid,
            kappa,
            Vsp,
            duration
        );

        const Populations P =
            calculate_populations(psi, layout);

        write_populations(output, t, P);
    }

    // Exact accumulated delta loss after the pulse
    accumulated_delta_loss +=
        P_pulse_end.Pdelta
        * (-std::expm1(-kappa * post_pulse_duration));


    // Fluorescence spectrum immediately after the pulse
    save_fluorescence_spectrum(
        psi_pulse_end,
        layout,
        photon_grid,
        "results/fluorescence_pulse_end.csv"
    );

    // Fluorescence spectrum after further spontaneous decay
    save_fluorescence_spectrum(
        psi,
        layout,
        photon_grid,
        "results/fluorescence_final.csv"
    );

    std::cout << std::scientific
              << std::setprecision(12);

    std::cout << "Electron-ion-photon simulation completed\n";
    std::cout << "Final total population: "
              << psi.squaredNorm() << '\n';

    std::cout << "Accumulated delta loss: "
            << accumulated_delta_loss << '\n';

    std::cout << "Corrected final population: "
            << psi.squaredNorm() + accumulated_delta_loss
            << '\n';

    std::cout << "Electron grid points: " << Ne << '\n';
    std::cout << "Photon grid points: " << Np << '\n';
    std::cout << "State-vector dimension: "
            << dimension << '\n';
    std::cout << "Spontaneous decay rate: "
          << kappa << '\n';

    return 0;
}
