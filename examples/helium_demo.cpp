
#include "continuum_grid.hpp"
#include "continuum_layout.hpp"
#include "propagator.hpp"
#include "time_dependent_sparse_hamiltonian.hpp"
#include "field_free_propagator.hpp"
#include "grid_factory.hpp"
#include "units.hpp"

#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <filesystem>
#include <cstddef>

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


void save_photoelectron_spectrum(
    const StateVector& psi,
    const ContinuumLayout& layout,
    const ContinuumGrid& electron_grid,
    const std::string& filename)
{
    std::ofstream spectrum(filename);

    if (!spectrum) {
        throw std::runtime_error(
            "Could not open photoelectron spectrum file"
        );
    }

    spectrum << std::setprecision(16);

    spectrum << "electron_energy,"
             << "Salpha,Sbeta,Sgamma,Sdelta,Stotal\n";

    for (std::size_t i = 0;
         i < layout.num_electron(); ++i) {

        const double weight = electron_grid.weight(i);

        const double Salpha =
            std::norm(psi(layout.alpha(i))) / weight;

        const double Sbeta =
            std::norm(psi(layout.beta(i))) / weight;

        double Sgamma = 0.0;
        double Sdelta = 0.0;

        for (std::size_t j = 0;
             j < layout.num_photon(); ++j) {

            Sgamma += std::norm(
                psi(layout.gamma(i, j))
            );

            Sdelta += std::norm(
                psi(layout.delta(i, j))
            );
        }

        Sgamma /= weight;
        Sdelta /= weight;

        const double Stotal =
            Salpha + Sbeta + Sgamma + Sdelta;

        spectrum << electron_grid.energy(i) << ","
                 << Salpha << ","
                 << Sbeta << ","
                 << Sgamma << ","
                 << Sdelta << ","
                 << Stotal << '\n';
    }
}


void write_time_resolved_fluorescence(
    std::ostream& output,
    double t,
    const StateVector& psi,
    const ContinuumLayout& layout,
    const ContinuumGrid& photon_grid)
{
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

        const double weight =
            photon_grid.weight(j);

        Sgamma /= weight;
        Sdelta /= weight;

        output << t << ","
               << photon_grid.energy(j) << ","
               << Sgamma << ","
               << Sdelta << '\n';
    }
}


void save_joint_spectrum(
    const StateVector& psi,
    const ContinuumLayout& layout,
    const ContinuumGrid& electron_grid,
    const ContinuumGrid& photon_grid,
    const std::string& filename)
{
    std::ofstream output(filename);

    if (!output) {
        throw std::runtime_error(
            "Could not open joint spectrum file"
        );
    }

    output << std::setprecision(16);

    output << "electron_energy,photon_energy,"
           << "Sgamma,Sdelta,Stotal\n";

    for (std::size_t i = 0;
         i < layout.num_electron(); ++i) {

        const double we = electron_grid.weight(i);

        for (std::size_t j = 0;
             j < layout.num_photon(); ++j) {

            const double wp = photon_grid.weight(j);

            const double weight = we * wp;

            const double Sgamma =
                std::norm(
                    psi(layout.gamma(i, j))
                ) / weight;

            const double Sdelta =
                std::norm(
                    psi(layout.delta(i, j))
                ) / weight;

            output << electron_grid.energy(i) << ","
                   << photon_grid.energy(j) << ","
                   << Sgamma << ","
                   << Sdelta << ","
                   << Sgamma + Sdelta << '\n';
        }
    }
}


void save_wavefunction(
    const StateVector& psi,
    const ContinuumLayout& layout,
    const ContinuumGrid& electron_grid,
    const ContinuumGrid& photon_grid,
    const std::string& prefix)
{
    std::ofstream ground(
        prefix + "_ground.csv"
    );

    std::ofstream zero_photon(
        prefix + "_zero_photon.csv"
    );

    std::ofstream one_photon(
        prefix + "_one_photon.csv"
    );

    if (!ground || !zero_photon || !one_photon) {

        throw std::runtime_error(
            "Could not open wavefunction files"
        );
    }

    ground << std::setprecision(17);
    zero_photon << std::setprecision(17);
    one_photon << std::setprecision(17);

    // Neutral ground state
    ground << "g_real,g_imag\n";

    const Complex g = psi(0);

    ground << g.real() << ","
           << g.imag() << '\n';

    // Zero-photon continuum
    zero_photon
        << "electron_energy,electron_weight,"
        << "alpha_real,alpha_imag,"
        << "beta_real,beta_imag\n";

    // One-photon continuum
    one_photon
        << "electron_energy,photon_energy,"
        << "electron_weight,photon_weight,"
        << "gamma_real,gamma_imag,"
        << "delta_real,delta_imag\n";

    for (std::size_t i = 0;
         i < layout.num_electron(); ++i) {

        const double eps = electron_grid.energy(i);
        const double we = electron_grid.weight(i);

        const Complex alpha =
            psi(layout.alpha(i));

        const Complex beta =
            psi(layout.beta(i));

        zero_photon
            << eps << ","
            << we << ","
            << alpha.real() << ","
            << alpha.imag() << ","
            << beta.real() << ","
            << beta.imag() << '\n';

        for (std::size_t j = 0;
             j < layout.num_photon(); ++j) {

            const double eps_l =
                photon_grid.energy(j);

            const double wp =
                photon_grid.weight(j);

            const Complex gamma =
                psi(layout.gamma(i, j));

            const Complex delta =
                psi(layout.delta(i, j));

            one_photon
                << eps << ","
                << eps_l << ","
                << we << ","
                << wp << ","
                << gamma.real() << ","
                << gamma.imag() << ","
                << delta.real() << ","
                << delta.imag() << '\n';
        }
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


void write_wavefunction_binary(
    const StateVector& psi,
    const ContinuumLayout& layout,
    const std::filesystem::path& filename
)
{
    const std::size_t Ne = layout.num_electron();
    const std::size_t Np = layout.num_photon();

    std::vector<double> buffer;

    buffer.reserve(
        2 * (1 + 2 * Ne + 2 * Ne * Np)
    );

    auto append = [&](const auto& z)
    {
        buffer.push_back(z.real());
        buffer.push_back(z.imag());
    };

    // Neutral ground state
    append(psi(0));

    // Alpha amplitudes
    for (std::size_t i = 0; i < Ne; ++i) {
        append(psi(layout.alpha(i)));
    }

    // Beta amplitudes
    for (std::size_t i = 0; i < Ne; ++i) {
        append(psi(layout.beta(i)));
    }

    // Gamma amplitudes
    for (std::size_t i = 0; i < Ne; ++i) {
        for (std::size_t j = 0; j < Np; ++j) {
            append(psi(layout.gamma(i, j)));
        }
    }

    // Delta amplitudes
    for (std::size_t i = 0; i < Ne; ++i) {
        for (std::size_t j = 0; j < Np; ++j) {
            append(psi(layout.delta(i, j)));
        }
    }

    // Write the numerical data directly to disk
    std::ofstream output(
        filename,
        std::ios::binary
    );

    if (!output) {
        throw std::runtime_error(
            "Could not open binary wavefunction file"
        );
    }

    output.write(
        reinterpret_cast<const char*>(buffer.data()),
        static_cast<std::streamsize>(
            buffer.size() * sizeof(double)
        )
    );

    output.close();

    if (!output) {
        throw std::runtime_error(
            "Failed to write binary wavefunction"
        );
    }
}


int main(int argc, char* argv[])
{

    // Physical constants
    const double pi = std::acos(-1.0);
    const double c = 137.0;

    // Helium parameters
    const double eps_ba = 1.5;
    const double det = 0.0;
    const double omega_0 = eps_ba + det;

    const double z_ag = 0.502;
    const double z_ba = 0.37323;

    // Laser parameters
    const double I0 = 1.246759e13;
    const double E0 = std::sqrt(I0 / 3.51e16);

    // Peak coupling strengths
    const double VI0 = z_ag * E0 / 2.0;
    const double Omega0 = z_ba * E0;

    const double AT_peak_diff = Omega0;

    // Spontaneous emission at resonance
    const double Vsp =
        z_ba * std::sqrt(
            2.0 * std::pow(omega_0, 3)
            / (pi * std::pow(c, 3))
        );

    const double kappa = 2.0 * pi * Vsp * Vsp;

    // Numerical parameters
    const double target_dt =
        (argc > 1) ? std::stod(argv[1]) : 5.0;

    const double electron_bandwidth =
        (argc > 2) ? std::stod(argv[2]) : 1.0;

    const int Ne_points =
        (argc > 3) ? std::stoi(argv[3]) : 26;

    const int Np_points =
        (argc > 4) ? std::stoi(argv[4]) : 25;

    const double pulse_duration_fs =
        (argc > 5) ? std::stod(argv[5]) : 44.0;

    if (!std::isfinite(pulse_duration_fs)
        || pulse_duration_fs <= 0.0) {
        throw std::invalid_argument(
            "Pulse duration must be finite and positive"
        );
    }

    if (!std::isfinite(target_dt) ||
        !std::isfinite(electron_bandwidth) ||
        target_dt <= 0.0 ||
        electron_bandwidth <= 0.0 ||
        Ne_points < 2 ||
        Np_points < 2) {

        std::cerr << "Invalid numerical parameters\n";
        return 1;
    }

    // Continuum grids
    const ContinuumGrid electron_grid(
        -electron_bandwidth * AT_peak_diff,
        electron_bandwidth * AT_peak_diff,
        Ne_points
    );

    const ContinuumGrid photon_grid =
        make_symmetric_log_grid(
            2.0 * kappa,
            0.1 * Omega0,
            2.4 * Omega0,
            40,
            126,
            126
        );

    const std::size_t Ne = electron_grid.size();
    const std::size_t Np = photon_grid.size();

    const ContinuumLayout layout(Ne, Np);
    const Eigen::Index dimension = layout.size();

    const double fwhm_fs = pulse_duration_fs;
    const double tau = units::fs_to_au(fwhm_fs);

    const double sigma =
        tau / (2.0 * std::sqrt(std::log(2.0)));

    // Laser-driven propagation
    const double t_start = -2.0 * tau;
    const double t_pulse_end = 2.0 * tau;

    const int pulse_steps = static_cast<int>(
        std::ceil(
            (t_pulse_end - t_start) / target_dt
        )
    );

    // Ensure that the final step lands exactly
    // at the end of the propagation interval
    const double dt =
        (t_pulse_end - t_start) / pulse_steps;

    // No additional spontaneous decay for now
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
        "results/helium_populations.csv"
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
    double max_population_error = 0.0;

    const int fluorescence_stride = 5;

    std::ofstream fluorescence_time_output(
        "results/helium_fluorescence_time.csv"
    );

    if (!fluorescence_time_output) {
        throw std::runtime_error(
            "Could not open time-resolved fluorescence file"
        );
    }

    fluorescence_time_output << std::setprecision(16);

    fluorescence_time_output
        << "t,photon_energy,Sgamma,Sdelta\n";

    write_time_resolved_fluorescence(
        fluorescence_time_output,
        t_start,
        psi,
        layout,
        photon_grid
    );

    const std::filesystem::path snapshot_directory =
        "results/pulse_snapshots";

    std::filesystem::create_directories(
        snapshot_directory
    );

    std::ofstream manifest(
        snapshot_directory / "manifest.csv"
    );

    if (!manifest) {
        throw std::runtime_error(
            "Could not open snapshot manifest"
        );
    }

    manifest << std::setprecision(17);
    manifest << "step,time_au,filename\n";

    auto save_snapshot =
        [&](std::size_t step, double time_au)
    {
        const std::string filename =
            "snapshot_"
            + std::to_string(step)
            + ".bin";

        write_wavefunction_binary(
            psi,
            layout,
            snapshot_directory / filename
        );

        manifest
            << step << ','
            << time_au << ','
            << filename << '\n';

        if (!manifest) {
            throw std::runtime_error(
                "Failed to write snapshot manifest"
            );
        }
    };

    const std::size_t snapshot_stride =
        (pulse_steps + 79) / 80;

    save_snapshot(0, t_start);

    // Stage 1: Laser-driven RK4 propagation
    for (int n = 0; n <= pulse_steps; ++n) {

        const double t = t_start + n * dt;

        const Populations P =
            calculate_populations(psi, layout);

        write_populations(output, t, P);
        
        if ((n + 1) % fluorescence_stride == 0 ||
            (n + 1) == pulse_steps) {

            write_time_resolved_fluorescence(
                fluorescence_time_output,
                t,
                psi,
                layout,
                photon_grid
            );
        }
        
        max_population_error = std::max(
            max_population_error,
            std::abs(P.total() - 1.0)
        );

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

        const std::size_t completed_steps = n + 1;

        if (
            completed_steps % snapshot_stride == 0
            || completed_steps == pulse_steps
        ) {
            save_snapshot(
                completed_steps,
                t_start + completed_steps * dt
            );
        }

    }

    // Save the complete pulse-end state
    const StateVector psi_pulse_end = psi;

    const Populations P_pulse_end =
        calculate_populations(psi_pulse_end, layout);

    manifest.close();

    if (!manifest) {
        throw std::runtime_error(
            "Failed to finalize snapshot manifest"
        );
    }

    // Stage 2: Analytical field-free propagation
    if (post_pulse_duration > 0.0) {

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
        "results/helium_fluorescence_pulse_end.csv"
    );

    // Fluorescence spectrum after further spontaneous decay
    save_fluorescence_spectrum(
        psi,
        layout,
        photon_grid,
        "results/helium_fluorescence_final.csv"
    );

    save_photoelectron_spectrum(
        psi_pulse_end,
        layout,
        electron_grid,
        "results/helium_photoelectron_pulse_end.csv"
    );

    save_photoelectron_spectrum(
        psi,
        layout,
        electron_grid,
        "results/helium_photoelectron_final.csv"
    );

    save_joint_spectrum(
        psi_pulse_end,
        layout,
        electron_grid,
        photon_grid,
        "results/helium_joint_pulse_end.csv"
    );

    save_joint_spectrum(
        psi,
        layout,
        electron_grid,
        photon_grid,
        "results/helium_joint_final.csv"
    );

    save_wavefunction(
        psi_pulse_end,
        layout,
        electron_grid,
        photon_grid,
        "results/helium_wavefunction_pulse_end"
    );

    save_wavefunction(
        psi,
        layout,
        electron_grid,
        photon_grid,
        "results/helium_wavefunction_final"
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



    const Populations P_final =
        calculate_populations(psi, layout);

    std::cout << "\nPhysical parameters\n";

    std::cout << "Peak electric field: "
            << E0 << '\n';

    std::cout << "Peak Rabi frequency: "
            << Omega0 << '\n';

    std::cout << "Pulse area / pi: "
            << Omega0 * sigma
                * std::sqrt(2.0 * pi) / pi
            << '\n';

    std::cout << "Spontaneous decay rate: "
            << kappa << '\n';

    std::cout << "Spontaneous lifetime (ps): "
            << units::au_to_fs(1.0 / kappa) / 1000.0
            << '\n';

    std::cout << "Time step: "
            << dt << '\n';

    std::cout << "\nFinal populations\n";

    std::cout << "Pg: " << P_final.Pg << '\n';
    std::cout << "Pa: " << P_final.Pa << '\n';
    std::cout << "Pb: " << P_final.Pb << '\n';
    std::cout << "Pgamma: " << P_final.Pgamma << '\n';
    std::cout << "Pdelta: " << P_final.Pdelta << '\n';

    std::cout << "Ionization yield: "
            << 1.0 - P_final.Pg << '\n';

    std::cout << "Total population: "
            << P_final.total() << '\n';

    std::cout << "Maximum population error: "
            << max_population_error << '\n';

    std::cout << "Pulse duration (fs): "
          << pulse_duration_fs << '\n';
          
    return 0;
}
