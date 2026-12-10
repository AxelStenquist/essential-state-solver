
#include "continuum_grid.hpp"
#include "grid_factory.hpp"
#include "units.hpp"
#include "state_layout.hpp"
#include "observables.hpp"
#include "physical_system.hpp"
#include "simulation.hpp"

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
#include <limits>
#include <functional>
#include <utility>

void save_fluorescence_spectrum(
    const StateVector& psi,
    const StateLayout& layout,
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

    const auto Sgamma = channel_spectrum(
        psi, layout, "gamma", 1, photon_grid
    );

    const auto Sdelta = channel_spectrum(
        psi, layout, "delta", 1, photon_grid
    );

    for (std::size_t j = 0;
         j < photon_grid.size(); ++j) {

        spectrum << photon_grid.energy(j) << ","
                 << Sgamma[j] << ","
                 << Sdelta[j] << ","
                 << Sgamma[j] + Sdelta[j] << '\n';
    }
}


void save_photoelectron_spectrum(
    const StateVector& psi,
    const StateLayout& layout,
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

    const auto Salpha = channel_spectrum(
        psi, layout, "alpha", 0, electron_grid
    );

    const auto Sbeta = channel_spectrum(
        psi, layout, "beta", 0, electron_grid
    );

    const auto Sgamma = channel_spectrum(
        psi, layout, "gamma", 0, electron_grid
    );

    const auto Sdelta = channel_spectrum(
        psi, layout, "delta", 0, electron_grid
    );

    for (std::size_t i = 0;
         i < electron_grid.size(); ++i) {

        const double Stotal =
            Salpha[i] + Sbeta[i]
            + Sgamma[i] + Sdelta[i];

        spectrum << electron_grid.energy(i) << ","
                 << Salpha[i] << ","
                 << Sbeta[i] << ","
                 << Sgamma[i] << ","
                 << Sdelta[i] << ","
                 << Stotal << '\n';
    }
}


void write_time_resolved_fluorescence(
    std::ostream& output,
    double t,
    const StateVector& psi,
    const StateLayout& layout,
    const ContinuumGrid& photon_grid)
{
    const auto Sgamma = channel_spectrum(
        psi, layout, "gamma", 1, photon_grid
    );

    const auto Sdelta = channel_spectrum(
        psi, layout, "delta", 1, photon_grid
    );

    for (std::size_t j = 0;
         j < photon_grid.size(); ++j) {

        output << t << ","
               << photon_grid.energy(j) << ","
               << Sgamma[j] << ","
               << Sdelta[j] << '\n';
    }
}


void save_joint_spectrum(
    const StateVector& psi,
    const StateLayout& layout,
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

    const auto Sgamma = channel_spectrum_nd(
        psi,
        layout,
        "gamma",
        {0, 1},
        {
            std::cref(electron_grid),
            std::cref(photon_grid)
        }
    );

    const auto Sdelta = channel_spectrum_nd(
        psi,
        layout,
        "delta",
        {0, 1},
        {
            std::cref(electron_grid),
            std::cref(photon_grid)
        }
    );

    const std::size_t Ne = electron_grid.size();
    const std::size_t Np = photon_grid.size();

    for (std::size_t i = 0; i < Ne; ++i) {
        for (std::size_t j = 0; j < Np; ++j) {

            const std::size_t k = i * Np + j;

            output << electron_grid.energy(i) << ","
                   << photon_grid.energy(j) << ","
                   << Sgamma.values[k] << ","
                   << Sdelta.values[k] << ","
                   << Sgamma.values[k]
                      + Sdelta.values[k] << '\n';
        }
    }
}


void save_wavefunction(
    const StateVector& psi,
    const StateLayout& layout,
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

    const Complex g =
        psi(layout.index("g", {}));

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
         i < electron_grid.size(); ++i) {

        const double eps = electron_grid.energy(i);
        const double we = electron_grid.weight(i);

        const Complex alpha =
            psi(layout.index("alpha", {i}));

        const Complex beta =
            psi(layout.index("beta", {i}));

        zero_photon
            << eps << ","
            << we << ","
            << alpha.real() << ","
            << alpha.imag() << ","
            << beta.real() << ","
            << beta.imag() << '\n';

        for (std::size_t j = 0;
             j < photon_grid.size(); ++j) {

            const double eps_l =
                photon_grid.energy(j);

            const double wp =
                photon_grid.weight(j);

            const Complex gamma =
                psi(layout.index("gamma", {i, j}));

            const Complex delta =
                psi(layout.index("delta", {i, j}));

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

Populations calculate_helium_populations(
    const StateVector& psi,
    const StateLayout& layout)
{
    Populations P;

    P.Pg = channel_population(psi, layout, "g");
    P.Pa = channel_population(psi, layout, "alpha");
    P.Pb = channel_population(psi, layout, "beta");

    P.Pgamma = channel_population(
        psi, layout, "gamma"
    );

    P.Pdelta = channel_population(
        psi, layout, "delta"
    );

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
    const StateLayout& layout,
    const std::filesystem::path& filename)
{
    std::vector<double> buffer;

    buffer.reserve(2 * layout.size());


    // Preserve the existing binary channel ordering

    for (const auto& name :
         {"g", "alpha", "beta", "gamma", "delta"}) {

        const auto& channel =
            layout.channel(name);

        for (std::size_t k = 0;
             k < channel.size; ++k) {

            const Complex amplitude =
                psi(channel.offset + k);

            buffer.push_back(amplitude.real());

            buffer.push_back(amplitude.imag());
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

    // Optional mode and control-field amplitude ratio.
    const std::string mode = (argc > 6) ? argv[6] : "";

    const bool pulse_end_only = mode == "--pulse-end-only";
    const bool control_enabled =
        mode == "--control" || mode == "--control-ionization";
    const bool control_ionization = mode == "--control-ionization";

    if ((!mode.empty() && !pulse_end_only && !control_enabled)
        || argc > 8 || (argc > 7 && !control_enabled)) {
        throw std::invalid_argument("Invalid simulation mode");
    }

    const double control_field_ratio =
        (control_enabled && argc > 7) ? std::stod(argv[7]) : 1.0;

    if (!std::isfinite(control_field_ratio)
        || control_field_ratio <= 0.0) {
        throw std::invalid_argument("Control field ratio must be finite and positive");
    }

    // Isolate control-pulse runs from the original single-pulse results.
    std::string output_directory = "results/";
    if (control_enabled) {
        output_directory += "two_pulse/";
        output_directory += control_ionization
            ? "with_ionization/" : "rotation_only/";
        output_directory += "f_" + std::to_string(control_field_ratio) + "/";
    }
    std::filesystem::create_directories(output_directory);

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

    const double fwhm_fs = pulse_duration_fs;
    const double tau = units::fs_to_au(fwhm_fs);

    const double sigma =
        tau / (2.0 * std::sqrt(std::log(2.0)));

    // Laser-driven propagation
    const double t_start = -2.0 * tau;
    const double t_pulse_end = 2.0 * tau;

    // Control pulse: area pi/2 within the finite Gaussian window.
    const double control_phase = pi / 2.0;
    const double control_area = pi / 2.0;
    const double control_E0 = control_field_ratio * E0;

    const double gaussian_factor =
        std::sqrt(pi / std::log(4.0))
        * std::erf(2.0 * std::sqrt(std::log(4.0)));

    const double control_tau =
        control_area / (z_ba * control_E0 * gaussian_factor);

    const double control_gap = units::fs_to_au(10.0);
    const double control_start = t_pulse_end + control_gap;
    const double control_center = control_start + 2.0 * control_tau;
    const double control_end = control_center + 2.0 * control_tau;

    if (control_enabled &&
        (!std::isfinite(control_end)
         || control_end <= control_start
         || (control_end - control_start) / target_dt
             > static_cast<double>(std::numeric_limits<int>::max() - 1))) {
        throw std::invalid_argument("Invalid control propagation interval");
    }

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

    // ======================================================
    // Physical system
    // ======================================================

    PhysicalSystem helium_base;


    // Internal states in the resonant rotating frame

    helium_base.add_state("g", 0.0);
    helium_base.add_state("a", 0.0);
    helium_base.add_state("b", 0.0);


    // Continua

    helium_base.add_continuum(
        "electron", electron_grid
    );

    helium_base.add_continuum(
        "photon", photon_grid
    );


    // Physical channels

    helium_base.add_channel("g", "g", {});

    helium_base.add_channel(
        "alpha", "a", {"electron"}
    );

    helium_base.add_channel(
        "beta", "b", {"electron"}
    );

    helium_base.add_channel(
        "gamma", "a", {"electron", "photon"}
    );

    helium_base.add_channel(
        "delta", "b", {"electron", "photon"}
    );

    // Spontaneous emission

    helium_base.add_directional_interaction(
        "beta", "gamma", Vsp
    );


    // Decay into the omitted two-photon continuum

    helium_base.add_directional_interaction(
        "delta", std::nullopt, Vsp
    );

    const StateLayout state_layout =
        helium_base.build_layout();

    const Eigen::Index dimension =
        static_cast<Eigen::Index>(
            state_layout.size()
        );

    // ======================================================
    // First laser pulse
    // ======================================================

    PhysicalSystem helium = helium_base;

    helium.add_field(
        "laser",
        [envelope](double t) {
            return Complex(envelope(t), 0.0);
        }
    );


    // Photoionization

    helium.add_directional_interaction(
        "g", "alpha", VI0,
        std::nullopt, "laser"
    );


    // Ionic Rabi coupling

    helium.add_hermitian_interaction(
        "alpha", "beta",
        Omega0 / 2.0, "laser"
    );

    helium.add_hermitian_interaction(
        "gamma", "delta",
        Omega0 / 2.0, "laser"
    );

    // Initial state
    StateVector psi = StateVector::Zero(dimension);

    psi(state_layout.index("g", {})) = 1.0;

    // Output populations
    std::ofstream output(
        output_directory + "helium_populations.csv"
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
        output_directory + "helium_fluorescence_time.csv"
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
        state_layout,
        photon_grid
    );

    const std::filesystem::path snapshot_directory =
        output_directory + "pulse_snapshots";

    std::ofstream manifest;

    if (!pulse_end_only) {

        std::filesystem::create_directories(
            snapshot_directory
        );

        manifest.open(
            snapshot_directory / "manifest.csv"
        );

        if (!manifest) {
            throw std::runtime_error(
                "Could not open snapshot manifest"
            );
        }

        manifest << std::setprecision(17);
        manifest << "step,time_au,filename\n";
    }

    auto save_snapshot =
        [&](std::size_t step,
            double time_au,
            const StateVector& snapshot_state)
    {
        
        if (pulse_end_only) {
            return;
        }
        
        const std::string filename =
            "snapshot_"
            + std::to_string(step)
            + ".bin";

        write_wavefunction_binary(
            snapshot_state,
            state_layout,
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

    // ======================================================
    // Control-pulse physical system
    // ======================================================

    PhysicalSystem helium_control = helium_base;

    if (control_enabled) {

        const Complex phase =
            std::polar(1.0, control_phase);

        const double control_Omega0 =
            z_ba * control_E0;

        const double control_VI0 =
            z_ag * control_E0 / 2.0;


        // Complex laser field

        helium_control.add_field(
            "control_laser",
            [control_center, control_tau, phase](double t) {

                const double x =
                    (t - control_center) / control_tau;

                return std::exp(
                    -std::log(4.0) * x * x
                ) * phase;
            }
        );


        // Ionic Rabi coupling

        helium_control.add_hermitian_interaction(
            "alpha", "beta",
            control_Omega0 / 2.0,
            "control_laser"
        );

        helium_control.add_hermitian_interaction(
            "gamma", "delta",
            control_Omega0 / 2.0,
            "control_laser"
        );


        // Optional photoionization

        if (control_ionization) {

            helium_control.add_directional_interaction(
                "g", "alpha",
                control_VI0,
                std::nullopt,
                "control_laser"
            );
        }
    }


    // Control-pulse integration parameters

    const int control_steps = control_enabled
        ? static_cast<int>(
            std::ceil(
                (control_end - control_start)
                / target_dt
            )
        )
        : 0;

    const double control_dt = control_enabled
        ? (control_end - control_start) / control_steps
        : 0.0;

    const int control_stride = control_enabled
        ? std::max(1, (control_steps - 1) / 40 + 1)
        : 1;

    const int gap_samples = 4;

    // ======================================================
    // Configure the simulation
    // ======================================================

    Simulation simulation(helium_base);

    simulation.set_initial_state("g");


    // Stage 1: First laser pulse

    simulation.add_uniform_rk4_stage(
        helium,
        t_start,
        t_pulse_end,
        pulse_steps
    );


    // Additional observation times for analytical stages

    std::vector<double> observation_times;


    if (control_enabled) {

        // Stage 2: Field-free gap

        simulation.add_stage(
            helium_base,
            t_pulse_end,
            control_start,
            PropagationMethod::Analytical
        );


        // Preserve the original gap observation times

        for (int n = 1; n <= gap_samples; ++n) {

            const double duration =
                control_gap * static_cast<double>(n)
                / gap_samples;

            const double t = (n == gap_samples)
                ? control_start
                : t_pulse_end + duration;

            observation_times.push_back(t);
        }


        // Stage 3: Control pulse

        simulation.add_uniform_rk4_stage(
            helium_control,
            control_start,
            control_end,
            control_steps
        );

    } else if (!pulse_end_only &&
            post_pulse_duration > 0.0) {

        // Preserve the original post-pulse observation times

        for (int n = 1;
            n <= post_pulse_samples; ++n) {

            const double duration =
                post_pulse_duration
                * static_cast<double>(n)
                / post_pulse_samples;

            observation_times.push_back(
                t_pulse_end + duration
            );
        }


        // Stage 2: Long-time spontaneous emission

        simulation.add_stage(
            helium_base,
            t_pulse_end,
            observation_times.back(),
            PropagationMethod::Analytical
        );
    }


    simulation.set_observation_times(
        observation_times
    );

    // ======================================================
    // Helium-specific observations
    // ======================================================

    std::size_t first_index = 0;

    std::size_t gap_index = 0;

    std::size_t control_index = 0;


    // Retain important intermediate results

    Populations first_end;

    StateVector psi_pulse_end;

    simulation.add_observer(
        [&](double t,
            const StateVector& state,
            const StateLayout& observation_layout)
        {
            const Populations P =
                calculate_helium_populations(
                    state,
                    observation_layout
                );


            // ==================================================
            // First laser pulse
            // ==================================================

            if (t <= t_pulse_end) {

                const std::size_t n = first_index++;


                // Preserve the original output time convention

                const double time =
                    t_start + static_cast<double>(n) * dt;


                write_populations(output, time, P);


                // Time-resolved fluorescence

                if ((n + 1) % fluorescence_stride == 0 ||
                    (n + 1) == pulse_steps) {

                    write_time_resolved_fluorescence(
                        fluorescence_time_output,
                        time,
                        state,
                        observation_layout,
                        photon_grid
                    );
                }


                // Population conservation diagnostic

                max_population_error = std::max(
                    max_population_error,
                    std::abs(P.total() - 1.0)
                );


                // Accumulated two-photon loss

                if (n > 0) {

                    accumulated_delta_loss +=
                        0.5 * kappa * dt
                        * (previous_Pdelta + P.Pdelta);
                }

                previous_Pdelta = P.Pdelta;


                // Binary snapshots

                if (n == 0 ||
                    n % snapshot_stride == 0 ||
                    n == pulse_steps) {

                    save_snapshot(n, time, state);
                }


                // End of first pulse

                if (n == pulse_steps) {

                    first_end = P;

                    if (control_enabled) {

                        save_wavefunction(
                            state,
                            state_layout,
                            electron_grid,
                            photon_grid,
                            output_directory
                            + "helium_wavefunction_first_pulse_end"
                        );

                    } else {

                        psi_pulse_end = state;
                    }
                }

                return;
            }


            // ==================================================
            // Field-free gap
            // ==================================================

            if (control_enabled &&
                t <= control_start) {

                ++gap_index;

                write_populations(output, t, P);

                write_time_resolved_fluorescence(
                    fluorescence_time_output,
                    t,
                    state,
                    observation_layout,
                    photon_grid
                );


                save_snapshot(
                    pulse_steps + gap_index,
                    t,
                    state
                );


                max_population_error = std::max(
                    max_population_error,
                    std::abs(P.total() - 1.0)
                );


                // End of the field-free gap

                if (t == control_start) {

                    // Exact accumulated delta loss

                    accumulated_delta_loss +=
                        first_end.Pdelta
                        * (-std::expm1(
                            -kappa * control_gap
                        ));

                    previous_Pdelta = P.Pdelta;


                    save_wavefunction(
                        state,
                        state_layout,
                        electron_grid,
                        photon_grid,
                        output_directory
                        + "helium_wavefunction_control_start"
                    );
                }

                return;
            }


            // ==================================================
            // Control pulse
            // ==================================================

            if (control_enabled) {

                ++control_index;

                write_populations(output, t, P);


                // Accumulated delta loss

                accumulated_delta_loss +=
                    0.5 * kappa * control_dt
                    * (previous_Pdelta + P.Pdelta);

                previous_Pdelta = P.Pdelta;


                max_population_error = std::max(
                    max_population_error,
                    std::abs(P.total() - 1.0)
                );


                // Time-resolved fluorescence

                if (control_index % fluorescence_stride == 0 ||
                    control_index == control_steps) {

                    write_time_resolved_fluorescence(
                        fluorescence_time_output,
                        t,
                        state,
                        observation_layout,
                        photon_grid
                    );
                }


                // Binary snapshots

                if (control_index % control_stride == 0 ||
                    control_index == control_steps) {

                    save_snapshot(
                        pulse_steps
                        + gap_samples
                        + control_index,
                        t,
                        state
                    );
                }


                // End of control pulse

                if (t == control_end) {

                    psi_pulse_end = state;
                }

                return;
            }


            // ==================================================
            // Long-time spontaneous emission
            // ==================================================

            write_populations(output, t, P);
        }
    );

    // ======================================================
    // Execute the complete simulation
    // ======================================================

    psi = simulation.run().final_state;


    // Verify that the expected observations were generated

    if (first_index !=
        static_cast<std::size_t>(pulse_steps) + 1) {

        throw std::runtime_error(
            "Incorrect number of first-pulse observations"
        );
    }

    if (control_enabled) {

        if (gap_index !=
            static_cast<std::size_t>(gap_samples) ||

            control_index !=
            static_cast<std::size_t>(control_steps)) {

            throw std::runtime_error(
                "Incorrect number of control-stage observations"
            );
        }
    }

    if (psi_pulse_end.size() != dimension) {

        throw std::runtime_error(
            "Pulse-end wavefunction was not recorded"
        );
    }


    // Control-pulse metadata and diagnostics

    if (control_enabled) {

        // Metadata for the snapshot analysis in Python.
        std::ofstream metadata(output_directory + "control_parameters.csv");

        if (!metadata) {
            throw std::runtime_error("Could not open control metadata");
        }

        metadata << std::setprecision(17);
        metadata << "field_ratio,intensity_ratio,phase_rad,area_rad,"
                 << "tau1_fs,tau2_fs,first_end_au,control_start_au,"
                 << "control_center_au,control_end_au,kappa,"
                 << "dt1_au,dt2_au,ionization_enabled,Ne,Np\n";

        metadata << control_field_ratio << ','
                 << control_field_ratio * control_field_ratio << ','
                 << control_phase << ',' << control_area << ','
                 << fwhm_fs << ',' << units::au_to_fs(control_tau) << ','
                 << t_pulse_end << ',' << control_start << ','
                 << control_center << ',' << control_end << ','
                 << kappa << ',' << dt << ',' << control_dt << ','
                 << control_ionization << ',' << Ne << ',' << Np << '\n';

        metadata.close();
        if (!metadata) {
            throw std::runtime_error("Failed to write control metadata");
        }

        const Populations control_final = calculate_helium_populations(psi, state_layout);

        std::cout << std::scientific << std::setprecision(12);
        std::cout << "\nControl-pulse simulation\n";
        std::cout << "Output directory: " << output_directory << '\n';
        std::cout << "Control field ratio: " << control_field_ratio << '\n';
        std::cout << "Control area / pi: " << control_area / pi << '\n';
        std::cout << "Control duration (fs): "
                  << units::au_to_fs(control_tau) << '\n';
        std::cout << "Control center (fs): "
                  << units::au_to_fs(control_center) << '\n';
        std::cout << "Control time step (a.u.): " << control_dt << '\n';
        std::cout << "Control ionization enabled: " << control_ionization << '\n';
        std::cout << "Pg after first pulse: " << first_end.Pg << '\n';
        std::cout << "Pg after control pulse: " << control_final.Pg << '\n';
        std::cout << "Additional neutral depletion: "
                  << first_end.Pg - control_final.Pg << '\n';
        std::cout << "Maximum population error: "
                  << max_population_error << '\n';
        std::cout << "Accumulated delta loss: "
                  << accumulated_delta_loss << '\n';
        std::cout << "Corrected control-end population: "
                  << control_final.total() + accumulated_delta_loss << '\n';
    }

    const Populations P_pulse_end =
        calculate_helium_populations(
            psi_pulse_end, state_layout
        );
    
    if (!pulse_end_only) {

        manifest.close();

        if (!manifest) {
            throw std::runtime_error(
                "Failed to finalize snapshot manifest"
            );
        }
    }

    save_wavefunction(
        psi_pulse_end,
        state_layout,
        electron_grid,
        photon_grid,
        output_directory + "helium_wavefunction_pulse_end"
    );

    if (control_enabled) {

        save_photoelectron_spectrum(
            psi_pulse_end, state_layout, electron_grid,
            output_directory + "helium_photoelectron_pulse_end.csv"
        );

        save_fluorescence_spectrum(
            psi_pulse_end, state_layout, photon_grid,
            output_directory + "helium_fluorescence_pulse_end.csv"
        );

        // Long-time dynamics will be calculated analytically in Python.
        std::cout << "Two-pulse simulation completed\n";
        return 0;
    }

    if (pulse_end_only) {

        std::cout
            << "Pulse-end-only simulation completed\n";

        return 0;
    }

    // Exact accumulated delta loss after the pulse
    accumulated_delta_loss +=
        P_pulse_end.Pdelta
        * (-std::expm1(-kappa * post_pulse_duration));

    // Fluorescence spectrum immediately after the pulse
    save_fluorescence_spectrum(
        psi_pulse_end,
        state_layout,
        photon_grid,
        output_directory + "helium_fluorescence_pulse_end.csv"
    );

    save_photoelectron_spectrum(
        psi_pulse_end,
        state_layout,
        electron_grid,
        output_directory + "helium_photoelectron_pulse_end.csv"
    );

    
    save_joint_spectrum(
        psi_pulse_end,
        state_layout,
        electron_grid,
        photon_grid,
        output_directory + "helium_joint_pulse_end.csv"
    );

    // Fluorescence spectrum after further spontaneous decay
    save_fluorescence_spectrum(
        psi,
        state_layout,
        photon_grid,
        output_directory + "helium_fluorescence_final.csv"
    );

    save_photoelectron_spectrum(
        psi,
        state_layout,
        electron_grid,
        output_directory + "helium_photoelectron_final.csv"
    );

    save_joint_spectrum(
        psi,
        state_layout,
        electron_grid,
        photon_grid,
        output_directory + "helium_joint_final.csv"
    );

    save_wavefunction(
        psi,
        state_layout,
        electron_grid,
        photon_grid,
        output_directory + "helium_wavefunction_final"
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
        calculate_helium_populations(psi, state_layout);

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
