
#pragma once

#include <cmath>

namespace units {

inline constexpr double hartree_to_ev = 27.211386245988;
inline constexpr double atomic_time_to_fs = 0.024188843265;
inline constexpr double atomic_intensity = 3.5094452e16;

// Energy conversions
inline double ev_to_au(double energy)
{
    return energy / hartree_to_ev;
}

inline double au_to_ev(double energy)
{
    return energy * hartree_to_ev;
}

// Time conversions
inline double fs_to_au(double time)
{
    return time / atomic_time_to_fs;
}

inline double au_to_fs(double time)
{
    return time * atomic_time_to_fs;
}

inline double ps_to_au(double time)
{
    return fs_to_au(1000.0 * time);
}

inline double intensity_to_field(double intensity)
{
    return std::sqrt(intensity / atomic_intensity);
}

inline double field_to_intensity(double field)
{
    return atomic_intensity * field * field;
}

}
