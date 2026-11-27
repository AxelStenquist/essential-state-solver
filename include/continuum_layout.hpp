
#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <stdexcept>

class ContinuumLayout {
public:
    ContinuumLayout(
        std::size_t num_electron,
        std::size_t num_photon
    )
        : Ne_(num_electron),
          Np_(num_photon)
    {
        if (Ne_ == 0 || Np_ == 0) {
            throw std::invalid_argument(
                "Continuum dimensions must be positive"
            );
        }
    }

    Eigen::Index ground() const noexcept
    {
        return 0;
    }

    Eigen::Index alpha(std::size_t i) const
    {
        check_electron(i);
        return static_cast<Eigen::Index>(1 + i);
    }

    Eigen::Index beta(std::size_t i) const
    {
        check_electron(i);
        return static_cast<Eigen::Index>(1 + Ne_ + i);
    }

    Eigen::Index gamma(
        std::size_t i,
        std::size_t j
    ) const
    {
        check_electron(i);
        check_photon(j);

        return static_cast<Eigen::Index>(
            1 + 2 * Ne_ + i * Np_ + j
        );
    }

    Eigen::Index delta(
        std::size_t i,
        std::size_t j
    ) const
    {
        check_electron(i);
        check_photon(j);

        return static_cast<Eigen::Index>(
            1 + 2 * Ne_ + Ne_ * Np_ + i * Np_ + j
        );
    }

    Eigen::Index size() const noexcept
    {
        return static_cast<Eigen::Index>(
            1 + 2 * Ne_ + 2 * Ne_ * Np_
        );
    }

    std::size_t num_electron() const noexcept
    {
        return Ne_;
    }

    std::size_t num_photon() const noexcept
    {
        return Np_;
    }

private:
    void check_electron(std::size_t i) const
    {
        if (i >= Ne_) {
            throw std::out_of_range(
                "Electron index out of range"
            );
        }
    }

    void check_photon(std::size_t j) const
    {
        if (j >= Np_) {
            throw std::out_of_range(
                "Photon index out of range"
            );
        }
    }

    std::size_t Ne_;
    std::size_t Np_;
};
