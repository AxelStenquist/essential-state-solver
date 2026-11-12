
#include <Eigen/Dense>

#include <complex>
#include <iostream>

int main()
{
    using Complex = std::complex<double>;

    // Define a two-state wavefunction
    Eigen::VectorXcd psi(2);

    psi << Complex(1.0, 0.0),
           Complex(0.0, 0.0);

    // Define a two-state Hamiltonian
    Eigen::MatrixXcd H(2, 2);

    H << 0.0, 0.5,
         0.5, 0.0;

    // Matrix-vector multiplication
    Eigen::VectorXcd Hpsi = H * psi;

    std::cout << "Wavefunction:\n" << psi << "\n\n";
    std::cout << "Hamiltonian:\n" << H << "\n\n";
    std::cout << "H * psi:\n" << Hpsi << "\n\n";

    // Calculate the norm
    std::cout << "Norm = " << psi.squaredNorm() << '\n';

    return 0;
}
