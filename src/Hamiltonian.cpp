#include "common.h"
#include "Lattice.h"
#include <xdiag/all.hpp>
#include "Hamiltonian.h"
#include <complex>

using namespace xdiag;
using namespace arma;

Hamiltonian::Hamiltonian(Lattice *lattice_, double theta_, double h_, int seed_) : lattice(lattice_), theta(theta_), h(h_), seed(seed_) // ✅ 保存 lattice
{

    //// 现在 lattice 已经被正确初始化，可以安全使用
    Nsites = lattice->get_Nsites();

    Nbonds = lattice->get_Nbonds();

    Nplaqs = lattice->get_Nplaqs();

    Group = lattice->get_Group();

    Irreps = lattice->get_Irreps();

    Plaquettes = lattice->get_Plaquettes();

    //****************************** */

    double K = std::cos(theta * PI);
    double Kx = K;
    double Ky = K;
    double Kz = K;

    double G = -std::sin(theta * PI);
    double Gx = G;
    double Gy = G;
    double Gz = G;

    // double hx = -h / std::sqrt(3.0);
    //  double hy = -h / std::sqrt(3.0);
    //  double hz = -h / std::sqrt(3.0);

    auto TomlName = FileToml(fmt::format(lattice->get_TomlFile(), Nsites));

    // 读取算符和耦合常数
    auto ops_read = read_opsum(TomlName, "Interactions");

    // 初始化自旋矩阵
    Sx = arma::cx_mat(arma::mat({{0., 0.5}, {0.5, 0.}}), arma::mat({{0., 0.}, {0., 0.}}));
    Sy = arma::cx_mat(arma::mat({{0., 0.}, {0., 0.}}), arma::mat({{0., -0.5}, {0.5, 0.}}));
    Sz = arma::cx_mat(arma::mat({{0.5, 0.0}, {0.0, -0.5}}), arma::mat({{0., 0.}, {0., 0.0}}));

    arma::cx_mat SxSx = kron(Sx, Sx);
    arma::cx_mat SySy = kron(Sy, Sy);
    arma::cx_mat SzSz = kron(Sz, Sz);
    arma::cx_mat gSx = kron(Sy, Sz) + kron(Sz, Sy);
    arma::cx_mat gSy = kron(Sx, Sz) + kron(Sz, Sx);
    arma::cx_mat gSz = kron(Sx, Sy) + kron(Sy, Sx);

    // auto ops = OpSum();
    for (auto [cpl, op] : ops_read)
    {
        std::string type = op.type();
        auto sites = op.sites();

        if (type == "KitaevX")
        {
            ops += Kx * Op("Matrix", sites, SxSx);
        }
        else if (type == "KitaevY")
        {
            ops += Ky * Op("Matrix", sites, SySy);
        }
        else if (type == "KitaevZ")
        {
            ops += Kz * Op("Matrix", sites, SzSz);
        }

        if (type == "GammaX")
        {
            ops += Gx * Op("Matrix", sites, gSx);
        }
        else if (type == "GammaY")
        {
            ops += Gy * Op("Matrix", sites, gSy);
        }
        else if (type == "GammaZ")
        {
            ops += Gz * Op("Matrix", sites, gSz);
        }
    }

    // *************************** 磁场 ***************************************
    double Htheta = 0.00; // polar angle of field from c* direction (degrees)
    double Hpsi = 0.00;   // azimuthal angle of field from a -> c direction (degrees)

    // 定义晶格方向矢量
    std::vector<double> ha = {1.0, 1.0, -2.0};
    Normalize(ha.size(), ha.data()); // crystallographic a direction of honeycomb

    std::vector<double> hb = {-1.0, 1.0, 0.0};
    Normalize(hb.size(), hb.data()); // crystallographic b direction of honeycomb

    std::vector<double> hc = {1.0, 1.0, 1.0};
    Normalize(hc.size(), hc.data()); // crystallographic c* direction of honeycomb

    // 计算磁场分量
    std::vector<double> trans(3);
    trans[0] = h * (sin(PI * Htheta / 180.0) * (cos(PI * Hpsi / 180.0) * ha[0] + sin(PI * Hpsi / 180.0) * hb[0]) + cos(PI * Htheta / 180.0) * hc[0]);
    trans[1] = h * (sin(PI * Htheta / 180.0) * (cos(PI * Hpsi / 180.0) * ha[1] + sin(PI * Hpsi / 180.0) * hb[1]) + cos(PI * Htheta / 180.0) * hc[1]);
    trans[2] = h * (sin(PI * Htheta / 180.0) * (cos(PI * Hpsi / 180.0) * ha[2] + sin(PI * Hpsi / 180.0) * hb[2]) + cos(PI * Htheta / 180.0) * hc[2]);

    double hx = trans[0];
    double hy = trans[1];
    double hz = trans[2];

    // auto ops = OpSum();
    for (auto [cpl, op] : ops_read)
    {
        std::string type = op.type();
        auto sites = op.sites();

        if (type == "FieldX")
        {
            ops += hx * Op("Matrix", sites, Sx);
        }
        else if (type == "FieldY")
        {
            ops += hy * Op("Matrix", sites, Sy);
        }
        else if (type == "FieldZ")
        {
            ops += hz * Op("Matrix", sites, Sz);
        }
    }

    // XDIAG_SHOW(ops);

    // 输出磁场信息（可选）
    std::cout << "      H = " << std::setw(9) << h << std::endl;
    std::cout << "  theta = " << std::setw(9) << Htheta / 180.0 << " PI" << std::endl;
    std::cout << "    psi = " << std::setw(9) << Hpsi / 180.0 << " PI" << std::endl;
    std::cout << "   hvec =  (" << trans[0] << ", " << trans[1] << ", " << trans[2] << ") xyz" << std::endl;
    std::cout << "   hvec =  (" << sin(PI * Htheta / 180.0) * cos(PI * Hpsi / 180.0) << ", " << sin(PI * Htheta / 180.0) * sin(PI * Hpsi / 180.0) << ", " << cos(PI * Htheta / 180.0) << ") abc*" << std::endl;
    std::cout << std::endl;
}