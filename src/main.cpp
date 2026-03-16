#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <complex>
#include <set>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <stdexcept>

#include <xdiag/all.hpp>
#include "common.h"
#include "Lattice.h"
#include "Hamiltonian.h"

using namespace xdiag;
using namespace arma;

int main(int argc, char **argv)
try
{
  say_hello();
  set_verbosity(0); // 设置全局输出级别

  Log("Start calculate ...");
  auto time0 = rightnow();
  std::cout << std::endl;

  if (argc != 3)
  {
    cerr << "Usage: " << argv[0] << " <theta> <field>" << endl;
    return 1;
  }

  // 获取命令行参数
  double theta = atof(argv[1]); // 参数 1：theta
  double Field = atof(argv[2]); // 参数 2：field

  cout << "theta: " << std::fixed << std::setprecision(4) << theta << endl;
  cout << "Field: " << std::fixed << std::setprecision(4) << Field << endl;

  Lattice lattice(2); // 0:6;  1:2*2*2; 2:3*2*2; 3:3*3*2; 4:24_C6; 5:4*3*2

  lattice.CyclicGroup();
  lattice.Irrep();

  int seed = 42;

  Hamiltonian Ham(&lattice, theta, Field, seed);

  if (1)
  {
    std::cout << "==================================== Zero Temperature ====================================" << std::endl;

    int Nstate = 2;
    //Ham.LOBPCG(Nstate, true);
    Ham.Lanczos(Nstate, true);
    //Ham.LanczosArpack(Nstate, true);

    //************************************************************************

    int ReState = 1;
    Ham.S_Moments(ReState);
    Ham.SS_Correlations(ReState);
    Ham.SSS_Chirality(ReState);

    Ham.Wp_Corr(ReState);

    int sizeX = 12;
    uint32_t *sitesX = new uint32_t[sizeX]{0, 7, 8, 3, 4, 11, 6, 1, 2, 9, 10, 5};

    int sizeY = 4;
    uint32_t *sitesY = new uint32_t[sizeY]{0, 7, 6, 1};

    int sizeZ = 6;
    uint32_t *sitesZ = new uint32_t[sizeZ]{0, 1, 2, 3, 4, 5};

    //Ham.WilsonLoop(ReState, sizeX, sitesX, sizeY, sitesY, sizeZ, sitesZ);

    delete[] sitesX;
    delete[] sitesY;
    delete[] sitesZ;

    Ham.HalfEE(ReState);

    uint32_t sizeA = 2;
    uint32_t *sitesA = new uint32_t[sizeA]{0, 1};
    uint32_t sizeB = 2;
    uint32_t *sitesB = new uint32_t[sizeB]{2, 3};
    uint32_t sizeC = 2;
    uint32_t *sitesC = new uint32_t[sizeC]{4, 5};

    Ham.TEE(ReState, sizeA, sitesA, sizeB, sitesB, sizeC, sitesC);
    delete[] sitesA;
    delete[] sitesB;
    delete[] sitesC;

    double omegaMax = 1.0;
    double deltaOmega = 0.01;
    double eta = 0.05;
    int MaxIter = 500;
    Ham.DSSF(omegaMax, deltaOmega, eta, MaxIter, ReState);
  }

  //************************** Translate ******************************/

  if (0)
  {
    std::cout << "==================================== Translate ====================================" << std::endl;

    std::vector<std::string> CusIrreps = {"0_0", "0_1"};

    int Nstate2 = 5;

    Ham.MomentEnergy(Nstate2, CusIrreps, true);
    // Ham.MomentEnergyArpack(Nstate2, CusIrreps, true);
  }

  if (0)
  {
    std::cout << "==================================== Finite Temperature 计算 =======================================" << std::endl;
    bool ComSmoments = true;
    bool ComSScorr = true;
    bool ComWpMoments = true;

    Ham.TPQ(2, 10, 1000, ComSmoments, ComSScorr, ComWpMoments);

    Ham.FTLM(2, 10, 1000);
  }

  if (0)
  {
    std::cout << "================================ Full Diagonalization =============================" << std::endl;
    arma::vec eigval;
    arma::cx_mat eigvec;
    Ham.FullDiag(eigval, eigvec, true);

    // Ham.MomFullDiag(true);

    double T = 10; // 设置温度

    bool ComSmoments = true;
    bool ComSScorr = true;
    bool ComWpMoments = true;
    Ham.Fulldiag_cal(eigval, eigvec, T, ComSmoments, ComSScorr, ComWpMoments);
  }

  auto time1 = rightnow();
  timing(time0, time1, "All Computation time", 0);
  std::cout << std::endl;

  return 0;
}

catch (const xdiag::Error &e)
{
  cerr << "XDiag error: " << e.what() << endl;
  return 1;
}
catch (const std::exception &e)
{
  cerr << "Standard exception: " << e.what() << endl;
  return 1;
}
