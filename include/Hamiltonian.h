#pragma once

#include "common.h"
#include "Lattice.h"
#include <xdiag/all.hpp>
#include <complex>

using namespace xdiag;
using namespace arma;

class Hamiltonian
{
private:
    Lattice *lattice;

    xdiag::OpSum ops;

    PermutationGroup Group;             // 对称群
    std::vector<Representation> Irreps; // 不可约表示

    xdiag::State AllPsi; // 保存所有本征向量
    arma::vec AllEn;     // 保存所有能量

    double theta;

    double h;

    int seed;

    int Nsites;

    int Nbonds;

    int Nplaqs;

    arma::cx_mat Sx;
    arma::cx_mat Sy;
    arma::cx_mat Sz;

    std::vector<std::tuple<int, int, int, int, int, int>> Plaquettes;

public:
    // ~Hamiltonian(); // Destructor declaratiosn

    Hamiltonian(Lattice *lattice, double theta, double h, int seed);

    void Lanczos(int Neig, bool outPsi);
    void LanczosArpack(int Neig, bool outPsi);
    void LOBPCG(int Neig, bool outPsi);
    void FullDiag(arma::vec &eigval, arma::cx_mat &eigvec, bool outPsi);
    void S_Moments(arma::cx_mat &eigvec, double *SxMoment, double *SyMoment, double *SzMoment);
    void SS_Correlations(arma::cx_mat &eigvec, double *SxSxCorr, double *SySyCorr, double *SzSzCorr);
    void Wp_Corr(arma::cx_mat &eigvec, double *WpCorrs);
    void MomentEnergy(int Neig, std::vector<std::string> &CusIrreps, bool outPsi);
    void MomentEnergyArpack(int Neig, std::vector<std::string> &CusIrreps, bool outPsi);
    void MomFullDiag(bool outPsi);

    void Fulldiag_cal(arma::vec &eigval, arma::cx_mat &eigvec, double T, bool isSmoments, bool isSScorr, bool isWpMoments);

    //

    void S_Moments(int ReState);
    void SS_Correlations(int ReState);
    void SSS_Chirality(int ReState);
    void Wp_Corr(int ReState);

    void WilsonLoop(int ReState, const uint32_t &sizeX, uint32_t *sitesX, const uint32_t &sizeY, uint32_t *sitesY, const uint32_t &sizeZ, uint32_t *sitesZ);

    //
    double GetVnE(arma::cx_mat &RDM);

    double CustomEE(const arma::cx_vec &vstate, const std::vector<int> &subsystem_sites);

    void TEE(int ReState, const std::vector<int> sitesA, const std::vector<int> sitesB, const std::vector<int> sitesC);

    void HalfEE(int ReState);

    double EE(State &psi, const uint32_t &size_A, uint32_t *sites_A);
    void TEE(int ReState, const uint32_t &size_A, uint32_t *sites_A, const uint32_t &size_B, uint32_t *sites_B, const uint32_t &size_C, uint32_t *sites_C);

    xdiag::ProductState CreateCustomState(xdiag::ProductState &psA, xdiag::ProductState &psB, const std::vector<int> &subsystemA, const std::vector<int> &subsystemB);

    void CreateCustomRDM(arma::cx_mat &RDM, const arma::cx_vec &vstate, Spinhalf &Block, Spinhalf &BlockA, Spinhalf &BlockB, const std::vector<int> &subsystem_sites);

    //
    void FTLM(int Rtqp, double LarVal, int N_Temps);
    void TPQ(int R_TPQ, double LarVal, int N_Temps, bool isSmoments, bool isSScorr, bool isWpMoments);
    void S_Moments(State &Psi, double norm2, int nTPQ, double &TotSx, double &TotSy, double &TotSz);
    void SS_Correlations(State &Psi, double norm2, int nTPQ, double &TotSxSx, double &TotSySy, double &TotSzSz);
    void Wp_Corr(State &Psi, double norm2, int nTPQ, double &TotWp);

    //
    void ReadCoordinates(std::vector<std::pair<double, double>> &coordinates);
    void ReadDSSF_Mline(std::vector<std::pair<double, double>> &Mline);
    void DSSF(double omegaMax, double deltaOmega, double eta, int maxIterations, int ReState);

    void myLanczos(xdiag::State &psi, int maxIterations, std::vector<double> &alphas, std::vector<double> &betas);

    //
};
