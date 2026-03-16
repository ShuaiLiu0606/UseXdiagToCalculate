#include "Hamiltonian.h"
#include "Lattice.h"
#include "common.h"
#include <xdiag/all.hpp>

#include <iostream>

using namespace xdiag;
using namespace arma;

void Hamiltonian::FullDiag(arma::vec &eigval, arma::cx_mat &eigvec, bool outPsi)
{
    std::string base_dir = "Full_Results";
    std::filesystem::create_directories(base_dir);

    std::string EnFileName = base_dir + "/Eigenvalue.dat";
    std::ofstream EnFile(EnFileName);
    if (!EnFile)
    {
        throw std::runtime_error("Failed to open Eigenvalue.dat");
    }

    std::string PsiDir = base_dir + "/States";
    if (outPsi)
    {
        std::filesystem::create_directories(PsiDir);
    }

    Log("Creating block ...");
    tic();
    auto block = Spinhalf(Nsites);

    // XDIAG_SHOW(block);
    // 遍历所有自旋构型并打印信息
    for (auto spins : block)
    {                                      // 遍历所有可能的自旋构型
        Log(2, "{}", to_string(spins));    // 打印当前自旋构型(所有基矢)的字符串表示（如"↑↓↑↓"）
        Log(2, "{}", index(block, spins)); // 打印当前构型在基态中的索引
    }
    Log("Hdim: {}", size(block));
    toc();

    std::cout << std::endl;

    arma::cx_mat Hmat = matrixC(ops, block);
    // Hmat.print(); // 打印矩阵

    if (arma_config::debug && !arma::approx_equal(Hmat, Hmat.t(), "absdiff", 1e-10))
    {
        Log("警告：哈密顿量矩阵不是厄米特矩阵！");
    }

    Log("Running FullDiag ...");
    tic();

    // （计算特征值和特征向量）
    if (!arma::eig_sym(eigval, eigvec, Hmat))
    {
        EnFile.close();
        throw std::runtime_error("对角化计算失败！");
    }
    toc();
    std::cout << std::endl;

    // eigval.print(); // 输出能量
    for (size_t i = 0; i < eigvec.n_cols; i++)
    {
        EnFile << i << "    " << std::fixed << std::setprecision(14) << eigval(i) << std::endl;
        std::cout << "Energy " << i << ": " << std::fixed << std::setprecision(8) << eigval(i) << std::endl;

        if (outPsi)
        {
            std::string fname = PsiDir + "/Spec_S" + std::to_string(i) + ".bin";
            Vec_fwrite_complex(fname, eigvec.col(i)); // 将特征向量写入二进制文件
        }
    }

    EnFile.close();

    std::cout << std::endl;
}

void Hamiltonian::MomFullDiag(bool outPsi)
{
    std::cout << "============================== Momentum Full Diagonalization ==============================" << std::endl;

    std::string base_dir = "Full_Results";
    std::filesystem::create_directories(base_dir);
    std::string EnFileName = base_dir + "/MoEigenvalue.dat";
    std::ofstream MoEnFile(EnFileName, std::ios::app);

    std::string PsiDir = base_dir + "/MomentStates";
    if (outPsi)
    {
        std::filesystem::create_directories(PsiDir);
    }

    for (int k = 0; k < Irreps.size(); k++)
    {

        Representation Irrep = Irreps[k];

        Log("Creating block ...");
        tic();
        auto block = Spinhalf(Nsites, Irrep);

        // XDIAG_SHOW(block);
        // 遍历所有自旋构型并打印信息
        for (auto spins : block)
        {                                      // 遍历所有可能的自旋构型
            Log(2, "{}", to_string(spins));    // 打印当前自旋构型(所有基矢)的字符串表示（如"↑↓↑↓"）
            Log(2, "{}", index(block, spins)); // 打印当前构型在基态中的索引
        }
        Log("Hdim: {}", size(block));
        toc();

        std::cout << std::endl;

        arma::cx_mat Hmat = matrixC(ops, block);

        // Hmat.print(); // 打印矩阵

        if (arma_config::debug && !arma::approx_equal(Hmat, Hmat.t(), "absdiff", 1e-10))
        {
            Log("警告：哈密顿量矩阵不是厄米特矩阵！");
        }

        Log("Running FullDiag ...");
        tic();

        arma::vec eigval;
        arma::cx_mat eigvec;
        // （计算特征值和特征向量）
        if (!arma::eig_sym(eigval, eigvec, Hmat))
        {
            MoEnFile.close();
            throw std::runtime_error("对角化计算失败！");
        }
        toc();

        // eigval.print(); // 输出能量

        for (size_t i = 0; i < eigval.n_elem; ++i)
        {
            MoEnFile << i << "    " << std::fixed << std::setprecision(14) << eigval(i) << std::endl;

            std::cout << "Energy " << i << ": " << std::fixed << std::setprecision(8) << eigval(i) << std::endl;

            if (outPsi)
            {
                const std::string fname = PsiDir + "/Spec_k" + std::to_string(k) + "_S" + std::to_string(i) + ".bin";
                Vec_fwrite_complex(fname, eigvec.col(i)); // 将特征向量写入二进制文件
            }
        }

        std::cout << "======================================= " << std::endl;
        std::cout << std::endl;
    }

    MoEnFile.close();

    std::cout << std::endl;
}

void Hamiltonian::Fulldiag_cal(arma::vec &eigval, arma::cx_mat &eigvec, double T, bool isSmoments, bool isSScorr, bool isWpMoments)
{
    Log("Running Full diagonalization finite-T calculation ...");
    auto time0 = rightnow();

    std::string base_dir = "Full_Results";

    std::string out_file2;
    std::ofstream ofc2;
    bool writePhy = (isSmoments || isSScorr || isWpMoments);
    if (writePhy)
    {

        out_file2 = base_dir + "/FulldiagPhyT.dat";
        ofc2.open(out_file2);
        ofc2 << "# Temp";
    }

    // --- 计算所有本征态的 <Sx>, <Sy>, <Sz> ---
    double *SxMoment = new double[eigvec.n_cols];
    double *SyMoment = new double[eigvec.n_cols];
    double *SzMoment = new double[eigvec.n_cols];

    if (isSmoments)
    {
        S_Moments(eigvec, SxMoment, SyMoment, SzMoment);
        ofc2 << "    Mx    My    Mz";
    }

    //------ 计算所有本征态的 <SxSx>, <SySy>, <SzSz> ---
    double *SxSxCorr = new double[eigvec.n_cols];
    double *SySyCorr = new double[eigvec.n_cols];
    double *SzSzCorr = new double[eigvec.n_cols];
    if (isSScorr)
    {
        SS_Correlations(eigvec, SxSxCorr, SySyCorr, SzSzCorr);
        ofc2 << "    Mx2    My2    Mz2";
    }

    if (isSmoments && isSScorr)
    {
        ofc2 << "    chiX    chiY    chiZ";
    }

    //------ 计算所有本征态的 <Wp> ---------
    double *WpMoment = new double[eigvec.n_cols];
    if (isWpMoments)
    {
        Wp_Corr(eigvec, WpMoment);

        ofc2 << "    Wp";
    }
    ofc2 << std::endl;

    // --- 主输出文件 -------------
    const std::string out_file1 = base_dir + "/FulldiagT.dat";
    std::ofstream ofc(out_file1);
    if (!ofc.is_open())
    {
        std::cerr << "Error: Cannot open Fulldiag.dat file!" << std::endl;
        return;
    }

    ofc << "# Temp    Energy    Cv    S" << std::endl;

    // --- 温度采样 ---
    double e_temp = -2; // 最低温 10^-5
    int int_temp = 0;
    double temp = -1.0;
    int p_N = 50;

    while (true)
    {
        temp = (1 + (9.0 / p_N * int_temp)) * pow(10, e_temp);
        if (temp > T)
            break;

        double beta = 1.0 / temp;
        int_temp++;

        double Z = 0.0;
        double all_E = 0.0;
        double all_E2 = 0.0;

        double Mx_mean = 0.0, My_mean = 0.0, Mz_mean = 0.0;
        double Mx2_mean = 0.0, My2_mean = 0.0, Mz2_mean = 0.0;
        double Wp_mean = 0.0;

        for (int en = 0; en < eigval.size(); en++)
        {

            double norm_ene = eigval[en];
            // double norm_ene = eigval[en] - eigval[0];
            double exp_factor = exp(-beta * norm_ene);

            Z += exp_factor;

            all_E += eigval[en] * exp_factor;

            all_E2 += eigval[en] * eigval[en] * exp_factor;

            // =================================== 磁矩及磁化率计算 ===================================
            // 累积磁矩

            if (isSmoments)
            {
                // 累积磁矩的平均值
                Mx_mean += SxMoment[en] * exp_factor;
                My_mean += SyMoment[en] * exp_factor;
                Mz_mean += SzMoment[en] * exp_factor;
            }

            if (isSScorr)
            {

                Mx2_mean += SxSxCorr[en] * exp_factor;
                My2_mean += SySyCorr[en] * exp_factor;
                Mz2_mean += SzSzCorr[en] * exp_factor;
            }

            if (isWpMoments)
            {

                Wp_mean += WpMoment[en] * exp_factor;
            }
        }

        //=======================================================================

        // --- 能量期望值计算 ---
        double ob_H = all_E / Z;
        double ob_H2 = all_E2 / Z;

        // --- 比热计算 ---
        double Cv = (ob_H2 - ob_H * ob_H) * (beta * beta) / Nsites;

        // --- 熵计算 ---
        // ---------------- shift = 0.0 ---------------------ln(Hdim) = Nsites * ln(2)
        double Ent = (std::log(Z) + beta * ob_H) / Nsites / std::log(2.0);
        // ---------------- shift = E0 ---------------------ln(Hdim) = Nsites * ln(2)
        // double Ent = (std::log(Z) + (ob_H - eigval[0]) * beta) / Nsites / std::log(2.0);

        // --- 写入全局物理量 ---
        ofc << std::setw(15) << std::fixed << std::left << std::setprecision(8) << temp
            << std::setw(18) << std::fixed << std::setprecision(10) << ob_H
            << std::setw(18) << Cv
            << std::setw(18) << Ent
            << std::endl;

        //================================================================================

        if (writePhy)
        {
            ofc2 << std::setw(15) << std::fixed << std::left << std::setprecision(8) << temp;
        }

        double obMx_mean = 0.0, obMy_mean = 0.0, obMz_mean = 0.0;
        if (isSmoments)
        {
            obMx_mean = Mx_mean / Z;
            obMy_mean = My_mean / Z;
            obMz_mean = Mz_mean / Z;

            ofc2 << std::setw(18) << obMx_mean
                 << std::setw(18) << obMy_mean
                 << std::setw(18) << obMz_mean;
        }

        double obMx2_mean = 0.0, obMy2_mean = 0.0, obMz2_mean = 0.0;
        if (isSScorr)
        {
            obMx2_mean = Mx2_mean / Z;
            obMy2_mean = My2_mean / Z;
            obMz2_mean = Mz2_mean / Z;

            ofc2 << std::setw(18) << obMx2_mean
                 << std::setw(18) << obMy2_mean
                 << std::setw(18) << obMz2_mean;
        }

        // --- 磁化率 ---
        double Chi_x = 0.0, Chi_y = 0.0, Chi_z = 0.0;
        if (isSmoments && isSScorr)
        {
            Chi_x = (obMx2_mean - obMx_mean * obMx_mean) * beta / Nsites;
            Chi_y = (obMy2_mean - obMy_mean * obMy_mean) * beta / Nsites;
            Chi_z = (obMz2_mean - obMz_mean * obMz_mean) * beta / Nsites;

            ofc2 << std::setw(18) << Chi_x
                 << std::setw(18) << Chi_y
                 << std::setw(18) << Chi_z;
        }

        if (isWpMoments)
        {

            ofc2 << std::setw(18) << Wp_mean / Z / Nplaqs;
        }
        if (writePhy)
        {
            ofc2 << endl;
        }

        // 检查是否需要切换到下一个数量级
        if (int_temp == p_N) // 控制在10^e_temp范围内生成p_N个温度点
        {
            int_temp = 0;
            e_temp += 1;
            // 检查下一个数量级是否已经超过T
            if (pow(10, e_temp) > T)
            {
                break;
            }
        }
    }

    ofc.close();
    ofc2.close();

    delete[] SxMoment;
    delete[] SyMoment;
    delete[] SzMoment;

    delete[] SxSxCorr;
    delete[] SySyCorr;
    delete[] SzSzCorr;
    delete[] WpMoment;

    auto time3 = rightnow();
    timing(time0, time3, "Total Fulldiag finite-T computation time", 0);
    std::cout << std::endl;
}

void Hamiltonian::S_Moments(arma::cx_mat &eigvec, double *SxMoment, double *SyMoment, double *SzMoment)
{
    Log("Running S_Moments for all states ...");
    auto time0 = rightnow();
    std::cout << std::endl;

    auto block = Spinhalf(Nsites);

    std::string base_dir = "Full_Results";

    for (int n = 0; n < eigvec.n_cols; n++)
    {
        std::string SxFile = base_dir + "/SxMoment_State" + std::to_string(n) + ".dat";
        std::string SyFile = base_dir + "/SyMoment_State" + std::to_string(n) + ".dat";
        std::string SzFile = base_dir + "/SzMoment_State" + std::to_string(n) + ".dat";

        std::ofstream Sx_ofc(SxFile);
        std::ofstream Sy_ofc(SyFile);
        std::ofstream Sz_ofc(SzFile);

        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        //  你需要将 eigvec.col(n) 显式转换为 arma::cx_vec 类型：
        State phi(block, arma::cx_vec(eigvec.col(n)));

        double TotSx = 0.0, TotSy = 0.0, TotSz = 0.0;
        for (int i = 0; i < Nsites; i++)
        {
            // 创建算符
            auto SxOp = xdiag::Op("Matrix", i, Sx);
            auto SyOp = xdiag::Op("Matrix", i, Sy);
            auto SzOp = xdiag::Op("Matrix", i, Sz);

            // <Sx>
            auto SxCorr = xdiag::innerC(SxOp, phi);
            Sx_ofc << std::left << std::setw(3) << i << std::setw(18) << std::fixed << std::setprecision(10) << SxCorr.real() << std::endl;
            TotSx += SxCorr.real();

            // <Sy>
            auto SyCorr = xdiag::innerC(SyOp, phi);
            Sy_ofc << std::left << std::setw(3) << i << std::setw(18) << std::fixed << std::setprecision(10) << SyCorr.real() << std::endl;
            TotSy += SyCorr.real();

            // <Sz>
            auto SzCorr = xdiag::innerC(SzOp, phi);
            Sz_ofc << std::left << std::setw(3) << i << std::setw(18) << std::fixed << std::setprecision(10) << SzCorr.real() << std::endl;
            TotSz += SzCorr.real();
        }

        SxMoment[n] = TotSx;
        SyMoment[n] = TotSy;
        SzMoment[n] = TotSz;

        auto state_time1 = rightnow();

        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto time3 = rightnow();
    timing(time0, time3, "Total S_Moments computation time", 0);

    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::SS_Correlations(arma::cx_mat &eigvec, double *SxSxCorr, double *SySyCorr, double *SzSzCorr)
{

    Log("Running SS_Correlations for all states ...");
    auto time0 = rightnow();
    std::cout << std::endl;

    auto block = Spinhalf(Nsites);

    std::string base_dir = "Full_Results";
    for (int n = 0; n < eigvec.n_cols; n++)
    {
        std::string SxSxFile = base_dir + "/SxSxMoment_State" + std::to_string(n) + ".dat";
        std::string SxSyFile = base_dir + "/SxSyMoment_State" + std::to_string(n) + ".dat";
        std::string SxSzFile = base_dir + "/SxSzMoment_State" + std::to_string(n) + ".dat";
        std::string SySxFile = base_dir + "/SySxMoment_State" + std::to_string(n) + ".dat";
        std::string SySyFile = base_dir + "/SySyMoment_State" + std::to_string(n) + ".dat";
        std::string SySzFile = base_dir + "/SySzMoment_State" + std::to_string(n) + ".dat";
        std::string SzSxFile = base_dir + "/SzSxMoment_State" + std::to_string(n) + ".dat";
        std::string SzSyFile = base_dir + "/SzSyMoment_State" + std::to_string(n) + ".dat";
        std::string SzSzFile = base_dir + "/SzSzMoment_State" + std::to_string(n) + ".dat";

        std::ofstream SxSx_ofc(SxSxFile);
        std::ofstream SxSy_ofc(SxSyFile);
        std::ofstream SxSz_ofc(SxSzFile);
        std::ofstream SySx_ofc(SySxFile);
        std::ofstream SySy_ofc(SySyFile);
        std::ofstream SySz_ofc(SySzFile);
        std::ofstream SzSx_ofc(SzSxFile);
        std::ofstream SzSy_ofc(SzSyFile);
        std::ofstream SzSz_ofc(SzSzFile);

        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        //  将 eigvec.col(n) 显式转换为 arma::cx_vec 类型：
        State phi(block, arma::cx_vec(eigvec.col(n)));

        double TotSxSx = 0.0, TotSySy = 0.0, TotSzSz = 0.0;
        for (int i = 0; i < Nsites; i++)
        {
            for (int j = 0; j < Nsites; j++)
            {
                // 创建算符
                auto SxOp_i = xdiag::Op("Matrix", i, Sx);
                auto SxOp_j = xdiag::Op("Matrix", j, Sx);
                auto SyOp_i = xdiag::Op("Matrix", i, Sy);
                auto SyOp_j = xdiag::Op("Matrix", j, Sy);
                auto SzOp_i = xdiag::Op("Matrix", i, Sz);
                auto SzOp_j = xdiag::Op("Matrix", j, Sz);

                // SxSx
                auto SxSx_psi = xdiag::apply(SxOp_j, xdiag::apply(SxOp_i, phi));
                std::complex<double> SxSx_corr = xdiag::dotC(phi, SxSx_psi);
                SxSx_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SxSx_corr << "    ";
                TotSxSx += SxSx_corr.real();

                // SxSy
                auto SxSy_psi = xdiag::apply(SyOp_j, xdiag::apply(SxOp_i, phi));
                std::complex<double> SxSy_corr = xdiag::dotC(phi, SxSy_psi);
                SxSy_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SxSy_corr << "    ";

                // SxSz
                auto SxSz_psi = xdiag::apply(SzOp_j, xdiag::apply(SxOp_i, phi));
                std::complex<double> SxSz_corr = xdiag::dotC(phi, SxSz_psi);
                SxSz_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SxSz_corr << "    ";

                // SySx
                auto SySx_psi = xdiag::apply(SxOp_j, xdiag::apply(SyOp_i, phi));
                std::complex<double> SySx_corr = xdiag::dotC(phi, SySx_psi);
                SySx_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SySx_corr << "    ";

                // SySy
                auto SySy_psi = xdiag::apply(SyOp_j, xdiag::apply(SyOp_i, phi));
                std::complex<double> SySy_corr = xdiag::dotC(phi, SySy_psi);
                SySy_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SySy_corr << "    ";
                TotSySy += SySy_corr.real();

                // SySz
                auto SySz_psi = xdiag::apply(SzOp_j, xdiag::apply(SyOp_i, phi));
                std::complex<double> SySz_corr = xdiag::dotC(phi, SySz_psi);
                SySz_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SySz_corr << "    ";

                // SzSx
                auto SzSx_psi = xdiag::apply(SxOp_j, xdiag::apply(SzOp_i, phi));
                std::complex<double> SzSx_corr = xdiag::dotC(phi, SzSx_psi);
                SzSx_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SzSx_corr << "    ";

                // SzSy
                auto SzSy_psi = xdiag::apply(SyOp_j, xdiag::apply(SzOp_i, phi));
                std::complex<double> SzSy_corr = xdiag::dotC(phi, SzSy_psi);
                SzSy_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SzSy_corr << "    ";

                // SzSz
                auto SzSz_psi = xdiag::apply(SzOp_j, xdiag::apply(SzOp_i, phi));
                std::complex<double> SzSz_corr = xdiag::dotC(phi, SzSz_psi);
                SzSz_ofc << std::setw(16) << std::fixed << std::setprecision(10) << SzSz_corr << "    ";
                TotSzSz += SzSz_corr.real();
            }

            SxSx_ofc << std::endl;
            SxSy_ofc << std::endl;
            SxSz_ofc << std::endl;
            SySx_ofc << std::endl;
            SySy_ofc << std::endl;
            SySz_ofc << std::endl;
            SzSx_ofc << std::endl;
            SzSy_ofc << std::endl;
            SzSz_ofc << std::endl;
        }

        SxSxCorr[n] = TotSxSx;
        SySyCorr[n] = TotSySy;
        SzSzCorr[n] = TotSzSz;

        auto state_time1 = rightnow();

        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto time3 = rightnow();
    timing(time0, time3, "Total SS_Correlations computation time", 0);

    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::Wp_Corr(arma::cx_mat &eigvec, double *WpCorrs)
{

    Log("Running Wp_Corr for all states ...");
    auto time0 = rightnow();
    std::cout << std::endl;

    auto block = Spinhalf(Nsites);

    std::string base_dir = "Full_Results";

    // 预构造 WpMat = Sz ⊗ Sy ⊗ Sx ⊗ Sz ⊗ Sy ⊗ Sx
    arma::cx_mat WpMat = arma::eye<arma::cx_mat>(1, 1);
    auto mats = {Sz, Sy, Sx, Sz, Sy, Sx};

    for (const auto &m : mats)
    {
        WpMat = kron(WpMat, m);
    }

    for (int n = 0; n < eigvec.n_cols; n++)
    {
        std::string WpFile = base_dir + "/WpMoment_State" + std::to_string(n) + ".dat";
        std::ofstream Wp_ofc(WpFile);
        if (!Wp_ofc)
        {
            std::cerr << "Failed to open " << WpFile << std::endl;
            continue;
        }

        Wp_ofc << std::fixed << std::setprecision(14);

        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        //  将 eigvec.col(n) 显式转换为 arma::cx_vec 类型：
        State phi(block, arma::cx_vec(eigvec.col(n)));

        double TotWp = 0.0;
        for (int p = 0; p < Nplaqs; p++)
        {
            const auto &plaq = Plaquettes[p];

            int i = std::get<0>(plaq);
            int j = std::get<1>(plaq);
            int k = std::get<2>(plaq);
            int l = std::get<3>(plaq);
            int m = std::get<4>(plaq);
            int g = std::get<5>(plaq); // 重命名避免与状态索引冲突

            try
            {
                auto WpOp = xdiag::Op("Matrix", {i, j, k, l, m, g}, WpMat);
                auto WpCorr_raw = xdiag::innerC(WpOp, phi);
                auto WpCorr = std::pow(2.0, 6) * WpCorr_raw;
                TotWp += WpCorr.real();
                Wp_ofc << p << "     " << std::right << std::fixed << std::setprecision(14) << WpCorr.real() << std::endl;
            }
            catch (const std::exception &e)
            {
                std::cerr << "Error processing plaquette " << p << ": " << e.what() << std::endl;
                Wp_ofc << p << "\t" << "NaN" << "\t" << "NaN" << std::endl;
            }
        }

        WpCorrs[n] = TotWp;

        auto state_time1 = rightnow();

        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto time2 = rightnow();
    timing(time0, time2, "Total Wp_Corr computation time", 0);

    std::cout << std::endl
              << std::endl;
}
