#include "Hamiltonian.h"
#include "Lattice.h"
#include "common.h"
#include <xdiag/all.hpp>

#include <iostream>
#include <fstream>
#include <unordered_set>
#include <algorithm> // 添加了algorithm头文件用于排序

using namespace xdiag;

void Hamiltonian::TPQ(int R_TPQ, double LarVal, int N_Temps, bool isSmoments, bool isSScorr, bool isWpMoments)
{

    Log("Running TPQ ...");
    Log("随机态数量: {}, LarVal = {}, 温度点数: {}", R_TPQ, LarVal, N_Temps);

    double MintTemp = 1 / (N_Temps * (1 / LarVal));
    double MaxTemp = 1 / (1.0 * (1 / LarVal));
    Log("温度范围: {} ~ {}", MintTemp, MaxTemp);
    std::cout << std::endl;

    auto t0 = rightnow();

    Log("Creating block ...");
    tic();
    auto block = Spinhalf(Nsites);

    // XDIAG_SHOW(block);
    //  遍历所有自旋构型并打印信息
    for (auto spins : block)
    {                                      // 遍历所有可能的自旋构型
        Log(2, "{}", to_string(spins));    // 打印当前自旋构型(所有基矢)的字符串表示（如"↑↓↑↓"）
        Log(2, "{}", index(block, spins)); // 打印当前构型在基态中的索引
    }
    Log("Hdim: {}", size(block));
    toc();
    std::cout << std::endl;

    auto tmat = eigs_lanczos(ops, block, 2, 1e-16, 2000, 1e-7, seed);
    double E0 = tmat.eigenvalues[0];
    // XDIAG_SHOW(E0);

    double Hdim = block.dim();

    if (N_Temps <= 0)
    {
        std::cout << "ERROR !!! Temperature points must be positive." << std::endl;
        exit(0);
    }

    // 3. 生成温度列表 (从高温到低温)
    arma::vec Temp(N_Temps);
    for (int n = 1; n <= N_Temps; n++)
    {
        Temp(n - 1) = 1 / (n * (1 / LarVal));
    }

    // 4. 创建结果文件夹

    std::string base_dir = "FinTemper_Results";
    std::filesystem::create_directories(base_dir);

    double deltaTau = 1 / LarVal;

    // 5. 主循环：对每个随机态
    for (int r = 0; r < R_TPQ; r++)
    {
        // 生成不同的随机种子
        size_t hash = std::hash<int>{}(seed + r * 33);
        int TheSeed = static_cast<int>(hash);

        Log("开始第 {} 个随机初态 (seed={})", r + 1, TheSeed);
        auto t1 = rightnow();

        // 打开当前随机态的输出文件
        std::string filename1 = base_dir + "/TPQ_Sample_" + std::to_string(r + 1) + ".dat";
        std::ofstream ofs1(filename1);

        ofs1 << "# Temp    Energy    Cv    S    RaNorm    1Norm     step" << std::endl;
        ofs1 << std::fixed << std::setprecision(8) << std::setw(12);

        // 打开当前随机态的输出文件
        std::string filename2;
        std::ofstream ofs2;
        bool writePhy = (isSmoments || isSScorr || isWpMoments);

        if (writePhy)
        {
            filename2 = base_dir + "/TPQ_PhySample_" + std::to_string(r + 1) + ".dat";
            ofs2.open(filename2);
            ofs2 << "# Temp";
        }

        if (isSmoments)
        {
            ofs2 << "    Mx    My    Mz";
        }

        if (isSScorr)
        {
            ofs2 << "    Mx2    My2    Mz2";
        }

        if (isSmoments && isSScorr)
        {
            ofs2 << "    chiX    chiY    chiZ";
        }

        if (isWpMoments)
        {

            ofs2 << "    Wp";
        }

        if (writePhy)
        {
            ofs2 << "    RaNorm    1Norm     step" << std::endl;
            ofs2 << std::fixed << std::setprecision(8) << std::setw(12);
        }

        //====================================================================================
        // 生成随机初始态
        State psi0 = random_state(block, false, 1, TheSeed, true);

        //XDIAG_SHOW(psi0);
        //XDIAG_SHOW(psi0.vectorC());

        // 计算初始态的模 <psi0 | psi0>
        double norm0 = xdiag::dotC(psi0, psi0).real();

        // XDIAG_SHOW(xdiag::dotC(psi0, psi0));

        // 初始化当前温度点的态
        State current_psi = psi0;

        // 记录上一次演化的虚时间（用于连续温度点之间的增量演化）
        double previous_tau = 0.0;

        // 对每个温度进行演化（从高温到低温）
        double lastNorm = norm0; // 初始态的范数
        for (int k = 0; k < N_Temps; ++k)
        {
            double T = Temp(k);
            double beta = 1.0 / T;

            // 计算当前温度需要的演化时间
            double tau_needed = beta / 2.0;

            // 计算还需要演化多长时间
            double tau_to_evolve = (k == 0) ? tau_needed : (tau_needed - previous_tau);

            // 虚时间演化
            double precision = 1e-14;
            try
            {
                if (tau_to_evolve > 1e-12)
                {
                    current_psi = imaginary_time_evolve(ops, current_psi, tau_to_evolve, precision, 0.0);
                    // current_psi = imaginary_time_evolve(ops, current_psi, tau_to_evolve, precision, E0);
                }

                // 计算波函数的模平方（配分函数的近似）
                double norm2 = xdiag::dotC(current_psi, current_psi).real();
                // XDIAG_SHOW(xdiag::dotC(current_psi, current_psi));

                double ratioNorm = norm2 / lastNorm;
                lastNorm = norm2;

                // 计算能量
                auto H_psi = xdiag::apply(ops, current_psi);
                std::complex<double> E_complex = xdiag::dotC(current_psi, H_psi);
                double E_val = E_complex.real() / norm2;

                // 计算能量平方
                auto H2_psi = xdiag::apply(ops, H_psi);
                std::complex<double> E2_complex = xdiag::dotC(current_psi, H2_psi);
                double E2_val = E2_complex.real() / norm2;

                // 计算热容
                double Cv_val = (E2_val - (E_val * E_val)) / (T * T) / Nsites;

                // 计算熵 // Ent = (log(Z) + <H>/T) / log(Hdim)
                // ---------------- 这里进行虚时演化时，shift = 0.0 ---------------------ln(Hdim) = Nsites * ln(2)
                double Entropy = (std::log(norm2) + E_val / T + std::log(Hdim)) / std::log(Hdim);
                // ---------------- 这里进行虚时演化时，shift = E0 ---------------------ln(Hdim) = Nsites * ln(2)
                // double Entropy = (std::log(norm2) + (E_val - E0) / T + std::log(Hdim)) / std::log(Hdim);

                // 输出当前温度点的结果
                ofs1 << std::left << T << " " // 温度
                     << E_val << " "
                     << Cv_val << " "
                     << Entropy << " "
                     << ratioNorm << " "
                     << norm0 << " "
                     << k << std::endl;

                //=========================// 计算 <Sα>==============================================================

                if (writePhy)
                {
                    ofs2 << std::left << T << " "; // 温度
                }

                double Mx_avg = 0.0, My_avg = 0.0, Mz_avg = 0.0;
                if (isSmoments)
                {

                    S_Moments(current_psi, norm2, k, Mx_avg, My_avg, Mz_avg);

                    ofs2 << Mx_avg << " "
                         << My_avg << " "
                         << Mz_avg << " ";
                }

                //================================ 计算自旋自相关函数 ⟨Sα_i Sα_j⟩ ============================================================

                double Mx2_avg = 0.0, My2_avg = 0.0, Mz2_avg = 0.0;
                if (isSScorr)
                {
                    SS_Correlations(current_psi, norm2, k, Mx2_avg, My2_avg, Mz2_avg);
                    ofs2 << Mx2_avg << " "
                         << My2_avg << " "
                         << Mz2_avg << " ";
                }

                //================================ 计算磁化率 ============================================================

                if (isSmoments && isSScorr)
                {
                    double chiX_val = 0.0, chiY_val = 0.0, chiZ_val = 0.0;
                    chiX_val = beta * (Mx2_avg - Mx_avg * Mx_avg) / Nsites;
                    chiY_val = beta * (My2_avg - My_avg * My_avg) / Nsites;
                    chiZ_val = beta * (Mz2_avg - Mz_avg * Mz_avg) / Nsites;

                    ofs2 << chiX_val << " "
                         << chiY_val << " "
                         << chiZ_val << " ";
                }
                //================================ Wilson loop 矩阵元 Wp = ⟨Sz ⊗ Sy ⊗ Sx ⊗ Sz ⊗ Sy ⊗ Sx⟩======================

                double Wp_avg = 0.0;
                if (isWpMoments)
                {
                    Wp_Corr(current_psi, norm2, k, Wp_avg);
                    ofs2 << Wp_avg << " ";
                }

                if (writePhy)
                {
                    ofs2 << ratioNorm << " "
                         << norm0 << " "
                         << k << std::endl;
                }

                // 记录当前的演化时间，用于下一个温度点
                previous_tau = tau_needed;
            }
            catch (const std::exception &e)
            {
                Log("错误: 在温度 T={} (β={}) 时演化失败: {}", T, beta, e.what());
                // 输出错误标记
                ofs1 << T << " NaN NaN NaN NaN NaN NaN NaN NaN NaN" << std::endl;
                if (writePhy)
                {
                    ofs2 << T << " NaN NaN NaN NaN NaN NaN NaN NaN NaN" << std::endl;
                }
            }
        }

        ofs1.close();
        if (writePhy)
        {
            ofs2.close();
        }

        auto t2 = rightnow();
        timing(t1, t2, "随机态计算时间", 0);
        std::cout << std::endl;
    }

    // 7. 简单报告
    auto t3 = rightnow();
    timing(t0, t3, "TPQ computation time", 0);
    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::S_Moments(State &Psi, double norm2, int nTPQ, double &TotSx, double &TotSy, double &TotSz)
{
    Log("Running S_Moments for the {} TPQ state ...", nTPQ);
    auto time0 = rightnow();
    for (int i = 0; i < Nsites; i++)
    {
        auto SxOp = xdiag::Op("Matrix", i, Sx);
        auto SyOp = xdiag::Op("Matrix", i, Sy);
        auto SzOp = xdiag::Op("Matrix", i, Sz);

        // Sx
        auto Sx_psi = xdiag::apply(SxOp, Psi);
        std::complex<double> Sx_corr = xdiag::dotC(Psi, Sx_psi);
        TotSx += Sx_corr.real() / norm2;

        // Sy
        auto Sy_psi = xdiag::apply(SyOp, Psi);
        std::complex<double> Sy_corr = xdiag::dotC(Psi, Sy_psi);
        TotSy += Sy_corr.real() / norm2;

        // Sz
        auto Sz_psi = xdiag::apply(SzOp, Psi);
        std::complex<double> Sz_corr = xdiag::dotC(Psi, Sz_psi);
        TotSz += Sz_corr.real() / norm2;
    }

    std::cout << "<Sx>: " << std::fixed << std::setprecision(6) << TotSx << std::endl;
    std::cout << "<Sy>: " << std::fixed << std::setprecision(6) << TotSy << std::endl;
    std::cout << "<Sz>: " << std::fixed << std::setprecision(6) << TotSz << std::endl;

    auto time1 = rightnow();
    timing(time0, time1, "Computation time", 0);

    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::SS_Correlations(State &Psi, double norm2, int nTPQ, double &TotSxSx, double &TotSySy, double &TotSzSz)
{

    Log("Running SS_Correlations for the {} TPQ state ...", nTPQ);

    auto time0 = rightnow();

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
            auto SxSx_psi = xdiag::apply(SxOp_j, xdiag::apply(SxOp_i, Psi));
            std::complex<double> SxSx_corr = xdiag::dotC(Psi, SxSx_psi);
            TotSxSx += SxSx_corr.real() / norm2;

            // SySy
            auto SySy_psi = xdiag::apply(SyOp_j, xdiag::apply(SyOp_i, Psi));
            std::complex<double> SySy_corr = xdiag::dotC(Psi, SySy_psi);
            TotSySy += SySy_corr.real() / norm2;

            // SzSz
            auto SzSz_psi = xdiag::apply(SzOp_j, xdiag::apply(SzOp_i, Psi));
            std::complex<double> SzSz_corr = xdiag::dotC(Psi, SzSz_psi);
            TotSzSz += SzSz_corr.real() / norm2;
        }
    }

    std::cout << "<SxSx>: " << std::fixed << std::setprecision(6) << TotSxSx << std::endl;
    std::cout << "<SySy>: " << std::fixed << std::setprecision(6) << TotSySy << std::endl;
    std::cout << "<SzSz>: " << std::fixed << std::setprecision(6) << TotSzSz << std::endl;

    auto time1 = rightnow();
    timing(time0, time1, "Computation time", 0);

    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::Wp_Corr(State &Psi, double norm2, int nTPQ, double &TotWp)
{
    Log("Running Wp_Corr for the {} TPQ state ...", nTPQ);
    auto time0 = rightnow();

    // 预构造 WpMat = Sz ⊗ Sy ⊗ Sx ⊗ Sz ⊗ Sy ⊗ Sx
    arma::cx_mat WpMat = arma::eye<arma::cx_mat>(1, 1);
    auto mats = {Sz, Sy, Sx, Sz, Sy, Sx};

    for (const auto &m : mats)
    {
        WpMat = kron(WpMat, m);
    }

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
            auto WpCorr_raw = xdiag::innerC(WpOp, Psi);
            auto WpCorr = std::pow(2.0, 6) * WpCorr_raw;
            TotWp += WpCorr.real() / norm2;
        }
        catch (const std::exception &e)
        {
            std::cerr << "Error processing plaquette " << p << ": " << e.what() << std::endl;
        }
    }

    TotWp /= Nplaqs;
    std::cout << "<Wp>: " << std::fixed << std::setprecision(6) << TotWp << std::endl;

    auto time1 = rightnow();
    timing(time0, time1, "Computation time", 0);

    std::cout << std::endl
              << std::endl;
}

// 使用 Lanczos + TPQ (Thermal Pure Quantum state) 方法计算有限温度物理量
void Hamiltonian::FTLM(int Rtqp, double LarVal, int N_Temps)
{
    Log("Running FTLM ...");
    Log("随机态数量: {}, LarVal = {}, 温度点数: {}", Rtqp, LarVal, N_Temps);

    double MintTemp = 1 / (N_Temps * (1 / LarVal));
    double MaxTemp = 1 / (1.0 * (1 / LarVal));
    Log("温度范围: {} ~ {}", MintTemp, MaxTemp);
    std::cout << std::endl;

    auto t0 = rightnow();

    Log("Creating block ...");
    tic();
    auto block = Spinhalf(Nsites);

    // XDIAG_SHOW(block);
    //  遍历所有自旋构型并打印信息
    for (auto spins : block)
    {                                      // 遍历所有可能的自旋构型
        Log(2, "{}", to_string(spins));    // 打印当前自旋构型(所有基矢)的字符串表示（如"↑↓↑↓"）
        Log(2, "{}", index(block, spins)); // 打印当前构型在基态中的索引
    }
    Log("Hdim: {}", size(block));
    toc();
    std::cout << std::endl;

    double Hdim = block.dim();

    if (N_Temps <= 0)
    {
        std::cout << "ERROR !!! Temperature points must be positive." << std::endl;
        exit(0);
    }

    // 3. 生成温度列表 (从高温到低温)
    arma::vec Temp(N_Temps);
    for (int n = 1; n <= N_Temps; n++)
    {
        Temp(n - 1) = 1 / (n * (1 / LarVal));
    }

    // 4. 创建结果文件夹

    std::string base_dir = "FinTemper_Results";
    std::filesystem::create_directories(base_dir);

    // Lanczos 三对角矩阵 T 示意图：

    //      | α0  β0   0   0   ... |
    // T  = | β0  α1  β1   0   ... |
    //      | 0   β1  α2  β2   ... |
    //      | 0    0  β2  α3   ... |
    //      | ...  ... ...  ...  ...|
    // - 对角线 αi : Lanczos alpha 系数
    // - 上对角线 βi : Lanczos beta 系数
    // - 下对角线 βi : 同上，对称位置
    // - T 是 Hamiltonian 在 Krylov 子空间中的三对角表示

    for (int r = 0; r < Rtqp; r++)
    {
        size_t hash = std::hash<int>{}(seed + r * 333);
        int TheSeed = static_cast<int>(hash);

        Log("开始第 {} 个随机初态 (seed={})", r + 1, TheSeed);
        auto t1 = rightnow();

        // 打开当前随机态的输出文件
        std::string filename1 = base_dir + "/FTLM_Sample_" + std::to_string(r + 1) + ".dat";
        std::ofstream ofs1(filename1);

        ofs1 << "# Temp    Energy    Cv    S   Z    step" << std::endl;
        ofs1 << std::fixed << std::setprecision(8) << std::setw(12);

        // 求解三对角矩阵系数 alpha, beta
        auto res = eigs_lanczos(ops, block, 1, 1e-14, 2000, 1e-7, TheSeed);
        double E0 = res.eigenvalues[0];
        // XDIAG_SHOW(E0);

        // 构造 Lanczos 三对角矩阵 T
        arma::mat tmatrix = arma::diagmat(res.alphas); // 主对角线元素

        // 因为 Lanczos 三对角矩阵是 n×n，但 beta 的数量是 n-1，所以取前 size-1 个;第二个参数 1 表示把这个向量放在 上对角线：
        tmatrix += arma::diagmat(res.betas.head(res.betas.size() - 1), 1);  // 上对角线元素
        tmatrix += arma::diagmat(res.betas.head(res.betas.size() - 1), -1); // 下对角线元素

        // Lanczos 三对角矩阵的本征值、本征矢
        arma::vec eigs_T;
        arma::mat vecs_T;

        // 对 T 做完全对角化
        arma::eig_sym(eigs_T, vecs_T, tmatrix);

        for (size_t k = 0; k < N_Temps; ++k)
        {
            double Tval = Temp(k);
            double beta = 1.0 / Tval;

            // ψ1​=e−β/2ΛU†e1​
            //   vecs_T.row(0) → Lanczos 三对角矩阵的第 0 行本征向量;
            //   .t() → 转置为列向量; arma::conj(...) → 取共轭（TPQ 态可以是复数向量）;逐元素相乘 %
            arma::vec psi1 = arma::exp(-(eigs_T - eigs_T(0)) / (2.0 * Tval)) % arma::conj((vecs_T.row(0).t())); // compute psi_1

            // 配分函数 Z = <ψ|ψ>
            double Z = arma::dot(psi1, psi1);

            // 能量期望 <H>
            double E = arma::dot(psi1, eigs_T % psi1) / Z;

            // 能量平方期望 <H^2>
            double E2 = arma::dot(psi1, eigs_T % eigs_T % psi1) / Z;

            // 比热 Cv = ( <H^2> - <H>^2 ) / T^2 / Nsites
            double Cv = (E2 - E * E) / (Tval * Tval) / Nsites;

            // 熵（归一化到 ln(Hdim)）
            double S = ((E - E0) / Tval + std::log(Z) + std::log(Hdim)) / std::log(Hdim);

            ofs1 << std::left << std::setprecision(14) << Tval << "  "
                 << E << "  "
                 << E2 << "  "
                 << Cv << "  "
                 << S << "  "
                 << Z << "  "
                 << k << std::endl;
        }

        ofs1.close();

        auto t2 = rightnow();
        timing(t1, t2, "随机态计算时间", 0);
        std::cout << std::endl;
    }

    auto t3 = rightnow();
    timing(t0, t3, "LanWithTPQ computation time", 0);
    std::cout << std::endl
              << std::endl;
}

/*
void Hamiltonian::TPQ(int Rtqp, double LarVal, int LanczosMax)
{
    Log("TPQ 计算");
    Log("随机态数量 : {}, LanczosMax = {}", Rtqp, LanczosMax);

    double MintTemp = 1 / (LanczosMax * (1 / LarVal));
    double MaxTime = 1 / (1.0 * (1 / LarVal));
    Log("温度范围: {} ~ {}", MintTemp, MaxTime);
    std::cout << std::endl;

    auto t0 = rightnow();

    // 温度列表
    arma::vec Temp(LanczosMax);
    for (int n = 1; n <= LanczosMax; n++)
    {
        Temp(n - 1) = 1 / (n * (1 / LarVal));
    }

    int MaxIter = 5000;
    arma::mat Obser;
    Obser.zeros(LanczosMax, 3); // [sum_Z, sum_E, sum_E2]

    // 保存每个随机态的数据用于bootstrap
    std::vector<arma::vec> Z_vals(Rtqp, arma::zeros(LanczosMax));
    std::vector<arma::vec> E_vals(Rtqp, arma::zeros(LanczosMax));
    std::vector<arma::vec> E2_vals(Rtqp, arma::zeros(LanczosMax));

    double Hdim = 0.0;
    double E0 = 0.0;

    for (int r = 0; r < Rtqp; r++)
    {
        size_t hash = std::hash<int>{}(seed + r * 333);
        int TheSeed = static_cast<int>(hash);

        Log("开始第 {} 个随机初态 (seed={})", r, TheSeed);
        auto t1 = rightnow();

        auto block = Spinhalf(Nsites);
        auto tmat = eigs_lanczos(ops, block, 5, 1e-14, MaxIter, 1e-7, TheSeed);
        Hdim = size(block);
        Log("Hdim: {}", Hdim);

        E0 = tmat.eigenvalues[0];
        Log("E0: {}", E0);

        // 构造三对角矩阵 T
        arma::mat T = arma::diagmat(tmat.alphas);
        T += arma::diagmat(tmat.betas.head(tmat.betas.n_elem - 1), 1);
        T += arma::diagmat(tmat.betas.head(tmat.betas.n_elem - 1), -1);

        // 对角化 T 矩阵T进行特征分解（谱分解）
        arma::vec eigs_T; // 用于存储特征值的向量
        arma::mat vecs_T; // 用于存储特征向量的矩阵
        arma::eig_sym(eigs_T, vecs_T, T);

        for (size_t k = 0; k < Temp.n_elem; ++k)
        {
            double beta = 1.0 / Temp(k);

            // 因为 𝑒−𝛽𝐸 在低温下可能 underflow，把能量谱整体平移，不影响物理量的比值
            arma::vec psi1 = arma::exp(-0.5 * beta * (eigs_T - eigs_T(0))) % vecs_T.row(0).t();

            double Z = arma::dot(psi1, psi1);
            double E = arma::dot(psi1, eigs_T % psi1);           // E = ⟨ψ₁|E|ψ₁⟩ % 是Armadillo中的元素级乘法（逐元素相乘）
            double E2 = arma::dot(psi1, eigs_T % eigs_T % psi1); // E2 = ⟨ψ₁|E*E|ψ₁⟩

            // 保存每个随机态的数据
            Z_vals[r](k) = Z;
            E_vals[r](k) = E;
            E2_vals[r](k) = E2;

            // 累加用于加权平均
            Obser(k, 0) += Z;
            Obser(k, 1) += E;
            Obser(k, 2) += E2;
        }

        auto t2 = rightnow();
        timing(t1, t2, "Computation time", 0);
        std::cout << std::endl;
    }

    // 取平均（加权平均的基础）
    Obser /= Rtqp;

    if (1)
    {
        // 使用所有随机态的加权平均值来计算物理量
        std::ofstream ofa("TPQ_avg.dat");
        ofa << "# T      Z_avg      E_avg      E_err      E2_avg      E2_err      Cv_avg      Cv_err      S_avg      S_err" << std::endl;

        for (size_t k = 0; k < Temp.n_elem; ++k)
        {
            double T_val = Temp(k);

            // 平均的配分函数
            double Z_avg = Obser(k, 0);

            // 加权平均能量和能量平方
            double E_avg_val = Obser(k, 1) / Z_avg;
            double E2_avg_val = Obser(k, 2) / Z_avg;

            // 热容
            double Cv_val = (E2_avg_val - E_avg_val * E_avg_val) / (T_val * T_val) / Nsites;

            // 熵（以 log2 归一化）
            double S_val = ((E_avg_val - E0) / T_val + std::log(Z_avg) + std::log(Hdim)) / Nsites / std::log(2);

            // ====== 计算误差 ======
            arma::vec E_samples(Rtqp);
            arma::vec E2_samples(Rtqp);
            arma::vec Cv_samples(Rtqp);
            arma::vec S_samples(Rtqp);

            for (int r = 0; r < Rtqp; r++)
            {
                double Z_r = Z_vals[r](k);
                double E_r = E_vals[r](k) / Z_r;
                double E2_r = E2_vals[r](k) / Z_r;
                double Cv_r = (E2_r - E_r * E_r) / (T_val * T_val) / Nsites;
                double S_r = ((E_r - E0) / T_val + std::log(Z_r) + std::log(Hdim)) / Nsites / std::log(2);

                E_samples(r) = E_r;
                E2_samples(r) = E2_r;
                Cv_samples(r) = Cv_r;
                S_samples(r) = S_r;
            }

            double E_err = arma::stddev(E_samples) / std::sqrt(Rtqp);
            double E2_err = arma::stddev(E2_samples) / std::sqrt(Rtqp);
            double Cv_err = arma::stddev(Cv_samples) / std::sqrt(Rtqp);
            double S_err = arma::stddev(S_samples) / std::sqrt(Rtqp);

            ofa << std::setw(22) << std::fixed << std::setprecision(16) << std::left << T_val
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << Z_avg
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << E_avg_val
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << E_err
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << E2_avg_val
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << E2_err
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << Cv_val
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << Cv_err
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << S_val
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << S_err
                << std::endl;
        }

        ofa.close();
    }

    if (1)
    {
        // 使用Bootstrap

        // 输出结果
        std::ofstream ofc("TPQ.dat");
        ofc << "# T      Z      E      E_err      E2      E2_err       Cv      Cv_err      S      S_err" << std::endl;

        // Bootstrap参数
        const int bootstrap_samples = Rtqp / 2;
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> dist(0, Rtqp - 1);

        // 为每个温度点准备bootstrap结果
        arma::vec E_bootstrap_means(LanczosMax);
        arma::vec E2_bootstrap_means(LanczosMax);
        arma::vec Cv_bootstrap_means(LanczosMax);
        arma::vec S_bootstrap_means(LanczosMax);

        arma::vec E_bootstrap_stderr(LanczosMax);
        arma::vec E2_bootstrap_stderr(LanczosMax);
        arma::vec Cv_bootstrap_stderr(LanczosMax);
        arma::vec S_bootstrap_stderr(LanczosMax);

        for (size_t k = 0; k < Temp.n_elem; ++k)
        {
            double T_val = Temp(k);

            // 计算加权平均值（作为参考值）
            double Z_avg = Obser(k, 0);
            double E_avg_val = Obser(k, 1) / Z_avg;
            double E2_avg_val = Obser(k, 2) / Z_avg;
            double Cv_val = (E2_avg_val - E_avg_val * E_avg_val) / (T_val * T_val) / Nsites;
            double S_val = ((E_avg_val - E0) / T_val + std::log(Z_avg) + std::log(Hdim)) / Nsites / std::log(2);

            // Bootstrap重采样
            arma::vec bootstrap_E(bootstrap_samples);
            arma::vec bootstrap_E2(bootstrap_samples);
            arma::vec bootstrap_Cv(bootstrap_samples);
            arma::vec bootstrap_S(bootstrap_samples);

            for (int b = 0; b < bootstrap_samples; b++)
            {
                double sum_Z = 0.0;
                double sum_E = 0.0;
                double sum_E2 = 0.0;

                // 重采样（有放回）
                for (int i = 0; i < Rtqp; i++)
                {
                    int idx = dist(rng);
                    sum_Z += Z_vals[idx](k);
                    sum_E += E_vals[idx](k);
                    sum_E2 += E2_vals[idx](k);
                }

                // 计算bootstrap样本的物理量
                double Z_bootstrap = sum_Z / Rtqp;
                double E_bootstrap = sum_E / sum_Z;
                double E2_bootstrap = sum_E2 / sum_Z;
                double Cv_bootstrap = (E2_bootstrap - E_bootstrap * E_bootstrap) / (T_val * T_val) / Nsites;
                double S_bootstrap = ((E_bootstrap - E0) / T_val + std::log(Z_bootstrap) + std::log(Hdim)) / Nsites / std::log(2);

                bootstrap_E(b) = E_bootstrap;
                bootstrap_E2(b) = E2_bootstrap;
                bootstrap_Cv(b) = Cv_bootstrap;
                bootstrap_S(b) = S_bootstrap;
            }

            // 计算bootstrap均值和标准误差
            E_bootstrap_means(k) = arma::mean(bootstrap_E);
            E2_bootstrap_means(k) = arma::mean(bootstrap_E2);
            Cv_bootstrap_means(k) = arma::mean(bootstrap_Cv);
            S_bootstrap_means(k) = arma::mean(bootstrap_S);

            E_bootstrap_stderr(k) = arma::stddev(bootstrap_E);
            E2_bootstrap_stderr(k) = arma::stddev(bootstrap_E2);
            Cv_bootstrap_stderr(k) = arma::stddev(bootstrap_Cv);
            S_bootstrap_stderr(k) = arma::stddev(bootstrap_S);
        }

        for (size_t k = 0; k < Temp.n_elem; ++k)
        {
            double Z_avg = Obser(k, 0);
            double E_avg_val = Obser(k, 1) / Z_avg; // 使用加权平均值

            ofc << std::setw(22) << std::fixed << std::setprecision(16) << std::left << Temp(k)
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << Z_avg
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << E_avg_val
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << E_bootstrap_stderr(k)
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << E2_bootstrap_means(k)
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << E2_bootstrap_stderr(k)
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << Cv_bootstrap_means(k)
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << Cv_bootstrap_stderr(k)
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << S_bootstrap_means(k)
                << std::setw(22) << std::fixed << std::setprecision(16) << std::right << S_bootstrap_stderr(k) << std::endl;
        }

        ofc.close();
    }

    auto t3 = rightnow();
    timing(t0, t3, "TPQ computation time", 0);
    std::cout << std::endl
              << std::endl;
}

*/