#include "Hamiltonian.h"
#include "Lattice.h"
#include "common.h"
#include <xdiag/all.hpp>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <cmath>

extern "C"
{
    void dnaupd_(int *ido, char *bmat, int *n, char *which,
                 int *nev, double *tol, double *resid, int *ncv,
                 double *v, int *ldv, int *iparam, int *ipntr,
                 double *workd, double *workl, int *lworkl, int *info);

    void dneupd_(int *rvec, char *howmny, int *select, double *d,
                 double *z, int *ldz, double *sigmar, double *sigmai,
                 double *workev, char *bmat, int *n, char *which,
                 int *nev, double *tol, double *resid, int *ncv,
                 double *v, int *ldv, int *iparam, int *ipntr,
                 double *workd, double *workl, int *lworkl, int *info);

    void znaupd_(int *ido, char *bmat, int *n, char *which,
                 int *nev, double *tol, std::complex<double> *resid,
                 int *ncv, std::complex<double> *v, int *ldv,
                 int *iparam, int *ipntr, std::complex<double> *workd,
                 std::complex<double> *workl, int *lworkl, double *rwork,
                 int *info);

    void zneupd_(int *rvec, char *howmny, int *select,
                 std::complex<double> *d, std::complex<double> *z,
                 int *ldz, std::complex<double> *sigma,
                 std::complex<double> *workev, char *bmat, int *n,
                 char *which, int *nev, double *tol, std::complex<double> *resid,
                 int *ncv, std::complex<double> *v, int *ldv,
                 int *iparam, int *ipntr, std::complex<double> *workd,
                 std::complex<double> *workl, int *lworkl, double *rwork,
                 int *info);
}

using namespace xdiag;
using namespace arma;

void Hamiltonian::LOBPCG(int Neig, bool outPsi)
{
    std::string base_dir = "ZeroTemper_Results";
    std::filesystem::create_directories(base_dir);

    std::string EnFileName = base_dir + "/Energy.dat";
    std::ofstream EnFile(EnFileName);

    std::string PsiDir = base_dir + "/States";
    if (outPsi)
    {
        std::filesystem::create_directories(PsiDir);
    }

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
    const int dim = block.size();

    const int maxIter = 10000;
    const double tol = 1e-13;

    Log("Running LOBPCG ...");
    tic();
    // ===============================
    // 1. 初始随机子空间 X
    // ===============================
    arma::cx_mat X(dim, Neig, arma::fill::randn);

    arma::cx_mat P(dim, Neig, arma::fill::zeros); // 搜索方向
    arma::cx_mat R(dim, Neig, arma::fill::zeros); // 残差

    arma::vec lambda(Neig, arma::fill::zeros);

    // ===============================
    // 2. LOBPCG 主循环
    // ===============================
    for (int iter = 0; iter < maxIter; ++iter)
    {
        // --------------------------------
        // 2.1 计算 H*X
        // --------------------------------
        arma::cx_mat HX(dim, Neig);

        for (int i = 0; i < Neig; ++i)
        {
            arma::cx_vec xi = X.col(i);
            State psi_in(block, xi);
            State psi_out(block);
            apply(ops, psi_in, psi_out);
            HX.col(i) = psi_out.vectorC();
        }

        // --------------------------------
        // 2.2 Rayleigh–Ritz
        // --------------------------------
        arma::cx_mat Hproj = X.t() * HX;
        arma::vec evals;
        arma::cx_mat evecs;

        arma::eig_sym(evals, evecs, Hproj);

        lambda = evals.head(Neig);
        X = X * evecs.cols(0, Neig - 1);
        HX = HX * evecs.cols(0, Neig - 1);

        // --------------------------------
        // 2.3 计算残差 R = HX - X*Λ
        // --------------------------------
        std::cout << "Iter " << iter << "  En: ";
        double maxRes = 0.0;
        for (int i = 0; i < Neig; ++i)
        {
            R.col(i) = HX.col(i) - lambda(i) * X.col(i);

            maxRes = std::max(maxRes, arma::norm(R.col(i)));

            // 打印能量，空格分隔
            std::cout << std::setprecision(8) << std::fixed << lambda(i) << " ";
        }

        std::cout << "  Res: " << std::scientific << std::setprecision(6) << maxRes << std::endl;

        if (maxRes < tol)
        {
            Log("LOBPCG converged.");
            toc();
            std::cout << std::endl;
            break;
        }

        // --------------------------------
        // 2.4 构造扩展子空间 Z = [X, R, P]
        // --------------------------------
        arma::cx_mat Z;
        if (iter == 0)
            Z = arma::join_rows(X, R);
        else
            Z = arma::join_rows(arma::join_rows(X, R), P);

        // 正交化 Z（关键：不原地！）
        {
            arma::cx_mat Ztmp = Z;
            arma::cx_mat Rtmp;
            arma::qr_econ(Z, Rtmp, Ztmp); // ✔
        }

        // --------------------------------
        // 2.5 在 Z 子空间做 Ritz
        // --------------------------------
        arma::cx_mat HZ(dim, Z.n_cols);

        for (arma::uword i = 0; i < Z.n_cols; ++i)
        {
            arma::cx_vec zi = Z.col(i);
            State psi_in(block, zi);
            State psi_out(block);
            apply(ops, psi_in, psi_out);
            HZ.col(i) = psi_out.vectorC();
        }

        arma::cx_mat HZproj = Z.t() * HZ;
        arma::vec evals2;
        arma::cx_mat evecs2;

        arma::eig_sym(evals2, evecs2, HZproj);

        X = Z * evecs2.cols(0, Neig - 1);

        // 更新 P（经典 LOBPCG）
        if (iter > 0)
            P = Z * evecs2.cols(Neig, 2 * Neig - 1);
    }

    // ===============================
    // 3. 保存结果
    // ===============================

    AllPsi = State(block, X); // 保存所有本征向量
    AllEn = lambda;           // 保存所有本征值

    for (int n = 0; n < Neig; ++n)
    {
        // 输出结果
        std::cout << "State   " << n << std::endl;
        std::cout << "Energy  " << std::fixed << std::setprecision(8) << lambda(n) << std::endl;
        std::cout << "Res     " << std::scientific << std::setprecision(6) << arma::norm(R.col(n)) << std::endl;
        std::cout << std::endl;

        EnFile << "State " << n << std::endl;
        EnFile << "  " << std::fixed << std::setprecision(14) << "Energy  " << lambda(n) << std::endl;
        EnFile << "  " << std::scientific << std::setprecision(6) << "Res  " << arma::norm(R.col(n)) << std::endl
               << std::endl;

        if (outPsi)
        {
            std::string fname = PsiDir + "/Spec_S" + std::to_string(n) + ".bin";
            Vec_fwrite_complex(fname, X.col(n));
        }
    }
}

void Hamiltonian::LanczosArpack(int Neig, bool outPsi)
{
    // Neig = 4; // 计算前 Neig 个本征值和本征向量

    std::string base_dir = "ZeroTemper_Results";
    std::filesystem::create_directories(base_dir);
    std::string EnFileName = base_dir + "/Energy.dat";
    std::ofstream EnFile(EnFileName);

    std::string PsiDir = base_dir + "/States";
    if (outPsi)
    {
        std::filesystem::create_directories(PsiDir);
    }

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

    int dim = block.size();
    double tol = 1e-14;
    int maxIter = 5000;
    int ncv = std::min(dim, std::max(2 * Neig + 1, 20));

    // ==== ARPACK 参数 ====
    int ido = 0;
    char bmat = 'I';
    char which[] = "SR"; // 找最小实部本征值（通常是基态）
    int nev = Neig;
    std::vector<std::complex<double>> resid(dim, 0.0);
    std::vector<std::complex<double>> v(dim * ncv, 0.0);
    int ldv = dim;
    std::vector<int> iparam(11, 0);
    std::vector<int> ipntr(14, 0);
    iparam[0] = 1;       // shift strategy
    iparam[2] = maxIter; // 最大迭代次数
    iparam[6] = 1;       // 标准本征值问题

    std::vector<std::complex<double>> workd(3 * dim, 0.0);
    int lworkl = std::max(3 * ncv * (ncv + 2), 10 * Neig);
    std::vector<std::complex<double>> workl(lworkl, 0.0);
    std::vector<double> rwork(ncv, 0.0);
    int info = 0;

    Log("Running Lanczos by Arpack...");
    tic();

    // ==== ARPACK 主迭代 ====
    do
    {
        znaupd_(&ido, &bmat, &dim, which, &nev, &tol,
                resid.data(), &ncv, v.data(), &ldv,
                iparam.data(), ipntr.data(),
                workd.data(), workl.data(), &lworkl, rwork.data(), &info);

        if (ido == -1 || ido == 1)
        {
            arma::cx_vec x(&workd[ipntr[0] - 1], dim, false, true);
            arma::cx_vec y(dim, arma::fill::zeros);

            {
                State psi_in(block, x);
                State psi_out(block);
                apply(ops, psi_in, psi_out);
                y = psi_out.vectorC();
            }
            std::memcpy(&workd[ipntr[1] - 1], y.memptr(), dim * sizeof(std::complex<double>));
        }

    } while (ido != 99);

    if (info != 0)
    {
        std::cerr << "Error with znaupd_, info = " << info << std::endl;
        return;
    }
    toc();
    std::cout << std::endl;

    // ==== 获取本征值和本征向量 ====
    int rvec = 1;
    char howmny = 'A';
    std::vector<int> select(ncv, 0);
    std::vector<std::complex<double>> d(nev);
    std::vector<std::complex<double>> z(dim * nev);
    std::complex<double> sigma = 0.0;
    std::vector<std::complex<double>> workev(3 * ncv, 0.0);

    zneupd_(&rvec, &howmny, select.data(),
            d.data(), z.data(), &ldv, &sigma,
            workev.data(), &bmat, &dim, which, &nev, &tol,
            resid.data(), &ncv, v.data(), &ldv,
            iparam.data(), ipntr.data(),
            workd.data(), workl.data(), &lworkl, rwork.data(), &info);

    if (info != 0)
    {
        std::cerr << "Error with zneupd_, info = " << info << std::endl;
        return;
    }

    // ==== 输出结果 ====
    for (int n = 0; n < nev; n++)
    {
        arma::cx_vec eigvec(&z[n * dim], dim, false, true);
        State psi(block, eigvec); // 把 eigvec 转换成 State

        if (outPsi)
        {
            const std::string fname = PsiDir + "/Spec_S" + std::to_string(n) + ".bin";
            Vec_fwrite_complex(fname, eigvec); // 将特征向量写入二进制文件
        }

        // ==== 残差检查 ====
        arma::cx_vec Hpsi(dim, arma::fill::zeros);
        {
            State psi_out(block);
            apply(ops, psi, psi_out);
            Hpsi = psi_out.vectorC();
        }
        double res = arma::norm(Hpsi - d[n] * eigvec);

        std::cout << "State   " << n << std::endl;
        std::cout << "Energy  " << std::fixed << std::setprecision(8) << d[n].real() << std::endl;
        std::cout << "Res     " << std::scientific << std::setprecision(6) << res << std::endl;
        std::cout << std::endl;

        EnFile << "State " << n << std::endl;
        EnFile << " " << std::fixed << std::setprecision(14) << "Energy  " << d[n].real() << std::endl;
        EnFile << " " << std::scientific << std::setprecision(6) << "Res  " << res << std::endl;
    }

    // ===== 在循环结束后一次性保存所有本征态,能量 =====

    arma::cx_mat z_mat(z.data(), dim, nev, false, true);
    AllPsi = State(block, z_mat);
    AllEn = arma::real(arma::cx_vec(d.data(), nev, false, true));
}

void Hamiltonian::Lanczos(int Neig, bool outPsi)
{
    std::string base_dir = "ZeroTemper_Results";
    std::filesystem::create_directories(base_dir);
    std::string EnFileName = base_dir + "/Energy.dat";
    std::ofstream EnFile(EnFileName);

    std::string PsiDir = base_dir + "/States";
    if (outPsi)
    {
        std::filesystem::create_directories(PsiDir);
    }

    Log("Creating block ...");
    tic();
    auto block = Spinhalf(Nsites);
    // auto spMat = csr_matrix(ops, block);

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

    // arma::cx_mat Hmat = matrixC(ops, block);
    // Hmat.print(); // 打印矩阵

    int MaxIter = 10000;

    Log("Running Lanczos ...");
    tic();
    auto tmat = eigs_lanczos(ops, block, Neig, 1e-16, MaxIter, 1e-7, seed);
    toc();
    std::cout << std::endl;

    if (tmat.eigenvectors.isvalid() != 1)
    {
        std::cout << "eigenvectors is in valid: " << tmat.eigenvectors.isvalid() << std::endl;

        return;
    }

    AllPsi = tmat.eigenvectors; // 保存所有本征向量
    AllEn = tmat.eigenvalues;   // 保存所有本征值

    for (int n = 0; n < tmat.eigenvectors.ncols(); n++)
    {

        if (outPsi)
        {
            const std::string fname = PsiDir + "/Spec_S" + std::to_string(n) + ".bin";
            Vec_fwrite_complex(fname, xdiag::vectorC(tmat.eigenvectors.col(n))); // 将特征向量写入二进制文件
        }

        // ==== 新增残差检查 ====

        State psi_n = tmat.eigenvectors.col(n);
        State Hpsi_n(block);       // 创建了一个空的 State，大小和 block 的 Hilbert 空间一致，系数默认全是 0。
        apply(ops, psi_n, Hpsi_n); // Hpsi_n = H|ψ_n⟩

        auto Hpsi_vec = Hpsi_n.vectorC();
        auto psi_vec = psi_n.vectorC();
        auto residual = arma::norm(Hpsi_vec - tmat.eigenvalues[n] * psi_vec);

        // 输出结果
        std::cout << "State   " << n << std::endl;
        std::cout << "Energy  " << std::fixed << std::setprecision(8) << tmat.eigenvalues[n] << std::endl;
        std::cout << "Res     " << std::scientific << std::setprecision(6) << residual << std::endl;
        std::cout << std::endl;

        EnFile << "State " << n << std::endl;
        EnFile << "  " << std::fixed << std::setprecision(14) << "Energy  " << tmat.eigenvalues[n] << std::endl;
        EnFile << "  " << std::scientific << std::setprecision(6) << "Res  " << residual << std::endl
               << std::endl;
    }
}

void Hamiltonian::MomentEnergyArpack(int Neig, std::vector<std::string> &CusIrreps, bool outPsi)
{
    std::string base_dir = "ZeroTemper_Results";
    std::filesystem::create_directories(base_dir);
    std::string EnFileName = base_dir + "/MoEnergy.dat";
    std::ofstream CusMoEnFile(EnFileName, std::ios::app);

    std::string PsiDir = base_dir + "/MomentStates";
    if (outPsi)
    {
        std::filesystem::create_directories(PsiDir);
    }

    std::cout << "Seed: " << seed << std::endl;

    for (int i = 0; i < CusIrreps.size(); i++)
    {
        auto irrep = CusIrreps[i];
        std::cout << "Irrep  " << irrep << std::endl;
        CusMoEnFile << "Irrep  " << irrep << std::endl;

        auto TomlName = FileToml(fmt::format(lattice->get_TomlFile(), Nsites));
        auto irrep2 = read_representation(TomlName, irrep, "Symmetries");

        Log("Creating block ...");
        tic();
        auto block = Spinhalf(Nsites, irrep2);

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

        // arma::cx_mat Hmat = matrixC(ops, block);
        // Hmat.print(); // 打印矩阵

        int dim = block.size();
        double tol = 1e-14;
        int maxIter = 5000;
        int ncv = std::min(dim, std::max(2 * Neig + 1, 20));

        // ARPACK 参数
        int ido = 0;
        char bmat = 'I';
        char which[] = "SR";
        int nev = Neig;
        std::vector<std::complex<double>> resid(dim, 0.0);
        std::vector<std::complex<double>> v(dim * ncv, 0.0);
        int ldv = dim;
        std::vector<int> iparam(11, 0);
        std::vector<int> ipntr(14, 0);
        iparam[0] = 1;
        iparam[2] = maxIter;
        iparam[6] = 1;

        std::vector<std::complex<double>> workd(3 * dim, 0.0);
        // int lworkl = ncv * (ncv + 8);
        int lworkl = std::max(3 * ncv * (ncv + 2), 10 * Neig);
        std::vector<std::complex<double>> workl(lworkl, 0.0);
        std::vector<double> rwork(ncv, 0.0);
        int info = 0;

        Log("Running Lanczos by Arpack...");
        tic();

        // ARPACK 主循环
        do
        {
            znaupd_(&ido, &bmat, &dim, which, &nev, &tol,
                    resid.data(), &ncv, v.data(), &ldv,
                    iparam.data(), ipntr.data(),
                    workd.data(), workl.data(), &lworkl, rwork.data(), &info);

            if (ido == -1 || ido == 1)
            {
                arma::cx_vec x(&workd[ipntr[0] - 1], dim, false, true);
                arma::cx_vec y(dim, arma::fill::zeros);

                {
                    State psi_in(block, x);
                    State psi_out(block);
                    apply(ops, psi_in, psi_out);
                    y = psi_out.vectorC();
                }

                std::memcpy(&workd[ipntr[1] - 1], y.memptr(), dim * sizeof(std::complex<double>));
            }

        } while (ido != 99);

        if (info != 0)
        {
            std::cerr << "Error with znaupd_, info = " << info << std::endl;
            continue;
        }

        toc();
        std::cout << std::endl;

        // 获取本征值和本征向量
        int rvec = 1;
        char howmny = 'A';
        std::vector<int> select(ncv, 0);
        std::vector<std::complex<double>> d(nev);
        std::vector<std::complex<double>> z(dim * nev);
        std::complex<double> sigma = 0.0;
        std::vector<std::complex<double>> workev(3 * ncv, 0.0);

        zneupd_(&rvec, &howmny, select.data(),
                d.data(), z.data(), &ldv, &sigma,
                workev.data(), &bmat, &dim, which, &nev, &tol,
                resid.data(), &ncv, v.data(), &ldv,
                iparam.data(), ipntr.data(),
                workd.data(), workl.data(), &lworkl, rwork.data(), &info);

        if (info != 0)
        {
            std::cerr << "Error with zneupd_, info = " << info << std::endl;
            continue;
        }

        // 输出结果并检查残差
        std::cout << "Energy  " << std::endl;

        for (int n = 0; n < nev; n++)
        {
            if (std::abs(d[n].imag()) > 1e-10)
            {
                std::cout << "Complex eigenvalue found: " << d[n] << std::endl;
                std::cout << std::endl;
            }
            std::cout << std::fixed << std::setprecision(8) << d[n].real();
            CusMoEnFile << std::fixed << std::setprecision(14) << d[n].real();
            if (n < nev - 1)
            {
                std::cout << "   ";
                CusMoEnFile << "   ";
            }

            arma::cx_vec eigvec(&z[n * dim], dim, false, true);

            // ==== 残差检查 ====
            arma::cx_vec Hpsi(dim, arma::fill::zeros);
            {
                State psi_in(block, eigvec);
                State psi_out(block);
                apply(ops, psi_in, psi_out);
                Hpsi = psi_out.vectorC();
            }
            double res = arma::norm(Hpsi - d[n] * eigvec);
            // std::cout << "   Res " << std::fixed << std::setprecision(6) << res << std::endl;

            //  可选保存本征向量
            if (outPsi)
            {
                const std::string fname = PsiDir + "/Spec_k" + std::to_string(i) + "_S" + std::to_string(n) + ".bin";
                Vec_fwrite_complex(fname, eigvec); // 将特征向量写入二进制文件
            }
        }
        std::cout << std::endl;
        std::cout << "===========================================================================" << std::endl;
        std::cout << std::endl;
        CusMoEnFile << std::endl
                    << std::endl;
    }
}

void Hamiltonian::MomentEnergy(int Neig, std::vector<std::string> &CusIrreps, bool outPsi)
{
    std::string base_dir = "ZeroTemper_Results";
    std::filesystem::create_directories(base_dir);
    std::string EnFileName = base_dir + "/MoEnergy.dat";
    std::ofstream CusMoEnFile(EnFileName, std::ios::app);

    std::string PsiDir = base_dir + "/MomentStates";
    if (outPsi)
    {
        std::filesystem::create_directories(PsiDir);
    }

    std::cout << "Seed: " << seed << std::endl;

    for (int i = 0; i < CusIrreps.size(); i++)
    {
        auto irrep = CusIrreps[i];

        std::cout << "Irrep  " << irrep << std::endl;

        CusMoEnFile << "Irrep  " << irrep << std::endl;

        auto TomlName = FileToml(fmt::format(lattice->get_TomlFile(), Nsites));
        auto irrep2 = read_representation(TomlName, irrep, "Symmetries");

        Log("Creating block ...");
        tic();
        auto block = Spinhalf(Nsites, irrep2);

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

        // arma::cx_mat Hmat = matrixC(ops, block);
        // Hmat.print(); // 打印矩阵

        int MaxIter = 5000;

        Log("Running Lanczos ...");
        tic();
        auto tmat = eigs_lanczos(ops, block, Neig, 1e-14, MaxIter, 1e-7, seed);
        toc();
        std::cout << std::endl;

        arma::vec eig0 = tmat.eigenvalues;

        std::cout << "Energy  " << std::endl;

        for (int n = 0; n < Neig; n++)
        {
            std::cout << std::fixed << std::setprecision(8);
            std::cout << eig0[n];

            CusMoEnFile << std::fixed << std::setprecision(14);
            CusMoEnFile << eig0[n];

            if (n < Neig - 1)
            {
                std::cout << "   ";
                CusMoEnFile << "   ";
            }

            if (outPsi)
            {
                const std::string fname = PsiDir + "/Spec_k" + std::to_string(i) + "_S" + std::to_string(n) + ".bin";
                Vec_fwrite_complex(fname, xdiag::vectorC(tmat.eigenvectors.col(n))); // 将特征向量写入二进制文件
            }
        }
        std::cout << std::endl;
        std::cout << "======================================" << std::endl;

        std::cout << std::endl;

        CusMoEnFile << std::endl
                    << std::endl;
    }
}
