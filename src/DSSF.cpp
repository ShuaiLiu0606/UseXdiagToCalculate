#include "Hamiltonian.h"
#include "Lattice.h"
#include "common.h"
#include <xdiag/all.hpp>

#include <iostream>
#include <utility>

using namespace xdiag;
using namespace arma;

void Hamiltonian::myLanczos(xdiag::State &psi, int maxIterations, std::vector<double> &alphas, std::vector<double> &betas)
{
    // 用于计算DSSF 的Lanczos, Xdiag提供的Lanczos 会快速收敛

    alphas.clear();
    betas.clear();
    betas.push_back(0.0); // beta_0

    auto block = Spinhalf(Nsites);

    xdiag::State v_prev(block);
    xdiag::State v_curr = psi;
    xdiag::State w(block);

    double beta = 0.0;
    for (int iter = 0; iter < maxIterations; ++iter)
    {
        // w = H |v_curr>
        apply(ops, v_curr, w);
        double alpha = real(dotC(v_curr, w));
        alphas.push_back(alpha);

        w -= alpha * v_curr;

        if (iter > 0)
        {
            w -= beta * v_prev;
        }

        double beta_next = norm(w);
        betas.push_back(beta_next);

        v_prev = v_curr;
        v_curr = w / beta_next;
        beta = beta_next;
    }
}

void Hamiltonian::DSSF(double omegaMax, double deltaOmega, double eta, int maxIterations, int ReState)
{

    Log("Running DSSF (Lanczos continued fraction) for " + std::to_string(ReState) + " states ...");
    auto total_time0 = rightnow();
    std::cout << "maxIterations: " << maxIterations << std::endl;
    std::cout << std::endl;

    // ===== 读取动量路径 =====
    std::vector<std::pair<double, double>> Mline;
    ReadDSSF_Mline(Mline);

    // ===== 读取实空间坐标 =====
    std::vector<std::pair<double, double>> Rspace;
    ReadCoordinates(Rspace);

    std::string base_dir = "ZeroTemper_Results";

    // ===== Hilbert 空间 =====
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

    for (int s = 0; s < ReState; s++)
    {
        Log("The " + std::to_string(s) + " states ...");

        auto state_time0 = rightnow();

        std::string SpectrumXFile = base_dir + "/SpectrumSxSx" + std::to_string(s) + ".dat";
        std::string SpectrumYFile = base_dir + "/SpectrumSySy" + std::to_string(s) + ".dat";
        std::string SpectrumZFile = base_dir + "/SpectrumSzSz" + std::to_string(s) + ".dat";

        std::ofstream SpectrumX(SpectrumXFile);
        std::ofstream SpectrumY(SpectrumYFile);
        std::ofstream SpectrumZ(SpectrumZFile);

        // ===== 基态 ====

        State psi = AllPsi.col(s);

        double En = AllEn[s];
        std::cout << "En: " << std::setprecision(8) << En << std::endl;
        std::cout << std::endl;

        // ===== 频率网格 =====
        int nOmega = static_cast<int>(omegaMax / deltaOmega) + 1;

        // ===== 遍历动量点 =====
        for (int k = 0; k < (int)Mline.size(); ++k)
        {
            double kx = Mline[k].first;
            double ky = Mline[k].second;

            Log("Momentum q = ({}, {})", kx, ky);
            auto MomTime0 = rightnow();

            // 引入动量算符 Sα(q)
            OpSum Sx_q_op, Sy_q_op, Sz_q_op;
            for (int i = 0; i < Nsites; i++)
            {
                double Rx = Rspace[i].first;
                double Ry = Rspace[i].second;

                std::complex<double> phase = std::exp(std::complex<double>(0.0, -(kx * Rx + ky * Ry))); // e^{-i(qxRx + qyRy)}

                //  e^{-i(qxRx - qyRy)} Sα
                Sx_q_op += phase * Op("Matrix", i, Sx);
                Sy_q_op += phase * Op("Matrix", i, Sy);
                Sz_q_op += phase * Op("Matrix", i, Sz);
            }

            State fx0 = apply(Sx_q_op, psi);
            State fy0 = apply(Sy_q_op, psi);
            State fz0 = apply(Sz_q_op, psi);

            // Fourier 归一化
            fx0 /= std::sqrt(Nsites);
            fy0 /= std::sqrt(Nsites);
            fz0 /= std::sqrt(Nsites);

            double normFx0 = norm(fx0);
            double normFy0 = norm(fy0);
            double normFz0 = norm(fz0);

            // 归一化
            fx0 /= normFx0;
            fy0 /= normFy0;
            fz0 /= normFz0;

            //  ===== Lanczos：三对角矩阵 =====
            std::vector<double> alphasXX;
            std::vector<double> betasXX;

            myLanczos(fx0, maxIterations, alphasXX, betasXX);

            std::vector<double> alphasYY;
            std::vector<double> betasYY;

            myLanczos(fy0, maxIterations, alphasYY, betasYY);

            std::vector<double> alphasZZ;
            std::vector<double> betasZZ;

            myLanczos(fz0, maxIterations, alphasZZ, betasZZ);

            std::vector<double> spectrumSx(nOmega, 0.0);
            std::vector<double> spectrumSy(nOmega, 0.0);
            std::vector<double> spectrumSz(nOmega, 0.0);

            // ===== 连分式 =====
            std::complex<double> c2x, c2y, c2z = 0.0;

            for (int i = 0; i < nOmega; ++i)
            {
                double omega = i * deltaOmega;
                std::complex<double> z(omega + En, eta);

                // 最后一次迭代c3 = 0
                std::complex<double> c3x, c3y, c3z = 0.0;

                // 进行连分式展开;  从后往前
                for (int j = maxIterations - 1; j > 0; j--)
                {
                    // ========== SxSx ===============
                    c2x = betasXX[j] * betasXX[j] / (z - alphasXX[j] - c3x);
                    c3x = c2x;

                    // ========== SySy ===============
                    c2y = betasYY[j] * betasYY[j] / (z - alphasYY[j] - c3y);
                    c3y = c2y;

                    // ========== SzSz ===============
                    c2z = betasZZ[j] * betasZZ[j] / (z - alphasZZ[j] - c3z);
                    c3z = c2z;
                }

                std::complex<double> Gx = normFx0 * normFx0 / (z - alphasXX[0] - c3x);
                std::complex<double> Gy = normFy0 * normFy0 / (z - alphasYY[0] - c3y);
                std::complex<double> Gz = normFz0 * normFz0 / (z - alphasZZ[0] - c3z);

                spectrumSx[i] = -std::imag(Gx) / M_PI;
                spectrumSy[i] = -std::imag(Gy) / M_PI;
                spectrumSz[i] = -std::imag(Gz) / M_PI;
            }

            // ===== 输出 =====
            for (int i = 0; i < nOmega; ++i)
            {
                double omega = i * deltaOmega;

                SpectrumX << std::left << std::setw(4) << k
                          << std::fixed << std::setw(12) << std::setprecision(8) << kx
                          << std::fixed << std::setw(12) << std::setprecision(8) << ky
                          << std::fixed << std::setw(12) << std::setprecision(6) << omega
                          << std::fixed << std::setw(16) << std::setprecision(10) << spectrumSx[i] << std::endl;

                SpectrumY << std::left << std::setw(4) << k
                          << std::fixed << std::setw(12) << std::setprecision(8) << kx
                          << std::fixed << std::setw(12) << std::setprecision(8) << ky
                          << std::fixed << std::setw(12) << std::setprecision(6) << omega
                          << std::fixed << std::setw(16) << std::setprecision(10) << spectrumSy[i] << std::endl;

                SpectrumZ << std::left << std::setw(4) << k
                          << std::fixed << std::setw(12) << std::setprecision(8) << kx
                          << std::fixed << std::setw(12) << std::setprecision(8) << ky
                          << std::fixed << std::setw(12) << std::setprecision(6) << omega
                          << std::fixed << std::setw(16) << std::setprecision(10) << spectrumSz[i] << std::endl;
            }

            SpectrumX << std::endl;
            SpectrumY << std::endl;
            SpectrumZ << std::endl;

            auto MomTime1 = rightnow();
            timing(MomTime0, MomTime1, "Momentum point time", 0);
            std::cout << std::endl;
        }

        SpectrumX.close();
        SpectrumY.close();
        SpectrumZ.close();

        auto state_time1 = rightnow();
        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto total_time1 = rightnow();
    timing(total_time0, total_time1, "Total DSSF computation time", 0);
    std::cout << std::endl
              << std::endl;
}

// 读取 Coordinates 数组
void Hamiltonian::ReadCoordinates(std::vector<std::pair<double, double>> &coordinates)
{
    if (lattice == nullptr)
    {
        std::cerr << "Error: lattice pointer is null!" << std::endl;
        std::cout << std::endl;
        return;
    }

    std::string filename = lattice->get_TomlFile();

    std::ifstream file(filename);
    if (!file.is_open())
    {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        std::cout << std::endl;
        return;
    }

    std::string line;
    bool foundCoordinates = false;

    while (std::getline(file, line))
    {
        // 查找 Coordinates 开始行
        if (line.find("Coordinates = [") != std::string::npos)
        {
            foundCoordinates = true;
            continue;
        }

        if (foundCoordinates)
        {
            // 遇到独立的 ] 行，停止读取
            if (line.find("]") != std::string::npos && line.find("[") == std::string::npos)
                break;

            // 跳过空行和注释
            if (line.empty() || line[0] == '#' || line.find("//") != std::string::npos)
                continue;

            // 处理坐标行 [x, y] 或 [x, y],
            if (line.find("[") != std::string::npos && line.find("]") != std::string::npos)
            {
                size_t start = line.find("[");
                size_t end = line.find("]");
                std::string coordStr = line.substr(start + 1, end - start - 1);

                std::istringstream iss(coordStr);
                std::string xStr, yStr;
                std::getline(iss, xStr, ',');
                std::getline(iss, yStr, ',');

                // 去掉 yStr 尾部可能的逗号
                if (!yStr.empty() && yStr.back() == ',')
                    yStr.pop_back();

                try
                {
                    double x = std::stod(xStr);
                    double y = std::stod(yStr);
                    coordinates.emplace_back(x, y);
                }
                catch (const std::exception &e)
                {
                    std::cerr << "Error parsing coordinate: " << line << std::endl;
                    std::cout << std::endl;
                }
            }
        }
    }

    file.close();

    /*   // 打印坐标
      for (size_t i = 0; i < coordinates.size(); ++i)
      {
          std::cout << "Site " << i << ": (" << coordinates[i].first << ", " << coordinates[i].second << ")" << std::endl;
      } */
}

void Hamiltonian::ReadDSSF_Mline(std::vector<std::pair<double, double>> &Mline)
{
    if (lattice == nullptr)
    {
        std::cerr << "Error: lattice pointer is null!" << std::endl;
        std::cout << std::endl;
        return;
    }

    std::string filename = lattice->get_TomlFile();

    std::ifstream file(filename);
    if (!file.is_open())
    {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        std::cout << std::endl;
        return;
    }

    std::string line;
    bool foundDSSF_Mline = false;

    while (std::getline(file, line))
    {
        // 查找 DSSF_Mline 开始行
        if (line.find("DSSF_Mline = [") != std::string::npos)
        {
            foundDSSF_Mline = true;
            continue;
        }

        if (foundDSSF_Mline)
        {
            // 遇到独立的 ] 行，停止读取
            if (line.find("]") != std::string::npos && line.find("[") == std::string::npos)
                break;

            // 跳过空行和注释
            if (line.empty() || line[0] == '#' || line.find("//") != std::string::npos)
                continue;

            // 处理坐标行 [x, y] 或 [x, y],
            if (line.find("[") != std::string::npos && line.find("]") != std::string::npos)
            {
                size_t start = line.find("[");
                size_t end = line.find("]");
                std::string coordStr = line.substr(start + 1, end - start - 1);

                std::istringstream iss(coordStr);
                std::string xStr, yStr;
                std::getline(iss, xStr, ',');
                std::getline(iss, yStr, ',');

                // 去掉 yStr 尾部可能的逗号
                if (!yStr.empty() && yStr.back() == ',')
                    yStr.pop_back();

                try
                {
                    double x = std::stod(xStr);
                    double y = std::stod(yStr);
                    Mline.emplace_back(x, y);
                }
                catch (const std::exception &e)
                {
                    std::cerr << "Error parsing coordinate: " << line << std::endl;
                    std::cout << std::endl;
                }
            }
        }
    }

    file.close();

    // 打印坐标
    /* for (size_t i = 0; i < Mline.size(); ++i)
    {
        std::cout << "Site " << i << ": (" << Mline[i].first << ", " << Mline[i].second << ")" << std::endl;
    } */
}
