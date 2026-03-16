#include "Hamiltonian.h"
#include "Lattice.h"
#include "common.h"
#include <xdiag/all.hpp>

#include <iostream>

using namespace xdiag;
using namespace arma;

void Hamiltonian::S_Moments(int ReState)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        std::cout << std::endl;
        std::exit(EXIT_FAILURE); // 立即退出整个程序
    }
    std::cout << std::endl;

    Log("Running S_Moments for " + std::to_string(ReState) + " states ...");
    auto time0 = rightnow();
    std::cout << std::endl;

    // 创建结果文件夹
    std::string base_dir = "ZeroTemper_Results";
    if (!std::filesystem::exists(base_dir))
    {
        std::filesystem::create_directories(base_dir);
    }

    // #pragma omp parallel for
    for (int n = 0; n < ReState; n++)
    {

        Log("The " + std::to_string(n) + " states ...");

        auto state_time0 = rightnow();

        std::string SFile = base_dir + "/S_Moments" + std::to_string(n) + ".dat";
        std::ofstream SOutFile(SFile);

        std::complex<double> ToSx = 0.0;
        std::complex<double> ToSy = 0.0;
        std::complex<double> ToSz = 0.0;

        SOutFile << std::fixed << std::setprecision(14) << std::right;

        // 取出第 n 个本征态
        State psi = AllPsi.col(n);

        for (int i = 0; i < Nsites; i++)
        {
            auto SxOp = xdiag::Op("Matrix", i, Sx);
            auto SxCorr = xdiag::innerC(SxOp, psi);
            SOutFile << SxCorr.real() << "      ";

            auto SyOp = xdiag::Op("Matrix", i, Sy);
            auto SyCorr = xdiag::innerC(SyOp, psi);
            SOutFile << SyCorr.real() << "      ";

            auto SzOp = xdiag::Op("Matrix", i, Sz);
            auto SzCorr = xdiag::innerC(SzOp, psi);
            SOutFile << SzCorr.real() << std::endl;

            ToSx += SxCorr;
            ToSy += SyCorr;
            ToSz += SzCorr;
        }

        std::cout << std::fixed << std::setprecision(8) << std::right;
        std::cout << "Total <Sx>  " << ToSx.real() << std::endl;
        std::cout << "Total <Sy>  " << ToSy.real() << std::endl;
        std::cout << "Total <Sz>  " << ToSz.real() << std::endl;

        auto state_time1 = rightnow();
        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto time3 = rightnow();
    timing(time0, time3, "Total S_Moments computation time", 0);

    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::SS_Correlations(int ReState)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        std::cout << std::endl;
        std::exit(EXIT_FAILURE); // 立即退出整个程序
    }

    Log("Running SS_Correlations for " + std::to_string(ReState) + " states ...");
    auto total_time0 = rightnow();
    std::cout << std::endl;

    std::string base_dir = "ZeroTemper_Results";
    for (int n = 0; n < ReState; n++)
    {
        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        // 为每个状态创建单独的输出文件

        std::string SxSxFile = base_dir + "/SxSxCorr" + std::to_string(n) + ".dat";
        std::string SxSyFile = base_dir + "/SxSyCorr" + std::to_string(n) + ".dat";
        std::string SxSzFile = base_dir + "/SxSzCorr" + std::to_string(n) + ".dat";
        std::string SySxFile = base_dir + "/SySxCorr" + std::to_string(n) + ".dat";
        std::string SySyFile = base_dir + "/SySyCorr" + std::to_string(n) + ".dat";
        std::string SySzFile = base_dir + "/SySzCorr" + std::to_string(n) + ".dat";
        std::string SzSxFile = base_dir + "/SzSxCorr" + std::to_string(n) + ".dat";
        std::string SzSyFile = base_dir + "/SzSyCorr" + std::to_string(n) + ".dat";
        std::string SzSzFile = base_dir + "/SzSzCorr" + std::to_string(n) + ".dat";

        std::ofstream SxSxOutFile(SxSxFile);
        std::ofstream SxSyOutFile(SxSyFile);
        std::ofstream SxSzOutFile(SxSzFile);
        std::ofstream SySxOutFile(SySxFile);
        std::ofstream SySyOutFile(SySyFile);
        std::ofstream SySzOutFile(SySzFile);
        std::ofstream SzSxOutFile(SzSxFile);
        std::ofstream SzSyOutFile(SzSyFile);
        std::ofstream SzSzOutFile(SzSzFile);

        // 设置输出精度
        auto set_precision = [](std::ofstream &file)
        {
            file << std::fixed << std::setprecision(14);
        };

        set_precision(SxSxOutFile);
        set_precision(SxSyOutFile);
        set_precision(SxSzOutFile);
        set_precision(SySxOutFile);
        set_precision(SySyOutFile);
        set_precision(SySzOutFile);
        set_precision(SzSxOutFile);
        set_precision(SzSyOutFile);
        set_precision(SzSzOutFile);

        // 获取当前状态
        State psi = AllPsi.col(n);

        std::complex<double> ToSxSx = 0.0;
        std::complex<double> ToSySy = 0.0;
        std::complex<double> ToSzSz = 0.0;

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
                auto SxSx_psi = xdiag::apply(SxOp_j, xdiag::apply(SxOp_i, psi));
                std::complex<double> SxSx_corr = xdiag::dotC(psi, SxSx_psi);
                SxSxOutFile << SxSx_corr << "    ";

                // SxSy
                auto SxSy_psi = xdiag::apply(SyOp_j, xdiag::apply(SxOp_i, psi));
                std::complex<double> SxSy_corr = xdiag::dotC(psi, SxSy_psi);
                SxSyOutFile << SxSy_corr << "    ";

                // SxSz
                auto SxSz_psi = xdiag::apply(SzOp_j, xdiag::apply(SxOp_i, psi));
                std::complex<double> SxSz_corr = xdiag::dotC(psi, SxSz_psi);
                SxSzOutFile << SxSz_corr << "    ";

                // SySx
                auto SySx_psi = xdiag::apply(SxOp_j, xdiag::apply(SyOp_i, psi));
                std::complex<double> SySx_corr = xdiag::dotC(psi, SySx_psi);
                SySxOutFile << SySx_corr << "    ";

                // SySy
                auto SySy_psi = xdiag::apply(SyOp_j, xdiag::apply(SyOp_i, psi));
                std::complex<double> SySy_corr = xdiag::dotC(psi, SySy_psi);
                SySyOutFile << SySy_corr << "    ";

                // SySz
                auto SySz_psi = xdiag::apply(SzOp_j, xdiag::apply(SyOp_i, psi));
                std::complex<double> SySz_corr = xdiag::dotC(psi, SySz_psi);
                SySzOutFile << SySz_corr << "    ";

                // SzSx
                auto SzSx_psi = xdiag::apply(SxOp_j, xdiag::apply(SzOp_i, psi));
                std::complex<double> SzSx_corr = xdiag::dotC(psi, SzSx_psi);
                SzSxOutFile << SzSx_corr << "    ";

                // SzSy
                auto SzSy_psi = xdiag::apply(SyOp_j, xdiag::apply(SzOp_i, psi));
                std::complex<double> SzSy_corr = xdiag::dotC(psi, SzSy_psi);
                SzSyOutFile << SzSy_corr << "    ";

                // SzSz
                auto SzSz_psi = xdiag::apply(SzOp_j, xdiag::apply(SzOp_i, psi));
                std::complex<double> SzSz_corr = xdiag::dotC(psi, SzSz_psi);
                SzSzOutFile << SzSz_corr << "    ";

                ToSxSx += SxSx_corr;
                ToSySy += SySy_corr;
                ToSzSz += SzSz_corr;
            }

            // 每行结束换行
            SxSxOutFile << std::endl;
            SxSyOutFile << std::endl;
            SxSzOutFile << std::endl;
            SySxOutFile << std::endl;
            SySyOutFile << std::endl;
            SySzOutFile << std::endl;
            SzSxOutFile << std::endl;
            SzSyOutFile << std::endl;
            SzSzOutFile << std::endl;
        }

        // 输出该状态的总和相关值
        std::cout << std::fixed << std::setprecision(8) << std::right;
        std::cout << "Total <SxSx>: " << ToSxSx.real() << std::endl;
        std::cout << "Total <SySy>: " << ToSySy.real() << std::endl;
        std::cout << "Total <SzSz>: " << ToSzSz.real() << std::endl;

        auto state_time1 = rightnow();
        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto total_time1 = rightnow();
    timing(total_time0, total_time1, "Total SS_Correlations computation time", 0);

    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::SSS_Chirality(int ReState)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        std::exit(EXIT_FAILURE);
    }

    Log("Running SSS_Chirality for " + std::to_string(ReState) + " states ...");
    auto time0 = rightnow();
    std::cout << std::endl;

    arma::cx_mat SxSySz = kron(kron(Sz, Sy), Sx);
    arma::cx_mat SxSzSy = kron(kron(Sy, Sz), Sx);
    arma::cx_mat SySxSz = kron(kron(Sz, Sx), Sy);
    arma::cx_mat SySzSx = kron(kron(Sx, Sz), Sy);
    arma::cx_mat SzSxSy = kron(kron(Sy, Sx), Sz);
    arma::cx_mat SzSySx = kron(kron(Sx, Sy), Sz);

    std::vector<arma::cx_mat> operators = {SxSySz, SxSzSy, SySxSz, SySzSx, SzSxSy, SzSySx};
    std::vector<std::string> operator_names1 = {"0", "0", "1", "1", "2", "2"};
    std::vector<std::string> operator_names2 = {"1", "2", "0", "2", "0", "1"};
    std::vector<std::string> operator_names3 = {"2", "1", "2", "0", "1", "0"};

    std::string base_dir = "ZeroTemper_Results";
    for (int n = 0; n < ReState; n++)
    {
        Log("The " + std::to_string(n) + " state ...");
        auto state_time0 = rightnow();

        // ==============================================================
        // 输出文件：单算符结果（原逻辑）
        // ==============================================================
        std::string filename1 = base_dir + "/SSS_Chirality" + std::to_string(n) + ".dat";
        std::ofstream outfile1(filename1);
        outfile1 << std::fixed << std::setprecision(14);
        outfile1 << "# i    a    j    b    k    c      <S_i^a S_j^b S_k^c>" << std::endl;

        std::string filename2 = base_dir + "/SSS_ChiralityNoMag" + std::to_string(n) + ".dat";
        std::ofstream outfile2(filename2);
        outfile2 << std::fixed << std::setprecision(14);
        outfile2 << "# i    a    j    b    k    c      <S_i^a S_j^b S_k^c>" << std::endl;

        // ==============================================================
        // 新增：三角形总手性
        // ==============================================================
        std::string tri_file = base_dir + "/SSS_ChiralityTriangle" + std::to_string(n) + ".dat";
        std::ofstream fout_tri(tri_file);
        std::string tri_nomag_file = base_dir + "/SSS_ChiralityTriangleNoMag" + std::to_string(n) + ".dat";
        std::ofstream fout_tri_nomag(tri_nomag_file);

        fout_tri << std::fixed << std::setprecision(14);
        fout_tri_nomag << std::fixed << std::setprecision(14);
        fout_tri << "# i   j   k    Re    Im" << std::endl;
        fout_tri_nomag << "# i   j   k    Re    Im" << std::endl;

        // ==============================================================
        // 读取态与关联函数
        // ==============================================================
        State psi = AllPsi.col(n);

        std::vector<std::vector<double>> S_matrix;
        Mat_Read(base_dir + "/S_Moments" + std::to_string(n) + ".dat", S_matrix);

        std::vector<std::vector<std::complex<double>>> SxSyCorr, SxSzCorr, SySxCorr, SySzCorr, SzSxCorr, SzSyCorr;
        Mat_Read(base_dir + "/SxSyCorr" + std::to_string(n) + ".dat", SxSyCorr);
        Mat_Read(base_dir + "/SxSzCorr" + std::to_string(n) + ".dat", SxSzCorr);
        Mat_Read(base_dir + "/SySxCorr" + std::to_string(n) + ".dat", SySxCorr);
        Mat_Read(base_dir + "/SySzCorr" + std::to_string(n) + ".dat", SySzCorr);
        Mat_Read(base_dir + "/SzSxCorr" + std::to_string(n) + ".dat", SzSxCorr);
        Mat_Read(base_dir + "/SzSyCorr" + std::to_string(n) + ".dat", SzSyCorr);

        // ==============================================================
        // 三体循环
        // ==============================================================
        for (int i = 0; i < Nsites; i++)
        {
            for (int j = i + 1; j < Nsites; j++)
            {
                for (int k = j + 1; k < Nsites; k++)
                {
                    std::complex<double> chi_total = 0.0;
                    std::complex<double> chi_nomag_total = 0.0;

                    for (int op_idx = 0; op_idx < operators.size(); op_idx++)
                    {
                        auto triple_op = xdiag::Op("Matrix", {i, j, k}, operators[op_idx]);
                        std::complex<double> corr = xdiag::innerC(triple_op, psi);

                        // 输出单个三体算符结果
                        outfile1 << i << "   " << operator_names1[op_idx] << "   "
                                 << j << "   " << operator_names2[op_idx] << "   "
                                 << k << "   " << operator_names3[op_idx] << "   "
                                 << std::setw(20) << corr.real()
                                 << std::setw(20) << corr.imag() << std::endl;

                        std::complex<double> tmp = 0.0;
                        if (op_idx == 0)
                            tmp = corr - S_matrix[i][0] * SySzCorr[j][k] - S_matrix[j][1] * SxSzCorr[i][k] - S_matrix[k][2] * SxSyCorr[i][j] + 2.0 * S_matrix[i][0] * S_matrix[j][1] * S_matrix[k][2];
                        else if (op_idx == 1)
                            tmp = corr - S_matrix[i][0] * SzSyCorr[j][k] - S_matrix[j][2] * SxSyCorr[i][k] - S_matrix[k][1] * SxSzCorr[i][j] + 2.0 * S_matrix[i][0] * S_matrix[j][2] * S_matrix[k][1];
                        else if (op_idx == 2)
                            tmp = corr - S_matrix[i][1] * SxSzCorr[j][k] - S_matrix[j][0] * SySzCorr[i][k] - S_matrix[k][2] * SySxCorr[i][j] + 2.0 * S_matrix[i][1] * S_matrix[j][0] * S_matrix[k][2];
                        else if (op_idx == 3)
                            tmp = corr - S_matrix[i][1] * SzSxCorr[j][k] - S_matrix[j][2] * SySxCorr[i][k] - S_matrix[k][0] * SySzCorr[i][j] + 2.0 * S_matrix[i][1] * S_matrix[j][2] * S_matrix[k][0];
                        else if (op_idx == 4)
                            tmp = corr - S_matrix[i][2] * SxSyCorr[j][k] - S_matrix[j][0] * SzSyCorr[i][k] - S_matrix[k][1] * SzSxCorr[i][j] + 2.0 * S_matrix[i][2] * S_matrix[j][0] * S_matrix[k][1];
                        else if (op_idx == 5)
                            tmp = corr - S_matrix[i][2] * SySxCorr[j][k] - S_matrix[j][1] * SzSxCorr[i][k] - S_matrix[k][0] * SzSyCorr[i][j] + 2.0 * S_matrix[i][2] * S_matrix[j][1] * S_matrix[k][0];

                        outfile2 << i << "   " << operator_names1[op_idx] << "   "
                                 << j << "   " << operator_names2[op_idx] << "   "
                                 << k << "   " << operator_names3[op_idx] << "   "
                                 << std::setw(20) << tmp.real()
                                 << std::setw(20) << tmp.imag() << std::endl;

                        // 手性加权 (+ + + - - -)
                        double sign = (op_idx < 3) ? 1.0 : -1.0;
                        chi_total += sign * corr;
                        chi_nomag_total += sign * tmp;
                    }

                    // 输出三角形总手性
                    fout_tri << i << "   " << j << "   " << k << "   "
                             << std::setw(20) << chi_total.real()
                             << std::setw(20) << chi_total.imag() << std::endl;

                    fout_tri_nomag << i << "   " << j << "   " << k << "   "
                                   << std::setw(20) << chi_nomag_total.real()
                                   << std::setw(20) << chi_nomag_total.imag() << std::endl;
                }
            }
        }

        outfile1.close();
        outfile2.close();
        fout_tri.close();
        fout_tri_nomag.close();

        timing(state_time0, rightnow(), "Computation time for one state", 0);
        std::cout << std::endl;
    }

    timing(time0, rightnow(), "Total SSS_Chirality computation time", 0);
    std::cout << std::endl
              << std::endl;
}

/* void Hamiltonian::SSS_Chirality(int ReState)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        std::exit(EXIT_FAILURE);
    }

    Log("Running SSS_Chirality for " + std::to_string(ReState) + " states ...");
    auto time0 = rightnow();
    std::cout << std::endl;

    arma::cx_mat SxSySz = kron(kron(Sz, Sy), Sx);
    arma::cx_mat SxSzSy = kron(kron(Sy, Sz), Sx);
    arma::cx_mat SySxSz = kron(kron(Sz, Sx), Sy);
    arma::cx_mat SySzSx = kron(kron(Sx, Sz), Sy);
    arma::cx_mat SzSxSy = kron(kron(Sy, Sx), Sz);
    arma::cx_mat SzSySx = kron(kron(Sx, Sy), Sz);

    std::vector<arma::cx_mat> operators = {SxSySz, SxSzSy, SySxSz, SySzSx, SzSxSy, SzSySx};
    std::vector<std::string> operator_names1 = {"0", "0", "1", "1", "2", "2"};
    std::vector<std::string> operator_names2 = {"1", "2", "0", "2", "0", "1"};
    std::vector<std::string> operator_names3 = {"2", "1", "2", "0", "1", "0"};

    std::string base_dir = "Lanczos_Results";
    for (int n = 0; n < ReState; n++)
    {
        Log("The " + std::to_string(n) + " state ...");
        auto state_time0 = rightnow();

        // ==============================================================
        // 输出文件：单算符结果（原逻辑）
        // ==============================================================
        std::string filename1 = base_dir + "/SSS_Chirality" + std::to_string(n) + ".dat";
        std::ofstream outfile1(filename1);
        outfile1 << std::fixed << std::setprecision(14);
        outfile1 << "# i    a    j    b    k    c      <S_i^a S_j^b S_k^c>" << std::endl;

        std::string filename2 = base_dir + "/SSS_ChiralityNoMag" + std::to_string(n) + ".dat";
        std::ofstream outfile2(filename2);
        outfile2 << std::fixed << std::setprecision(14);
        outfile2 << "# i    a    j    b    k    c      <S_i^a S_j^b S_k^c>" << std::endl;

        // ==============================================================
        // 新增：三角形总手性
        // ==============================================================
        std::string tri_file = base_dir + "/SSS_ChiralityTriangle" + std::to_string(n) + ".dat";
        std::ofstream fout_tri(tri_file);
        std::string tri_nomag_file = base_dir + "/SSS_ChiralityTriangleNoMag" + std::to_string(n) + ".dat";
        std::ofstream fout_tri_nomag(tri_nomag_file);

        fout_tri << std::fixed << std::setprecision(14);
        fout_tri_nomag << std::fixed << std::setprecision(14);
        fout_tri << "# i   j   k    Re    Im" << std::endl;
        fout_tri_nomag << "# i   j   k    Re    Im" << std::endl;

        // ==============================================================
        // 读取态与关联函数
        // ==============================================================
        State psi = AllPsi.col(n);

        std::vector<std::vector<double>> S_matrix;
        Mat_Read(base_dir + "/S_Moments" + std::to_string(n) + ".dat", S_matrix);

        std::vector<std::vector<std::complex<double>>> SxSyCorr, SxSzCorr, SySxCorr, SySzCorr, SzSxCorr, SzSyCorr;
        Mat_Read(base_dir + "/SxSyCorr" + std::to_string(n) + ".dat", SxSyCorr);
        Mat_Read(base_dir + "/SxSzCorr" + std::to_string(n) + ".dat", SxSzCorr);
        Mat_Read(base_dir + "/SySxCorr" + std::to_string(n) + ".dat", SySxCorr);
        Mat_Read(base_dir + "/SySzCorr" + std::to_string(n) + ".dat", SySzCorr);
        Mat_Read(base_dir + "/SzSxCorr" + std::to_string(n) + ".dat", SzSxCorr);
        Mat_Read(base_dir + "/SzSyCorr" + std::to_string(n) + ".dat", SzSyCorr);

        // ==============================================================
        // 三体循环
        // ==============================================================
        for (int i = 0; i < Nsites; i++)
        {
            for (int j = i + 1; j < Nsites; j++)
            {
                for (int k = j + 1; k < Nsites; k++)
                {
                    std::complex<double> chi_total = 0.0;
                    std::complex<double> chi_nomag_total = 0.0;

                    for (int op_idx = 0; op_idx < operators.size(); op_idx++)
                    {
                        auto triple_op = xdiag::Op("Matrix", {i, j, k}, operators[op_idx]);
                        std::complex<double> corr = xdiag::innerC(triple_op, psi);

                        // 输出单个三体算符结果
                        outfile1 << i << "   " << operator_names1[op_idx] << "   "
                                 << j << "   " << operator_names2[op_idx] << "   "
                                 << k << "   " << operator_names3[op_idx] << "   "
                                 << std::setw(20) << corr.real()
                                 << std::setw(20) << corr.imag() << std::endl;

                        std::complex<double> tmp = 0.0;
                        if (op_idx == 0)
                            tmp = corr - S_matrix[i][0] * SySzCorr[j][k] - S_matrix[j][1] * SxSzCorr[i][k] - S_matrix[k][2] * SxSyCorr[i][j] + 2.0 * S_matrix[i][0] * S_matrix[j][1] * S_matrix[k][2];
                        else if (op_idx == 1)
                            tmp = corr - S_matrix[i][0] * SzSyCorr[j][k] - S_matrix[j][2] * SxSyCorr[i][k] - S_matrix[k][1] * SxSzCorr[i][j] + 2.0 * S_matrix[i][0] * S_matrix[j][2] * S_matrix[k][1];
                        else if (op_idx == 2)
                            tmp = corr - S_matrix[i][1] * SxSzCorr[j][k] - S_matrix[j][0] * SySzCorr[i][k] - S_matrix[k][2] * SySxCorr[i][j] + 2.0 * S_matrix[i][1] * S_matrix[j][0] * S_matrix[k][2];
                        else if (op_idx == 3)
                            tmp = corr - S_matrix[i][1] * SzSxCorr[j][k] - S_matrix[j][2] * SySxCorr[i][k] - S_matrix[k][0] * SySzCorr[i][j] + 2.0 * S_matrix[i][1] * S_matrix[j][2] * S_matrix[k][0];
                        else if (op_idx == 4)
                            tmp = corr - S_matrix[i][2] * SxSyCorr[j][k] - S_matrix[j][0] * SzSyCorr[i][k] - S_matrix[k][1] * SzSxCorr[i][j] + 2.0 * S_matrix[i][2] * S_matrix[j][0] * S_matrix[k][1];
                        else if (op_idx == 5)
                            tmp = corr - S_matrix[i][2] * SySxCorr[j][k] - S_matrix[j][1] * SzSxCorr[i][k] - S_matrix[k][0] * SzSyCorr[i][j] + 2.0 * S_matrix[i][2] * S_matrix[j][1] * S_matrix[k][0];

                        outfile2 << i << "   " << operator_names1[op_idx] << "   "
                                 << j << "   " << operator_names2[op_idx] << "   "
                                 << k << "   " << operator_names3[op_idx] << "   "
                                 << std::setw(20) << tmp.real()
                                 << std::setw(20) << tmp.imag() << std::endl;

                        // 手性加权 (+ + + - - -)
                        double sign = (op_idx < 3) ? 1.0 : -1.0;
                        chi_total += sign * corr;
                        chi_nomag_total += sign * tmp;
                    }

                    // 输出三角形总手性
                    fout_tri << i << "   " << j << "   " << k << "   "
                             << std::setw(20) << chi_total.real()
                             << std::setw(20) << chi_total.imag() << std::endl;

                    fout_tri_nomag << i << "   " << j << "   " << k << "   "
                                   << std::setw(20) << chi_nomag_total.real()
                                   << std::setw(20) << chi_nomag_total.imag() << std::endl;
                }
            }
        }

        outfile1.close();
        outfile2.close();
        fout_tri.close();
        fout_tri_nomag.close();

        timing(state_time0, rightnow(), "Computation time for one state", 0);
        std::cout << std::endl;
    }

    timing(time0, rightnow(), "Total SSS_Chirality computation time", 0);
    std::cout << std::endl
              << std::endl;
}
 */

void Hamiltonian::Wp_Corr(int ReState)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        std::cout << std::endl;
        std::exit(EXIT_FAILURE); // 立即退出整个程序
    }

    Log("Running Wp_Corr for " + std::to_string(ReState) + " states ...");
    auto total_time0 = rightnow();
    std::cout << std::endl;

    // 预构造 WpMat = Sz ⊗ Sy ⊗ Sx ⊗ Sz ⊗ Sy ⊗ Sx
    arma::cx_mat WpMat = arma::eye<arma::cx_mat>(1, 1);
    auto mats = {Sz, Sy, Sx, Sz, Sy, Sx};

    for (const auto &m : mats)
    {
        WpMat = kron(WpMat, m);
    }

    std::string base_dir = "ZeroTemper_Results";
    for (int n = 0; n < ReState; n++)
    {
        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        // 为每个状态创建单独的输出文件
        std::string WpFile = base_dir + "/WpCorr" + std::to_string(n) + ".dat";
        std::ofstream WpOutFile(WpFile);
        if (!WpOutFile)
        {
            std::cerr << "Failed to open " << WpFile << std::endl;
            continue;
        }

        WpOutFile << std::fixed << std::setprecision(14);

        // 获取当前状态
        State psi = AllPsi.col(n);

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
                auto WpCorr_raw = xdiag::innerC(WpOp, psi);
                auto WpCorr = std::pow(2.0, 6) * WpCorr_raw;

                WpOutFile << p << "     " << std::right << std::fixed << std::setprecision(14) << WpCorr.real() << std::endl;
                std::cout << "Plaq " << p << ": " << std::right << std::fixed << std::setprecision(8) << WpCorr.real() << std::endl;
            }
            catch (const std::exception &e)
            {
                std::cerr << "Error processing plaquette " << p << ": " << e.what() << std::endl;
                WpOutFile << p << "\t" << "NaN" << "\t" << "NaN" << std::endl;
            }
        }

        auto state_time1 = rightnow();

        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto total_time1 = rightnow();
    timing(total_time0, total_time1, "Total Wp_Corr computation time", 0);

    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::WilsonLoop(int ReState, const uint32_t &sizeX, uint32_t *sitesX, const uint32_t &sizeY, uint32_t *sitesY, const uint32_t &sizeZ, uint32_t *sitesZ)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        std::cout << std::endl;
        std::exit(EXIT_FAILURE); // 立即退出整个程序
    }

    Log("Running WilsonLoop for " + std::to_string(ReState) + " states ...");
    auto total_time0 = rightnow();
    std::cout << std::endl;

    // 预构造 Wilson loop 算符矩阵
    arma::cx_mat WxMat = arma::eye<arma::cx_mat>(1, 1);
    for (uint32_t n = 0; n < sizeX; n++)
    {
        WxMat = kron(WxMat, Sx);
    }

    arma::cx_mat WyMat = arma::eye<arma::cx_mat>(1, 1);
    for (uint32_t n = 0; n < sizeY; n++)
    {
        WyMat = kron(WyMat, Sy);
    }

    arma::cx_mat WzMat = arma::eye<arma::cx_mat>(1, 1);
    for (uint32_t n = 0; n < sizeZ; n++)
    {
        WzMat = kron(WzMat, Sz);
    }

    // 转换格点索引
    std::vector<int64_t> siteX(sizeX);
    for (uint32_t idx = 0; idx < sizeX; idx++)
    {
        siteX[idx] = static_cast<int64_t>(sitesX[idx]);
    }

    std::vector<int64_t> siteY(sizeY);
    for (uint32_t idx = 0; idx < sizeY; idx++)
    {
        siteY[idx] = static_cast<int64_t>(sitesY[idx]);
    }

    std::vector<int64_t> siteZ(sizeZ);
    for (uint32_t idx = 0; idx < sizeZ; idx++)
    {
        siteZ[idx] = static_cast<int64_t>(sitesZ[idx]);
    }

    // 构造算符（只需要构造一次）
    auto WxOp = xdiag::Op("Matrix", siteX, WxMat);
    auto WyOp = xdiag::Op("Matrix", siteY, WyMat);
    auto WzOp = xdiag::Op("Matrix", siteZ, WzMat);

    std::string base_dir = "ZeroTemper_Results";
    for (int n = 0; n < ReState; n++)
    {
        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        // 为每个状态创建单独的输出文件
        std::string WilsonLoopFile = base_dir + "/WilsonLoop" + std::to_string(n) + ".dat";
        std::ofstream WilsonLoopOutFile(WilsonLoopFile);
        if (!WilsonLoopOutFile)
        {
            std::cerr << "Failed to open " << WilsonLoopFile << std::endl;
            continue;
        }

        WilsonLoopOutFile << std::fixed << std::setprecision(14);

        // 获取当前状态
        State psi = AllPsi.col(n);

        // 计算期望值
        auto WxCorr_raw = xdiag::innerC(WxOp, psi);
        auto WyCorr_raw = xdiag::innerC(WyOp, psi);
        auto WzCorr_raw = xdiag::innerC(WzOp, psi);

        auto WxCorr = std::pow(2.0, sizeX) * WxCorr_raw;
        auto WyCorr = std::pow(2.0, sizeY) * WyCorr_raw;
        auto WzCorr = std::pow(2.0, sizeZ) * WzCorr_raw;

        std::cout << "<Wx>  " << std::fixed << std::setprecision(8) << -WxCorr.real() << std::endl;
        std::cout << "<Wy>  " << std::fixed << std::setprecision(8) << -WyCorr.real() << std::endl;
        std::cout << "<Wz>  " << std::fixed << std::setprecision(8) << -WzCorr.real() << std::endl;

        // 输出到文件
        WilsonLoopOutFile << "# <Wx>            <Wy>            <Wz>" << std::endl;
        WilsonLoopOutFile << std::left << std::fixed << std::setw(20) << std::setprecision(14) << -WxCorr.real();
        WilsonLoopOutFile << std::left << std::fixed << std::setw(20) << std::setprecision(14) << -WyCorr.real();
        WilsonLoopOutFile << std::left << std::fixed << std::setw(20) << std::setprecision(14) << -WzCorr.real() << std::endl;

        auto state_time1 = rightnow();
        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto total_time1 = rightnow();
    timing(total_time0, total_time1, "Total WilsonLoop computation time", 0);

    std::cout << std::endl
              << std::endl;
}
