#include "Hamiltonian.h"
#include "Lattice.h"
#include "common.h"
#include <xdiag/all.hpp>

#include <iostream>
#include <fstream>
#include <unordered_set>
#include <algorithm> // 添加了algorithm头文件用于排序

using namespace xdiag;
// using namespace arma;

void Hamiltonian::TEE(int ReState, const std::vector<int> sitesA, const std::vector<int> sitesB, const std::vector<int> sitesC)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        std::cout << std::endl;
        std::exit(EXIT_FAILURE); // 立即退出整个程序
    }

    Log("Running TEE for " + std::to_string(ReState) + " states ...");
    auto total_time0 = rightnow();
    std::cout << std::endl;

    // 预计算所有需要的子区域组合（只需要计算一次）
    std::vector<int> sitesAB = sitesA;
    sitesAB.insert(sitesAB.end(), sitesB.begin(), sitesB.end());
    std::sort(sitesAB.begin(), sitesAB.end());

    std::vector<int> sitesAC = sitesA;
    sitesAC.insert(sitesAC.end(), sitesC.begin(), sitesC.end());
    std::sort(sitesAC.begin(), sitesAC.end());

    std::vector<int> sitesBC = sitesB;
    sitesBC.insert(sitesBC.end(), sitesC.begin(), sitesC.end());
    std::sort(sitesBC.begin(), sitesBC.end());

    std::vector<int> sitesABC = sitesA;
    sitesABC.insert(sitesABC.end(), sitesB.begin(), sitesB.end());
    sitesABC.insert(sitesABC.end(), sitesC.begin(), sitesC.end());
    std::sort(sitesABC.begin(), sitesABC.end());

    std::string base_dir = "ZeroTemper_Results";
    for (int n = 0; n < ReState; n++)
    {
        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        // 获取当前状态
        State psi = AllPsi.col(n);
        arma::cx_vec vstate = xdiag::vectorC(psi);

        // 计算各子系统的纠缠熵
        double EE_A = CustomEE(vstate, sitesA);
        double EE_B = CustomEE(vstate, sitesB);
        double EE_C = CustomEE(vstate, sitesC);
        double EE_AB = CustomEE(vstate, sitesAB);
        double EE_AC = CustomEE(vstate, sitesAC);
        double EE_BC = CustomEE(vstate, sitesBC);
        double EE_ABC = CustomEE(vstate, sitesABC);
        // 计算拓扑纠缠熵

        double TEE = EE_A + EE_B + EE_C - EE_AB - EE_AC - EE_BC + EE_ABC;

        // 输出到终端（保持原有格式）
        std::cout << "  A:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_A << std::endl;
        std::cout << "  B:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_B << std::endl;
        std::cout << "  C:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_C << std::endl;
        std::cout << " AB:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_AB << std::endl;
        std::cout << " AC:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_AC << std::endl;
        std::cout << " BC:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_BC << std::endl;
        std::cout << "ABC:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_ABC << std::endl;
        std::cout << "TEE:" << std::fixed << std::setprecision(8) << std::setw(12) << TEE << std::endl;

        // 保存结果（为每个状态创建单独文件）
        std::string filename = base_dir + "/TEE" + std::to_string(n) + ".dat";
        std::ofstream outF(filename);
        outF << "# EE_A      EE_B      EE_C      EE_AB      EE_AC      EE_BC      EE_ABC      TEE" << std::endl;

        outF << std::fixed << std::setw(24) << std::left << std::setprecision(14) << EE_A
             << std::setw(24) << EE_B << std::setw(24) << EE_C << std::setw(24) << EE_AB
             << std::setw(24) << EE_AC << std::setw(24) << EE_BC << std::setw(24) << EE_ABC
             << std::setw(24) << TEE << std::endl;
        outF.close();

        auto state_time1 = rightnow();
        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto total_time1 = rightnow();
    timing(total_time0, total_time1, "Total TEE computation time", 0);
    std::cout << std::endl
              << std::endl;
}

void Hamiltonian::HalfEE(int ReState)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        std::cout << std::endl;
        std::exit(EXIT_FAILURE); // 立即退出整个程序
    }

    Log("Running HalfEE for " + std::to_string(ReState) + " states ...");
    auto total_time0 = rightnow();
    std::cout << std::endl;

    std::string base_dir = "ZeroTemper_Results";
    for (int n = 0; n < ReState; n++)
    {
        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        // 获取当前状态
        State psi = AllPsi.col(n);
        arma::cx_vec vstate = xdiag::vectorC(psi);

        // 为每个状态创建单独的输出文件
        std::string filename = base_dir + "/HalfEE" + std::to_string(n) + ".dat";
        std::ofstream outF(filename);
        if (!outF.is_open())
        {
            std::cerr << "Error opening " << filename << " for writing" << std::endl;
            continue;
        }

        //std::vector<int> sites_halfA;
        std::vector<uint32_t> sites_half;
        for (int i = 0; i < Nsites / 2; i++)
        {
            sites_half.push_back(i);
            //double EE_half = CustomEE(vstate, sitesA_halfA);
            double EE_half = EE(psi, static_cast<uint32_t>(i + 1), sites_half.data());
            outF << i << "    " << std::fixed << std::setprecision(14) << EE_half << std::endl;

            std::cout << "Sites " << i << ": EE: " << std::fixed << std::setprecision(8) << EE_half << std::endl;

           
        }
        outF.close();

        auto state_time1 = rightnow();
        timing(state_time0, state_time1, "Computation time", 0);
        std::cout << std::endl;
    }

    auto total_time1 = rightnow();
    timing(total_time0, total_time1, "Total HalfEE computation time", 0);
    std::cout << std::endl
              << std::endl;
}

double Hamiltonian::CustomEE(const arma::cx_vec &vstate, const std::vector<int> &subsystem_sites)
{
    auto block = Spinhalf(Nsites);

    // 创建子系统块结构
    int na = subsystem_sites.size();
    int nb = Nsites - na;
    auto blockA = Spinhalf(na);
    auto blockB = Spinhalf(nb);

    // 初始化约化密度矩阵
    arma::cx_mat RDM = arma::cx_mat(dim(blockA), dim(blockA), arma::fill::zeros);

    // 创建自定义的约化密度矩阵
    CreateCustomRDM(RDM, vstate, block, blockA, blockB, subsystem_sites);

    // 计算冯·诺依曼熵
    return GetVnE(RDM);
}

void Hamiltonian::CreateCustomRDM(arma::cx_mat &RDM, const arma::cx_vec &vstate, Spinhalf &Block, Spinhalf &BlockA, Spinhalf &BlockB, const std::vector<int> &subsystem_sites)
{
    // 创建子系统A的排序副本
    std::vector<int> sorted_subsystem = subsystem_sites;
    std::sort(sorted_subsystem.begin(), sorted_subsystem.end());

    // 创建全系统索引并排序
    std::vector<int> full_system(Nsites);
    std::iota(full_system.begin(), full_system.end(), 0);
    std::sort(full_system.begin(), full_system.end());

    // 计算子系统B（补集）
    std::vector<int> subsystemB;
    std::set_difference(full_system.begin(), full_system.end(), sorted_subsystem.begin(), sorted_subsystem.end(), std::back_inserter(subsystemB));

    int i = 0;
    int j = 0;

    // 遍历子系统A的所有基态
    for (auto p1 : BlockA)
    {
        j = 0;
        for (auto p2 : BlockA)
        {
            for (auto p3 : BlockB)
            {
                // 创建组合态

                auto p1aux = CreateCustomState(p1, p3, sorted_subsystem, subsystemB);
                auto p2aux = CreateCustomState(p2, p3, sorted_subsystem, subsystemB);

                // 获取组合态在全系统中的索引
                int id1 = index(Block, p1aux);
                int id2 = index(Block, p2aux);

                // 累加到约化密度矩阵（这里只是读取vstate的值，没有修改）
                RDM(j, i) += vstate(id2) * std::conj(vstate(id1));
            }
            j++;
        }
        i++;
    }
}

xdiag::ProductState Hamiltonian::CreateCustomState(xdiag::ProductState &psA, xdiag::ProductState &psB, const std::vector<int> &subsystemA, const std::vector<int> &subsystemB)
{
    // 检查输入有效性（添加详细错误信息）
    if (psA.size() < subsystemA.size() || psB.size() < subsystemB.size())
    {
        std::cerr << "Error in CreateCustomState: Size mismatch\n";
        std::cerr << "  psA size: " << psA.size() << ", subsystemA size: " << subsystemA.size() << "\n";
        std::cerr << "  psB size: " << psB.size() << ", subsystemB size: " << subsystemB.size() << "\n";
        throw std::runtime_error("Input ProductState size mismatch");
    }

    // 创建全系统状态
    xdiag::ProductState full_state(Nsites);

    // 填充子系统A
    for (int i = 0; i < subsystemA.size(); ++i)
    {
        int site = subsystemA[i];
        if (site >= Nsites)
        {
            std::cerr << "Error: SubsystemA site " << site << " out of range [0, " << Nsites - 1 << "]\n";
            throw std::out_of_range("subsystemA index out of range");
        }
        full_state[site] = psA[i];
    }

    // 填充子系统B
    for (int i = 0; i < subsystemB.size(); i++)
    {
        int site = subsystemB[i];
        if (site >= Nsites)
        {
            std::cerr << "Error: SubsystemB site " << site << " out of range [0, " << Nsites - 1 << "]\n";
            throw std::out_of_range("subsystemB index out of range");
        }
        full_state[site] = psB[i];
    }

    return full_state;
}

double Hamiltonian::GetVnE(arma::cx_mat &RDM)
{
    // 检查RDM是否为方阵
    if (RDM.n_rows != RDM.n_cols)
    {
        std::cerr << "Error: RDM is not square (" << RDM.n_rows << "x" << RDM.n_cols << ")\n";
        return 0.0;
    }

    // 计算特征值
    arma::vec pvals;
    arma::cx_mat eigvec;

    try
    {
        arma::eig_sym(pvals, eigvec, RDM);
    }
    catch (const std::runtime_error &e)
    {
        std::cerr << "Eigenvalue computation failed: " << e.what() << std::endl;
        return 0.0;
    }

    // 计算冯·诺依曼熵
    double vne = 0.0;
    for (int p = 0; p < pvals.n_elem; p++)
    {
        if (pvals(p) > 1e-14)
        {
            vne -= pvals(p) * std::log(pvals(p));
        }
    }
    return vne;
}

double Hamiltonian::EE(State &psi, const uint32_t &size_A, uint32_t *sites_A)
{

    arma::cx_vec phi = xdiag::vectorC(psi);
    // 计算任意格点区域的纠缠熵
    // size_A: 区域A的大小
    // sites_A: 区域A的格点

    uint32_t size_B = Nsites - size_A;   // 区域B的大小
    uint32_t DimA = std::pow(2, size_A); // 列的维度
    uint32_t DimB = std::pow(2, size_B); // 行的维度
    uint32_t dim_2d = DimA * DimB;
    my_cplx *wf_2d = new my_cplx[dim_2d];

#pragma omp parallel for
    for (uint32_t k = 0; k < dim_2d; k++)
    {
        uint32_t state = k;
        uint32_t ind_a, ind_b;
        Bits_Decomposition(state, Nsites, size_A, sites_A, ind_a, ind_b); // bit分解将state分解为两部分
        wf_2d[ind_b * DimA + ind_a] = phi[k];
    }

    // lambda: 存储奇异值，大小为 min(m, n)。
    double *lambda = new double[std::min(DimA, DimB)];
    Mat_Svd(LAPACK_ROW_MAJOR, 'N', 'N', DimB, DimA, wf_2d, DimA, lambda, NULL, DimA, NULL, DimB);

    // singular value is the sqrt of eigenvalues of reduced density martrix
    vdSqr(std::min(DimA, DimB), lambda, lambda);
    double ee = VN_Entropy(std::min(DimA, DimB), lambda);
    delete[] wf_2d;
    delete[] lambda;

    return ee;
}

void Hamiltonian::TEE(int ReState, const uint32_t &size_A, uint32_t *sites_A, const uint32_t &size_B, uint32_t *sites_B, const uint32_t &size_C, uint32_t *sites_C)
{
    if (ReState <= 0 || ReState > AllPsi.ncols())
    {
        std::cerr << "Error: Required State " << ReState << " is out of range! Available states: 1 ~ "
                  << AllPsi.ncols() << std::endl;
        return;
    }

    Log("Running TEE for " + std::to_string(ReState) + " states ...");
    auto total_time0 = rightnow();
    std::cout << std::endl;

    // 预计算所有需要的子区域组合
    const uint32_t size_AB = size_A + size_B;
    uint32_t *sites_AB = new uint32_t[size_AB];
    for (uint32_t i = 0; i < size_A; i++)
    {
        sites_AB[i] = sites_A[i];
    }
    for (uint32_t j = 0; j < size_B; j++)
    {
        sites_AB[size_A + j] = sites_B[j];
    }

    const uint32_t size_AC = size_A + size_C;
    uint32_t *sites_AC = new uint32_t[size_AC];
    for (uint32_t i = 0; i < size_A; i++)
    {
        sites_AC[i] = sites_A[i];
    }
    for (uint32_t j = 0; j < size_C; j++)
    {
        sites_AC[size_A + j] = sites_C[j];
    }

    const uint32_t size_BC = size_B + size_C;
    uint32_t *sites_BC = new uint32_t[size_BC];
    for (uint32_t i = 0; i < size_B; i++)
    {
        sites_BC[i] = sites_B[i];
    }
    for (uint32_t j = 0; j < size_C; j++)
    {
        sites_BC[size_B + j] = sites_C[j];
    }

    const uint32_t size_ABC = size_A + size_B + size_C;
    uint32_t *sites_ABC = new uint32_t[size_ABC];
    for (uint32_t i = 0; i < size_A; i++)
    {
        sites_ABC[i] = sites_A[i];
    }
    for (uint32_t j = 0; j < size_B; j++)
    {
        sites_ABC[size_A + j] = sites_B[j];
    }
    for (uint32_t k = 0; k < size_C; k++)
    {
        sites_ABC[size_A + size_B + k] = sites_C[k];
    }

    std::string base_dir = "ZeroTemper_Results";
    for (int n = 0; n < ReState; n++)
    {

        Log("The " + std::to_string(n) + " states ...");
        auto state_time0 = rightnow();

        // 获取当前状态
        State psi = AllPsi.col(n);

        // 计算各个子区域的纠缠熵
        double EE_A = EE(psi, size_A, sites_A);
        double EE_B = EE(psi, size_B, sites_B);
        double EE_C = EE(psi, size_C, sites_C);
        double EE_AB = EE(psi, size_AB, sites_AB);
        double EE_AC = EE(psi, size_AC, sites_AC);
        double EE_BC = EE(psi, size_BC, sites_BC);
        double EE_ABC = EE(psi, size_ABC, sites_ABC);

        // 计算拓扑纠缠熵
        double TEE = EE_A + EE_B + EE_C - EE_AB - EE_AC - EE_BC + EE_ABC;

        // 输出到终端（保持原有格式）
        std::cout << "E_A:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_A << std::endl;
        std::cout << "E_B:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_B << std::endl;
        std::cout << "E_C:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_C << std::endl;
        std::cout << "E_AB:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_AB << std::endl;
        std::cout << "E_AC:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_AC << std::endl;
        std::cout << "E_BC:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_BC << std::endl;
        std::cout << "E_ABC:" << std::fixed << std::setprecision(8) << std::setw(12) << EE_ABC << std::endl;
        std::cout << "TEE:" << std::fixed << std::setprecision(8) << std::setw(12) << TEE << std::endl;

        // 保存TEE到文件（为每个状态创建单独文件）
        std::string TEE_FileName = base_dir + "/TEE" + std::to_string(n) + ".dat";
        std::ofstream TEE_file(TEE_FileName, std::ios::app);

        TEE_file << "#  EE_A      EE_B      EE_C      EE_AB      EE_AC      EE_BC      EE_ABC      TEE" << std::endl;

        TEE_file << std::fixed << std::setw(24) << std::left << std::setprecision(14) << EE_A
                 << std::setw(24) << EE_B << std::setw(24) << EE_C << std::setw(24) << EE_AB
                 << std::setw(24) << EE_AC << std::setw(24) << EE_BC << std::setw(24) << EE_ABC
                 << std::setw(24) << TEE << std::endl;
        TEE_file.close();

        auto state_time1 = rightnow();

        timing(state_time0, state_time1, "Computation time", 0);

        std::cout << std::endl;
    }

    // 释放内存
    delete[] sites_AB;
    delete[] sites_AC;
    delete[] sites_BC;
    delete[] sites_ABC;

    auto total_time1 = rightnow();

    timing(total_time0, total_time1, "Total TEE computation time", 0);

    std::cout << std::endl
              << std::endl;
}
