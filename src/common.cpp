#include <common.h>
#include <complex>

//****************** 向量归一 *********************
void Normalize(const int &dim, double *wf)
{
    if (wf == nullptr || dim <= 0)
    {
        return;
    }

    double norm = cblas_dnrm2(dim, wf, 1);
    if (norm > 0.0)
    {
        cblas_dscal(dim, 1.0 / norm, wf, 1);
    }
}

void Normalize(const int &dim, std::complex<double> *wf)
{
    if (wf == nullptr || dim <= 0)
    {
        return;
    }

    double norm = cblas_dznrm2(dim, wf, 1);
    if (norm > 0.0)
    {
        cblas_zdscal(dim, 1.0 / norm, wf, 1);
    }
}

double Vec_Dot(const int &dim, double *x, const int incx, double *y, const int incy)
{
    return cblas_ddot(dim, x, incx, y, incy);
}

my_cplx Vec_Dot(const int &dim, my_cplx *x, const int incx, my_cplx *y, const int incy)
{
    my_cplx aux;
    cblas_zdotc_sub(dim, x, incx, y, incy, &aux);
    return aux;
}

void Vec_Cross(const double *vec1, const double *vec2, double *result)
{
    std::fill(result, result + 3, 0.0);
    if (vec1 == nullptr || vec2 == nullptr || result == nullptr)
    {
        std::cerr << "Error: Null pointer passed to Vec_cross." << std::endl;
        return;
    }

    // 计算叉积
    result[0] = vec1[1] * vec2[2] - vec1[2] * vec2[1];
    result[1] = vec1[2] * vec2[0] - vec1[0] * vec2[2];
    result[2] = vec1[0] * vec2[1] - vec1[1] * vec2[0];
}

void Vec_Cross(const my_cplx *vec1, const my_cplx *vec2, my_cplx *result)
{
    std::fill(result, result + 3, std::complex<double>(0.0, 0.0));
    if (vec1 == nullptr || vec2 == nullptr || result == nullptr)
    {
        std::cerr << "Error: Null pointer passed to Vec_cross." << std::endl;
        return;
    }

    // 计算叉积
    result[0] = vec1[1] * vec2[2] - vec1[2] * vec2[1];
    result[1] = vec1[2] * vec2[0] - vec1[0] * vec2[2];
    result[2] = vec1[0] * vec2[1] - vec1[1] * vec2[0];
}

// y = a*x
void Vec_ax(const int &dim, const my_cplx &a, my_cplx *x, my_cplx *y)
{
    for (int i = 0; i < dim; i++)
    {
        y[i] = a * x[i];
    }
}

void Vec_ax(const int &dim, const double &a, double *x, double *y)
{
    for (int i = 0; i < dim; i++)
    {
        y[i] = a * x[i];
    }
}

// 写入二进制文件（波函数数据）
void Vec_fwrite_complex(const std::string &fname, arma::cx_vec psi_vec)
{

    my_int vec_size = psi_vec.n_elem;

    FILE *f_out = fopen(fname.c_str(), "wb");
    if (!f_out)
    {
        std::cerr << "Error: Cannot open file " << fname << " for writing." << std::endl;
        return;
    }

    // 1. 写入向量长度
    if (fwrite(&vec_size, sizeof(my_int), 1, f_out) != 1)
    {
        std::cerr << "Error writing vector size to file." << std::endl;
        fclose(f_out);
        return;
    }

    // 2. 写入复数数据（实部和虚部交替存储）
    for (my_int i = 0; i < vec_size; ++i)
    {
        double real_part = psi_vec(i).real();
        double imag_part = psi_vec(i).imag();
        if (fwrite(&real_part, sizeof(double), 1, f_out) != 1 || fwrite(&imag_part, sizeof(double), 1, f_out) != 1)
        {
            std::cerr << "Error writing complex data at index " << i << std::endl;
            break;
        }
    }

    fclose(f_out);
}

// 读取二进制文件（波函数数据）
void Vec_fread_complex(const std::string &fname, xdiag::State &psi, const xdiag::Block &block)
{
    // 检查目标block的维度
    my_int expected_size = size(block);

    FILE *f_in = fopen(fname.c_str(), "rb");
    if (!f_in)
    {
        std::cerr << "Error: Cannot open file " << fname << " for reading." << std::endl;
        return;
    }

    // 1. 读取向量长度
    my_int vec_size;
    if (fread(&vec_size, sizeof(my_int), 1, f_in) != 1)
    {
        std::cerr << "Error reading vector size from file." << std::endl;
        fclose(f_in);
        return;
    }

    // 检查尺寸是否匹配
    if (vec_size != expected_size)
    {
        std::cerr << "Error: Wavefunction size mismatch! File contains " << vec_size
                  << " elements, but block expects " << expected_size << std::endl;
        fclose(f_in);
        return;
    }

    // 2. 读取复数数据
    arma::cx_vec psi_vec(vec_size);
    for (my_int i = 0; i < vec_size; ++i)
    {
        double real_part, imag_part;
        if (fread(&real_part, sizeof(double), 1, f_in) != 1 ||
            fread(&imag_part, sizeof(double), 1, f_in) != 1)
        {
            std::cerr << "Error reading complex data at index " << i << std::endl;
            break;
        }
        psi_vec(i) = std::complex<double>(real_part, imag_part);
    }

    fclose(f_in);

    // 3. 创建State对象
    try
    {
        psi = xdiag::State(block, psi_vec);
        std::cout << "Successfully read wavefunction (size = " << vec_size << ") from " << fname << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error creating state from vector: " << e.what() << std::endl;
    }
}
//****************** 向量,矩阵的读取，输出 **************************
void Vec_Read(const std::string &fname, std::vector<std::complex<double>> &data)
{
    // 从文件fname中读取复数向量

    std::ifstream f_in(fname);
    if (!f_in)
    {
        std::cerr << "Failed to open: " << fname << std::endl;
        return;
    }
    data.clear();

    double real, imag;
    while (f_in >> real >> imag)
    {
        data.emplace_back(real, imag);
    }
    f_in.close();
}

void Vec_Read(const std::string &fname, std::vector<double> &data)
{
    // 从文件fname中读取实数向量

    std::ifstream f_in(fname);
    if (!f_in)
    {
        std::cerr << "Failed to open: " << fname << std::endl;
    }
    data.clear();

    double aa;
    while (f_in >> aa)
    {
        data.emplace_back(aa);
    }

    f_in.close();
}

void Vec_Print(const std::complex<double> *data, const int dsize)
{
    // 输出复数向量
    for (int i = 0; i < dsize; ++i)
    {
        double realPart = data[i].real();
        double imagPart = data[i].imag();

        std::cout << std::setprecision(8) << "(" << std::right << std::setw(11) << realPart << "," << std::right << std::setw(11) << imagPart << ")  ";
    }
}

void Vec_Print(const double *data, const int dsize)
{
    // 输出实数向量
    for (int i = 0; i < dsize; i++)
    {
        std::cout << std::setprecision(8) << std::setw(11) << std::right << data[i] << "  ";
    }
}

// mat
void Mat_Read(const std::string &filename, std::vector<std::vector<double>> &matrix)
{
    // 从文件filename中读取实数矩阵
    std::ifstream file(filename);
    if (!file.is_open())
    {
        std::cerr << "Failed open to file: " << filename << std::endl;
        return;
    }

    matrix.clear();

    std::string line;
    while (getline(file, line))
    {
        std::vector<double> row;
        std::istringstream iss(line);
        double value;
        while (iss >> value)
        {
            row.push_back(value);
        }
        matrix.push_back(row);
    }

    file.close();
}

void Mat_Read(const std::string &filename, std::vector<std::vector<std::complex<double>>> &matrix)
{
    // 从文件filename中读取复数矩阵

    std::ifstream file(filename);
    if (!file.is_open())
    {
        std::cerr << "Failed open to file: " << filename << std::endl;
        return;
    }

    matrix.clear(); // 关键：清空旧数据，防止内存累积

    std::string line;
    while (getline(file, line))
    {
        std::vector<std::complex<double>> row;
        std::istringstream iss(line);
        std::string value_str;

        // 从行中读取每个复数值
        while (iss >> value_str)
        {
            // 去除括号
            value_str.erase(remove(value_str.begin(), value_str.end(), '('), value_str.end());
            value_str.erase(remove(value_str.begin(), value_str.end(), ')'), value_str.end());

            // 找到逗号的位置
            size_t comma_pos = value_str.find(',');

            if (comma_pos != std::string::npos)
            {
                try
                {
                    // 提取实部和虚部字符串
                    std::string real_str = value_str.substr(0, comma_pos);
                    std::string imag_str = value_str.substr(comma_pos + 1);

                    // 转换为 double 并创建复数
                    double real = std::stod(real_str);
                    double imag = std::stod(imag_str);

                    std::complex<double> value(real, imag);
                    row.push_back(value);
                }
                catch (const std::invalid_argument &e)
                {
                    std::cerr << "Invalid number format in: " << value_str << std::endl;
                }
                catch (const std::out_of_range &e)
                {
                    std::cerr << "Number out of range in: " << value_str << std::endl;
                }
            }
        }

        matrix.push_back(row);
    }
    file.close();
}

//****************************************** 比特操作************************************
void Bits_Decomposition(const uint32_t &s, const uint32_t &n, const uint32_t &size_A, uint32_t *sites_A, uint32_t &a, uint32_t &b)
{
    // 其主要作用是将一个整数 s 按照一组指定的位索引 sites_A 进行分解，分解成两部分 a 和 b。
    // 用n是格点数Nsites
    // size_A表示sites_A中有几个个位置
    // sites_A = {1, 3} (表示要将 s 的第 1 和第 3 位放入 a 中)
    uint32_t aux_B = 0;
    //
    a = 0;
    b = 0;
    for (uint32_t ia = 0; ia < size_A; ia++)
    {
        // 将 s 右移 sites_A[ia] 位； 取出第 sites_A[ia] 位的值(0或1），将这个值放到 a 的第 ia 位，
        // 右移：0101->0010(要将最右边的数字丢掉，最左边补0)，左移一样
        a += (((s >> sites_A[ia]) & 1) << ia); // 取出s的第sites_A[ia])位置。&：同1为1，否则为0
        aux_B += (1 << sites_A[ia]);
    }
    // aux_B 用来记录 sites_A 中指定的位,例如(00101)，1表示指定的位，之后通过取反操作来得到那些未被指定的位。（通过二进制的方式）
    // 例如 n=4, size_A = 2， sites_A = {1, 3}， aux_B首先变为2(0010)，然后变为2+8=10(1010)
    // 1010表示系统A中标记了第1，3位

    uint32_t ib = 0;
    aux_B = (~aux_B);
    // 取反操作，将二进制中的0变为1，1变为0
    for (uint32_t i = 0; i < n; i++)
    {
        if ((aux_B >> i) & 1)
        { // 检查 aux_B 的第 i 位是否为 1。如果是，则表示 s 的第 i 位应该被分配到 b 中。
          // 这里的i应该是前面ia的补集
            b += ((s >> i) & 1) << ib;
            // 将 s 右移 i 位； 取出第 i 位的值(1或0)，将这个值放到 b 的第 ib 位
            ib++;
        }
    }

    // 例如：s = 011010, sites_A = {0,4}
    // 则：a = {1,0}(2), b = {0,1,0,1}(5)
}

//******************************Matrix evd (use mkl lapacke function)**********************************

void Mat_Svd(int matrix_layout, char jobu, char jobvt, lapack_int m, lapack_int n, double *a, lapack_int lda, double *s, double *u, lapack_int ldu, double *vt, lapack_int ldvt)
{
    // 使用mkl lapacke函数计算矩阵的奇异值分解
    std::vector<double> superb(std::min(m, n));
    lapack_int info = LAPACKE_dgesvd(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb.data());
    if (info > 0)
    {
        // 错误处理：LAPACKE_zgesvd未能收敛
        std::cerr << "SVD failed to converge, error code: " << info << std::endl;
    }
}

void Mat_Svd(int matrix_layout, char jobu, char jobvt, lapack_int m, lapack_int n, my_cplx *a, lapack_int lda, double *s, my_cplx *u, lapack_int ldu, my_cplx *vt, lapack_int ldvt)
{
    // 使用mkl lapacke函数计算矩阵的奇异值分解
    std::vector<double> superb(std::min(m, n));
    lapack_int info = LAPACKE_zgesvd(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb.data());
    if (info > 0)
    {
        // 错误处理：LAPACKE_zgesvd未能收敛
        std::cerr << "SVD failed to converge, error code: " << info << std::endl;
    }
}

//

//******************************others************************
double VN_Entropy(const int &dim, double *p)
{
    // 计算诺伊曼熵
    double aux = 0;
    int n = 0;
    for (int i = 0; i < dim; i++)
    {
        if (p[i] > 1e-14)
        {
            aux += -p[i] * std::log(p[i]);
        }
    }

    return aux;
}
