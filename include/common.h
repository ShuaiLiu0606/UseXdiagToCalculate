#pragma once

#include <iostream>
#include <fstream>
#include <string>
#include <cstring>
#include <complex>
#include <vector>
#include <tuple>
#include <iomanip>
#include <cmath>
#include <random>
#include <numeric>
#include <cstdint>
#include <set>
#include <map>
#include <chrono>
#include <omp.h>
#include <algorithm>
#include <filesystem>

#define MKL_Complex16 std::complex<double>

#include <mkl.h>
#include <xdiag/all.hpp>

#define my_int MKL_INT
#define my_cplx std::complex<double>

#define PI 3.14159265358979323846264338327950288419
#define cplxi std::complex<double>(0.0, 1.0)

#define ACCURATECUT 1.0e-9

void Normalize(const int &dim, double *wf);

void Normalize(const int &dim, std::complex<double> *wf);

double Vec_Dot(const int &dim, double *x, const int incx, double *y, const int incy);

my_cplx Vec_Dot(const int &dim, my_cplx *x, const int incx, my_cplx *y, const int incy);

void Vec_ax(const int &dim, const my_cplx &a, my_cplx *x, my_cplx *y);

void Vec_ax(const int &dim, const double &a, double *x, double *y);

void Vec_Cross(const double *vec1, const double *vec2, double *result);

void Vec_Cross(const my_cplx *vec1, const my_cplx *vec2, my_cplx *result);

//*****************************************

void Vec_fwrite_complex(const std::string &fname, arma::cx_vec psi_vec);

void Vec_fread_complex(const std::string &fname, xdiag::State &psi, const xdiag::Block &block);

//******************************************

void Vec_Read(const std::string &fname, std::vector<std::complex<double>> &data);

void Vec_Read(const std::string &fname, std::vector<double> &data);

void Vec_Print(const std::complex<double> *data, const int dsize);

void Vec_Print(const double *data, const int dsize);

void Mat_Read(const std::string &filename, std::vector<std::vector<double>> &matrix);

void Mat_Read(const std::string &filename, std::vector<std::vector<std::complex<double>>> &matrix);

//*******************************************************

void Bits_Decomposition(const uint32_t &s, const uint32_t &n, const uint32_t &size_A, uint32_t *sites_A, uint32_t &a, uint32_t &b);

//*****************
void Mat_Svd(int matrix_layout, char jobu, char jobvt, lapack_int m, lapack_int n, double *a, lapack_int lda, double *s, double *u, lapack_int ldu, double *vt, lapack_int ldvt);

void Mat_Svd(int matrix_layout, char jobu, char jobvt, lapack_int m, lapack_int n, my_cplx *a, lapack_int lda, double *s, my_cplx *u, lapack_int ldu, my_cplx *vt, lapack_int ldvt);

//

double VN_Entropy(const int &dim, double *p);