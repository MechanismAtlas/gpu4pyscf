// Licensed under the Apache License, Version 2.0.

#include "sycl/sycl_device.hpp"
#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#include <oneapi/tbb/task_arena.h>
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void onemkl_dgemm(int, int, long, long, long, double, const double *, long,
                             const double *, long, double, double *, long);

// Small host counterpart of _omol25_scf._occupied_eig. The input is
// symmetric and expressed in an orthonormal frame. Return zero to use
// a full diagonalization whenever the occupied subspace is uncertain.
namespace occupied {
using Array = std::vector<double>;

inline void multiply(int rows, int cols, int k, const double *a, int lda,
                     const double *b, int ldb, double *c, int ldc,
                     double alpha = 1., double beta = 0.,
                     bool trans_a = false, bool trans_b = false) {
    cblas_dgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                trans_b ? CblasTrans : CblasNoTrans, rows, cols, k,
                alpha, a, lda, b, ldb, beta, c, ldc);
}

static bool solve(const double *f, double *rotation, double *energy, int n, int m) {
    // Row major. The first m columns are the initial occupied subspace.
    const int v = n - m;
    double last = f[0], first = f[(n+1)*m];
    for (int i = 1; i < m; ++i) last = std::max(last, f[i*(n+1)]);
    for (int i = m+1; i < n; ++i) first = std::min(first, f[i*(n+1)]);
    if (!(first - last > .01)) return false;
    Array u(v*m), gap(v*m), fq(n*m), residual(v*m);
    for (int i = 0; i < v; ++i) {
        for (int j = 0; j < m; ++j) {
            double inverse = 1. / (f[(m+i)*(n+1)] - f[j*(n+1)]);
            gap[i*m+j] = inverse;
            u[i*m+j] = -inverse * f[(m+i)*n+j];
        }
    }
    // F [I; U] must have bottom block U times its top block.
    double prior = 1.e3;
    constexpr int max_steps = 16;
    for (int step = 0; step < max_steps; ++step) {
        for (int i = 0; i < n; ++i) std::copy_n(f+i*n, m, fq.data()+i*m);
        multiply(n, m, v, f+m, n, u.data(), m, fq.data(), m, 1., 1.);
        multiply(v, m, m, u.data(), m, fq.data(), m, residual.data(), m);
        double norm2 = 0.;
        for (int i = 0; i < v*m; ++i) {
            double value = fq[m*m+i] - residual[i];
            residual[i] = value;
            norm2 += value * value;
        }
        if (norm2 < 1.e-20) break;
        if (step+1 == max_steps || !(norm2 < 25. && norm2 < .98*.98*prior)) return false;
        prior = norm2;
        for (int i = 0; i < v*m; ++i) u[i] -= residual[i] * gap[i];
    }

    // Cholesky QR, Q = [I; U] L^-T. LAPACK sees the row-major lower
    // triangle of L as a column-major upper triangle.
    Array l(m*m), q(n*m), small(m*m);
    for (int j = 0; j < m; ++j) l[j*(m+1)] = q[j*(m+1)] = 1.;
    std::copy(u.begin(), u.end(), q.data()+m*m);
    multiply(m, m, v, u.data(), m, u.data(), m, l.data(), m, 1., 1., true);
    if (LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'U', m, l.data(), m)) return false;
    auto normalize = [&](Array &a, int rows) {
        cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans,
                    CblasNonUnit, rows, m, 1., l.data(), m, a.data(), m);
    };
    normalize(q, n);
    normalize(fq, n);
    multiply(m, m, n, q.data(), m, fq.data(), m, small.data(), m, 1., 0., true);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < i; ++j) {
            double x = .5 * (small[i*m+j] + small[j*m+i]);
            small[i*m+j] = small[j*m+i] = x;
        }
    }
    // LAPACK returns column-major eigenvectors. Transpose them for Q V.
    Array work(2*m*m + 64*m + 512);
    std::vector<MKL_INT> iwork(6*m+64);
    if (LAPACKE_dsyevd_work(LAPACK_COL_MAJOR, 'V', 'U', m, small.data(), m, energy,
                            work.data(), work.size(), iwork.data(), iwork.size())) return false;

    // By interlacing, lambda_min(F_vv) bounds lambda_(m+1) from below.
    // A positive definite shift rules out a lower, missed virtual state.
    if (!(first - energy[m-1] > .005)) return false;
    Array vv(v*v);
    for (int i = 0; i < v; ++i) {
        std::copy_n(f+(m+i)*n+m, v, vv.data()+i*v);
        vv[i*(v+1)] -= energy[m-1] + 1.e-7;
    }
    if (LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'L', v, vv.data(), v)) return false;
    multiply(n, m, m, q.data(), m, small.data(), m, rotation, n, 1., 0., false, true);

    // Recompute the residual and orthogonality defect from the actual
    // output columns, independently of the graph iteration.
    Array product(n*m);
    multiply(n, m, n, f, n, rotation, n, product.data(), m);
    multiply(m, m, n, rotation, n, rotation, n, small.data(), m, 1., 0., true);
    double error = 0., defect = 0.;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            double d = product[i*m+j] - rotation[i*n+j] * energy[j];
            error += d*d;
        }
    }
    for (int j = 0; j < m; ++j) small[j*(m+1)] -= 1.;
    for (double d : small) defect += d*d;
    if (!(error < 1.e-16 && defect < 1.e-18)) return false;

    // Complete Q with virtual columns B = [0; I] - Z W.T,
    // Z = [I; 0] + Q and W = U (I+L)^-T. Only the diagonal
    // of B.T F B is needed, so avoid a cubic virtual-space product.
    for (int j = 0; j < m; ++j) {
        l[j*(m+1)] += 1.;
        q[j*(m+1)] += 1.;
    }
    normalize(u, v);
    multiply(n, v, m, q.data(), m, u.data(), m, rotation+m, n, -1., 0., false, true);
    for (int j = m; j < n; ++j) rotation[j*(n+1)] += 1.;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j) fq[i*m+j] += f[i*n+j];
    multiply(m, m, n, q.data(), m, fq.data(), m, small.data(), m, 1., 0., true);
    multiply(v, m, m, u.data(), m, small.data(), m, residual.data(), m);
    for (int i = 0; i < v; ++i) {
        double e = f[(m+i)*(n+1)];
        for (int j = 0; j < m; ++j)
            e += u[i*m+j] * (residual[i*m+j] - 2.*fq[(i+m)*m+j]);
        if (!(e > energy[m-1] && std::isfinite(e))) return false;
        energy[m+i] = e;
    }
    return true;
}
} // namespace occupied

extern "C" int onemkl_occupied_host(const double *fock, double *rotation, double *energy,
                                    int n, int nocc) {
    if (!fock || !rotation || !energy || n > 512 || nocc <= 0 || nocc >= n) return 0;
    try {
        // Workers sharing one tile also share its CPU cores.
        oneapi::tbb::task_arena arena(1);
        return arena.execute([&]() { return occupied::solve(fock, rotation, energy, n, nocc); });
    } catch (...) {
        return 0;
    }
}

// Rayleigh-Ritz and orthogonal completion of [I;U] in the device solver.
// Only the occupied square blocks need to cross the bus. Like solve(),
// all host calculations use FP64 in row-major order.
namespace occupied {
static bool ritz(const double *gram, const double *projected, double *result, int n) {
    int p = n*n;
    double *q = result, *a = q+p, *b = a+p, *w = b+p;
    Array lower(gram, gram+p), f(projected, projected+p);
    for (int i = 0; i < n; ++i) {
        lower[(n+1)*i] += 1.;
        for (int j = 0; j < i; ++j)
            f[i*n+j] = f[j*n+i] = .5*(projected[i*n+j]+projected[j*n+i]);
    }
    // G = I + U.T U = L L.T. Use the same factor for the small
    // eigenproblem L^-1 F L^-T and the occupied rotation L^-T V.
    if (LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'U', n, lower.data(), n)) return false;
    auto solve_left = [&](double *x, CBLAS_TRANSPOSE transpose) {
        cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, transpose, CblasNonUnit,
                    n, n, 1., lower.data(), n, x, n);
    };
    solve_left(f.data(), CblasNoTrans);
    cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit,
                n, n, 1., lower.data(), n, f.data(), n);
    Array mat(f), work(2*p+64*n+512);
    std::vector<MKL_INT> iwork(6*n+64);
    if (LAPACKE_dsyevd_work(LAPACK_COL_MAJOR, 'V', 'U', n, mat.data(), n, w,
                            work.data(), work.size(), iwork.data(), iwork.size())) return false;

    // Check every eigenvector before restoring the original coordinates.
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) q[i*n+j] = mat[j*n+i];
    multiply(n, n, n, f.data(), n, q, n, b, n);
    multiply(n, n, n, q, n, q, n, a, n, 1., 0., true);
    double defect = 0., residual = 0., energy = 0.;
    for (int i = 0; i < n; ++i) {
        if (i && w[i] < w[i-1]) return false;
        energy += w[i]*w[i];
        a[i*(n+1)] -= 1.;
        for (int j = 0; j < n; ++j) {
            double z = b[i*n+j]-q[i*n+j]*w[j];
            residual += z*z;
            defect += a[i*n+j]*a[i*n+j];
        }
    }
    if (!std::isfinite(energy) ||
        !(std::sqrt(defect) + std::sqrt(residual)/(1.+std::sqrt(energy)) < 1.e-9))
        return false;
    solve_left(q, CblasTrans);

    // M = (I+L)^-1, B = L^-T M, A = M+B. Save the diagonal of L
    // before the shift to avoid subtractive cancellation on restoration.
    std::fill_n(a, p, 0.);
    for (int i = 0; i < n; ++i) {
        a[i*(n+1)] = 1.;
        work[i] = lower[i*(n+1)];
        lower[i*(n+1)] += 1.;
    }
    solve_left(a, CblasNoTrans);
    for (int i = 0; i < n; ++i) lower[i*(n+1)] = work[i];
    std::copy_n(a, p, b);
    solve_left(b, CblasTrans);
    for (int i = 0; i < p; ++i) a[i] += b[i];
    return true;
}
} // namespace occupied

// top and bottom are the two row blocks of F [I;U]. Return Q, A, B
// and the sorted occupied energies in 3*n*n+n doubles of device storage.
extern "C" int onemkl_occupied_ritz(const double *u, const double *top, const double *bottom,
                                    double *out, int v, int n) {
    if (!u || !top || !bottom || !out || v < 1 || v > 16384 || n < 1 || n > 384) return 0;
    try {
        auto &queue = *sycl_get_queue();
        if (!queue.is_in_order()) return 0;
        int p = n*n;
        occupied::Array in(2*p), result(3*p+n);
        // oneMKL sees transposed matrices. Reuse the output buffer for
        // the Gram matrix and the projected Fock matrix until read back.
        onemkl_dgemm(0, 1, n, n, v, 1., u, n, u, n, 0., out, n);
        queue.memcpy(out+p, top, p*sizeof(double));
        onemkl_dgemm(0, 1, n, n, v, 1., bottom, n, u, n, 1., out+p, n);
        queue.memcpy(in.data(), out, in.size()*sizeof(double)).wait_and_throw();
        oneapi::tbb::task_arena arena(n < 192 ? 1 : 3);
        if (!arena.execute([&]() {
            return occupied::ritz(in.data(), in.data()+p, result.data(), n);
        })) return 0;
        queue.memcpy(out, result.data(), result.size()*sizeof(double)).wait_and_throw();
        return 1;
    } catch (const sycl::exception &) {
        return -1;
    } catch (const std::exception &) {
        return 0;
    }
}
