#include "sycl/sycl_device.hpp"
#include <oneapi/mkl/lapack.hpp>
#include <oneapi/mkl/blas.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>


// Left-side in-place triangular solve, column-major: B <- op(A)^-1 B.
// trans: 0 = N, 1 = T, 2 = C (conjugate transpose), as in cuBLAS / CuPy.
template <typename T>
static void onemkl_trsm_impl(T* a, T* b, int m, int n, int lda, int ldb,
                             int lower, int trans, int unit_diagonal) {
  auto queue = *sycl_get_queue();

  oneapi::mkl::uplo uplo = lower ? oneapi::mkl::uplo::L : oneapi::mkl::uplo::U;
  oneapi::mkl::transpose transA = trans == 2 ? oneapi::mkl::transpose::C
                                : trans == 1 ? oneapi::mkl::transpose::T
                                             : oneapi::mkl::transpose::N;
  oneapi::mkl::diag diag = unit_diagonal ? oneapi::mkl::diag::U : oneapi::mkl::diag::N;
  T alpha = T(1);

  // in-place. Not waited on, like cuBLAS trsm on a stream: later work on
  // the in-order queue is ordered after it, and trsm has no scratchpad or
  // info output to read back.
  oneapi::mkl::blas::column_major::trsm(queue,
                                        oneapi::mkl::side::left,
                                        uplo,
                                        transA,
                                        diag,
                                        m, n, alpha,
                                        a, lda, b, ldb);
}

extern "C" void onemkl_trsm(double* a, double* b,
                            int m, int n, int lda, int ldb,
                            int lower, int trans, int unit_diagonal) {
  onemkl_trsm_impl(a, b, m, n, lda, ldb, lower, trans, unit_diagonal);
}

extern "C" void onemkl_strsm(float* a, float* b,
                             int m, int n, int lda, int ldb,
                             int lower, int trans, int unit_diagonal) {
  onemkl_trsm_impl(a, b, m, n, lda, ldb, lower, trans, unit_diagonal);
}

extern "C" void onemkl_ctrsm(std::complex<float>* a, std::complex<float>* b,
                             int m, int n, int lda, int ldb,
                             int lower, int trans, int unit_diagonal) {
  onemkl_trsm_impl(a, b, m, n, lda, ldb, lower, trans, unit_diagonal);
}

extern "C" void onemkl_ztrsm(std::complex<double>* a, std::complex<double>* b,
                             int m, int n, int lda, int ldb,
                             int lower, int trans, int unit_diagonal) {
  onemkl_trsm_impl(a, b, m, n, lda, ldb, lower, trans, unit_diagonal);
}

// cuBLAS-style column-major dgemm: C <- alpha op(A) op(B) + beta C.
// trans: 0 = N, 1 = T, 2 = C. Not waited on, like cublasDgemm on a stream.
static inline oneapi::mkl::transpose _mkl_op(int t) {
  return t == 2 ? oneapi::mkl::transpose::C
       : t == 1 ? oneapi::mkl::transpose::T
                : oneapi::mkl::transpose::N;
}

// Intel oneMKL PVC column_major::gemm silently corrupts outputs when k, lda,
// or ldb exceeds 2^21 (e.g. ECP gradient contractions with nao > 1448 where
// K = ldb = nao^2 > 2^21). Recursively peel/chunk along k and large strides
// at 2^20 so every hardware call stays strictly within safe PVC limits with
// zero overhead for ordinary GEMMs.
static constexpr long ONEMKL_PVC_MAX_K = 1L << 20;

template <typename T, typename OutT, typename Fn>
static void _onemkl_gemm_chunked(int transa, int transb, long m, long n, long k,
                                 OutT alpha, const T* a, long lda,
                                 const T* b, long ldb,
                                 OutT beta, OutT* c, long ldc, Fn&& fn) {
  if (transb == 0 && ldb > ONEMKL_PVC_MAX_K) {
    for (long j = 0; j < n; ++j) {
      for (long k0 = 0; k0 < k; k0 += ONEMKL_PVC_MAX_K) {
        const long kb = std::min(ONEMKL_PVC_MAX_K, k - k0);
        const T* ak = a + (transa ? size_t(k0) : size_t(k0) * size_t(lda));
        const T* bk = b + size_t(j) * size_t(ldb) + size_t(k0);
        const OutT cur_beta = (k0 == 0) ? beta : OutT(1);
        _onemkl_gemm_chunked(transa, 0, m, 1, kb, alpha, ak, lda, bk, kb,
                             cur_beta, c + size_t(j) * size_t(ldc), ldc, fn);
      }
    }
    return;
  }
  if (transa != 0 && lda > ONEMKL_PVC_MAX_K) {
    for (long i = 0; i < m; ++i) {
      for (long k0 = 0; k0 < k; k0 += ONEMKL_PVC_MAX_K) {
        const long kb = std::min(ONEMKL_PVC_MAX_K, k - k0);
        const T* ak = a + size_t(i) * size_t(lda) + size_t(k0);
        const T* bk = b + (transb ? size_t(k0) * size_t(ldb) : size_t(k0));
        const OutT cur_beta = (k0 == 0) ? beta : OutT(1);
        _onemkl_gemm_chunked(transa, transb, 1, n, kb, alpha, ak, kb, bk, ldb,
                             cur_beta, c + size_t(i), ldc, fn);
      }
    }
    return;
  }
  for (long k0 = 0; k0 < k; k0 += ONEMKL_PVC_MAX_K) {
    const long kb = std::min(ONEMKL_PVC_MAX_K, k - k0);
    const T* ak = a + (transa ? size_t(k0) : size_t(k0) * size_t(lda));
    const T* bk = b + (transb ? size_t(k0) * size_t(ldb) : size_t(k0));
    const OutT cur_beta = (k0 == 0) ? beta : OutT(1);
    fn(transa, transb, m, n, kb, alpha, ak, lda, bk, ldb, cur_beta, c, ldc);
  }
}

extern "C" void onemkl_dgemm(int transa, int transb, long m, long n, long k,
                             double alpha, const double* a, long lda,
                             const double* b, long ldb,
                             double beta, double* c, long ldc) {
  if (m <= 0 || n <= 0) return;
  auto queue = *sycl_get_queue();
  if (k <= 0) {
    if (beta == 1.0) return;
    queue.parallel_for(sycl::range<2>(size_t(n), size_t(m)), [=](sycl::id<2> idx) {
      size_t off = idx[0] * size_t(ldc) + idx[1];
      c[off] = (beta == 0.0) ? 0.0 : beta * c[off];
    });
    return;
  }
  _onemkl_gemm_chunked<double, double>(
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
      [&](int ta, int tb, long mm, long nn, long kk, double al,
          const double* aa, long la, const double* bb, long lb,
          double be, double* cc, long lc) {
        oneapi::mkl::blas::column_major::gemm(
            queue, _mkl_op(ta), _mkl_op(tb),
            mm, nn, kk, al, aa, la, bb, lb, be, cc, lc);
      });
}

// Column-major B <- A B with lower triangular A, both FP64. Some PVC
// builds produce incorrect results with a single B larger than 4 GiB.
// Columns are independent. Limit each operation to at most 2 GiB.
extern "C" int onemkl_dtrmm_lower(long m, long n, const double* a, long lda,
                                  double* b, long ldb) {
  namespace mk = oneapi::mkl;
  if (m < 1 || n < 0 || lda < m || ldb < m || ldb > (1L << 28)) return 1;
  try {
    auto queue = *sycl_get_queue();
    long step = std::min(32768L, (1L << 28) / ldb);
    for (long i = 0; i < n; i += step) {
      mk::blas::column_major::trmm(
          queue, mk::side::left, mk::uplo::L, mk::transpose::N, mk::diag::N,
          m, std::min(n - i, step), 1., a, lda, b + i * ldb, ldb);
    }
  } catch (const std::exception& ex) {
    std::cerr << "oneMKL dtrmm failed: " << ex.what() << std::endl;
    return 2;
  }
  return 0;
}

// For A = Fvv - shift I, D = diag(A), let C = D^-1/2 (A-D) D^-1/2.
// If D is positive and ||C^T C||_F < 1 then ||C||_2 < 1, so
// A = D^1/2 (I+C) D^1/2 is positive definite. This is sufficient
// but not necessary. Inconclusive tests leave the choice of a full
// factorization or a full eigensolve to the caller.
extern "C" int onemkl_positive_shift(const double* f, double* buffer, int n, double shift) {
  if (!f || !buffer || n < 1 || n > 4096 || !std::isfinite(shift))
    return 0;
  try {
    auto& q = *sycl_get_queue();
    if (!q.is_in_order())
      return 0;
    const int count = n * n;
    constexpr int block = 256;
    const int groups = (count + block - 1) / block;
    double* diagonal = buffer + 2 * count;
    double* partial = diagonal + n;
    double *matrix = buffer, *gram = buffer + count;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
      int i = idx[0];
      double d = f[i * (n + 1)] - shift;
      diagonal[i] = sycl::isfinite(d) && d > 1.e-8 ? 1. / sycl::sqrt(d) : 0.;
    });
    q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
      int t = idx[0], i = t / n, j = t % n;
      // A zero scale means the diagonal check failed. Set a unit
      // entry so that the Frobenius test will conservatively fail.
      matrix[t] = i == j ? double(diagonal[i] == 0.) : (f[t] * diagonal[i]) * diagonal[j];
    });
    // The Frobenius bound can be loose when several directions contribute.
    // Reapply the same test to successive Gram matrices. For T = C or a
    // previous Gram matrix, ||T^T T||_F >= ||T||_2^2. Thus a passing
    // result at any power implies ||C||_2 < 1. Use the other matrix for
    // the scalar reduction once the dense product has consumed its input.
    double *src = matrix, *dst = gram;
    for (int pass = 0; pass < 3; ++pass) {
      onemkl_dgemm(0, 1, n, n, n, 1., src, n, src, n, 0., dst, n);
      q.parallel_for(sycl::nd_range<1>(groups * block, block), [=](sycl::nd_item<1> it) {
        int i = it.get_global_linear_id();
        double x = i < count ? dst[i] : 0.;
        double t = sycl::reduce_over_group(it.get_group(), x * x, sycl::plus<double>());
        if (!it.get_local_linear_id())
          partial[it.get_group_linear_id()] = t;
      });
      q.parallel_for(sycl::nd_range<1>(block, block), [=](sycl::nd_item<1> it) {
        double sum = 0.;
        for (int i = it.get_local_linear_id(); i < groups; i += block)
          sum += partial[i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<double>());
        if (!it.get_local_linear_id())
          src[0] = sum;
      });
      double bound;
      q.memcpy(&bound, src, sizeof(double)).wait_and_throw();
      // Keep the original roundoff margin. Avoid further work on
      // nonfinite or very large norms and use the ordinary fallback.
      if (!(bound >= 0. && bound < 64.)) return 0;
      if (bound < .98) return 1;
      std::swap(src, dst);
    }
    return 0;
  } catch (const std::exception&) {
    return -1;
  }
}

// Iterate the occupied graph [I; U] in an orthonormal reference frame.
// F is row-major n x n. U and the reciprocal gaps have (n-o) x o entries.
// Return the iteration count, zero for a full solve or -1 on a backend error.
// On success both U and W = F [I; U] refer to the same, tested iterate.
int iterate_occupied_graph(const double* f, const double* inv_gap,
                           double* u0, double* w, double* work,
                           int n, int o, int maxiter, double tol,
                           bool accelerate) {
  namespace mk = oneapi::mkl;
  if (o < 1 || n <= o || n > 16384 || maxiter < 1) return 0;
  try {
    auto q = *sycl_get_queue();
    if (!q.is_in_order()) return 0;
    const int v = n - o, count = v * o;
    constexpr int block = 256;
    const int groups = (count + block - 1) / block;
    double* u = u0;
    double* next = work;
    double* product = work + count;
    double* sums = product + count;
    double* total = sums + groups;
    const auto no = mk::transpose::N;
    double previous = 1.e100;
    double beta = 0.;
    for (int it = 0; it < maxiter; ++it) {
      // oneMKL sees the transposes. Keep the original row stride of F.
      mk::blas::column_major::gemm(q, no, no, o, n, v, 1., u, o, f + o, n, 0., w, o);
      q.parallel_for(sycl::range<1>(n * o), [=](sycl::id<1> ix) {
        int i = ix[0];
        w[i] += f[(i / o) * n + i % o];
      });
      mk::blas::column_major::gemm(q, no, no, o, v, o, 1., w, o, u, o, 0., product, o);
      // Residual Wv - U Wo. Retain the previous U until convergence is known.
      q.parallel_for(sycl::nd_range<1>(groups * block, block), [=](sycl::nd_item<1> item) {
        int i = item.get_global_linear_id();
        double r = 0.;
        if (i < count) {
          r = w[o * o + i] - product[i];
          // After swapping, next holds the iterate immediately
          // preceding u. On the first step it is uninitialized.
          double x = u[i];
          double correction = it && beta != 0. ? beta * (x - next[i]) : 0.;
          next[i] = (x - inv_gap[i] * r) + correction;
        }
        double t = sycl::reduce_over_group(item.get_group(), r * r, sycl::plus<double>());
        if (item.get_local_linear_id() == 0) sums[item.get_group_linear_id()] = t;
      });
      q.parallel_for(sycl::nd_range<1>(block, block), [=](sycl::nd_item<1> item) {
        double sum = 0.;
        for (int i = item.get_local_linear_id(); i < groups; i += block) sum += sums[i];
        sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<double>());
        if (item.get_local_linear_id() == 0) total[0] = sum;
      });
      double norm2;
      q.memcpy(&norm2, total, sizeof(double)).wait_and_throw();
      double norm = std::sqrt(norm2);
      if (norm < tol) {
        if (u != u0) q.memcpy(u0, u, count * sizeof(double)).wait_and_throw();
        return it + 1;
      }
      if (!std::isfinite(norm) || norm > 5. || norm > previous * .98) return 0;
      if (it == 1 && accelerate) {
        // Use two plain steps to estimate the contraction rate.
        // A fixed momentum can spoil the rapid convergence of a
        // nearly diagonal frame. Cap it for slow frames as well.
        double ratio = norm / previous;
        beta = std::min(.12, .45 * ratio * ratio);
      }
      previous = norm;
      std::swap(next, u);
    }
  } catch (const std::exception& ex) {
    std::cerr << "oneMKL occupied graph failed: " << ex.what() << std::endl;
    return -1;
  }
  return 0;
}

extern "C" int onemkl_occupied_graph(const double* f, const double* inv_gap,
                                     double* u0, double* w, double* work,
                                     int n, int o, int maxiter, double tol) {
  return iterate_occupied_graph(f, inv_gap, u0, w, work, n, o, maxiter, tol, false);
}

// Column-major FP32 sgemm. mode: 0 = standard FP32, 1 = float_to_tf32 (PVC XMX),
// 2 = float_to_bf16 (PVC XMX).
extern "C" void onemkl_sgemm(int transa, int transb, long m, long n, long k,
                             float alpha, const float* a, long lda,
                             const float* b, long ldb,
                             float beta, float* c, long ldc, int mode) {
  if (m <= 0 || n <= 0) return;
  auto queue = *sycl_get_queue();
  if (k <= 0) {
    if (beta == 1.0f) return;
    queue.parallel_for(sycl::range<2>(size_t(n), size_t(m)), [=](sycl::id<2> idx) {
      size_t off = idx[0] * size_t(ldc) + idx[1];
      c[off] = (beta == 0.0f) ? 0.0f : beta * c[off];
    });
    return;
  }
  _onemkl_gemm_chunked<float, float>(
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
      [&](int ta, int tb, long mm, long nn, long kk, float al,
          const float* aa, long la, const float* bb, long lb,
          float be, float* cc, long lc) {
        if (mode == 1) {
          oneapi::mkl::blas::column_major::gemm(
              queue, _mkl_op(ta), _mkl_op(tb),
              mm, nn, kk, al, aa, la, bb, lb, be, cc, lc,
              oneapi::mkl::blas::compute_mode::float_to_tf32);
        } else if (mode == 2) {
          oneapi::mkl::blas::column_major::gemm(
              queue, _mkl_op(ta), _mkl_op(tb),
              mm, nn, kk, al, aa, la, bb, lb, be, cc, lc,
              oneapi::mkl::blas::compute_mode::float_to_bf16);
        } else {
          oneapi::mkl::blas::column_major::gemm(
              queue, _mkl_op(ta), _mkl_op(tb),
              mm, nn, kk, al, aa, la, bb, lb, be, cc, lc);
        }
      });
}

// Column-major native FP16 (sycl::half) -> FP32 accumulate XMX GEMM (233+ TFLOP/s on PVC).
extern "C" void onemkl_hgemm_f32(int transa, int transb, long m, long n, long k,
                                 float alpha, const void* a, long lda,
                                 const void* b, long ldb,
                                 float beta, float* c, long ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  auto queue = *sycl_get_queue();
  _onemkl_gemm_chunked<sycl::half, float>(
      transa, transb, m, n, k, alpha,
      static_cast<const sycl::half*>(a), lda,
      static_cast<const sycl::half*>(b), ldb, beta, c, ldc,
      [&](int ta, int tb, long mm, long nn, long kk, float al,
          const sycl::half* aa, long la, const sycl::half* bb, long lb,
          float be, float* cc, long lc) {
        oneapi::mkl::blas::column_major::gemm(
            queue, _mkl_op(ta), _mkl_op(tb),
            mm, nn, kk, al, aa, la, bb, lb, be, cc, lc);
      });
}

// Column-major native BF16 -> FP32 accumulate XMX GEMM (233+ TFLOP/s on PVC).
extern "C" void onemkl_bfgemm_f32(int transa, int transb, long m, long n, long k,
                                  float alpha, const void* a, long lda,
                                  const void* b, long ldb,
                                  float beta, float* c, long ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  auto queue = *sycl_get_queue();
  _onemkl_gemm_chunked<oneapi::mkl::bfloat16, float>(
      transa, transb, m, n, k, alpha,
      static_cast<const oneapi::mkl::bfloat16*>(a), lda,
      static_cast<const oneapi::mkl::bfloat16*>(b), ldb, beta, c, ldc,
      [&](int ta, int tb, long mm, long nn, long kk, float al,
          const oneapi::mkl::bfloat16* aa, long la,
          const oneapi::mkl::bfloat16* bb, long lb,
          float be, float* cc, long lc) {
        oneapi::mkl::blas::column_major::gemm(
            queue, _mkl_op(ta), _mkl_op(tb),
            mm, nn, kk, al, aa, la, bb, lb, be, cc, lc);
      });
}

// Intel oneMKL PVC column_major::syrk silently corrupts outputs on large
// operands (observed 0.354 error on 173a DHFR at n=11030, k=162409, 14.3 GiB).
// Route large syrk calls through our chunked onemkl_dgemm / onemkl_sgemm path
// so every hardware call stays strictly within safe PVC limits.
static constexpr size_t ONEMKL_PVC_SYRK_MAX_BYTES = 1ULL << 30;  // 1 GiB
static constexpr long ONEMKL_PVC_SYRK_MAX_K = 1L << 16;          // 65536

// Column-major symmetric rank-k update: C <- alpha op(A) op(A)^T + beta C.
// uplo: 0 = U, 1 = L. trans: 0 = N (A A^T), 1 = T (A^T A).
extern "C" void onemkl_dsyrk(int uplo_lower, int trans, long n, long k,
                             double alpha, const double* a, long lda,
                             double beta, double* c, long ldc) {
  if (n <= 0) return;
  const size_t a_bytes = size_t(trans ? n : k) * size_t(lda) * sizeof(double);
  if (k <= 0 || k > ONEMKL_PVC_SYRK_MAX_K || lda > ONEMKL_PVC_SYRK_MAX_K ||
      a_bytes >= ONEMKL_PVC_SYRK_MAX_BYTES) {
    onemkl_dgemm(trans, trans ? 0 : 1, n, n, k, alpha, a, lda, a, lda, beta, c, ldc);
    return;
  }
  auto queue = *sycl_get_queue();
  auto uplo = uplo_lower ? oneapi::mkl::uplo::L : oneapi::mkl::uplo::U;
  oneapi::mkl::blas::column_major::syrk(queue, uplo, _mkl_op(trans),
                                        n, k, alpha, a, lda, beta, c, ldc);
}

extern "C" void onemkl_ssyrk(int uplo_lower, int trans, long n, long k,
                             float alpha, const float* a, long lda,
                             float beta, float* c, long ldc) {
  if (n <= 0) return;
  const size_t a_bytes = size_t(trans ? n : k) * size_t(lda) * sizeof(float);
  if (k <= 0 || k > ONEMKL_PVC_SYRK_MAX_K || lda > ONEMKL_PVC_SYRK_MAX_K ||
      a_bytes >= ONEMKL_PVC_SYRK_MAX_BYTES) {
    onemkl_sgemm(trans, trans ? 0 : 1, n, n, k, alpha, a, lda, a, lda, beta, c, ldc, 0);
    return;
  }
  auto queue = *sycl_get_queue();
  auto uplo = uplo_lower ? oneapi::mkl::uplo::L : oneapi::mkl::uplo::U;
  oneapi::mkl::blas::column_major::syrk(queue, uplo, _mkl_op(trans),
                                        n, k, alpha, a, lda, beta, c, ldc);
}

extern "C" void onemkl_dsygvd_scratchpad_size(int itype,
                                              int n,
                                              int lda,
                                              int ldb,
                                              int* scratch_size) {
  try {
    auto queue = *sycl_get_queue();
    *scratch_size = oneapi::mkl::lapack::sygvd_scratchpad_size<double>(queue,
                                                                       itype,
                                                                       oneapi::mkl::job::vec,
                                                                       oneapi::mkl::uplo::lower,
                                                                       n, lda, ldb);
  } catch (sycl::exception const& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
  }
}
extern "C" void onemkl_zhegvd_scratchpad_size(int itype,
                                              int n,
                                              int lda,
                                              int ldb,
                                              int* scratch_size) {
  try {
    auto queue = *sycl_get_queue();
    *scratch_size = oneapi::mkl::lapack::hegvd_scratchpad_size<std::complex<double>>(queue,
                                                                                     itype,
                                                                                     oneapi::mkl::job::vec,
                                                                                     oneapi::mkl::uplo::lower,
                                                                                     n, lda, ldb);
  } catch (sycl::exception const& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
  }
}

extern "C" void onemkl_dsygvd(int itype,
                              int n,
                              double* A,
                              int lda,
                              double* B,
                              int ldb,
                              double* w,
                              double* scratchpad,
                              int scratchpad_size) {
  try {
    auto queue = *sycl_get_queue();
    auto e = oneapi::mkl::lapack::sygvd(queue,
                                        itype,
                                        oneapi::mkl::job::vec,
                                        oneapi::mkl::uplo::lower,
                                        n,
                                        A, lda,
                                        B, ldb,
                                        w, scratchpad, scratchpad_size);
    e.wait();
  } catch (sycl::exception const& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
  }
}
extern "C" void onemkl_zhegvd(int itype,
                              int n,
                              std::complex<double>* A,
                              int lda,
                              std::complex<double>* B,
                              int ldb,
                              double* w,
                              std::complex<double>* scratchpad,
                              int scratchpad_size) {
  try {
    auto queue = *sycl_get_queue();
    auto e = oneapi::mkl::lapack::hegvd(queue,
                                        itype,
                                        oneapi::mkl::job::vec,
                                        oneapi::mkl::uplo::lower,
                                        n,
                                        A, lda,
                                        B, ldb,
                                        w, scratchpad, scratchpad_size);
    e.wait();
  } catch (sycl::exception const& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
  }
}



extern "C" int64_t onemkl_dpotrf_scratchpad_size(int n,
                                                 int lda) {
  try {
    auto queue = *sycl_get_queue();
    auto scratch_size = oneapi::mkl::lapack::potrf_scratchpad_size<double>(queue,
                                                                           oneapi::mkl::uplo::upper,
                                                                           n, lda);
    return scratch_size;
  } catch (sycl::exception const& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
  }
}
extern "C" int64_t onemkl_zpotrf_scratchpad_size(int n,
                                                 int lda) {
  try {
    auto queue = *sycl_get_queue();
    auto scratch_size = oneapi::mkl::lapack::potrf_scratchpad_size<std::complex<double>>(queue,
                                                                                         oneapi::mkl::uplo::upper,
                                                                                         n, lda);
    return scratch_size;
  } catch (sycl::exception const& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
  }
}


// Returns 0 on success, non-zero if the factorization failed. cuSOLVER
// reports this through dev_info and cusolver.py raises LinAlgError on it;
// callers in df.py rely on that to fall back to an eigendecomposition when
// j2c is singular, so the status has to survive the wrapper.
extern "C" int onemkl_dpotrf(int n,
                              double* A,
                              int lda,
                              double* scratchpad,
                              int scratchpad_size) {
  try {
    auto queue = *sycl_get_queue();
    auto e = oneapi::mkl::lapack::potrf(queue,
                                        oneapi::mkl::uplo::upper,
                                        n,
                                        A, lda,
                                        scratchpad, scratchpad_size);
    e.wait();
  } catch (oneapi::mkl::lapack::exception const& e) {
    // info() > 0 means the leading minor of that order is not positive
    // definite -- the expected signal for a singular input, not a bug.
    return e.info() ? static_cast<int>(e.info()) : 1;
  } catch (sycl::exception const& e) {
    std::cerr << "SYCL exception in dpotrf: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
// Returns 0 on success, non-zero if the factorization failed. cuSOLVER
// reports this through dev_info and cusolver.py raises LinAlgError on it;
// callers in df.py rely on that to fall back to an eigendecomposition when
// j2c is singular, so the status has to survive the wrapper.
extern "C" int onemkl_zpotrf(int n,
                              std::complex<double>* A,
                              int lda,
                              std::complex<double>* scratchpad,
                              int scratchpad_size) {
  try {
    auto queue = *sycl_get_queue();
    auto e = oneapi::mkl::lapack::potrf(queue,
                                        oneapi::mkl::uplo::upper,
                                        n,
                                        A, lda,
                                        scratchpad, scratchpad_size);
    e.wait();
  } catch (oneapi::mkl::lapack::exception const& e) {
    // info() > 0 means the leading minor of that order is not positive
    // definite -- the expected signal for a singular input, not a bug.
    return e.info() ? static_cast<int>(e.info()) : 1;
  } catch (sycl::exception const& e) {
    std::cerr << "SYCL exception in zpotrf: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}

// Submit syevd directly onto the single master in-order queue and return its
// SYCL event so the main thread overlaps host setup with GPU execution without
// spawning a second sycl::queue or waiting off-thread (avoids the libsycl
// scheduler pthread_rwlock deadlock documented in cupy/cuda.py).
#include <memory>

extern "C" int64_t onemkl_dsyevd_workspace(int n) {
    try {
        return oneapi::mkl::lapack::syevd_scratchpad_size<double>(
            *sycl_get_queue(), oneapi::mkl::job::vec, oneapi::mkl::uplo::lower, n, n);
    } catch (const std::exception &) {
        return -1;
    }
}

extern "C" void *onemkl_dsyevd_start(int n, double *a, double *w, double *tmp,
                                       int64_t size) {
    try {
        auto *q = sycl_get_queue();
        if (!q) return nullptr;
        sycl::event ev = oneapi::mkl::lapack::syevd(
            *q, oneapi::mkl::job::vec, oneapi::mkl::uplo::lower,
            n, a, n, w, tmp, size);
        return new sycl::event(std::move(ev));
    } catch (const std::exception &) {
        return nullptr;
    }
}

extern "C" int onemkl_dsyevd_finish(void *handle) {
    std::unique_ptr<sycl::event> ev(static_cast<sycl::event *>(handle));
    try {
        if (ev) ev->wait_and_throw();
        return 0;
    } catch (...) {
        return 1;
    }
}
