// Licensed under the Apache License, Version 2.0.
// FP64 left-looking Cholesky of a real symmetric metric on PVC.
// The lower triangle of A is authoritative, as in LAPACK POTRF('L').
// Check the complete result before use. Some device POTRF implementations
// can return success even when L L^T fails to reconstruct the input.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
extern "C" void *sycl_get_queue_ptr();
extern "C" void onemkl_dgemm(int, int, long, long, long, double, const double *, long,
                             const double *, long, double, double *, long);

namespace {
// A subgroup owns all values of the diagonal submatrix. Lane i owns row i.
// Padding the final corner with identity keeps all lanes converged.
template <int B> void diagonal(sycl::queue &q, double *x, int stride, int n) {
    q.parallel_for(sycl::nd_range<1>(B, B),
                   [=](sycl::nd_item<1> t) [[sycl::reqd_sub_group_size(B)]] {
                       auto g = t.get_sub_group();
                       int i = t.get_local_linear_id();
                       double a[B];
#pragma unroll
                       for (int j = 0; j < B; ++j)
                           a[j] = (i < n && j <= i) ? x[i * stride + j] : (i == j ? 1. : 0.);
#pragma unroll
                       for (int k = 0; k < B; ++k) {
                           double diag = sycl::sqrt(sycl::select_from_group(g, a[k], k));
                           double y = i == k ? diag : (i > k ? a[k] / diag : 0.);
                           a[k] = y;
#pragma unroll
                           for (int j = k + 1; j < B; ++j) {
                               double u = sycl::select_from_group(g, y, j);
                               a[j] = sycl::fma(-u, y, a[j]);
                           }
                       }
                       if (i < n) {
#pragma unroll
                           for (int j = 0; j < B; ++j)
                               if (j <= i)
                                   x[i * stride + j] = a[j];
                       }
                   });
}

template <int B> void sweep(sycl::queue &q, double *x, int stride, int n) {
    if (n <= B)
        return;
    q.parallel_for(sycl::range<1>(n - B), [=](sycl::id<1> row) {
        auto z = x + (B + row[0]) * stride;
        double a[B];
#pragma unroll
        for (int k = 0; k < B; ++k)
            a[k] = z[k];
#pragma unroll
        for (int k = 0; k < B; ++k) {
            double v = a[k] / x[k * stride + k];
            a[k] = v;
#pragma unroll
            for (int j = k + 1; j < B; ++j)
                a[j] = sycl::fma(-v, x[j * stride + k], a[j]);
        }
#pragma unroll
        for (int k = 0; k < B; ++k)
            z[k] = a[k];
    });
}

template <int B> void build(sycl::queue &q, const double *a, double *out, double *work, int n) {
    constexpr int panel = 128;
    const int ld = work ? (n + 63) / 64 * 64 : n;
    double *x = work ? work : out;
    q.parallel_for(sycl::range<1>(size_t(n) * ld), [=](sycl::id<1> p) {
        int i = p[0] / ld, j = p[0] % ld;
        x[p[0]] = j <= i ? a[i * n + j] : 0.;
    });
    // All updates are on one in-order queue. Treat each row-major
    // view as a column-major transpose. Subtract the completed panels
    // in one GEMM, then use only the active panel for the inner sweep.
    for (int start = 0; start < n; start += panel) {
        int len = std::min(panel, n - start), end = start + len;
        // Previous columns times the transpose of the leading rows.
        if (start)
            onemkl_dgemm(1, 0, len, n - start, start, -1., x + start * ld, ld, x + start * ld,
                         ld, 1., x + start * ld + start, ld);
        for (int k = start; k < end; k += B) {
            int count = std::min(B, n - k);
            double *here = x + k * ld + k;
            if (k > start)
                onemkl_dgemm(1, 0, count, n - k, k - start, -1., x + k * ld + start, ld,
                             x + k * ld + start, ld, 1., here, ld);
            diagonal<B>(q, here, ld, count);
            sweep<B>(q, here, ld, n - k);
        }
    }
    // A rectangular GEMM can dirty the strict upper triangle. Restore
    // exact zeros even when computing directly in the output.
    q.parallel_for(sycl::range<1>(size_t(n) * n), [=](sycl::id<1> p) {
        int i = p[0] / n, j = p[0] % n;
        out[p[0]] = j <= i ? x[i * ld + j] : 0.;
    });
}
} // namespace

// The optional aligned workspace has n * round_up(n,64) doubles.
// This entry point only submits work. A successful return does not
// certify positive definiteness. Always call verify_metric_factor.
extern "C" int pvc_metric_factor(const double *a, double *out, double *work, int n) {
    if (!a || !out || out == a || work == a || work == out || n <= 0 || n > 16384)
        return 1;
    try {
        auto q = static_cast<sycl::queue *>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order())
            return 2;
        build<16>(*q, a, out, work, n);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "pvc_metric_factor: %s\n", e.what());
        return 3;
    }
}

// Check L L^T against every lower-triangle component. Inputs are real,
// C-contiguous and symmetric. Upper-triangular L entries must be zero.
// Scratch fits in (min(rows,n)*n+1) doubles. Only a failure updates the
// status word. An invalid number is a hard failure.
extern "C" int verify_metric_factor(const double *a, const double *l, double *scratch, int n,
                                    int rows, double tolerance, double *result) {
    if (!a || !l || !scratch || !result || n < 1 || n > 16384 || rows < 1 || rows > n ||
        !(tolerance >= 0.) || !std::isfinite(tolerance) || a == l || a == scratch ||
        l == scratch)
        return 1;
    try {
        auto q = static_cast<sycl::queue *>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order())
            return 2;
        using U = std::uint64_t;
        U *status = reinterpret_cast<U *>(scratch + size_t(n) * rows);
        q->memset(status, 0, sizeof(U));
        // Row i only depends on columns through i. Bound the scratch
        // space and skip most of the work on known zeros.
        for (int i = 0; i < n; i += rows) {
            int count = std::min(rows, n - i), end = i + count;
            onemkl_dgemm(1, 0, end, count, end, 1., l, n, l + size_t(i) * n, n, 0., scratch,
                         end);
            int len = end * count;
            q->parallel_for(
                sycl::nd_range<1>(((len + 255) / 256) * 256, 256),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    int p = it.get_global_linear_id();
                    double r = 0.;
                    if (p < len) {
                        int col = p % end, row = i + p / end;
                        if (col <= row) {
                            double scale =
                                sycl::fmax(1., sycl::fmax(a[row * n + row], a[col * n + col]));
                            r = sycl::fabs(scratch[p] - a[row * n + col]) / scale;
                            if (!sycl::isfinite(r) || !sycl::isfinite(scale) ||
                                !sycl::isfinite(l[row * n + col]) ||
                                (col == row
                                     ? !(a[row * n + row] > 0.) || !(l[row * n + row] > 0.)
                                     : l[col * n + row] != 0.))
                                r = std::numeric_limits<double>::infinity();
                        }
                    }
                    r = sycl::reduce_over_group(it.get_group(), r, sycl::maximum<double>());
                    if (!it.get_local_linear_id() && r > tolerance) {
                        // Finite nonnegative doubles and positive infinity
                        // sort identically as unsigned integers.
                        using Atom =
                            sycl::atomic_ref<U, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>;
                        Atom(*status).fetch_max(sycl::bit_cast<U>(r));
                    }
                });
        }
        // Host receives zero on success and the largest failing
        // scaled residual on failure (infinity for invalid entries).
        q->memcpy(result, status, sizeof(U)).wait_and_throw();
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "verify_metric_factor: %s\n", e.what());
        return 3;
    }
}
