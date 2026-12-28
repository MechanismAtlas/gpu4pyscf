// Licensed under the Apache License, Version 2.0.
#include "sycl/sycl_device.hpp"
#include <oneapi/mkl/blas.hpp>
#include <vector>
#include <cstdio>
#include <cstdint>

// Closed-shell DF hybrid. Form the potential and its energy traces
// together, including the core trace when H is already available.
namespace {
constexpr int wg = 256;
constexpr int repeat = 8;

template<bool core>
void assemble(sycl::queue &q, double *xc, const double *j, const double *k,
              const double *dm, const double *h, double *scratch, int n,
              int blocks, unsigned column_major) {
    q.parallel_for(sycl::nd_range<1>(size_t(blocks)*wg, wg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            int lane = item.get_local_id(0), b = item.get_group(0);
            double coul = 0., hybrid = 0., one = 0.;
#pragma unroll
            for (int r = 0; r < repeat; ++r) {
                int i = (b*repeat + r)*wg + lane;
                if (i < n*n) {
                    // Only dm is transposed in Tr(dm V). A set bit denotes
                    // column-major storage, so switch its indexing too.
                    int t = (i%n)*n + i/n;
                    double d = dm[(column_major & 1) ? i : t];
                    double vj = j[(column_major & 2) ? t : i];
                    double vk = k[(column_major & 4) ? t : i];
                    double v = vj - .5 * vk;
                    xc[(column_major & 8) ? t : i] += v;
                    coul += d * vj;
                    hybrid += d * v;
                    if constexpr (core) one += d * h[(column_major & 16) ? t : i];
                }
            }
            auto group = item.get_group();
            coul = sycl::reduce_over_group(group, coul, sycl::plus<double>());
            hybrid = sycl::reduce_over_group(group, hybrid, sycl::plus<double>());
            if constexpr (core)
                one = sycl::reduce_over_group(group, one, sycl::plus<double>());
            if (!lane) {
                scratch[b] = coul;
                scratch[blocks+b] = hybrid;
                if constexpr (core) scratch[2*blocks+b] = one;
            }
        });
    constexpr int traces = core ? 3 : 2;
    q.parallel_for(sycl::nd_range<1>(wg*traces, wg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            int lane = item.get_local_id(0), b = item.get_group(0);
            double sum = 0.;
            for (int i = lane; i < blocks; i += wg)
                sum += scratch[b*blocks+i];
            sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<double>());
            if (!lane) scratch[3*blocks+b] = sum;
        });
}
} // namespace

extern "C" int rks_assemble(double *xc, const double *j, const double *k,
                            const double *dm, const double *h, double *scratch,
                            double *sums, int n, int capacity, unsigned column_major) {
    if (!xc || !j || !k || !dm || !scratch || !sums || n <= 0 || n > 2048 ||
        column_major >= 32) return 1;
    int blocks = (n*n + wg*repeat - 1)/(wg*repeat);
    if (capacity < 3*blocks+3) return 1;
    try {
        auto q = sycl_get_queue();
        if (!q || !q->is_in_order()) return 2;
        auto run = h ? assemble<true> : assemble<false>;
        run(*q, xc, j, k, dm, h, scratch, n, blocks, column_major);
        q->memcpy(sums, scratch + 3*blocks, (h ? 3 : 2)*sizeof(double)).wait_and_throw();
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Restricted potential assembly failed: %s\n", e.what());
        return 3;
    }
}

namespace eigenpair_check {
constexpr int width = 128;

inline bool aligned(const double *p) {
    return p && reinterpret_cast<std::uintptr_t>(p) % alignof(double) == 0;
}

struct Mat {
    const double *ptr;
    int ld, tr;  // tr=1 denotes a row-major physical matrix.

    double read(int i, int j) const {
        return tr ? ptr[i*ld+j] : ptr[j*ld+i];
    }
    bool valid(int n) const {
        return aligned(ptr) && (tr == 0 || tr == 1) && ld >= n && ld <= 16384;
    }
};

inline void gram(sycl::queue &q, int n, Mat g, double *out) {
    // G may be read transposed since every entry participates in the norm.
    q.parallel_for(sycl::nd_range<1>(n*width, width), [=](sycl::nd_item<1> it) {
        int lane = it.get_local_id(0), j = it.get_group(0);
        double dot = 0.;
        for (int i = lane; i < n; i += width) {
            double d = g.ptr[g.ld*j+i] - double(i == j);
            dot = sycl::fma(d, d, dot);
        }
        double total = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<double>());
        if (lane == 0) out[j] = total;
    });
}

inline void residual(sycl::queue &q, int n, Mat a, Mat v, const double *w, Mat av, double *out) {
    q.parallel_for(sycl::nd_range<1>(n*width, width), [=](sycl::nd_item<1> it) {
        int lane = it.get_local_id(0), j = it.get_group(0);
        double value = w[j];
        double scale = sycl::fmax(sycl::fabs(value), 1.e-6);
        double r = 0., s = 0.;
        int bad = 0;
        for (int i = lane; i < n; i += width) {
            double coeff = v.read(i, j);
            double prod = av.read(i, j);
            bad |= !(sycl::isfinite(a.ptr[j*a.ld+i]) && sycl::isfinite(coeff) &&
                     sycl::isfinite(prod));
            // Keep the original rounded v*w as a separate value.
            double vw = sycl::fma(coeff, value, 0.);
            double e = prod - vw;
            double rel = e/scale;
            r = sycl::fma(e, e, r);
            s = sycl::fma(rel, rel, s);
        }
        auto g = it.get_group();
        double rt = sycl::reduce_over_group(g, r, sycl::plus<double>());
        double st = sycl::reduce_over_group(g, s, sycl::plus<double>());
        int invalid = sycl::reduce_over_group(g, bad, sycl::plus<int>());
        if (lane == 0) {
            bool ok = !invalid && sycl::isfinite(value) && (!j || value >= w[j-1]);
            out[n+j] = rt;
            out[2*n+j] = st;
            out[3*n+j] = ok ? value*value : -1.;
        }
    });
}
}  // namespace eigenpair_check

// Full physical eigenpair checks. The caller has already computed both
// FP64 products. Each work group writes four nonnegative squared norms
// for its column. Poison all outputs first and flag unordered eigenvalues.
extern "C" int onemkl_eigenpair_norms(void *stream, int n,
        const double *a, int lda, int ta, const double *v, int ldv, int tv,
        const double *w, const double *g, int ldg, int tg, const double *av,
        int ldp, int tp, double *work, size_t length, double *host) {
    using namespace eigenpair_check;
    Mat A{a, lda, ta}, V{v, ldv, tv}, G{g, ldg, tg}, P{av, ldp, tp};
    if (!stream || n < 1 || n > 4096 || !A.valid(n) || !V.valid(n) ||
        !aligned(w) || !G.valid(n) || !P.valid(n) || !aligned(work) || !aligned(host) ||
        length < 4*size_t(n))
        return 1;
    auto *q = static_cast<sycl::queue *>(stream);
    try {
        if (q != sycl_get_queue() || !q->is_in_order()) return 2;
        q->memset(work, 0xff, 4*n*sizeof(double));
        gram(*q, n, G, work);
        residual(*q, n, A, V, w, P, work);
        q->memcpy(host, work, 4*n*sizeof(double)).wait_and_throw();
        return 0;
    } catch (const std::exception &ex) {
        try { q->wait(); } catch (...) {}
        std::fprintf(stderr, "SYCL eigenpair check failed: %s\n", ex.what());
        return 3;
    }
}

// Column-major, contiguous FP64 batches for the restricted grid. All three
// orientations share one explicit queue and have no implicit padding.
extern "C" int onemkl_rks_batch(void *queue, int ta, int tb, long m, long n, long k,
                                const double *a, const double *b, double *c, long count)
{
    namespace mk = oneapi::mkl;
    auto q = static_cast<sycl::queue *>(queue);
    if (!q || !a || !b || !c || m <= 0 || n <= 0 || k <= 0 ||
        m > 1600 || n > 1600 || k > 1600 || count < 2 || count > 64)
        return 1;
    try {
        auto op = [](int t) { return t ? mk::transpose::trans : mk::transpose::nontrans; };
        mk::blas::column_major::gemm_batch(*q, op(ta), op(tb), m, n, k, 1.,
            a, ta ? k : m, m * k, b, tb ? n : k, n * k, 0., c, m, m * n,
            count, std::vector<sycl::event>{});
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "SYCL grid batch failed (%s)\n", e.what());
        return 2;
    }
}
