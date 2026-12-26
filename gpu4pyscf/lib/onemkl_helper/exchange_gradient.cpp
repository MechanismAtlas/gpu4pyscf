// Licensed under the Apache License, Version 2.0.
// Double-precision exchange derivative on one PVC tile. Only pairs present
// in the Rys list need to be formed. The Hermitian density is factored
// with the same occupied coefficients on both sides.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <exception>

extern "C" void *sycl_get_queue_ptr();
extern "C" void onemkl_dgemm(int, int, long, long, long, double, const double *, long,
                             const double *, long, double, double *, long);

namespace exchange_gradient {

constexpr int padded(int n) { return (n + 31) / 32 * 32; }

// C[p,i] -> C[p/32,i,p%32] and D[x,i,j] -> D[j,i,x]. The extra
// zeroes make the last AO and auxiliary tiles safe for vector loads.
static void pack(sycl::queue &q, const double *coeff, const double *density,
                 double *c, double *d, int n, int occ, int k, int ld) {
    q.parallel_for(sycl::range<1>(size_t(padded(n))*occ), [=](sycl::id<1> it) {
        int t = it[0], p = t/32/occ*32 + t%32, i = t/32%occ;
        c[t] = p < n ? coeff[p*occ+i] : 0.;
    });
    q.parallel_for(sycl::range<1>(size_t(occ)*occ*ld), [=](sycl::id<1> it) {
        int t = it[0], x = t%ld, i = t/ld%occ, j = t/ld/occ;
        d[t] = x < k ? density[(x*occ+i)*occ+j] : 0.;
    });
}

// For each group of 32 consecutive AO rows at fixed s, accumulate
// sum_i C[p,i] T[s,i,x] for 16 auxiliary functions at a time. Slots
// map a unique (p,s) back to Rys order. A negative slot is absent.
static void product(sycl::queue &q, const int *pairs, const int *slots,
                    const double *c, const double *tmp, double *out,
                    int jobs, int occ, int k, int ld, double alpha) {
    using namespace sycl::ext::intel::esimd;
    constexpr int group = 8, width = 16, rows = 32;
    int columns = (k + width - 1) / width;
    int count = jobs * columns;
    q.parallel_for(sycl::nd_range<1>((count+group-1)/group*group, group),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            int id = it.get_global_linear_id();
            if (id >= count) return;
            int job = id/columns, x = id%columns*width;
            int p = pairs[2*job], s = pairs[2*job+1];
            auto left = c + p*occ;
            auto right = tmp + s*occ*ld + x;
            auto props = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                    cache_hint_L2<cache_hint::cached>};
            simd<double,width> acc[rows];
#pragma unroll
            for (int r = 0; r < rows; ++r) acc[r] = 0.;
#pragma unroll 2
            for (int i = 0; i < occ; ++i) {
                auto a = block_load<double,rows>(left + i*rows, props);
                auto b = block_load<double,width>(right + i*ld, props);
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    double v = a[r];
                    acc[r] += b*v;
                }
            }
            auto dest = slots + rows*job;
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                int pair = dest[r];
                if (pair >= 0) {
                    double *dst = out + size_t(pair)*k + x;
                    simd<double,width> value = acc[r]*alpha;
                    if (x + width <= k) {
                        block_store<double,width>(dst, value, properties{alignment<8>});
                    } else {
#pragma unroll
                        for (int t = 0; t < width; ++t)
                            if (x + t < k) dst[t] = value[t];
                    }
                }
            }
        });
}

extern "C" int exchange_gradient_fp64(const double *coeff, const double *density,
                                      const int *pairs, const int *slots, double *work,
                                      double *out, int n, int occ, int k, int jobs,
                                      int capacity, double alpha) {
    if (!coeff || !density || !pairs || !slots || !work || !out ||
        uintptr_t(work)%64 || uintptr_t(out)%8 || n < 1 || n > 2048 ||
        occ < 1 || occ > 192 || occ >= n || k < 1 || k > 384 ||
        jobs < 1 || jobs > n*((n+31)/32)) return 1;
    int ld = padded(k);
    if (capacity < padded(n)*occ + (occ+n)*occ*ld) return 2;
    try {
        auto queue = static_cast<sycl::queue *>(sycl_get_queue_ptr());
        if (!queue || !queue->is_in_order()) return 3;
        double *d = work + padded(n)*occ, *tmp = d + occ*occ*ld;
        pack(*queue, coeff, density, work, d, n, occ, k, ld);
        // Column-major BLAS gives T[s,i,x] = sum_j D[x,i,j] C[s,j].
        onemkl_dgemm(0, 0, occ*ld, n, occ, 1., d, occ*ld, coeff, occ, 0., tmp, occ*ld);
        product(*queue, pairs, slots, work, tmp, out, jobs, occ, k, ld, alpha);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "exchange_gradient_fp64: %s\n", e.what());
        return 4;
    }
    return 0;
}

} // namespace exchange_gradient
