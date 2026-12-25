// Licensed under the Apache License, Version 2.0.
#include "sycl/sycl_device.hpp"
#include <cstdio>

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
