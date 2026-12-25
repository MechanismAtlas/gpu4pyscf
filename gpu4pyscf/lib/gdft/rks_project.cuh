#pragma once

// PVC FP64 projection onto the occupied space. A long integration panel
// gives a very skinny product (AOs x grid, grid x occupied). Split the
// grid, keep 48 x 16 microtiles in registers and sum partial products in
// a fixed order. The orbital buffer is dead after forming the weights.
#include <sycl/ext/intel/esimd.hpp>

namespace rks_grid::pvc {
constexpr int rows = 48;
constexpr int columns = 16;
constexpr int span = 1024;

// Fuse the MGGA product rule with a transpose. Each 16-orbital block
// has contiguous weights for each point, then for each spatial derivative.
// The padded column in local memory separates consecutive rows.
static void pack_weights(sycl::queue &q, const double *phi, const double *wv,
                         double *out, int g, int occ)
{
    const int blocks = (occ + columns - 1) / columns;
    q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<double, 1> buf(4 * 16 * 17, cgh);
        cgh.parallel_for(sycl::nd_range<1>(size_t(blocks) * (g / 16) * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int group = it.get_group_linear_id(), tid = it.get_local_linear_id();
                int row = group % blocks * columns, col = group / blocks * 16;
                int i = tid / 16, j = tid % 16;
                int t = col + j, base = i * 17 + j;
                if (row + i < occ) {
                    auto p = phi + (row + i) * 4 * g + t;
                    double x = p[0], value = 2. * x * wv[t];
#pragma unroll
                    for (int d = 1; d < 4; ++d) {
                        double dx = p[d * g], v = wv[d * g + t];
                        value += dx * v;
                        buf[d * 16 * 17 + base] = x * v + dx * wv[t + 4 * g];
                    }
                    buf[base] = value;
                } else {
#pragma unroll
                    for (int d = 0; d < 4; ++d)
                        buf[d * 16 * 17 + base] = 0.;
                }
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int d = 0; d < 4; ++d)
                    out[row * 4 * g + (d * g + col + i) * columns + j] =
                        buf[d * 16 * 17 + j * 17 + i];
            });
    });
}

// Left operand uses 2D loads, with hardware zero padding for the last
// AO tile. The packed right operand is zero-padded to 16 orbitals.
static void project(sycl::queue &q, const double *ao, const double *weights, double *scratch,
                    double *out, const int *idx, int n, int occ, int k)
{
    using namespace sycl::ext::intel::esimd;
    constexpr int groups = rows / 8;
    int nr = (n + rows - 1) / rows, nc = (occ + columns - 1) / columns;
    int intervals = (k + span - 1) / span;
    int stride = nr * rows * nc * columns;
    size_t count = size_t(nr) * nc * intervals;
    q.parallel_for(sycl::nd_range<1>((count + 7) / 8 * 8, 8),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            int id = it.get_global_linear_id();
            if (id >= count) return;
            int i = id / nc % nr, j = id % nc, start = id / (nr * nc) * span;
            unsigned pitch = k * sizeof(double) - 1;
            auto cache = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
            auto aligned = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                      cache_hint_L2<cache_hint::cached>};
            simd<double, 128> acc[groups];
#pragma unroll
            for (int x = 0; x < groups; ++x) acc[x] = 0.;
            for (int p = start; p < start + span && p < k; p += 8) {
                auto w = weights + (j * k + p) * columns;
                simd<double, 128> rhs;
                rhs.select<64, 1>(0) = block_load<double, 64>(w, aligned);
                rhs.select<64, 1>(64) = block_load<double, 64>(w + 64, aligned);
                simd<double, 64> lhs[groups];
#pragma unroll
                for (int x = 0; x < groups; ++x)
                    lhs[x] = load_2d<double, 8, 8>(ao, pitch, n - 1, pitch, p, i * rows + x * 8, cache);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    simd<double, 16> v = rhs.select<16, 1>(u * 16);
#pragma unroll
                    for (int x = 0; x < groups; ++x) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            double a = lhs[x][r * 8 + u];
                            acc[x].select<16, 1>(r * 16) += v * a;
                        }
                    }
                }
            }
            auto tile = scratch + size_t(id) * rows * columns;
#pragma unroll
            for (int x = 0; x < groups; ++x) {
                simd<double, 64> lo = acc[x].select<64, 1>(0);
                simd<double, 64> hi = acc[x].select<64, 1>(64);
                block_store<double, 64>(tile + x * 128, lo);
                block_store<double, 64>(tile + x * 128 + 64, hi);
            }
        });
    q.parallel_for(sycl::range<1>(size_t(n) * occ), [=](sycl::id<1> id) {
        int i = id[0] / occ, j = id[0] % occ;
        int offset = ((i / rows * nc + j / columns) * rows + i % rows) * columns + j % columns;
        double sum = 0.;
        for (int s = 0; s < intervals; ++s)
            sum += scratch[s * stride + offset];
        out[size_t(idx[i]) * occ + j] += sum;
    });
}

static bool try_project(sycl::queue &q, const double *ao, double *phi, double *weights,
                        const double *wv, double *out, const int *idx, int n, int occ,
                        int g, size_t work_size, size_t weight_size)
{
    if (n > 1600 || occ > 160 || g < 256 || g > 65536 || g % 16 ||
        (uintptr_t(ao) | uintptr_t(phi) | uintptr_t(weights)) % 64)
        return false;
    const int k = 4 * g;
    size_t m = (occ + columns - 1) / columns * columns;
    size_t need = m * ((n + rows - 1) / rows * rows) * ((k + span - 1) / span);
    if (m * k > weight_size || need > work_size || need >= (size_t(1) << 31))
        return false;
    pack_weights(q, phi, wv, weights, g, occ);
    project(q, ao, weights, phi, out, idx, n, occ, k);
    return true;
}
} // namespace rks_grid::pvc
