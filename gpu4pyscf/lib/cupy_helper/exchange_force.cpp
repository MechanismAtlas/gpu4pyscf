// Licensed under the Apache License, Version 2.0.
// PVC exchange force: compute C (C D) in the order consumed by the
// Rys derivative. Each dot product uses the same K=16 slices and
// HH, LH, HL FP32 accumulations as sparse_w followed by sycl_spgrad.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>

namespace exchange_force {
using U = uint32_t;
using BF = sycl::ext::oneapi::bfloat16;
struct Region {
    const void *base;
    size_t bytes, alignment;
};

template <size_t N> bool valid(const Region (&a)[N]) {
    for (size_t i = 0; i < N; ++i) {
        auto x = uintptr_t(a[i].base);
        if (!x || x % a[i].alignment || x > UINTPTR_MAX - a[i].bytes)
            return false;
        for (size_t j = 0; j < i; ++j) {
            auto y = uintptr_t(a[j].base);
            if (x < y + a[j].bytes && y < x + a[i].bytes)
                return false;
        }
    }
    return true;
}

// Host-only input: the usual unique AO addresses within ascending
// (j, i/32) bins. For each j the even floor of the first uncovered i starts a run of 8.
// A trailing run can start earlier when padding is shorter than 7.
// Only newly covered entries have a nonnegative destination in that run.
// Each original job can need at most four runs. Packing runs four at a
// time therefore never increases the number of jobs for any j.
extern "C" int pvc_force_plan(const int *ij, const int *addr, int *starts, int *dst, int n,
                              int pairs, int jobs, int size_ij, int size_addr, int size_starts,
                              int size_dst) {
    if (!ij || !addr || !starts || !dst || n < 1 || n > 8192 || pairs < 1 || pairs > n * n ||
        jobs < 1 || jobs > pairs || jobs > n * ((n + 31) / 32) || size_ij != 2 * jobs ||
        size_addr != 32 * jobs || size_starts != 5 * jobs || size_dst != 32 * jobs)
        return 0;
    const Region spans[] = {{ij, 4ul * size_ij, 4},
                            {addr, 4ul * size_addr, 4},
                            {starts, 4ul * size_starts, 4},
                            {dst, 4ul * size_dst, 4}};
    if (!valid(spans))
        return 0;
    try {
        std::vector<uint8_t> seen(pairs, 0);
        const int last = (n + 31) / 32 * 32 - 8;
        int prior = -1, prior_i = -1, block = -1, group = 4, left = -8, count = 0;
        for (int k = 0; k < jobs; ++k) {
            int i0 = ij[2 * k], j = ij[2 * k + 1];
            if (i0 < 0 || i0 >= n || i0 % 32 || j < 0 || j >= n || j < prior ||
                (j == prior && i0 <= prior_i))
                return 0;
            if (j != prior) {
                prior = j;
                group = 4;
                left = -8;
            }
            prior_i = i0;
            bool valid = false;
            for (int r = 0; r < 32; ++r) {
                const int slot = addr[32 * k + r];
                if (slot == -1)
                    continue;
                int i = i0 + r;
                if (slot < 0 || slot >= pairs || i >= n || seen[slot])
                    return 0;
                seen[slot] = 1;
                valid = true;
                ++count;
                if (i >= left + 8) {
                    if (++group >= 4) {
                        if (++block >= jobs)
                            return 0;
                        group = 0;
                        std::fill_n(starts + 5 * block, 4, 0);
                        starts[5 * block + 4] = j;
                        std::fill_n(dst + 32 * block, 32, -1);
                    }
                    // Keep the row origin of each 8x16 BF16 operand
                    // aligned on 64 bytes even at a 16-column pitch.
                    left = std::min(i & ~1, last);
                    starts[5 * block + group] = left;
                }
                dst[32 * block + 8 * group + i - left] = slot;
            }
            if (!valid)
                return 0;
        }
        return count == pairs ? block + 1 : 0;
    } catch (...) {
        return 0;
    }
}

static inline void split(float s, uint16_t &h_out, uint16_t &l_out) {

    uint32_t u = sycl::bit_cast<uint32_t>(s);
    uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float hf = sycl::bit_cast<float>(uh);
    float r = s - hf;
    uint32_t ur = sycl::bit_cast<uint32_t>(r);
    uint32_t ul = (ur + 0x7fffu + ((ur >> 16) & 1u)) & 0xffff0000u;
    h_out = static_cast<uint16_t>(uh >> 16);
    l_out = static_cast<uint16_t>(ul >> 16);
}

// Start every K slice on a 64-byte boundary. The plan above selects
// even AO rows so an 8-row block is also aligned on ragged panels.
extern "C" int pvc_force_coeff(const float *src, uint16_t *hi, uint16_t *lo, int rows, int p,
                               int len, int nh, int nl, sycl::queue &q) {
    if (rows < 32 || rows > 8192 || rows % 32 || p < 16 || p > 1024 || p % 16 || len != rows * p ||
        nh != len || nl != len)
        return 1;
    const Region spans[] = {{src, 4ul * len, 4}, {hi, 2ul * len, 64}, {lo, 2ul * len, 64}};
    if (!valid(spans) || !q.is_in_order())
        return 1;
    try {
        q.parallel_for(sycl::nd_range<1>(len, 128), [=](sycl::nd_item<1> it) {
            int id = it.get_group_linear_id() * 128 + it.get_local_linear_id();
            int row = id / p, col = id % p;
            int off = ((col / 16) * rows + row) * 16 + col % 16;
            uint16_t h, l;
            split(src[id], h, l);
            hi[off] = h;
            lo[off] = l;
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Packing exchange force coefficients failed: %s\n", e.what());
        return 2;
    }
}
// Pack D[k, m, x] with auxiliary and output orbital interleaved.
// The matrix columns of C D then already have the VNNI order for C (C D).
static void pack_density(sycl::queue &q, const float *d, uint32_t *high, uint32_t *low, int o,
                         int k, int p) {
    const int groups = (p / 2) * (p / 16);
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> tile(128 * 17, h);
        h.parallel_for(sycl::nd_range<1>(groups * 256, 256),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                           int g = it.get_group_linear_id(), id = it.get_local_linear_id();
                           int m = (g / (p / 16)) * 2, x0 = g % (p / 16) * 16;
#pragma unroll
                           for (int a = 0; a < 8; ++a) {
                               int t = id + a * 256, x = t % 16, r = t / 16;
                               int aux = r / 2, row = m + (r & 1);
                               float v = (x0 + x < o && row < o && aux < k)
                                             ? d[(aux * o + row) * o + x0 + x]
                                             : 0.f;
                               uint16_t hi, lo;
                               split(v, hi, lo);
                               tile[r * 17 + x] = hi | (uint32_t(lo) << 16);
                           }
                           it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                           for (int a = 0; a < 4; ++a) {
                               int t = id + a * 256, r = t % 128, x = t / 128;
                               uint32_t u = tile[r * 17 + x * 2], v = tile[r * 17 + x * 2 + 1];
                               int off = ((m + r / 64) * (p / 16) + x0 / 16) * 512 +
                                         (r % 64 / 16) * 128 + x * 16 + r % 16;
                               high[off] = (u & 0xffffu) | (v << 16);
                               low[off] = (u >> 16) | (v & 0xffff0000u);
                           }
                       });
    });
}
using namespace sycl::ext::intel::esimd;
// L is the auxiliary coordinate. The packed right operand pairs
// D[L,m,x] and D[L,m,x+1] while the 64 output columns alternate
// the even and odd m and cover 32 values of L. Each pair of
// consecutive m-slices therefore produces one 64-wide VNNI row.
static void project(sycl::queue &q, const U *ah, const U *al, const U *bh, const U *bl, U *yh,
                    U *yl, int n, int p) {
    constexpr int R = 4, C = 2, WG = 4, M = 8 * R, strips = 4 / C;
    int mt = (n + M - 1) / M, pad = (n + 31) / 32 * 32;
    int count = mt * p * strips;
    q.parallel_for(
        sycl::nd_range<1>((count + WG - 1) / WG * WG, WG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            int id = it.get_group_linear_id() * WG + it.get_local_linear_id();
            if (id >= count)
                return;
            int job = id / strips, block = job % mt;
            int m = job / mt, c0 = id % strips * C;
            simd<float, 128> acc[R][C];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < C; ++c)
                    acc[r][c] = 0.f;
            auto props = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                    cache_hint_L2<cache_hint::cached>};
#pragma unroll 1
            for (int x = 0; x < p / 16; ++x) {
                simd<BF, 128> X[R], dX[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int ix = (x * pad + block * M + 8 * r) * 8;
                    simd<U, 64> h = block_load<U, 64>(ah + ix, props);
                    simd<U, 64> l = block_load<U, 64>(al + ix, props);
                    X[r] = h.template bit_cast_view<BF>();
                    dX[r] = l.template bit_cast_view<BF>();
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    int iy = (m * p / 16 + x) * 512 + (c0 + c) * 128;
                    simd<U, 128> h = block_load<U, 128>(bh + iy, props);
                    simd<U, 128> l = block_load<U, 128>(bl + iy, props);
                    simd<BF, 256> Y = h.template bit_cast_view<BF>();
                    simd<BF, 256> dY = l.template bit_cast_view<BF>();
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][c] = xmx::dpas<8, 8, float>(acc[r][c], Y, X[r]);
                        acc[r][c] = xmx::dpas<8, 8, float>(acc[r][c], Y, dX[r]);
                        acc[r][c] = xmx::dpas<8, 8, float>(acc[r][c], dY, X[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    simd<float, 128> v = acc[r][c];
                    simd<U, 128> raw = v.template bit_cast_view<U>();
                    simd<U, 128> high = (raw + 0x7fffu + ((raw >> 16) & 1u)) & 0xffff0000u;
                    simd<float, 128> rounded = high.template bit_cast_view<float>();
                    simd<float, 128> err = v - rounded;
                    simd<U, 128> rem = err.template bit_cast_view<U>();
                    simd<U, 128> low = (rem + 0x7fffu + ((rem >> 16) & 1u)) >> 16;
                    simd<uint16_t, 128> a = convert<uint16_t>(high >> 16);
                    simd<uint16_t, 128> b = convert<uint16_t>(low);
                    simd<U, 64> x = a.template bit_cast_view<U>();
                    simd<U, 64> y = b.template bit_cast_view<U>();
                    int col = c0 + c;
#pragma unroll
                    for (int row = 0; row < 8; ++row) {
                        int i = block * M + r * 8 + row;
                        if (i >= n)
                            continue;
                        // Pack 16 inner terms × 16 auxiliaries per block.
                        int dest = (i * p / 16 + m / 16) * 512 + ((m % 2) * 2 + col / 2) * 128 +
                                   (m % 16 / 2) * 16 + (col % 2) * 8;
                        simd<U, 8> high_row = x.template select<8, 1>(row * 8);
                        simd<U, 8> low_row = y.template select<8, 1>(row * 8);
                        block_store<U, 8>(yh + dest, high_row, properties{alignment<32>});
                        block_store<U, 8>(yl + dest, low_row, properties{alignment<32>});
                    }
                }
        });
}

// One 4-thread group per schedule item. Each work-item updates
// 16 independently addressed rows and 32 auxiliary columns.
static void contract(sycl::queue &q, const U *ah, const U *al, const U *bh, const U *bl,
                     double *out, const int *ij, const int *slots, U *error, int n, int pairs,
                     int jobs, int p, int dk, int stride, float scale) {
    constexpr int R = 2, C = 2, group = 4;
    constexpr int nr = 4 / R, nc = 4 / C, tiles = nr * nc;
    int count = jobs * tiles;
    int pad = (n + 31) / 32 * 32;
    q.parallel_for(
        sycl::nd_range<1>((count + group - 1) / group * group, group),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int id = it.get_group_linear_id() * group + it.get_local_linear_id();
            if (id >= count)
                return;
            int job = id / tiles, t = id % tiles;
            int r0 = t / nc * R, c0 = t % nc * C, j = ij[5 * job + 4];
            int row[R];
            bool bad = (j < 0 || j >= n);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                row[r] = ij[5 * job + r0 + r];
                bad |= row[r] < 0 || row[r] > pad - 8 || (row[r] & 1);
            }
            if (bad) {
                error[id] = 1;
                return;
            }
            simd<float, 128> val[R][C];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < C; ++c)
                    val[r][c] = 0.f;
            auto a = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                cache_hint_L2<cache_hint::cached>};
            auto b = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                cache_hint_L2<cache_hint::cached>};
#pragma unroll 1
            for (int x = 0; x < p / 16; ++x) {
                simd<BF, 128> X[R], dX[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int ax = (x * pad + row[r]) * 8;
                    simd<U, 64> h = block_load<U, 64>(ah + ax, a);
                    simd<U, 64> l = block_load<U, 64>(al + ax, a);
                    X[r] = h.template bit_cast_view<BF>();
                    dX[r] = l.template bit_cast_view<BF>();
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    int bx = (j * p / 16 + x) * 512 + (c0 + c) * 128;
                    simd<U, 128> h = block_load<U, 128>(bh + bx, b);
                    simd<U, 128> l = block_load<U, 128>(bl + bx, b);
                    simd<BF, 256> Y = h.template bit_cast_view<BF>();
                    simd<BF, 256> dY = l.template bit_cast_view<BF>();
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        val[r][c] = xmx::dpas<8, 8, float>(val[r][c], Y, X[r]);
                        val[r][c] = xmx::dpas<8, 8, float>(val[r][c], Y, dX[r]);
                        val[r][c] = xmx::dpas<8, 8, float>(val[r][c], dY, X[r]);
                    }
                }
            }
            U record = 0;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                simd<int, 8> addr =
                    block_load<int, 8>(slots + 32 * job + 8 * (r0 + r), properties{alignment<32>});
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    int col = (c0 + c) * 16;
                    if (col >= dk)
                        continue;
                    simd<float, 128> scaled = val[r][c] * scale;
#pragma unroll
                    for (int rowid = 0; rowid < 8; ++rowid) {
                        int slot = addr[rowid];
                        if (slot == -1)
                            continue;
                        if (slot < 0 || slot >= pairs) {
                            record |= 1;
                            continue;
                        }
                        size_t index = size_t(slot) * stride + col;
                        simd<float, 16> f = scaled.template select<16, 1>(rowid * 16);
                        simd<double, 16> d = convert<double>(f);
                        if (col + 16 <= dk)
                            block_store<double, 16>(out + index, d, properties{alignment<8>});
                        else {
#pragma unroll
                            for (int z = 0; z < 16; ++z)
                                if (col + z < dk)
                                    out[index + z] = d[z];
                        }
                    }
                }
            }
            // Preserve an error across all in-order density panels.
            if (record)
                error[id] = 1;
        });
}

// Element counts are in the original array dtypes. The result is a
// non-contiguous slice of the current Rys batch, counted through its
// last element, never through the row padding beyond that element.
extern "C" int pvc_force_project(const U *ah, const U *al, const float *d, U *dh, U *dl, U *bh,
                                 U *bl, const int *ij, const int *slots, U *error, double *out,
                                 int n, int o, int p, int k, int pairs, int jobs, int stride,
                                 float alpha, int ca, int cb, int nd, int da, int db, int ta,
                                 int tb, int ni, int ns, int ne, int64_t span, sycl::queue &q) {
    if (n < 1 || n > 8192 || o < 1 || o > 1024 || p != (o + 15) / 16 * 16 || k < 1 || k > 64 ||
        pairs < 1 || pairs > n * n || jobs < 1 || jobs > pairs || jobs > n * ((n + 31) / 32) ||
        stride < k || stride > 32768 || !std::isfinite(alpha) || ca != (n + 31) / 32 * 32 * p ||
        cb != ca || nd != k * o * o || da != 64 * p * p || db != da || ta != n * p * 64 ||
        tb != ta || ni != 5 * jobs || ns != 32 * jobs || ne != 4 * jobs ||
        span != int64_t(pairs - 1) * stride + k)
        return 1;
    const Region spans[] = {{ah, 2ul * ca, 64},   {al, 2ul * cb, 64},  {d, 4ul * nd, 4},
                            {dh, 2ul * da, 64},   {dl, 2ul * db, 64},  {bh, 2ul * ta, 64},
                            {bl, 2ul * tb, 64},   {ij, 4ul * ni, 4},   {slots, 4ul * ns, 32},
                            {error, 4ul * ne, 4}, {out, 8ul * span, 8}};
    if (!valid(spans) || !q.is_in_order())
        return 1;
    try {
        pack_density(q, d, dh, dl, o, k, p);
        project(q, ah, al, dh, dl, bh, bl, n, p);
        contract(q, ah, al, bh, bl, out, ij, slots, error, n, pairs, jobs, p, k, stride, alpha);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Projecting the exchange force density failed: %s\n", e.what());
        return 2;
    }
}
} // namespace exchange_force
