// Licensed under the Apache License, Version 2.0.
// PVC sparse AO projection, for split FP16 with power-of-two scaling.
// The packed inputs and rounding order match sp_k::multiply in sparse_exchange.cuh.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>

namespace {
using namespace sycl::ext::intel::esimd;
using H = sycl::half;
using U = uint32_t;

// An explicit SIMD work-item computes 32 occupied rows by 32 auxiliaries
// for one AO. The two halves of the same 64-auxiliary panel are adjacent.
// A has contiguously packed rows of 16 half values. B interleaves the two
// halves of each reduction pair, one uint32_t per auxiliary per pair.
template <bool leading, bool keep>
void project(sycl::queue &q, const U *ah, const U *al, const U *bh, const U *bl, const int *meta,
             uint16_t *high, uint16_t *low, float *out, int n, int occ, float alpha, float scale) {
    constexpr int R = 4, C = 2;
    int pitch = (occ + 15) / 16 * 16;
    int tiles = (occ + 31) / 32 * 2;
    int total = n * tiles;
    size_t local = n < 2048 ? 8 : 16;
    q.parallel_for(
        sycl::nd_range<1>(((total + local - 1) / local) * local, local),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            int id = it.get_global_linear_id();
            if (id >= total)
                return;
            int row = id / tiles, rem = id % tiles;
            int i = (rem / 2) * 32, j = (rem % 2) * 32;
            simd<int, 4> keys = block_load<int, 4>(meta + row * 4, properties{alignment<16>});
            int dest = keys[0], a0 = keys[1], b0 = keys[2], k = keys[3];
            // ESIMD surface width, pitch (bytes) and height are all minus one.
            constexpr unsigned sw = 64 * sizeof(U) - 1;
            unsigned sh = (b0 + k) / 2 - 1;
            auto props =
                properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
            auto pa = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                 cache_hint_L2<cache_hint::cached>};
            simd<float, 128> s[R][C], ds[R][C];
#pragma unroll
            for (int a = 0; a < R; a++)
#pragma unroll
                for (int b = 0; b < C; b++) {
                    s[a][b] = 0.f;
                    ds[a][b] = 0.f;
                }
#pragma unroll 1
            for (int t = 0; t < k; t += 16) {
                size_t ax = size_t(a0 + t) * pitch / 2 + i * 8;
                int by = (b0 + t) / 2;
                // Fetch two reduction steps ahead. Neighboring items share
                // A. Alternate the B columns prefetched by the occupied tiles.
                if (t + 32 < k) {
#pragma unroll
                    for (int a = 0; a < R; a++) {
                        if (j == 0 && i + 8 * a < pitch) {
                            size_t next = ax + 16 * pitch + a * 64;
                            prefetch<U, 64>(ah + next, pa);
                            if constexpr (!leading)
                                prefetch<U, 64>(al + next, pa);
                        }
                    }
                    int col = j + 16 * ((i / 32) % 2);
                    prefetch_2d<U, 16, 8>(bh, sw, sh, sw, col, by + 16, props);
                    if constexpr (!leading)
                        prefetch_2d<U, 16, 8>(bl, sw, sh, sw, col, by + 16, props);
                }
                simd<H, 128> x[R], dx[R];
#pragma unroll
                for (int a = 0; a < R; a++) {
                    if (i + 8 * a < pitch) {
                        auto u = block_load<U, 64>(ah + ax + a * 64, pa);
                        x[a] = u.template bit_cast_view<H>();
                        if constexpr (!leading) {
                            auto v = block_load<U, 64>(al + ax + a * 64, pa);
                            dx[a] = v.template bit_cast_view<H>();
                        }
                    } else {
                        x[a] = H(0.f);
                        dx[a] = H(0.f);
                    }
                }
#pragma unroll
                for (int b = 0; b < C; b++) {
                    auto u = load_2d<U, 16, 8>(bh, sw, sh, sw, j + b * 16, by, props);
                    simd<H, 256> y = u.template bit_cast_view<H>();
                    simd<H, 256> dy;
                    if constexpr (!leading) {
                        auto v = load_2d<U, 16, 8>(bl, sw, sh, sw, j + b * 16, by, props);
                        dy = v.template bit_cast_view<H>();
                    }
#pragma unroll
                    for (int a = 0; a < R; a++) {
                        s[a][b] = xmx::dpas<8, 8, float>(s[a][b], y, x[a]);
                        if constexpr (!leading) {
                            ds[a][b] = xmx::dpas<8, 8, float>(ds[a][b], dy, x[a]);
                            ds[a][b] = xmx::dpas<8, 8, float>(ds[a][b], y, dx[a]);
                        }
                    }
                }
            }
            // Clip the last occupied tile at the AO boundary. Save the
            // unrounded projection when it is needed for the force pass.
            size_t base = size_t(dest) * occ * 64;
#pragma unroll
            for (int a = 0; a < R; a++)
#pragma unroll
                for (int b = 0; b < C; b++) {
                    simd<float, 128> val = (s[a][b] + ds[a][b] * (1.f / 1024.f)) * alpha;
                    if constexpr (keep)
                        store_2d<float, 16, 8>(out + base, 255, occ - 1, 255, j + 16 * b, i + 8 * a,
                                               val);
                    val *= scale;
                    // Match _split_f32_to_fp16_pair_scaled. Keep the subnormal
                    // part entirely in the residual. Decode the high part as
                    // integer fields to preserve the rounding before subtraction.
                    simd<H, 128> hh = val;
                    simd<uint16_t, 128> bits = hh.template bit_cast_view<uint16_t>();
                    bits.merge(0, (bits & 0x7fff) < 0x400);
                    store_2d<uint16_t, 16, 8>(high + base, 127, occ - 1, 127, j + 16 * b, i + 8 * a,
                                              bits);
                    if constexpr (!leading) {
                        simd<U, 128> mask = bits;
                        simd<U, 128> tmp =
                            ((mask & 0x8000u) << 16) | (((mask & 0x7fffu) + (112u << 10)) << 13);
                        tmp.merge(0, (mask & 0x7fffu) == 0u);
                        simd<float, 128> h = tmp.template bit_cast_view<float>();
                        simd<H, 128> lo = (val - h) * 1024.f;
                        simd<uint16_t, 128> l = lo.template bit_cast_view<uint16_t>();
                        store_2d<uint16_t, 16, 8>(low + base, 127, occ - 1, 127, j + 16 * b,
                                                  i + 8 * a, l);
                    }
                }
        });
}
} // namespace

bool pvc_project_exchange(sycl::queue &q, const void *ai, const void *aj, const void *bi,
                          const void *bj, const int *meta, float *out, uint16_t *high,
                          uint16_t *low, int n, int occ, int nl, float alpha, float scale) {
    auto aligned = [](const void *p) { return (reinterpret_cast<uintptr_t>(p) & 63) == 0; };
    // Bound the 2D surface height. Row offsets are multiples of 16 from
    // the same padded exchange layout used by the joint-matrix kernel.
    if (nl != 64 || n <= 0 || n > 4096 || occ <= 0 || occ > 512 || (!low && out) || !aligned(ai) ||
        !aligned(aj) || !aligned(bi) || !aligned(bj) || !aligned(high) || !aligned(low) ||
        !aligned(out) || (reinterpret_cast<uintptr_t>(meta) & 15))
        return false;
    auto ah = static_cast<const U *>(ai), al = static_cast<const U *>(aj);
    auto bh = static_cast<const U *>(bi), bl = static_cast<const U *>(bj);
    if (!low)
        project<true, false>(q, ah, al, bh, bl, meta, high, low, out, n, occ, alpha, scale);
    else if (out)
        project<false, true>(q, ah, al, bh, bl, meta, high, low, out, n, occ, alpha, scale);
    else
        project<false, false>(q, ah, al, bh, bl, meta, high, low, out, n, occ, alpha, scale);
    return true;
}

// Restricted K force fit.  The sparse projection already supplies
// R = B C in split FP16.  Compute C^T R for each of 64 auxiliaries.
// Within each 16 by 16 diagonal tile compute both orders.  The remaining
// tiles are paired by symmetry of the screened two-index integral B.
namespace occupied_fit {
using namespace sycl::ext::intel::esimd;
using Half = sycl::half;
using Bits = uint16_t;

static void pack(sycl::queue &queue, const Bits *high, const Bits *low, Bits *packed, int n,
                 int occ, int pitch) {
    // Contiguous 8 by 16 fragments of the transposed coefficient pair.
    queue.parallel_for(sycl::range<1>(occ * pitch), [=](sycl::id<1> id) {
        int i = id[0], a = i % occ, k = i / occ;
        int j = (a / 8) * 8 * pitch + (k / 16) * 128 + (a % 8) * 16 + k % 16;
        packed[j] = k < n ? high[i] : 0;
        packed[j + pitch * occ] = k < n ? low[i] : 0;
    });
}

static void contract(sycl::queue &queue, const Bits *packed, const Bits *rh, const Bits *rl,
                     float *work, int n, int occ, int pitch, float alpha) {
    // One group owns 64 occupied rows and one full auxiliary panel.
    queue.parallel_for(
        sycl::nd_range<1>(((occ + 63) / 64) * occ * 8, 8),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            int group = it.get_group_linear_id(), lane = it.get_local_linear_id();
            int i = group / occ * 64 + lane / 2 * 16, j = group % occ * 64 + lane % 2 * 32;
            if (i >= occ || i / 16 > (j / 64) / 16)
                return;
            auto cached =
                properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
            auto props = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                    cache_hint_L2<cache_hint::cached>};
            const unsigned sw = occ * 128 - 1, sh = n - 1;
            simd<float, 128> hh[2][2], sum[2][2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    hh[a][b] = 0.f;
                    sum[a][b] = 0.f;
                }
            }
#pragma unroll 1
            for (int k = 0; k < n; k += 16) {
                simd<Half, 128> x[2], dx[2];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    int t = (i + 8 * a) * pitch + 8 * k;
                    auto u = block_load<Bits, 128>(packed + t, props);
                    auto v = block_load<Bits, 128>(packed + pitch * occ + t, props);
                    x[a] = u.template bit_cast_view<Half>();
                    dx[a] = v.template bit_cast_view<Half>();
                }
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    // Transformed 2D loads zero-fill the tail of the AO axis.
                    auto hi = load_2d<Bits, 16, 16, 1, false, true>(rh, sw, sh, sw, j + 16 * b, k,
                                                                    cached);
                    auto lo = load_2d<Bits, 16, 16, 1, false, true>(rl, sw, sh, sw, j + 16 * b, k,
                                                                    cached);
                    simd<Half, 256> y = hi.template bit_cast_view<Half>(),
                                    dy = lo.template bit_cast_view<Half>();
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        // Recombine all four products with a 512-AO limit on
                        // the leading FP32 sum. Both residuals carry 10 extra bits.
                        hh[a][b] = xmx::dpas<8, 8, float>(hh[a][b], y, x[a]);
                        simd<float, 128> corr =
                            xmx::dpas<8, 8, float>(simd<float, 128>(0.f), dy, dx[a]);
                        corr = xmx::dpas<8, 8, float>(corr * (1.f / 1024.f), dy, x[a]);
                        corr = xmx::dpas<8, 8, float>(corr, y, dx[a]);
                        sum[a][b] += corr * (1.f / 1024.f);
                        if ((k & 511) == 496) {
                            sum[a][b] += hh[a][b];
                            hh[a][b] = 0.f;
                        }
                    }
                }
            }
            const unsigned span = occ * 64 * 4 - 1;
#pragma unroll
            for (int a = 0; a < 2; ++a) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    simd<float, 128> z = (hh[a][b] + sum[a][b]) * alpha;
                    store_2d<float, 16, 8>(work, span, occ - 1, span, j + 16 * b, i + 8 * a, z);
                }
            }
        });
}

static void scatter(sycl::queue &queue, const float *work, float *out, int occ, int valid) {
    queue.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>(16 * 17), h);
        h.parallel_for(sycl::nd_range<1>(occ * occ * 64, 256),
                       [=](sycl::nd_item<1> z) [[sycl::reqd_sub_group_size(16)]] {
                           int group = z.get_group_linear_id(), t = z.get_local_linear_id();
                           int x = t % 16, y = t / 16;
                           int k0 = 16 * (group % 4), i0 = 16 * ((group / 4) % (occ / 16)),
                               j = (group / 4) / (occ / 16);
                           bool flip = i0 / 16 > j / 16;
                           int base = flip ? j * occ + i0 : i0 * occ + j;
                           buf[17 * y + x] = work[(base + y * (flip ? 1 : occ)) * 64 + k0 + x];
                           z.barrier(sycl::access::fence_space::local_space);
                           if (k0 + y < valid)
                               out[((k0 + y) * occ + j) * occ + i0 + x] = buf[17 * x + y];
                       });
    });
}
} // namespace occupied_fit

extern "C" int spk_occupied_fit(const uint16_t *ch, const uint16_t *cl, const uint16_t *rh,
                                const uint16_t *rl, uint16_t *packed, float *work, float *out,
                                int n, int occ, int valid, float alpha, int first, size_t coeff,
                                size_t panel, size_t scratch, size_t temp, size_t result,
                                sycl::queue &queue) {
    if (n <= 0 || n > 4096 || occ <= 0 || occ > 512 || occ % 32 || valid < 1 || valid > 64)
        return 1;
    int pitch = (n + 15) / 16 * 16;
    if (!ch || !cl || !rh || !rl || !packed || !work || !out ||
        (uintptr_t(ch) | uintptr_t(cl) | uintptr_t(rh) | uintptr_t(rl) | uintptr_t(packed) |
         uintptr_t(work) | uintptr_t(out)) %
            64 ||
        !(alpha > 0.f) || !sycl::isfinite(alpha) || (first != 0 && first != 1) ||
        coeff < size_t(n) * occ || panel < size_t(n) * occ * 64 ||
        scratch < 2 * size_t(occ) * pitch || temp < size_t(occ) * occ * 64 ||
        result < size_t(occ) * occ * valid)
        return 1;
    try {
        if (!queue.is_in_order())
            return 1;
        if (first)
            occupied_fit::pack(queue, ch, cl, packed, n, occ, pitch);
        occupied_fit::contract(queue, packed, rh, rl, work, n, occ, pitch, alpha);
        occupied_fit::scatter(queue, work, out, occ, valid);
        return 0;
    } catch (const sycl::exception &) {
        return 2;
    }
}
