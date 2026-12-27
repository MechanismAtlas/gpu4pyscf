#pragma once

// Private PVC specializations. The portable paths use the same screened
// AO pairs, the same split precision, and dense oneMKL multiplications.
#include <type_traits>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#if __has_include(<sycl/ext/oneapi/experimental/prefetch.hpp>)
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#endif

extern "C" int sycl_pvc_exchange_supported(cudaStream_t stream) {
    try {
        auto device = stream.get_device();
        return device.ext_oneapi_architecture_is(
            sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc);
    } catch (const sycl::exception &) {
        return 0;
    }
}

// Contract Q[L,i,j] * C[j,o] over the stored j indices for each i.
// The sparse row patterns are shared between equivalent AOs. The
// decompressed matrix uses the packed (VNNI) layout for operand B.
namespace sp_k {
namespace jm = sycl::ext::oneapi::experimental::matrix;
namespace jmi = sycl::ext::intel::experimental::matrix;
using F = sycl::half;
using SG = sycl::sub_group;
template <typename T>
__global__ static void decode(const T *q, const float *scale, const int *loc, uint16_t *bh,
                              uint16_t *bl, int np, int dL, int valid, int pitch, int shift,
                              float sc, const int *rows) {
    setup_context();
    // The FP32 tensor has no per-group scales. Transpose 64 pairs per
    // workgroup for that layout, retaining 32 for the quantized format.
    constexpr bool direct = std::is_same_v<T, float>;
    constexpr int width = direct ? 64 : 32;
    int tid = threadIdx_x;
    int p0 = blockIdx_x * width;
    int l0 = blockIdx_y * 64;
    DECLARE_SHARED(uint32_t, buf, [64][width + 1]);
#pragma unroll
    for (int s = 0; s < width * 64; s += 256) {
        int x = (tid + s) % width, y = (tid + s) / width;
        int p = p0 + x, l = l0 + y;
        float val = 0.f;
        if (p < np && l < valid) {
            const size_t row = rows ? rows[l] : l;
            val = float(q[row * np + p]);
            if constexpr (!direct)
                val *= scale[row * pitch + (p >> shift)];
        }
        uint16_t a, b;
        _split_f32_to_fp16_pair_scaled(val, sc, a, b);
        buf[y][x] = a | (uint32_t(b) << 16);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < width * 64; s += 256) {
        int x = (tid + s) % 64, y = (tid + s) / 64;
        int p = p0 + y, l = l0 + x;
        if (p < np && l < dL) {
            uint32_t u = buf[x][y];
#pragma unroll
            for (int z = 0; z < 2; z++) {
                int k = loc[2 * p + z];
                if (k >= 0) {
                    size_t off = size_t(k & ~1) * dL + 2 * l + (k & 1);
                    bh[off] = uint16_t(u);
                    bl[off] = uint16_t(u >> 16);
                }
            }
        }
    }
}

__global__ static void arows(const uint16_t *fi, const uint16_t *fj, const int *idx, uint16_t *hi,
                             uint16_t *lo, int width, int nocc) {
    setup_context();
    int x = blockIdx_x * 32 + threadIdx_x;
    int y = blockIdx_y * 8 + threadIdx_y;
    if (x < width && y < nocc) {
        int j = idx[x];
        // Pack columns in panels of 16. The matrix engine then reads
        // each 8 x 16 fragment contiguously, even for very wide gathers.
        int padded = (nocc + 15) / 16 * 16;
        int dst = (x & ~15) * padded + 16 * y + (x & 15);
        hi[dst] = j < 0 ? 0 : fi[size_t(j) * nocc + y];
        lo[dst] = j < 0 ? 0 : fj[size_t(j) * nocc + y];
    }
}
template <class T> inline auto ptr(const T *p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(p);
}

// One subgroup computes a 16 x 64 tile of the result R[i,o,L].
// Separate accumulators keep the scaled residual out of the high
// product. The low parts have been multiplied by 1024 on input.
// Only the initial coarse exchange predictor can omit the residual
// matrices. Specialize at compile time to keep the full path unchanged.
template<bool leading_only, bool split = false, bool keep = false, bool centered = false>
static void multiply(sycl::queue &q, const F *ah, const F *al, const F *bh, const F *bl,
                     const int *meta, float *out, int n, int nocc, int nl, float alpha,
                     uint16_t *high = nullptr, uint16_t *low = nullptr, float scale = 1.f,
                     const F *reference = nullptr) {
    constexpr int R = 2, C = 4, M = 8 * R, N = 16 * C;
    constexpr int nw = 8;
    int mt = (nocc + M - 1) / M, nt = nl / N;
    int total = mt * nt * n;
    sycl::nd_range<1> range{sycl::range<1>((total + nw - 1) / nw * nw * 16),
                            sycl::range<1>(16 * nw)};
    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        int u = item.get_global_linear_id() / 16;
        if (u >= total) {
            return;
        }
        auto sg = item.get_sub_group();
        int r = u / (mt * nt);
        int rc = u % (mt * nt);
        int i = meta[4 * r], a0 = meta[4 * r + 1], b0 = meta[4 * r + 2], k = meta[4 * r + 3];
        int om = rc / nt * M, ln = rc % nt * N;
        jm::joint_matrix<SG, F, jm::use::a, 8, 16, jm::layout::row_major> x[R], dx[R];
        jm::joint_matrix<SG, F, jm::use::b, 16, 16, jm::layout::ext_intel_packed> y[C], dy[C];
        jm::joint_matrix<SG, float, jm::use::accumulator, 8, 16> s[R][C], ds[R][C];
#pragma unroll
        for (int a = 0; a < R; a++) {
#pragma unroll
            for (int b = 0; b < C; b++) {
                jm::joint_matrix_fill(sg, s[a][b], 0.f);
                jm::joint_matrix_fill(sg, ds[a][b], 0.f);
            }
        }
#pragma unroll 1
        for (int t = 0; t < k; t += 16) {
#if defined(SYCL_EXT_ONEAPI_PREFETCH) && __INTEL_LLVM_COMPILER >= 20250000
            // The B panel is shared across all occupied rows for this AO.
            // Spread the four column blocks over consecutive subgroups and
            // request the matching A panel two iterations in advance.
            int ahead = t + 32;
            if (ahead < k) {
                namespace sx = sycl::ext::oneapi::experimental;
                auto prop = sx::properties{sx::prefetch_hint_L1};
                int ia = (a0 + ahead) * ((nocc + 15) / 16 * 16) + om * 16;
                int ib = (b0 + ahead) * nl + 2 * ln + 32 * ((om / M) % 4);
                jm::joint_matrix_prefetch<16, 16>(sg, ah + ia, 16, jm::layout::row_major, prop);
                if constexpr (!leading_only)
                    jm::joint_matrix_prefetch<16, 16>(sg, al + ia, 16, jm::layout::row_major, prop);
                jm::joint_matrix_prefetch<8, 32>(sg, bh + ib, 2 * nl, jm::layout::row_major, prop);
                if constexpr (!leading_only)
                    jm::joint_matrix_prefetch<8, 32>(sg, bl + ib, 2 * nl, jm::layout::row_major, prop);
            }
#endif
#pragma unroll
            for (int a = 0; a < R; a++) {
                int padded = (nocc + 15) / 16 * 16;
                int ix = (a0 + t) * padded + (om + a * 8) * 16;
                jm::joint_matrix_load(sg, x[a], ptr(ah + ix), 16);
                if constexpr (!leading_only)
                    jm::joint_matrix_load(sg, dx[a], ptr(al + ix), 16);
            }
#pragma unroll
            for (int b = 0; b < C; b++) {
                int iy = (b0 + t) * nl + 2 * (ln + 16 * b);
                jm::joint_matrix_load(sg, y[b], ptr(bh + iy), 2 * nl);
                if constexpr (!leading_only)
                    jm::joint_matrix_load(sg, dy[b], ptr(bl + iy), 2 * nl);
            }
#pragma unroll
            for (int a = 0; a < R; a++) {
#pragma unroll
                for (int b = 0; b < C; b++) {
                    jm::joint_matrix_mad(sg, s[a][b], x[a], y[b], s[a][b]);
                    if constexpr (!leading_only) {
                        jm::joint_matrix_mad(sg, ds[a][b], x[a], dy[b], ds[a][b]);
                        jm::joint_matrix_mad(sg, ds[a][b], dx[a], y[b], ds[a][b]);
                    }
                }
            }
        }
#pragma unroll
        for (int a = 0; a < R; a++) {
#pragma unroll
            for (int b = 0; b < C; b++) {
                jm::joint_matrix_apply(sg, s[a][b], ds[a][b],
                                       [=](float v, float &d) { d = alpha * (v + d / 1024.f); });
                if constexpr (split) {
                    // Apply the scale from the first auxiliary block. The
                    // final gradient also uses the unrounded projection.
                    const int oo = om + a * 8;
                    if (oo < nocc) {
                        jmi::joint_matrix_apply(sg, ds[a][b],
                            [=](float &d, size_t row, size_t col) {
                                int o = oo + row;
                                if (o < nocc) {
                                    size_t idx = (size_t(i) * nocc + o) * nl + ln + b * 16 + col;
                                    if constexpr (centered) {
                                        // K(R)-K(H) = M D^T + D M^T, with D = R-H and
                                        // M = H + D/2. H is already scaled and in FP16.
                                        float h = static_cast<float>(reference[idx]);
                                        float delta = d * scale - h;
                                        high[idx] = sycl::bit_cast<uint16_t>(F(h + .5f * delta));
                                        low[idx] = sycl::bit_cast<uint16_t>(F(64.f * delta));
                                    } else {
                                        uint16_t hi, lo;
                                        _split_f32_to_fp16_pair_scaled(d, scale, hi, lo);
                                        high[idx] = hi;
                                        if constexpr (!leading_only) low[idx] = lo;
                                    }
                                    if constexpr (keep) out[idx] = d;
                                }
                            });
                    }
                } else if (om + a * 8 + 8 <= nocc) {
                    auto dest = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                         sycl::access::decorated::no>(
                        out + (i * nocc + om + a * 8) * nl + ln + b * 16);
                    jm::joint_matrix_store(sg, ds[a][b], dest, nl, jm::layout::row_major);
                } else if (om + a * 8 < nocc) {
                    jmi::joint_matrix_apply(sg, ds[a][b], [=](float &d, size_t row, size_t col) {
                        size_t o = om + a * 8 + row;
                        if (o < nocc)
                            out[(i * nocc + o) * nl + ln + b * 16 + col] = d;
                    });
                }
            }
        }
    });
}
} // namespace sp_k
// The CPU row plan reserves the low 24 bits for the destination.
// A positive high byte names the partner lane (plus one) in this
// 32-column input tile. It supplies the odd slot of an aligned pair.
// An unpaired destination only writes its own half, including when
// the two contributing input columns fall in different workgroups.
template <bool direct, typename T>
static int unpack_adjacent(const T *q, const float *scales, const int *loc,
                                    uint16_t *bh, uint16_t *bl, int np, int dl, int valid,
                                    int pitch, int shift, float scale, const int *rows,
                                    int slots, cudaStream_t stream) {
    if (!q || (!direct && !scales) || !loc || !bh || !bl || np < 1 || np > 16000000 ||
        dl != 64 || valid < 1 || valid > dl || shift < 0 || shift > 16 ||
        (!direct && pitch < ((np + (1 << shift) - 1) >> shift)) || slots <= 0 ||
        slots > (1 << 24) || slots % 16 || ((uintptr_t(bh) | uintptr_t(bl)) & 3))
        return 1;
    try {
        if (!stream.is_in_order()) return 1;
        const size_t groups = 2 * ((np + 31) / 32);
        stream.submit([&](sycl::handler &h) {
            constexpr int stride = 34;
            sycl::local_accessor<uint32_t, 1> buf(32 * stride, h);
            h.parallel_for(sycl::nd_range<1>(groups * 128, 128),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    int i = it.get_group(0), t = it.get_local_linear_id();
                    int p0 = (i / 2) * 32, l0 = (i % 2) * 32;
#pragma unroll
                    for (int j = 0; j < 1024; j += 128) {
                        int x = t % 32, y = (t + j) / 32;
                        int p = p0 + x, l = l0 + y;
                        float v = 0.f;
                        if (p < np && l < valid) {
                            size_t row = rows ? rows[l] : l;
                            v = float(q[row * np + p]);
                            if constexpr (!direct)
                                v *= scales[row * pitch + (p >> shift)];
                        }
                        uint16_t hi, lo;
                        _split_f32_to_fp16_pair_scaled(v, scale, hi, lo);
                        buf[y * stride + x] = hi | (uint32_t(lo) << 16);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                    for (int j = 0; j < 1024; j += 128) {
                        int x = t % 32, y = (t + j) / 32;
                        int p = p0 + y, l = l0 + x;
                        if (p >= np) continue;
                        uint32_t a = buf[x * stride + y];
#pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            int code = loc[2 * p + d];
                            if (code < 0) continue;
                            int k = code & 0xffffff;
                            int off = (k & ~1) * 64 + 2 * l;
                            int partner = code >> 24;
                            if (partner) {
                                uint32_t b = buf[x * stride + partner - 1];
                                uint32_t hi = (a & 65535u) | (b << 16);
                                uint32_t lo = (a >> 16) | (b & 0xffff0000u);
                                __builtin_memcpy(bh + off, &hi, sizeof(hi));
                                __builtin_memcpy(bl + off, &lo, sizeof(lo));
                            } else {
                                bh[off + (k & 1)] = uint16_t(a);
                                bl[off + (k & 1)] = uint16_t(a >> 16);
                            }
                        }
                    }
                });
        });
    } catch (const sycl::exception &ex) {
        fprintf(stderr, "SYCL error unpacking exchange panels: %s\n", ex.what());
        return 2;
    }
    return 0;
}

extern "C" int spk_decode_adjacent(const int16_t *q, const float *scales, const int *loc,
                                    uint16_t *bh, uint16_t *bl, int np, int dl, int valid,
                                    int pitch, int shift, float scale, const int *rows,
                                    int slots, cudaStream_t stream) {
    return unpack_adjacent<false>(q, scales, loc, bh, bl, np, dl, valid, pitch, shift, scale,
                                  rows, slots, stream);
}

// Four adjacent int16 values share a scale, including for the narrowest
// (four-pair) groups. Retain the original 32-pair map and VNNI store order.
namespace sp_k {
template<bool leading>
static int decode_quads(const int16_t *q, const float *scales, const int *loc,
                        uint16_t *bh, uint16_t *bl, int np, int valid, int pitch,
                        int shift, float scale, const int *rows, int slots,
                        int height, uint32_t increment, cudaStream_t stream) {
    using Word = std::conditional_t<leading, uint16_t, uint32_t>;
    constexpr int stride = 34;
    const size_t groups = 2 * ((np + 31) / 32);
    stream.submit([&](sycl::handler &h) {
        sycl::local_accessor<Word, 1> buf(32 * stride, h);
        h.parallel_for(sycl::nd_range<1>(groups * 128, 128),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                int i = it.get_group_linear_id(), t = it.get_local_linear_id();
                int p0 = (i / 2) * 32, l0 = (i % 2) * 32;
#pragma unroll
                for (int j = 0; j < 32; j += 16) {
                    int x = (t % 8) * 4, y = t / 8 + j;
                    int p = p0 + x, l = l0 + y;
                    int16_t src[4] = {};
                    float s = 0.f;
                    if (p < np && l < valid) {
                        size_t r = rows ? rows[l] : l;
                        if (r < size_t(height)) {
                            __builtin_memcpy(src, q + r*np + p, sizeof(src));
                            s = scales[r*pitch + (p >> shift)];
                        }
                    }
#pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        float v = float(src[z]) * s;
                        if constexpr (leading) {
                            uint16_t bits = sycl::bit_cast<uint16_t>(sycl::half(v * scale));
                            buf[y*stride + x + z] = (bits & 0x7fff) >= 1024 ? bits : 0;
                        } else {
                            // Preserve the scalar decoder's binary32 rounding before
                            // subtracting the leading half. A contracted q*(s*scale)-hi
                            // changes residual words. For normal products implement
                            // the exact power-of-two scale in the exponent field.
                            uint32_t bits = sycl::bit_cast<uint32_t>(v);
                            uint32_t mag = bits & 0x7fffffffu;
                            float a = sycl::bit_cast<float>(bits + increment);
                            if (mag < 0x00800000u || mag >= 0x7f800000u - increment)
                                a = v * scale;
                            uint16_t hi, lo;
                            _split_f32_to_fp16_pair_scaled(a, 1.f, hi, lo);
                            buf[y*stride + x + z] = hi | (uint32_t(lo) << 16);
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int j = 0; j < 32; j += 4) {
                    int x = t / 32 + j, y = t % 32;
                    int p = p0 + x, l = l0 + y;
                    if (p >= np) continue;
                    uint32_t a = buf[y*stride + x];
                    int code[2];
                    __builtin_memcpy(code, loc + 2*p, sizeof(code));
#pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        int v = code[d];
                        if (v < 0) continue;
                        int k = v & 0xffffff, partner = v >> 24;
                        if (k >= slots || partner > 32) continue;
                        int off = (k & ~1) * 64 + 2*l;
                        if (partner) {
                            if ((k & 1) || p0 + partner > np) continue;
                            uint32_t b = buf[y*stride + partner - 1];
                            uint32_t hi = (a & 65535u) | (b << 16);
                            __builtin_memcpy(bh + off, &hi, 4);
                            if constexpr (!leading) {
                                uint32_t lo = (a >> 16) | (b & 0xffff0000u);
                                __builtin_memcpy(bl + off, &lo, 4);
                            }
                        } else {
                            bh[off + (k & 1)] = uint16_t(a);
                            if constexpr (!leading) bl[off + (k & 1)] = uint16_t(a >> 16);
                        }
                    }
                }
            });
    });
    return 0;
}
} // namespace sp_k

// The Exchange plan owns the distinct buffers, checked physical row indices
// and paired destination map. A decline (1) submits no work. Device errors
// propagate to the caller. Retain the scalar API for every other layout.
extern "C" int spk_decode_quads(const int16_t *q, const float *scales, const int *loc,
                               uint16_t *bh, uint16_t *bl, int np, int dl, int valid,
                               int pitch, int shift, float scale, const int *rows,
                               int slots, int height, int leading, cudaStream_t stream) {
    uint32_t sf;
    __builtin_memcpy(&sf, &scale, sizeof(sf));
    if (!q || !scales || !loc || !bh || !bl || bh == bl || np < 4 || np > 16000000 ||
        np % 4 || dl != 64 || valid < 1 || valid > dl || height < valid || height > 131072 ||
        pitch < 1 || pitch > 16000000 || shift < 2 || shift > 16 ||
        pitch < ((np + (1 << shift) - 1) >> shift) || slots < 16 || slots > (1 << 24) ||
        slots % 16 || uintptr_t(q) % 8 || (leading != 0 && leading != 1) ||
        ((uintptr_t(scales) | uintptr_t(loc) | uintptr_t(bh) | uintptr_t(bl) | uintptr_t(rows)) & 3) ||
        (sf & 0x007fffffu) || sf < 0x3f800000u || sf > 0x4f000000u)
        return 1;
    try {
        if (!stream.is_in_order()) return 1;
        auto run = leading ? sp_k::decode_quads<true> : sp_k::decode_quads<false>;
        return run(q, scales, loc, bh, bl, np, valid, pitch, shift, scale, rows,
                   slots, height, sf - 0x3f800000u, stream);
    } catch (const sycl::exception &ex) {
        fprintf(stderr, "SYCL error decoding quantized exchange panels: %s\n", ex.what());
        return 2;
    }
}

extern "C" int spk_pack_adjacent(const float *q, const int *loc, uint16_t *bh, uint16_t *bl,
                                 int np, int dl, int valid, float scale, const int *rows,
                                 int slots, cudaStream_t stream) {
    return unpack_adjacent<true>(q, nullptr, loc, bh, bl, np, dl, valid, 0, 0, scale, rows,
                                 slots, stream);
}

extern "C" int spk_decode_selected(const int16_t *q, const float *scale, const int *loc,
                                   uint16_t *bh, uint16_t *bl, int np, int dl, int valid,
                                   int pitch, int shift, float sc, const int *rows,
                                   cudaStream_t stream) {
    auto threads = make_block(256);
    auto blocks = make_grid((np + 31) / 32, (dl + 63) / 64);
    LAUNCH_KERNEL(sp_k::decode<int16_t>, blocks, threads, 0, stream, q, scale, loc, bh, bl, np, dl, valid,
                  pitch, shift, sc, rows);
    return cudaGetLastError() != cudaSuccess;
}
extern "C" int spk_pack_f32(const float *q, const int *loc, uint16_t *bh, uint16_t *bl,
                            int np, int dl, int valid, float sc, const int *rows,
                            cudaStream_t stream) {
    if (dl != 64 || valid <= 0 || valid > dl || np <= 0)
        return 1;
    auto threads = make_block(256);
    auto blocks = make_grid((np + 63) / 64, 1);
    LAUNCH_KERNEL(sp_k::decode<float>, blocks, threads, 0, stream, q, nullptr, loc, bh, bl,
                  np, dl, valid, 0, 0, sc, rows);
    return cudaGetLastError() != cudaSuccess;
}
extern "C" int spk_decode_group(const int16_t *q, const float *scale, const int *loc,
                                uint16_t *bh, uint16_t *bl, int np, int dl, int valid,
                                int pitch, int shift, float sc, cudaStream_t stream) {
    return spk_decode_selected(q, scale, loc, bh, bl, np, dl, valid, pitch, shift, sc,
                               nullptr, stream);
}
extern "C" int spk_arows(const uint16_t *fi, const uint16_t *fj, const int *idx, uint16_t *hi,
                         uint16_t *lo, int width, int nocc, cudaStream_t stream) {
    auto threads = make_block(32, 8);
    auto blocks = make_grid((width + 31) / 32, (nocc + 7) / 8);
    LAUNCH_KERNEL(sp_k::arows, blocks, threads, 0, stream, fi, fj, idx, hi, lo, width, nocc);
    return cudaGetLastError() != cudaSuccess;
}
extern "C" int spk_gemm(const sp_k::F *ah, const sp_k::F *al, const sp_k::F *bh, const sp_k::F *bl,
                        const int *meta, float *out, int n, int width, int nocc, int nl,
                        float alpha, cudaStream_t stream) {
    try {
        sp_k::multiply<false>(stream, ah, al, bh, bl, meta, out, n, nocc, nl, alpha);
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in exchange: %s\n", e.what());
        return 2;
    }
    return 0;
}

extern "C" int spk_centered_gemm(const sp_k::F *ah, const sp_k::F *al, const sp_k::F *bh,
                                 const sp_k::F *bl, const int *meta, const sp_k::F *ref,
                                 float *out, uint16_t *mean, uint16_t *delta, int n, int nocc,
                                 int nl, float alpha, float scale, cudaStream_t stream) {
    if (!ref || !mean || !delta || nl != 64 || !(scale > 0.f)) return 1;
    try {
        if (out) {
            sp_k::multiply<false, true, true, true>(stream, ah, al, bh, bl, meta, out,
                                                    n, nocc, nl, alpha, mean, delta, scale, ref);
        } else {
            sp_k::multiply<false, true, false, true>(stream, ah, al, bh, bl, meta, nullptr,
                                                     n, nocc, nl, alpha, mean, delta, scale, ref);
        }
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in centered exchange: %s\n", e.what());
        return 2;
    }
    return 0;
}

#ifdef GPU4PYSCF_PVC_EXCHANGE
bool pvc_project_exchange(sycl::queue &, const void *, const void *, const void *, const void *,
                          const int *, float *, uint16_t *, uint16_t *, int, int, int, float, float);
#endif

extern "C" int spk_split_gemm(const sp_k::F *ah, const sp_k::F *al,
                               const sp_k::F *bh, const sp_k::F *bl, const int *meta,
                               float *out, uint16_t *high, uint16_t *low, int n,
                               int nocc, int nl, float alpha, float scale, cudaStream_t stream) {
    try {
#ifdef GPU4PYSCF_PVC_EXCHANGE
        if (pvc_project_exchange(stream, ah, al, bh, bl, meta, out, high, low,
                                 n, nocc, nl, alpha, scale))
            return 0;
#endif
        if (!low) {
            sp_k::multiply<true, true>(stream, ah, al, bh, bl, meta, nullptr,
                                       n, nocc, nl, alpha, high, nullptr, scale);
        } else if (out) {
            sp_k::multiply<false, true, true>(stream, ah, al, bh, bl, meta, out,
                                              n, nocc, nl, alpha, high, low, scale);
        } else {
            sp_k::multiply<false, true>(stream, ah, al, bh, bl, meta, nullptr,
                                        n, nocc, nl, alpha, high, low, scale);
        }
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in split exchange: %s\n", e.what());
        return 2;
    }
    return 0;
}

extern "C" int spk_coarse_gemm(const sp_k::F *ah, const sp_k::F *bh,
                               const int *meta, float *out, int n, int nocc,
                               int nl, float alpha, cudaStream_t stream) {
    try {
        sp_k::multiply<true>(stream, ah, nullptr, bh, nullptr, meta, out, n, nocc, nl, alpha);
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in coarse exchange: %s\n", e.what());
        return 2;
    }
    return 0;
}

namespace sparse_w {
namespace jm = sycl::ext::oneapi::experimental::matrix;
namespace jmi = sycl::ext::intel::experimental::matrix;
using BF = sycl::ext::oneapi::bfloat16;
using SG = sycl::sub_group;

// tmp[k,occ,j] -> transpose + split + pair-pack for the XMX B operand.
// The low and high parts have shape [j, occ/2, dk, 2], with zeros at
// the tail of the occupied and auxiliary dimensions.
__global__ static void transform(const float *tmp, uint32_t *hi, uint32_t *lo, int nao, int occ,
                                 int padded, int dk, int pitch) {
    setup_context();
    int oi = blockIdx_z * 2;
    int j0 = blockIdx_x * 32;
    int k0 = blockIdx_y * 32;
    int tx = threadIdx_x;
    int ty = threadIdx_y;
    DECLARE_SHARED(uint32_t, h, [32][33]);
    DECLARE_SHARED(uint32_t, l, [32][33]);
#pragma unroll
    for (int y = ty; y < 32; y += 8) {
        int j = j0 + tx, k = k0 + y;
        float v0 = 0, v1 = 0;
        if (j < nao && k < dk && oi < occ) {
            size_t off = ((size_t)k * occ + oi) * nao + j;
            v0 = tmp[off];
            if (oi + 1 < occ) {
                v1 = tmp[off + nao];
            }
        }
        uint16_t h0, h1, l0, l1;
        _split_f32_to_bf16_pair(v0, h0, l0);
        _split_f32_to_bf16_pair(v1, h1, l1);
        h[y][tx] = (uint32_t(h1) << 16) | h0;
        l[y][tx] = (uint32_t(l1) << 16) | l0;
    }
    __syncthreads();
#pragma unroll
    for (int y = ty; y < 32; y += 8) {
        int j = j0 + y, k = k0 + tx;
        if (j < nao && k < pitch) {
            size_t off = (((size_t)j * padded + oi) / 2) * pitch + k;
            hi[off] = h[tx][y];
            lo[off] = l[tx][y];
        }
    }
}

template <class T> inline auto global_ptr(const T *p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(p);
}

// Each subgroup contracts 32 rows of C with 64 auxiliaries at one
// fixed AO j. Only indices requested by the derivative integrals are
// scattered. The output pitch covers the entire current Rys batch.
static void compute(sycl::queue &q, const BF *ah, const BF *al, const BF *bh, const BF *bl,
                    double *out, const int *ij, const int *addr, int ngroup, int padded, int dk,
                    int pitch, int stride, float alpha) {
    constexpr int R = 4, C = 4, M = 8 * R, N = 16 * C;
    constexpr int SGs = 4;
    int nt = pitch / N;
    int nsub = ngroup * nt;
    sycl::nd_range<1> range{sycl::range<1>((nsub + SGs - 1) / SGs * SGs * 16),
                            sycl::range<1>(16 * SGs)};
    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        int u = item.get_global_linear_id() / 16;
        if (u >= nsub) {
            return;
        }
        auto sg = item.get_sub_group();
        int job = u % ngroup;
        int ct = u / ngroup;
        int j = ij[2 * job + 1], i = ij[2 * job];
        int k0 = ct * N;
        jm::joint_matrix<SG, BF, jm::use::a, 8, 16, jm::layout::row_major> a[R], da[R];
        jm::joint_matrix<SG, BF, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b[C], db[C];
        jm::joint_matrix<SG, float, jm::use::accumulator, 8, 16> sum[R][C];
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int c = 0; c < C; c++)
                jm::joint_matrix_fill(sg, sum[r][c], 0.f);
        }
#pragma unroll 1
        for (int o = 0; o < padded; o += 16) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                size_t off = (i + r * 8) * padded + o;
                jm::joint_matrix_load(sg, a[r], global_ptr(ah + off), padded);
                jm::joint_matrix_load(sg, da[r], global_ptr(al + off), padded);
            }
#pragma unroll
            for (int c = 0; c < C; c++) {
                size_t off = ((size_t)j * padded + o) * pitch + 2 * (k0 + c * 16);
                jm::joint_matrix_load(sg, b[c], global_ptr(bh + off), pitch * 2);
                jm::joint_matrix_load(sg, db[c], global_ptr(bl + off), pitch * 2);
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    jm::joint_matrix_mad(sg, sum[r][c], a[r], b[c], sum[r][c]);
                    jm::joint_matrix_mad(sg, sum[r][c], da[r], b[c], sum[r][c]);
                    jm::joint_matrix_mad(sg, sum[r][c], a[r], db[c], sum[r][c]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int c = 0; c < C; c++) {
                // Reconstruct a*b + da*b + a*db using FP32 accumulation.
                jmi::joint_matrix_apply(sg, sum[r][c], [=](float &v, size_t row, size_t col) {
                    int loc = addr[job * M + r * 8 + row];
                    int k = k0 + c * 16 + col;
                    if (loc >= 0 && k < dk)
                        out[size_t(loc) * stride + k] = double(alpha * v);
                });
            }
        }
    });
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
                               _split_f32_to_bf16_pair(v, hi, lo);
                               tile[r * 17 + x] = hi | (uint32_t(lo) << 16);
                           }
                           it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                           for (int a = 0; a < 4; ++a) {
                               int t = id + a * 256, r = t % 128, x = t / 128;
                               uint32_t u = tile[r * 17 + x * 2], v = tile[r * 17 + x * 2 + 1];
                               int off = ((m + (r / 64)) * (p / 2) + x0 / 2 + x) * 64 + r % 64;
                               high[off] = (u & 0xffffu) | (v << 16);
                               low[off] = (u >> 16) | (v & 0xffff0000u);
                           }
                       });
    });
}
// Compute T[j,m,L] = sum_x C[j,x] D[L,m,x] from split BF16
// factors. The 64-column tile covers two occupied states and
// 32 auxiliaries. Write T directly as the packed B operand of
// the second sparse projection, rounded only after the sum.
static void project(sycl::queue &q, const BF *ah, const BF *al, const BF *bh, const BF *bl,
                    uint16_t *out_hi, uint16_t *out_lo, int n, int p) {
    constexpr int R = 4, Nsg = 4, M = 8 * R, C = 4;
    int mt = (n + M - 1) / M, total = mt * p;
    q.parallel_for(
        sycl::nd_range<1>((total + Nsg - 1) / Nsg * Nsg * 16, Nsg * 16),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            int w = item.get_global_linear_id() / 16;
            if (w >= total) return;
            auto sg = item.get_sub_group();
            int m = w / mt, i0 = (w % mt) * M;
            jm::joint_matrix<SG, BF, jm::use::a, 8, 16, jm::layout::row_major> a[R], da[R];
            jm::joint_matrix<SG, BF, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b[C],
                db[C];
            jm::joint_matrix<SG, float, jm::use::accumulator, 8, 16> acc[R][C];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    jm::joint_matrix_fill(sg, acc[r][c], 0.f);
                }
            }
#pragma unroll 1
            for (int x = 0; x < p; x += 16) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int ix = (i0 + r * 8) * p + x;
                    jm::joint_matrix_load(sg, a[r], global_ptr(ah + ix), p);
                    jm::joint_matrix_load(sg, da[r], global_ptr(al + ix), p);
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    int ix = (m * p + x) * 64 + 32 * c;
                    jm::joint_matrix_load(sg, b[c], global_ptr(bh + ix), 128);
                    jm::joint_matrix_load(sg, db[c], global_ptr(bl + ix), 128);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int c = 0; c < C; ++c) {
                        jm::joint_matrix_mad(sg, acc[r][c], a[r], b[c], acc[r][c]);
                        jm::joint_matrix_mad(sg, acc[r][c], da[r], b[c], acc[r][c]);
                        jm::joint_matrix_mad(sg, acc[r][c], a[r], db[c], acc[r][c]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    jmi::joint_matrix_apply(sg, acc[r][c], [=](float &v, size_t row, size_t col) {
                        int i = i0 + 8 * r + row;
                        if (i < n) {
                            uint16_t hi, l;
                            _split_f32_to_bf16_pair(v, hi, l);
                            size_t off = (size_t(i) * p + m) * 64 + (16 * c) + col;
                            out_hi[off] = hi;
                            out_lo[off] = l;
                        }
                    });
                }
            }
        });
}
} // namespace sparse_w

// Padded C has a multiple of 32 rows and p columns. The two scratch
// arrays hold 64*p*p halfwords each. Each output needs n*64*p.
extern "C" int sycl_spgrad_project(const sparse_w::BF *ah, const sparse_w::BF *al, const float *d,
                                   uint32_t *th, uint32_t *tl, uint16_t *hi, uint16_t *lo, int n,
                                   int o, int p, int k, cudaStream_t stream) {
    if (!ah || !al || !d || !th || !tl || !hi || !lo || n < 1 || n > 8192 || o < 1 || o > 1024 ||
        p != (o + 15) / 16 * 16 || k < 1 || k > 64)
        return 1;
    try {
        if (!stream.is_in_order()) return 1;
        sparse_w::pack_density(stream, d, th, tl, o, k, p);
        auto bh = reinterpret_cast<const sparse_w::BF *>(th);
        auto bl = reinterpret_cast<const sparse_w::BF *>(tl);
        sparse_w::project(stream, ah, al, bh, bl, hi, lo, n, p);
    } catch (const sycl::exception &ex) {
        fprintf(stderr, "SYCL error in exchange gradient projection: %s\n", ex.what());
        return 2;
    }
    return 0;
}

extern "C" int sycl_spgrad_transform(const float *tmp, uint32_t *hi, uint32_t *lo, int nao,
                                     int nocc, int padded, int dk, int pitch, cudaStream_t stream) {
    auto blocks = make_grid((nao + 31) / 32, (pitch + 31) / 32, padded / 2);
    auto threads = make_block(32, 8);
    LAUNCH_KERNEL(sparse_w::transform, blocks, threads, 0, stream, tmp, hi, lo, nao, nocc, padded,
                  dk, pitch);
    return cudaGetLastError() != cudaSuccess;
}
extern "C" int sycl_spgrad(const sparse_w::BF *ah, const sparse_w::BF *al, const sparse_w::BF *bh,
                           const sparse_w::BF *bl, double *out, const int *ij, const int *addr,
                           int ngroup, int padded, int dk, int pitch, int stride, float alpha,
                           cudaStream_t stream) {
    try {
        sparse_w::compute(stream, ah, al, bh, bl, out, ij, addr, ngroup, padded, dk, pitch, stride,
                          alpha);
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in exchange gradient: %s\n", e.what());
        return 2;
    }
    return 0;
}

// Compute the row weights used to rank auxiliary functions in the coarse
// exchange predictor. A stored scale of one marks an all-zero block.
// Reduce in FP64 without materializing the full squared scale tensor.
extern "C" int spk_row_weights(const float *scales, double *weights, int rows, int pitch,
                               cudaStream_t stream) {
    if (!scales || !weights || rows < 1 || pitch < 1) return 1;
    try {
        constexpr int threads = 256;
        sycl::nd_range<1> range{sycl::range<1>(size_t(rows) * threads), sycl::range<1>(threads)};
        stream.parallel_for(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int row = it.get_group(0), lane = it.get_local_linear_id();
            const float *s = scales + size_t(row) * pitch;
            double sum = 0.;
            for (size_t j = lane; j < size_t(pitch); j += threads) {
                double v = s[j];
                if (v != 1.) sum = sycl::fma(v, v, sum);
            }
            double total = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<double>());
            if (!lane) weights[row] = total;
        });
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in exchange row weights: %s\n", e.what());
        return 2;
    }
    return 0;
}

// A panel of the occupied projection has shape (nao, naux, nocc).
// The matrix units produce the correction in (nao, nocc, 64) order.
// Transpose in local memory and add to the FP64 reference in one pass.
// Only the last panel can have fewer than 64 auxiliary functions.
extern "C" int spk_add_projection(const double *reference, const float *delta, double *out,
                                  int nao, int nocc, int naux, cudaStream_t stream) {
    if (!reference || !delta || !out || nao < 1 || nocc < 1 || nocc > nao || naux < 1 ||
        naux > 64 || size_t(nao) * nocc > 0x7fffffff / 64)
        return 1;
    try {
        constexpr int tile = 32, threads = 256;
        int chunks = (nocc + tile - 1) / tile;
        sycl::nd_range<1> range{sycl::range<1>(size_t(nao) * chunks * threads),
                                sycl::range<1>(threads)};
        stream.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> buffer(64 * (tile + 1), h);
            h.parallel_for(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int i = it.get_group(0) / chunks, j = it.get_group(0) % chunks * tile;
                int lane = it.get_local_linear_id();
#pragma unroll
                for (int k = 0; k < tile * 64; k += threads) {
                    int o = (lane + k) / 64, l = (lane + k) % 64;
                    buffer[l * (tile + 1) + o] =
                        j + o < nocc ? delta[(i * nocc + j + o) * 64 + l] : 0.f;
                }
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int k = 0; k < tile * 64; k += threads) {
                    int l = (lane + k) / tile, o = (lane + k) % tile;
                    if (j + o < nocc && l < naux) {
                        int p = (i * naux + l) * nocc + j + o;
                        out[p] = reference[p] + double(buffer[l * (tile + 1) + o]);
                    }
                }
            });
        });
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in occupied projection update: %s\n", e.what());
        return 2;
    }
    return 0;
}
