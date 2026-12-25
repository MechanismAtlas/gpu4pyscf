/*
 * Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "gpu_compat.h"
#ifdef USE_SYCL
#include <limits>
#include "wb97mv.cuh"
#endif

#define THREADS         16
#define RBLKSIZE        16
// Decode one full PVC subgroup of auxiliary rows per pair.
#ifdef USE_SYCL
#define FP16_RBLKSIZE   32
#else
#define FP16_RBLKSIZE   RBLKSIZE
#endif
#define CBLKSIZE        64
#define STRIDE          4
#define OF_COMPLEX      2

__global__ static
void _pack_tril(double *a_tril, double *a, size_t n, int counts)
{
    setup_context();
    size_t j = global_x;
    size_t i = global_y;

    if (i >= n || j >= n || i < j) {
        return;
    }
    size_t stride = ((n + 1) * n) / 2;
    size_t ptr = i*(i+1)/2 + j;
    size_t nao2 = n * n;
    for (int p = 0; p < counts; ++p) {
        a_tril[ptr + p*stride] = a[p*nao2 + i*n + j];
    }
}

__global__ static
void _unpack_tril(double *eri_tril, double *eri, size_t nao, int counts)
{
    setup_context();
    size_t j = global_x;
    size_t i = global_y;
    if (i >= nao || j >= nao || i < j) {
        return;
    }
    size_t stride = ((nao + 1) * nao) / 2;
    size_t ptr = i*(i+1)/2 + j;
    size_t nao2 = nao * nao;
    for (int p = 0; p < counts; ++p) {
        eri[p*nao2 + i*nao + j] = eri_tril[ptr + p*stride];
    }
}

__global__ static
void _dfill_triu(double *eri, size_t nao, int counts, int hermi)
{
    setup_context();
    int j = global_x;
    int i = global_y;
    if (i >= nao || j >= nao || i >= j) {
        return;
    }
    size_t nao2 = nao * nao;
    for (int p = 0; p < counts; ++p) {
        size_t off = p * nao2;
        if (hermi == 1) {
            eri[off + i*nao + j] = eri[off + j*nao + i];
        } else if (hermi == 2) {
            eri[off + i*nao + j] = -eri[off + j*nao + i];
        }
    }
}

__global__ static
void _zfill_triu(double *eri, size_t nao, int counts, int hermi)
{
    setup_context();
    int j = global_x;
    int i = global_y;
    if (i >= nao || j >= nao || i >= j) {
        return;
    }
    size_t nao2 = nao * nao * OF_COMPLEX;
    size_t ij = (i * nao + j) * OF_COMPLEX;
    size_t ji = (j * nao + i) * OF_COMPLEX;
    for (int p = 0; p < counts; ++p) {
        size_t off = p * nao2;
        if (hermi == 1) {
            eri[off + ij + 0] =  eri[off + ji + 0];
            eri[off + ij + 1] = -eri[off + ji + 1];
        } else if (hermi == 2) {
            eri[off + ij + 0] = -eri[off + ji + 0];
            eri[off + ij + 1] =  eri[off + ji + 1];
        }
    }
}

__global__ static
void decompress_kernel(double *out, size_t out_stride,
                       double *cderi, int *pair_idx, int npairs, int nao,
                       size_t naux, int aux0, int aux1)
{
    setup_context();
    int thread_id = threadIdx_x;
    int threads = blockDim_x;
    int batch_id = blockIdx_x;
    int dcol = aux1 - aux0;
    int pair0 = batch_id * RBLKSIZE;
    int pair1 = min(pair0 + RBLKSIZE, npairs);
    for (int pair_id = pair0; pair_id < pair1; ++pair_id) {
        int ij = pair_idx[pair_id];
        int i = ij / nao;
        int j = ij - nao * i;
        double *inp = cderi + pair_id * naux + aux0;
        double *out_ij = out + ij * out_stride;
        double *out_ji = out + (j * nao + i) * out_stride;
        for (int k = thread_id; k < dcol; k += threads) {
            double s = inp[k];
            out_ij[k] = s;
            if (i != j) {
                out_ji[k] = s;
            }
        }
    }
}

__global__ static
void d_t_kernel(double *out, size_t out_stride,
                double *cderi, int *pair_idx, int npairs, int nao,
                int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nao = nao;

    DECLARE_SHARED(double, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            buf[k][tx] = cderi[(aux0+aux_start+k)*Npairs+pair_start+tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            double s = buf[aux_id][k];
            out[(i*Nao+j)*out_stride+aux_start+aux_id] = s;
            if (fill_triu && i != j) {
                out[(j*Nao+i)*out_stride+aux_start+aux_id] = s;
            }
        }
    }
}


__global__ static
void z_d_t_kernel(double2 *out, size_t out_stride,
                  double2 *cderi, int *pair_idx, int npairs, int nao,
                  int aux0, int aux1)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nao = nao;

    DECLARE_SHARED(double2, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            buf[k][tx] = cderi[(aux0+aux_start+k)*Npairs+pair_start+tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            double2 s = buf[aux_id][k];
            out[(i*Nao+j)*out_stride+aux_start+aux_id] = s;
        }
    }
}

__global__ static
void d_t_kernel_f32_to_f32(float *out, size_t out_stride,
                           float *cderi, int *pair_idx, int npairs, int nao,
                           int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            buf[k][tx] = cderi[(aux0+aux_start+k)*Npairs+pair_start+tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            float s = buf[aux_id][k];
            out[(i*Nao+j)*out_stride+aux_start+aux_id] = s;
            if (fill_triu && i != j) {
                out[(j*Nao+i)*out_stride+aux_start+aux_id] = s;
            }
        }
    }
}


__global__ static
void d_t_kernel_f32_to_f64(double *out, size_t out_stride,
                           float *cderi, int *pair_idx, int npairs, int nao,
                           int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            buf[k][tx] = cderi[(aux0+aux_start+k)*Npairs+pair_start+tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            double s = (double)buf[aux_id][k];
            out[(i*Nao+j)*out_stride+aux_start+aux_id] = s;
            if (fill_triu && i != j) {
                out[(j*Nao+i)*out_stride+aux_start+aux_id] = s;
            }
        }
    }
}

#ifdef USE_SYCL
// Read adjacent auxiliary indices. Each lane computes one complete
// scale group before the workgroup transposes the packed values in
// local memory. The scale gives each row an odd pitch in 32-bit words.
template<int width>
__global__ static
void quantize_transpose_i16(int16_t *q, float *scales, const double *src,
                            int stride, int aux_off, int naux, int npairs,
                            int nscale, int b0, int nb, int start, int nsrc)
{
    setup_context();
    static_assert(width == 4 || width == 16);
    constexpr int groups = CBLKSIZE / width;
    constexpr int cols = width == 4 ? 16 : 32;
    constexpr int rows = 256 / cols;
    constexpr int threads = cols * rows;
    constexpr int words = width / 2;
    DECLARE_SHARED(uint32_t, tile, [threads][words + 1]);
    int t = threadIdx_x;
    int aux0 = blockIdx_x * cols;
    int group0 = blockIdx_y * rows;
    int l = aux0 + t % cols;
    int g = group0 + t / cols;
    int pair = b0 * CBLKSIZE + g * width;
    int row = start + g * width;
    double values[width], mx = 0.;
#pragma unroll
    for (int i = 0; i < width; ++i) {
        double v = 0.;
        if (l < naux && g < groups * nb && pair + i < npairs && row + i < nsrc)
            v = src[size_t(row + i) * stride + aux_off + l];
        values[i] = v;
        mx = sycl::fmax(mx, sycl::fabs(v));
    }
    float scale = mx > 0. ? float(mx / 32767.) : 1.f;
    double inv = mx > 0. ? 1. / double(scale) : 0.;
    sycl::vec<int16_t, width> a;
#pragma unroll
    for (int i = 0; i < width; ++i) {
        double z = values[i] * inv;
        int d = int(z + (z >= 0. ? .5 : -.5));
        a[i] = int16_t(sycl::max(-32767, sycl::min(32767, d)));
    }
#pragma unroll
    for (int i = 0; i < words; ++i)
        tile[t][i] = uint16_t(a[2*i]) | (uint32_t(uint16_t(a[2*i+1])) << 16);
    tile[t][words] = sycl::bit_cast<uint32_t>(scale);
    __syncthreads();

    l = aux0 + t / rows;
    g = group0 + t % rows;
    if (l < naux && g < groups * nb) {
        int s = (t % rows) * cols + t / rows;
        scales[size_t(l) * nscale + groups*b0 + g] = sycl::bit_cast<float>(tile[s][words]);
        if constexpr (width == 4) {
            int p = b0 * CBLKSIZE + g * width;
            if (p >= npairs) return;
            auto out = q + size_t(l) * npairs + p;
            sycl::vec<uint32_t, 2> pair(tile[s][0], tile[s][1]);
            auto values = pair.template as<sycl::vec<int16_t, 4>>();
            // A slice or an odd row stride can leave the first pair unaligned.
            if ((reinterpret_cast<uintptr_t>(out) & 7) == 0 && p + 4 <= npairs) {
                *reinterpret_cast<sycl::vec<int16_t, 4>*>(out) = values;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (p + i < npairs) out[i] = values[i];
            }
        }
    }
    if constexpr (width == 16) {
#pragma unroll
        for (int i = 0; i < words; ++i) {
            int k = t + i * threads;
            int x = k / 8 % rows, y = k / (8 * rows);
            int offset = k % 8;
            uint32_t word = tile[x * cols + y][offset];
            int p = b0 * CBLKSIZE + (group0 + x) * 16 + 2 * offset;
            if (aux0 + y < naux && group0 + x < groups * nb && p < npairs) {
                // A row may have an odd number of pairs.
                auto out = q + size_t(aux0 + y) * npairs + p;
                out[0] = int16_t(word);
                if (p + 1 < npairs) out[1] = int16_t(word >> 16);
            }
        }
    }
}
#endif

__global__ static
void quantize_f64_to_i16_blk_kernel(int16_t *q_out, float *scales_out,
                                    const double *src, size_t src_stride,
                                    int aux_off, int naux_d,
                                    size_t npairs_total, size_t nblk_total,
                                    int b0, int nblk_batch, int p_src_off,
                                    int p_src_len)
{
    setup_context();
    int bx = blockIdx_x;   // 0 .. nblk_batch-1
    int L  = blockIdx_y;   // 0 .. naux_d-1
    int tx = threadIdx_x;  // 0 .. CBLKSIZE-1 (64)
    if (bx >= nblk_batch || L >= naux_d) return;

    int b_global = b0 + bx;
    int p_local = p_src_off + bx * CBLKSIZE + tx;
    size_t p_global = (size_t)b_global * CBLKSIZE + tx;
    double val = 0.0;
    bool valid = (p_local >= 0 && p_local < p_src_len && p_global < npairs_total);
    if (valid) {
        val = src[(size_t)p_local * src_stride + (size_t)(aux_off + L)];
    }

    // Scale rows have one, four or sixteen entries per physical block.
    size_t blocks = (npairs_total + CBLKSIZE - 1) / CBLKSIZE;
    int groups = nblk_total == blocks ? 1 : (nblk_total == 4 * blocks ? 4 : 16);
    int width = CBLKSIZE / groups;
    int group = tx / width;
    int lane = tx % width;
    DECLARE_SHARED(double, smax, [CBLKSIZE]);
    smax[tx] = fabs(val);
    __syncthreads();
    for (int s = width >> 1; s > 0; s >>= 1) {
        if (lane < s) {
            double o = smax[tx + s];
            if (o > smax[tx]) smax[tx] = o;
        }
        __syncthreads();
    }
    double max_abs = smax[group * width];
    float sc = (max_abs > 0.0) ? (float)(max_abs / 32767.0) : 1.0f;
    double inv_sc = (max_abs > 0.0) ? (1.0 / (double)sc) : 0.0;
    if (lane == 0) {
        scales_out[(size_t)L * nblk_total + (size_t)b_global * groups + group] = sc;
    }
    if (valid) {
        double scaled = val * inv_sc;
        int iv = (int)(scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5));
        if (iv > 32767) iv = 32767;
        if (iv < -32767) iv = -32767;
        q_out[(size_t)L * npairs_total + p_global] = (int16_t)iv;
    }
}

__device__ static inline size_t scale_index(size_t npairs, size_t nblk, int bx, int tx)
{
    size_t blocks = (npairs + CBLKSIZE - 1) / CBLKSIZE;
    if (nblk == blocks) return bx;
    if (nblk == 4 * blocks) return bx * 4 + tx / 16;
    return bx * 16 + tx / 4;
}

__global__ static
void d_t_kernel_i16_blk_to_f64(double *out, size_t out_stride,
                               const int16_t *cderi, const float *scales,
                               int *pair_idx, int npairs, int nblk, int nao,
                               int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nblk = nblk;
    size_t Nao = nao;

    DECLARE_SHARED(double, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            size_t row = (size_t)(aux0 + aux_start + k);
            double sc = (double)scales[row * Nblk + scale_index(Npairs, Nblk, bx, tx)];
            buf[k][tx] = sc * (double)cderi[row * Npairs + pair_start + tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            double s = buf[aux_id][k];
            out[(i*Nao+j)*out_stride+aux_start+aux_id] = s;
            if (fill_triu && i != j) {
                out[(j*Nao+i)*out_stride+aux_start+aux_id] = s;
            }
        }
    }
}

__global__ static
void d_t_kernel_i16_blk_to_f32(float *out, size_t out_stride,
                               const int16_t *cderi, const float *scales,
                               int *pair_idx, int npairs, int nblk, int nao,
                               int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nblk = nblk;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            size_t row = (size_t)(aux0 + aux_start + k);
            float sc = scales[row * Nblk + scale_index(Npairs, Nblk, bx, tx)];
            buf[k][tx] = sc * (float)cderi[row * Npairs + pair_start + tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            float s = buf[aux_id][k];
            out[(i*Nao+j)*out_stride+aux_start+aux_id] = s;
            if (fill_triu && i != j) {
                out[(j*Nao+i)*out_stride+aux_start+aux_id] = s;
            }
        }
    }
}

__device__ static inline float _round_f32_to_tf32(float x)
{
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t exp = v.u & 0x7F800000u;
    if (exp == 0x7F800000u || exp == 0u) return x;
    // Round-to-nearest-even to 10-bit TF32 mantissa (drop low 13 bits)
    uint32_t lsb = (v.u >> 13) & 1u;
    v.u = (v.u + 0x0FFFu + lsb) & 0xFFFFE000u;
    return v.f;
}

__global__ static
void split_f32_to_tf32_pair_kernel(float *hi, float *lo, const float *src, size_t n)
{
    setup_context();
    size_t idx = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    size_t stride = (size_t)gridDim_x * blockDim_x;
    for (size_t i = idx; i < n; i += stride) {
        float x = src[i];
        float h = _round_f32_to_tf32(x);
        hi[i] = h;
        lo[i] = x - h;
    }
}

__global__ static
void d_t_kernel_f32_to_tf32_pair(float *out_hi, float *out_lo, size_t out_stride,
                                 const float *cderi, const int *pair_idx, int npairs, int nao,
                                 int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            buf[k][tx] = cderi[(size_t)(aux0+aux_start+k)*Npairs+pair_start+tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            float s = buf[aux_id][k];
            float h = _round_f32_to_tf32(s);
            float l = s - h;
            size_t off_ij = (i*Nao+j)*out_stride+aux_start+aux_id;
            out_hi[off_ij] = h;
            out_lo[off_ij] = l;
            if (fill_triu && i != j) {
                size_t off_ji = (j*Nao+i)*out_stride+aux_start+aux_id;
                out_hi[off_ji] = h;
                out_lo[off_ji] = l;
            }
        }
    }
}

__global__ static
void d_t_kernel_i16_blk_to_tf32_pair(float *out_hi, float *out_lo, size_t out_stride,
                                     const int16_t *cderi, const float *scales,
                                     const int *pair_idx, int npairs, int nblk, int nao,
                                     int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nblk = nblk;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            size_t row = (size_t)(aux0 + aux_start + k);
            float sc = scales[row * Nblk + scale_index(Npairs, Nblk, bx, tx)];
            buf[k][tx] = sc * (float)cderi[row * Npairs + pair_start + tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            float s = buf[aux_id][k];
            float h = _round_f32_to_tf32(s);
            float l = s - h;
            size_t off_ij = (i*Nao+j)*out_stride+aux_start+aux_id;
            out_hi[off_ij] = h;
            out_lo[off_ij] = l;
            if (fill_triu && i != j) {
                size_t off_ji = (j*Nao+i)*out_stride+aux_start+aux_id;
                out_hi[off_ji] = h;
                out_lo[off_ji] = l;
            }
        }
    }
}

__device__ static inline void _split_f32_to_bf16_pair(float s, uint16_t &h_out, uint16_t &l_out)
{
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
    uint32_t u = sycl::bit_cast<uint32_t>(s);
    uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float hf = sycl::bit_cast<float>(uh);
    float r = s - hf;
    uint32_t ur = sycl::bit_cast<uint32_t>(r);
    uint32_t ul = (ur + 0x7fffu + ((ur >> 16) & 1u)) & 0xffff0000u;
    h_out = static_cast<uint16_t>(uh >> 16);
    l_out = static_cast<uint16_t>(ul >> 16);
#else
    (void)s; h_out = 0; l_out = 0;
#endif
}

__global__ static
void d_t_kernel_f32_to_bf16_pair(uint16_t *out_hi, uint16_t *out_lo, size_t out_stride,
                                 const float *cderi, const int *pair_idx, int npairs, int nao,
                                 int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            buf[k][tx] = cderi[(size_t)(aux0+aux_start+k)*Npairs+pair_start+tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            uint16_t h, l;
            _split_f32_to_bf16_pair(buf[aux_id][k], h, l);
            size_t off_ij = (i*Nao+j)*out_stride+aux_start+aux_id;
            out_hi[off_ij] = h;
            out_lo[off_ij] = l;
            if (fill_triu && i != j) {
                size_t off_ji = (j*Nao+i)*out_stride+aux_start+aux_id;
                out_hi[off_ji] = h;
                out_lo[off_ji] = l;
            }
        }
    }
}

__global__ static
void d_t_kernel_i16_blk_to_bf16_pair(uint16_t *out_hi, uint16_t *out_lo, size_t out_stride,
                                     const int16_t *cderi, const float *scales,
                                     const int *pair_idx, int npairs, int nblk, int nao,
                                     int aux0, int aux1, int fill_triu)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nblk = nblk;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            size_t row = (size_t)(aux0 + aux_start + k);
            float sc = scales[row * Nblk + scale_index(Npairs, Nblk, bx, tx)];
            buf[k][tx] = sc * (float)cderi[row * Npairs + pair_start + tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            uint16_t h, l;
            _split_f32_to_bf16_pair(buf[aux_id][k], h, l);
            size_t off_ij = (i*Nao+j)*out_stride+aux_start+aux_id;
            out_hi[off_ij] = h;
            out_lo[off_ij] = l;
            if (fill_triu && i != j) {
                size_t off_ji = (j*Nao+i)*out_stride+aux_start+aux_id;
                out_hi[off_ji] = h;
                out_lo[off_ji] = l;
            }
        }
    }
}

__global__ static
void split_f32_to_bf16_pair_kernel(uint16_t *hi, uint16_t *lo, const float *src, size_t n)
{
    setup_context();
    size_t idx = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    size_t stride = (size_t)gridDim_x * blockDim_x;
    for (size_t i = idx; i < n; i += stride) {
        uint16_t h, l;
        _split_f32_to_bf16_pair(src[i], h, l);
        hi[i] = h;
        lo[i] = l;
    }
}

__global__ static
void split_f64_to_bf16_pair_kernel(uint16_t *hi, uint16_t *lo, const double *src, size_t n)
{
    setup_context();
    size_t idx = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    size_t stride = (size_t)gridDim_x * blockDim_x;
    for (size_t i = idx; i < n; i += stride) {
        uint16_t h, l;
        _split_f32_to_bf16_pair(static_cast<float>(src[i]), h, l);
        hi[i] = h;
        lo[i] = l;
    }
}

#ifdef USE_SYCL
// Each grid point supplies the scalar product and three tau products.
// For a derivative D and kinetic weight w, split A = D sqrt(abs(w)).
// Multiplying the high part by sign(w) is exact even in BF16. The low
// array on the right is needed only for the scalar product (plane zero).
__global__ static
void mgga_bf16_weights_kernel(uint16_t *hi, uint16_t *lo, uint16_t *ah, uint16_t *al,
                              const double *ao, const double *wv, int nao, int ng)
{
    setup_context();
    const int g = blockIdx_x * blockDim_x + threadIdx_x;
    if (g >= ng) return;
    const size_t idx = (size_t)blockIdx_y * ng + g;
    const size_t n = (size_t)nao * ng;
    const double x0 = ao[idx];
    double w = x0 * wv[g];
    uint16_t h, l;
    _split_f32_to_bf16_pair(static_cast<float>(x0), h, l);
    ah[idx] = h;
    al[idx] = l;
    const double tau = wv[4*ng+g];
    const double root = sycl::sqrt(fabs(tau));
    const uint16_t sign = tau < 0 ? 0x8000 : 0;
    for (int k = 1; k < 4; ++k) {
        const size_t i = k*n + idx;
        const double a = ao[i];
        w += a * wv[k*ng+g];
        _split_f32_to_bf16_pair(static_cast<float>(a*root), h, l);
        ah[i] = h;
        al[i] = l;
        hi[i] = h ^ sign;
    }
    _split_f32_to_bf16_pair(static_cast<float>(w), h, l);
    hi[idx] = h;
    lo[idx] = l;
}

// Two adjacent grid points share a load. Four consecutive AO rows reuse
// all five weights and the square roots of the two kinetic weights.
// Keep the signed high and residual planes in the scalar kernel's layout.
static int mgga_bf16_pairs(uint16_t *hi, uint16_t *lo, uint16_t *ah, uint16_t *al,
                           const double *ao, const double *wv, int nao, int ng,
                           sycl::queue &queue)
{
    constexpr int group_size = 128, rows = 4;
    const int width = ng / 2;
    const int plane = nao * width;
    const int groups = (width + group_size - 1) / group_size;
    const size_t blocks = size_t(groups) * ((nao + rows - 1) / rows);
    using Pair = sycl::vec<double, 2>;
    using Bits = sycl::vec<uint16_t, 2>;
    try {
        sycl::nd_range<1> range{sycl::range<1>(blocks * group_size),
                                sycl::range<1>(group_size)};
        queue.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            int block = item.get_group_linear_id();
            int column = (block % groups) * group_size + item.get_local_linear_id();
            if (column >= width) return;
            int first = (block / groups) * rows;
            auto load = [](const double *p, int index) {
                Pair v;
                v.load(index, p);
                return v;
            };
            auto split = [](Pair v, Bits &h, Bits &l) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint16_t high, low;
                    _split_f32_to_bf16_pair(static_cast<float>(v[j]), high, low);
                    h[j] = high;
                    l[j] = low;
                }
            };
            Pair w[4], root = load(wv, 4 * width + column);
            Bits sign;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                sign[j] = root[j] < 0 ? 0x8000 : 0;
                root[j] = sycl::sqrt(sycl::fabs(root[j]));
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) w[k] = load(wv, k * width + column);
#pragma unroll 1
            for (int row = first; row < first + rows && row < nao; ++row) {
                int pos = row * width + column;
                Pair a = load(ao, pos), sum = a * w[0];
                Bits h, l;
                split(a, h, l);
                h.store(pos, ah);
                l.store(pos, al);
#pragma unroll
                for (int k = 1; k < 4; ++k) {
                    int i = pos + k * plane;
                    a = load(ao, i);
                    sum += a * w[k];
                    split(a * root, h, l);
                    h.store(i, ah);
                    l.store(i, al);
                    Bits signed_high = h ^ sign;
                    signed_high.store(i, hi);
                }
                split(sum, h, l);
                h.store(pos, hi);
                l.store(pos, lo);
            }
        });
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in MGGA weight packing: %s\n", e.what());
        return 1;
    }
    return 0;
}
#endif

#define FP16_LO_SCALE 1024.0f

__device__ static inline void _split_f32_to_fp16_pair_scaled(
    float s, float pre_scale, uint16_t &h_out, uint16_t &l_out)
{
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
    float xs = s * pre_scale;
    sycl::half hh = static_cast<sycl::half>(xs);
    uint16_t bits = sycl::bit_cast<uint16_t>(hh);
    // Exact 5-op branchless IEEE FP16->FP32 bit-decode: prevents IGC from
    // folding xs - float(half(xs)) away and keeps 22-bit mantissa accuracy.
    uint32_t em = static_cast<uint32_t>(bits & 0x7FFFu);
    uint32_t fbits = (em >= 0x0400u)
        ? ((static_cast<uint32_t>(bits & 0x8000u) << 16) | ((em + (112u << 10)) << 13))
        : 0u;
    float hf = sycl::bit_cast<float>(fbits);
    h_out = (em >= 0x0400u) ? bits : static_cast<uint16_t>(0u);
    float r = (xs - hf) * FP16_LO_SCALE;
    l_out = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(r));
#else
    (void)s; (void)pre_scale; h_out = 0; l_out = 0;
#endif
}

__global__ static
void d_t_kernel_f32_to_fp16_pair(uint16_t *out_hi, uint16_t *out_lo, size_t out_stride,
                                 const float *cderi, const int *pair_idx, int npairs, int nao,
                                 int aux0, int aux1, int fill_triu, float pre_scale)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(RBLKSIZE, daux-aux_start); k += STRIDE) {
            buf[k][tx] = cderi[(size_t)(aux0+aux_start+k)*Npairs+pair_start+tx];
        }
    }
    __syncthreads();
    int stride = threads / RBLKSIZE;
    int pair_id = thread_id / RBLKSIZE;
    int aux_id = thread_id % RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            uint16_t h, l;
            _split_f32_to_fp16_pair_scaled(buf[aux_id][k], pre_scale, h, l);
            size_t off_ij = (i*Nao+j)*out_stride+aux_start+aux_id;
            out_hi[off_ij] = h;
            out_lo[off_ij] = l;
            if (fill_triu && i != j) {
                size_t off_ji = (j*Nao+i)*out_stride+aux_start+aux_id;
                out_hi[off_ji] = h;
                out_lo[off_ji] = l;
            }
        }
    }
}

__global__ static
void d_t_kernel_i16_blk_to_fp16_pair(uint16_t *out_hi, uint16_t *out_lo, size_t out_stride,
                                     const int16_t *cderi, const float *scales,
                                     const int *pair_idx, int npairs, int nblk, int nao,
                                     int aux0, int aux1, int fill_triu, float pre_scale)
{
    setup_context();
    int bx = blockIdx_x;
    int by = blockIdx_y;
    int thread_id = threadIdx_x;
    int threads = STRIDE * CBLKSIZE;
    int tx = thread_id % CBLKSIZE;
    int ty = thread_id / CBLKSIZE;
    int aux_start = by * FP16_RBLKSIZE;
    int pair_start = bx * CBLKSIZE;
    int daux = aux1 - aux0;
    size_t Npairs = npairs;
    size_t Nblk = nblk;
    size_t Nao = nao;

    DECLARE_SHARED(float, buf, [FP16_RBLKSIZE][CBLKSIZE+1]);
    if (pair_start+tx < npairs) {
        for (int k = ty; k < min(FP16_RBLKSIZE, daux-aux_start); k += STRIDE) {
            size_t row = (size_t)(aux0 + aux_start + k);
            float sc = scales[row * Nblk + scale_index(Npairs, Nblk, bx, tx)];
            buf[k][tx] = sc * (float)cderi[row * Npairs + pair_start + tx];
        }
    }
    __syncthreads();
    int stride = threads / FP16_RBLKSIZE;
    int pair_id = thread_id / FP16_RBLKSIZE;
    int aux_id = thread_id % FP16_RBLKSIZE;
    if (aux_start+aux_id < daux) {
        for (int k = pair_id; k < min(CBLKSIZE, npairs-pair_start); k += stride) {
            int pair_ij = pair_idx[pair_start+k];
            if (pair_ij < 0) continue;
            int i = pair_ij / nao;
            int j = pair_ij - nao * i;
            uint16_t h, l;
            _split_f32_to_fp16_pair_scaled(buf[aux_id][k], pre_scale, h, l);
            size_t off_ij = (i*Nao+j)*out_stride+aux_start+aux_id;
            out_hi[off_ij] = h;
            out_lo[off_ij] = l;
            if (fill_triu && i != j) {
                size_t off_ji = (j*Nao+i)*out_stride+aux_start+aux_id;
                out_hi[off_ji] = h;
                out_lo[off_ji] = l;
            }
        }
    }
}

__global__ static
void split_f32_to_fp16_pair_kernel(uint16_t *hi, uint16_t *lo, const float *src,
                                   size_t n, float pre_scale)
{
    setup_context();
    size_t idx = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    size_t stride = (size_t)gridDim_x * blockDim_x;
    for (size_t i = idx; i < n; i += stride) {
        uint16_t h, l;
        _split_f32_to_fp16_pair_scaled(src[i], pre_scale, h, l);
        hi[i] = h;
        lo[i] = l;
    }
}

__global__ static
void split_f64_to_fp16_pair_kernel(uint16_t *hi, uint16_t *lo, const double *src,
                                   size_t n, float pre_scale)
{
    setup_context();
    size_t idx = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    size_t stride = (size_t)gridDim_x * blockDim_x;
    for (size_t i = idx; i < n; i += stride) {
        uint16_t h, l;
        _split_f32_to_fp16_pair_scaled(static_cast<float>(src[i]), pre_scale, h, l);
        hi[i] = h;
        lo[i] = l;
    }
}

__global__ static
void split_f64_to_tf32_pair_kernel(float *hi, float *lo, const double *src, size_t n)
{
    setup_context();
    size_t idx = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    size_t stride = (size_t)gridDim_x * blockDim_x;
    for (size_t i = idx; i < n; i += stride) {
        double xd = src[i];
        float xf = (float)xd;
        float h = _round_f32_to_tf32(xf);
        hi[i] = h;
        lo[i] = (float)(xd - (double)h);
    }
}

__global__ static
void cast_transpose_f64_to_f32_into_kernel(float *out, size_t out_stride,
                                           const double *src, size_t src_stride,
                                           size_t p0, int n_p, int aux0, int naux_d)
{
    setup_context();
    // Tile 16 (p) x 64 (aux) read coalesced from src[p, aux0+a], write coalesced to out[a, p0+p]
    int bp = blockIdx_x;
    int ba = blockIdx_y;
    int tid = threadIdx_x;
    int tx = tid % 64;
    int ty = tid / 64; // 0..3
    int p_base = bp * 64;
    int a_base = ba * 16;

    DECLARE_SHARED(float, tile, [16][65]);
    // Load 64 pairs x 16 aux: actually read src[p_base+p, aux0+a_base+a]
    // To coalesce reads along aux (inner dim of src), use tx=0..15 for aux, ty=0..15 for p:
    int a_t = tid & 15;
    int p_t = tid >> 4; // 0..15
    for (int dp = p_t; dp < 64; dp += 16) {
        int p = p_base + dp;
        int a = a_base + a_t;
        if (p < n_p && a < naux_d) {
            tile[a_t][dp] = (float)src[(size_t)p * src_stride + (size_t)(aux0 + a)];
        }
    }
    __syncthreads();
    // Write coalesced along p (inner dim of out[a, p0+p]): tx=0..63 for p, ty=0..3 for a
    int p_out = p_base + tx;
    if (p_out < n_p) {
        for (int da = ty; da < 16; da += 4) {
            int a = a_base + da;
            if (a < naux_d) {
                out[(size_t)a * out_stride + p0 + (size_t)p_out] = tile[da][tx];
            }
        }
    }
}

__global__ static
void copy_slice_f32_2d_kernel(float *out, size_t out_stride,
                              const float *src, size_t src_stride,
                              size_t p0, int n_p, int naux_d)
{
    setup_context();
    int p = blockIdx_x * blockDim_x + threadIdx_x;
    int a = blockIdx_y * blockDim_y + threadIdx_y;
    if (p < n_p && a < naux_d) {
        out[(size_t)a * out_stride + p0 + (size_t)p] = src[(size_t)a * src_stride + (size_t)p];
    }
}

__global__ static
void pack_symmetric_kernel(double *out, size_t out_stride,
                           const double *in, size_t in_stride,
                           const int *pair_idx, int npairs, int nao,
                           int dk, int sym_add)
{
    setup_context();
    int pair_id = blockIdx_x * blockDim_y + threadIdx_y;
    if (pair_id >= npairs) return;
    int ij = pair_idx[pair_id];
    int i = ij / nao;
    int j = ij - nao * i;
    const double *src_ij = in + ((size_t)i * nao + j) * in_stride;
    const double *src_ji = sym_add ? (in + ((size_t)j * nao + i) * in_stride) : src_ij;
    double *dst = out + (size_t)pair_id * out_stride;
    if (sym_add) {
        for (int k = threadIdx_x; k < dk; k += blockDim_x) {
            dst[k] = src_ij[k] + src_ji[k];
        }
    } else {
        for (int k = threadIdx_x; k < dk; k += blockDim_x) {
            dst[k] = src_ij[k];
        }
    }
}

__global__ static
void pack_symmetric_f32_to_f64_kernel(double *out, size_t out_stride,
                                      const float *in, size_t in_stride,
                                      const int *pair_idx, int npairs, int nao,
                                      int dk, int sym_add)
{
    setup_context();
    int pair_id = blockIdx_x * blockDim_y + threadIdx_y;
    if (pair_id >= npairs) return;
    int ij = pair_idx[pair_id];
    int i = ij / nao;
    int j = ij - nao * i;
    const float *src_ij = in + ((size_t)i * nao + j) * in_stride;
    const float *src_ji = sym_add ? (in + ((size_t)j * nao + i) * in_stride) : src_ij;
    double *dst = out + (size_t)pair_id * out_stride;
    if (sym_add) {
        for (int k = threadIdx_x; k < dk; k += blockDim_x) {
            dst[k] = (double)src_ij[k] + (double)src_ji[k];
        }
    } else {
        for (int k = threadIdx_x; k < dk; k += blockDim_x) {
            dst[k] = (double)src_ij[k];
        }
    }
}

__global__ static
void copy_symmetric_kernel(double *a, int *i_addr, int *j_addr, int N1, int N2)
{
    setup_context();
    int k = blockIdx_x;
    size_t i = i_addr[k];
    size_t j = j_addr[k];
    size_t ij = (i * N1 + j) * N2;
    size_t ji = (j * N1 + i) * N2;
    for (int z = threadIdx_x; z < N2; z += blockDim_x) {
        a[ji + z] = a[ij + z];
    }
}

__global__ static
void scatter_add_kernel(double *a, double *b, int *idx, double alpha, int ncol)
{
    setup_context();
    int i = blockIdx_x;
    long long dst_base = (long long)idx[i] * ncol;
    long long src_base = (long long)i      * ncol;
    for (int j = threadIdx_x; j < ncol; j += blockDim_x) {
        a[dst_base + j] += b[src_base + j] * alpha;
    }
}

extern "C" {
int fill_triu(double *a, int n, int counts, int hermi, int dtype, cudaStream_t stream)
{
    int nx = (n + THREADS - 1) / THREADS;
    int ny = (n + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS, THREADS);
    auto blocks = make_grid(nx, ny);
    if (dtype == 1) { // float64
        LAUNCH_KERNEL(_dfill_triu, blocks, threads, 0, stream,
                      a, n, counts, hermi);
    } else {
        LAUNCH_KERNEL(_zfill_triu, blocks, threads, 0, stream,
                      a, n, counts, hermi);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "fill_tril error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int pack_tril(double *a_tril, double *a, int n, int counts, cudaStream_t stream)
{
    int nx = (n + THREADS - 1) / THREADS;
    int ny = (n + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS, THREADS);
    auto blocks = make_grid(nx, ny);
    LAUNCH_KERNEL(_pack_tril, blocks, threads, 0, stream,
                  a_tril, a, n, counts);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "pack_tril error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int unpack_tril(double *eri_tril, double *eri,
                int nao, int counts, int hermi, cudaStream_t stream)
{
    int nx = (nao + THREADS - 1) / THREADS;
    int ny = (nao + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS, THREADS);
    auto blocks = make_grid(nx, ny);
    LAUNCH_KERNEL(_unpack_tril, blocks, threads, 0, stream,
                  eri_tril, eri, nao, counts);
    LAUNCH_KERNEL(_dfill_triu, blocks, threads, 0, stream,
                  eri, nao, counts, hermi);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return 1;
    }
    return 0;
}

int decompress_and_fill(double *out, int out_stride,
                        double *cderi, int *pair_idx, int npairs, int nao,
                        int naux, int aux0, int aux1, cudaStream_t stream)
{
    auto threads = make_block(512);
    auto blocks = make_grid((npairs+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(decompress_kernel, blocks, threads, 0, stream,
                  out, out_stride, cderi, pair_idx, npairs, nao, naux, aux0, aux1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_fill error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose(double *out, int out_stride,
                             double *cderi, int *pair_idx, int npairs, int nao,
                             int aux0, int aux1, int fill_triu, int on_host, cudaStream_t stream)
{
    double *eri_gpu = cderi;
    if (on_host) {
        cudaError_t err = cudaHostGetDevicePointer((void **)&eri_gpu, (void *)cderi, 0);
        if (err != cudaSuccess) {
            fprintf(stderr, "decompress_and_transpose address mapping error %s\n", cudaGetErrorString(err));
            return 1;
        }
    }
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel, blocks, threads, 0, stream,
                  out, out_stride, eri_gpu, pair_idx, npairs, nao, aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int z_decompress_and_transpose(double2 *out, int out_stride,
                               double2 *cderi, int *pair_idx, int npairs, int nao,
                               int aux0, int aux1, int fill_triu, int on_host, cudaStream_t stream)
{
    double2 *eri_gpu = cderi;
    if (on_host) {
        cudaError_t err = cudaHostGetDevicePointer((void **)&eri_gpu, (void *)cderi, 0);
        if (err != cudaSuccess) {
            fprintf(stderr, "decompress_and_transpose address mapping error %s\n", cudaGetErrorString(err));
            return 1;
        }
    }
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(z_d_t_kernel, blocks, threads, 0, stream,
                  out, out_stride, eri_gpu, pair_idx, npairs, nao, aux0, aux1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_f32(float *out, int out_stride,
                                 float *cderi, int *pair_idx, int npairs, int nao,
                                 int aux0, int aux1, int fill_triu, int on_host, cudaStream_t stream)
{
    float *eri_gpu = cderi;
    if (on_host) {
        cudaError_t err = cudaHostGetDevicePointer((void **)&eri_gpu, (void *)cderi, 0);
        if (err != cudaSuccess) {
            fprintf(stderr, "decompress_and_transpose_f32 address mapping error %s\n", cudaGetErrorString(err));
            return 1;
        }
    }
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_f32_to_f32, blocks, threads, 0, stream,
                  out, out_stride, eri_gpu, pair_idx, npairs, nao, aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_f32 error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_f32_to_f64(double *out, int out_stride,
                                        float *cderi, int *pair_idx, int npairs, int nao,
                                        int aux0, int aux1, int fill_triu, int on_host, cudaStream_t stream)
{
    float *eri_gpu = cderi;
    if (on_host) {
        cudaError_t err = cudaHostGetDevicePointer((void **)&eri_gpu, (void *)cderi, 0);
        if (err != cudaSuccess) {
            fprintf(stderr, "decompress_and_transpose_f32_to_f64 address mapping error %s\n", cudaGetErrorString(err));
            return 1;
        }
    }
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_f32_to_f64, blocks, threads, 0, stream,
                  out, out_stride, eri_gpu, pair_idx, npairs, nao, aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_f32_to_f64 error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int quantize_f64_to_i16_blk(int16_t *q_out, float *scales_out,
                            const double *src, int src_stride,
                            int aux_off, int naux_d,
                            int npairs_total, int nblk_total,
                            int b0, int nblk_batch, int p_src_off,
                            int p_src_len, cudaStream_t stream)
{
    if (nblk_batch <= 0 || naux_d <= 0) return 0;
    int n = (npairs_total + CBLKSIZE - 1) / CBLKSIZE;
    if (nblk_total != n && nblk_total != 4 * n && nblk_total != 16 * n)
        return 1;
#ifdef USE_SYCL
    // For partial source ranges preserve the legacy masked stores.
    if (p_src_off >= 0 && p_src_len - p_src_off >=
        sycl::min(nblk_batch * CBLKSIZE, npairs_total - b0 * CBLKSIZE)) {
        if (nblk_total == 16 * n) {
            auto threads = make_block(256);
            auto blocks = make_grid((naux_d + 15) / 16, (16 * nblk_batch + 15) / 16);
            LAUNCH_KERNEL(quantize_transpose_i16<4>, blocks, threads, 0, stream,
                          q_out, scales_out, src, src_stride, aux_off, naux_d,
                          npairs_total, nblk_total, b0, nblk_batch, p_src_off, p_src_len);
            return cudaGetLastError() != cudaSuccess;
        }
        if (nblk_total == 4 * n) {
            auto threads = make_block(256);
            auto blocks = make_grid((naux_d + 31) / 32, (4 * nblk_batch + 7) / 8);
            LAUNCH_KERNEL(quantize_transpose_i16<16>, blocks, threads, 0, stream,
                          q_out, scales_out, src, src_stride, aux_off, naux_d,
                          npairs_total, nblk_total, b0, nblk_batch, p_src_off, p_src_len);
            return cudaGetLastError() != cudaSuccess;
        }
    }
#endif
    auto threads = make_block(CBLKSIZE);
    auto blocks = make_grid(nblk_batch, naux_d);
    LAUNCH_KERNEL(quantize_f64_to_i16_blk_kernel, blocks, threads, 0, stream,
                  q_out, scales_out, src, (size_t)src_stride,
                  aux_off, naux_d, (size_t)npairs_total, (size_t)nblk_total,
                  b0, nblk_batch, p_src_off, p_src_len);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "quantize_f64_to_i16_blk error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_i16_blk_to_f64(double *out, int out_stride,
                                            const int16_t *cderi, const float *scales,
                                            int *pair_idx, int npairs, int nblk, int nao,
                                            int aux0, int aux1, int fill_triu,
                                            cudaStream_t stream)
{
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_i16_blk_to_f64, blocks, threads, 0, stream,
                  out, (size_t)out_stride, cderi, scales, pair_idx, npairs, nblk, nao,
                  aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_i16_blk_to_f64 error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_i16_blk_to_f32(float *out, int out_stride,
                                            const int16_t *cderi, const float *scales,
                                            int *pair_idx, int npairs, int nblk, int nao,
                                            int aux0, int aux1, int fill_triu,
                                            cudaStream_t stream)
{
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_i16_blk_to_f32, blocks, threads, 0, stream,
                  out, (size_t)out_stride, cderi, scales, pair_idx, npairs, nblk, nao,
                  aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_i16_blk_to_f32 error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_f32_to_tf32_pair(float *out_hi, float *out_lo, int out_stride,
                                              const float *cderi, const int *pair_idx,
                                              int npairs, int nao, int aux0, int aux1,
                                              int fill_triu, cudaStream_t stream)
{
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_f32_to_tf32_pair, blocks, threads, 0, stream,
                  out_hi, out_lo, (size_t)out_stride, cderi, pair_idx, npairs, nao,
                  aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_f32_to_tf32_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_i16_blk_to_tf32_pair(float *out_hi, float *out_lo, int out_stride,
                                                  const int16_t *cderi, const float *scales,
                                                  const int *pair_idx, int npairs, int nblk, int nao,
                                                  int aux0, int aux1, int fill_triu,
                                                  cudaStream_t stream)
{
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_i16_blk_to_tf32_pair, blocks, threads, 0, stream,
                  out_hi, out_lo, (size_t)out_stride, cderi, scales, pair_idx, npairs, nblk, nao,
                  aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_i16_blk_to_tf32_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int split_f32_to_tf32_pair(float *hi, float *lo, const float *src,
                           long long n, cudaStream_t stream)
{
    if (n <= 0) return 0;
    int threads_n = 256;
    long long nblk = (n + threads_n - 1) / threads_n;
    if (nblk > 65535) nblk = 65535;
    auto threads = make_block(threads_n);
    auto blocks = make_grid((int)nblk);
    LAUNCH_KERNEL(split_f32_to_tf32_pair_kernel, blocks, threads, 0, stream,
                  hi, lo, src, (size_t)n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "split_f32_to_tf32_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int split_f64_to_tf32_pair(float *hi, float *lo, const double *src,
                           long long n, cudaStream_t stream)
{
    if (n <= 0) return 0;
    int threads_n = 256;
    long long nblk = (n + threads_n - 1) / threads_n;
    if (nblk > 65535) nblk = 65535;
    auto threads = make_block(threads_n);
    auto blocks = make_grid((int)nblk);
    LAUNCH_KERNEL(split_f64_to_tf32_pair_kernel, blocks, threads, 0, stream,
                  hi, lo, src, (size_t)n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "split_f64_to_tf32_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int cast_transpose_f64_to_f32_into(float *out, int out_stride,
                                   const double *src, int src_stride,
                                   int p0, int n_p, int aux0, int naux_d,
                                   cudaStream_t stream)
{
    if (n_p <= 0 || naux_d <= 0) return 0;
    auto threads = make_block(256);
    auto blocks = make_grid((n_p + 63) / 64, (naux_d + 15) / 16);
    LAUNCH_KERNEL(cast_transpose_f64_to_f32_into_kernel, blocks, threads, 0, stream,
                  out, (size_t)out_stride, src, (size_t)src_stride,
                  (size_t)p0, n_p, aux0, naux_d);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "cast_transpose_f64_to_f32_into error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int copy_slice_f32_2d(float *out, int out_stride,
                      const float *src, int src_stride,
                      int p0, int n_p, int naux_d,
                      cudaStream_t stream)
{
    if (n_p <= 0 || naux_d <= 0) return 0;
    auto threads = make_block(64, 4);
    auto blocks = make_grid((n_p + 63) / 64, (naux_d + 3) / 4);
    LAUNCH_KERNEL(copy_slice_f32_2d_kernel, blocks, threads, 0, stream,
                  out, (size_t)out_stride, src, (size_t)src_stride,
                  (size_t)p0, n_p, naux_d);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "copy_slice_f32_2d error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int pack_symmetric(double *out, int out_stride,
                   const double *in, int in_stride,
                   const int *pair_idx, int npairs, int nao,
                   int dk, int sym_add, cudaStream_t stream)
{
    constexpr int TX = 32;
    constexpr int TY = 8;
    auto threads = make_block(TX, TY);
    auto blocks = make_grid((npairs + TY - 1) / TY);
    LAUNCH_KERNEL(pack_symmetric_kernel, blocks, threads, 0, stream,
                  out, (size_t)out_stride, in, (size_t)in_stride,
                  pair_idx, npairs, nao, dk, sym_add);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "pack_symmetric error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int pack_symmetric_f32_to_f64(double *out, int out_stride,
                              const float *in, int in_stride,
                              const int *pair_idx, int npairs, int nao,
                              int dk, int sym_add, cudaStream_t stream)
{
    constexpr int TX = 32;
    constexpr int TY = 8;
    auto threads = make_block(TX, TY);
    auto blocks = make_grid((npairs + TY - 1) / TY);
    LAUNCH_KERNEL(pack_symmetric_f32_to_f64_kernel, blocks, threads, 0, stream,
                  out, (size_t)out_stride, in, (size_t)in_stride,
                  pair_idx, npairs, nao, dk, sym_add);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "pack_symmetric_f32_to_f64 error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int copy_symmetric(double *a, int *i_addr, int *j_addr,
                   int npairs, int N1, int N2, cudaStream_t stream)
{
    auto blocks = make_grid(npairs);
    auto threads = make_block(1024);
    LAUNCH_KERNEL(copy_symmetric_kernel, blocks, threads, 0, stream,
        a, i_addr, j_addr, N1, N2);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "copy_symmetric error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_f32_to_bf16_pair(uint16_t *out_hi, uint16_t *out_lo, int out_stride,
                                              const float *cderi, const int *pair_idx,
                                              int npairs, int nao, int aux0, int aux1,
                                              int fill_triu, cudaStream_t stream)
{
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_f32_to_bf16_pair, blocks, threads, 0, stream,
                  out_hi, out_lo, (size_t)out_stride, cderi, pair_idx, npairs, nao,
                  aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_f32_to_bf16_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_i16_blk_to_bf16_pair(uint16_t *out_hi, uint16_t *out_lo, int out_stride,
                                                  const int16_t *cderi, const float *scales,
                                                  const int *pair_idx, int npairs, int nblk, int nao,
                                                  int aux0, int aux1, int fill_triu,
                                                  cudaStream_t stream)
{
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_i16_blk_to_bf16_pair, blocks, threads, 0, stream,
                  out_hi, out_lo, (size_t)out_stride, cderi, scales, pair_idx, npairs, nblk, nao,
                  aux0, aux1, fill_triu);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_i16_blk_to_bf16_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int split_f32_to_bf16_pair(uint16_t *hi, uint16_t *lo, const float *src,
                           long long n, cudaStream_t stream)
{
    if (n <= 0) return 0;
    int threads_n = 256;
    long long nblk = (n + threads_n - 1) / threads_n;
    if (nblk > 65535) nblk = 65535;
    auto threads = make_block(threads_n);
    auto blocks = make_grid((int)nblk);
    LAUNCH_KERNEL(split_f32_to_bf16_pair_kernel, blocks, threads, 0, stream,
                  hi, lo, src, (size_t)n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "split_f32_to_bf16_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

#ifdef USE_SYCL
int mgga_bf16_pair(uint16_t *hi, uint16_t *lo, uint16_t *ah, uint16_t *al,
                   const double *ao, const double *wv, int nao, int ng, cudaStream_t stream)
{
    if (ng <= 0 || nao <= 0) return 0;
    // Use paired loads only for complete rows with 32-bit pair offsets.
    if (ng % 2 == 0 && int64_t(nao) * ng < (int64_t(1) << 30) && ng < (1 << 29))
        return mgga_bf16_pairs(hi, lo, ah, al, ao, wv, nao, ng, stream);
    auto threads = make_block(256);
    auto blocks = make_grid((ng + 255)/256, nao);
    LAUNCH_KERNEL(mgga_bf16_weights_kernel, blocks, threads, 0, stream,
                  hi, lo, ah, al, ao, wv, nao, ng);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
#endif

int split_f64_to_bf16_pair(uint16_t *hi, uint16_t *lo, const double *src,
                           long long n, cudaStream_t stream)
{
    if (n <= 0) return 0;
    int threads_n = 256;
    long long nblk = (n + threads_n - 1) / threads_n;
    if (nblk > 65535) nblk = 65535;
    auto threads = make_block(threads_n);
    auto blocks = make_grid((int)nblk);
    LAUNCH_KERNEL(split_f64_to_bf16_pair_kernel, blocks, threads, 0, stream,
                  hi, lo, src, (size_t)n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "split_f64_to_bf16_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_f32_to_fp16_pair(uint16_t *out_hi, uint16_t *out_lo, int out_stride,
                                              const float *cderi, const int *pair_idx,
                                              int npairs, int nao, int aux0, int aux1,
                                              int fill_triu, float pre_scale, cudaStream_t stream)
{
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_f32_to_fp16_pair, blocks, threads, 0, stream,
                  out_hi, out_lo, (size_t)out_stride, cderi, pair_idx, npairs, nao,
                  aux0, aux1, fill_triu, pre_scale);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_f32_to_fp16_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int decompress_and_transpose_i16_blk_to_fp16_pair(uint16_t *out_hi, uint16_t *out_lo, int out_stride,
                                                  const int16_t *cderi, const float *scales,
                                                  const int *pair_idx, int npairs, int nblk, int nao,
                                                  int aux0, int aux1, int fill_triu,
                                                  float pre_scale, cudaStream_t stream)
{
    auto threads = make_block(CBLKSIZE * STRIDE);
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+FP16_RBLKSIZE-1)/FP16_RBLKSIZE);
    LAUNCH_KERNEL(d_t_kernel_i16_blk_to_fp16_pair, blocks, threads, 0, stream,
                  out_hi, out_lo, (size_t)out_stride, cderi, scales, pair_idx, npairs, nblk, nao,
                  aux0, aux1, fill_triu, pre_scale);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "decompress_and_transpose_i16_blk_to_fp16_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int split_f32_to_fp16_pair(uint16_t *hi, uint16_t *lo, const float *src,
                           long long n, float pre_scale, cudaStream_t stream)
{
    if (n <= 0) return 0;
    int threads_n = 256;
    long long nblk = (n + threads_n - 1) / threads_n;
    if (nblk > 65535) nblk = 65535;
    auto threads = make_block(threads_n);
    auto blocks = make_grid((int)nblk);
    LAUNCH_KERNEL(split_f32_to_fp16_pair_kernel, blocks, threads, 0, stream,
                  hi, lo, src, (size_t)n, pre_scale);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "split_f32_to_fp16_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int split_f64_to_fp16_pair(uint16_t *hi, uint16_t *lo, const double *src,
                           long long n, float pre_scale, cudaStream_t stream)
{
    if (n <= 0) return 0;
    int threads_n = 256;
    long long nblk = (n + threads_n - 1) / threads_n;
    if (nblk > 65535) nblk = 65535;
    auto threads = make_block(threads_n);
    auto blocks = make_grid((int)nblk);
    LAUNCH_KERNEL(split_f64_to_fp16_pair_kernel, blocks, threads, 0, stream,
                  hi, lo, src, (size_t)n, pre_scale);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "split_f64_to_fp16_pair error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int scatter_add(double *a, double *b, int *idx,
                double alpha, int nrow, int ncol, cudaStream_t stream)
{
    auto blocks = make_grid(nrow);
    auto threads = make_block(1024);
    LAUNCH_KERNEL(scatter_add_kernel, blocks, threads, 0, stream,
        a, b, idx, alpha, ncol);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "scatter_add_kernel error %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}

#ifdef USE_SYCL
// For uncontracted auxiliary shells a column of the spherical transform
// references just one Cartesian shell. A work item owns four complete
// output elements, with no scatter, clearing pass, or atomic additions.
__global__ static void aux_columns_kernel(double *out, const double *src,
                                         const int *index, const double *coeff,
                                         int width, int np, int nc, int rows, int pitch)
{
    setup_context();
    int x = global_x;
    int r = global_y * 4;
    if (x >= nc || r >= rows) return;
    double sum[4] = {};
    for (int t = 0; t < width; ++t) {
        int i = index[x + t * nc];
        if (i < 0) break;
        double c = coeff[x + t * nc];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (r + k < rows) sum[k] += c * src[size_t(r + k) * np + i];
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (r + k < rows) out[size_t(r + k) * pitch + x] = sum[k];
    }
}

extern "C" int sycl_aux_columns(double *out, const double *src, const int *index,
                                const double *coeff, int width, int np, int nc,
                                int rows, int pitch, cudaStream_t stream)
{
    if (nc == 0 || rows == 0) return 0;
    auto blocks = make_grid((nc + 127) / 128, (rows + 3) / 4);
    auto threads = make_block(128);
    LAUNCH_KERNEL(aux_columns_kernel, blocks, threads, 0, stream,
                  out, src, index, coeff, width, np, nc, rows, pitch);
    return cudaGetLastError() != cudaSuccess;
}

// Grid screening lists each active AO once. Scatter into the full
// occupied projection without an intermediate array or atomic additions.
template<bool Scatter>
__global__ static void occupied_rows_kernel(double *dst, const double *src,
                                            const int *idx, int rows, int nocc)
{
    setup_context();
    int i = global_x;
    if (i >= rows * nocc) return;
    int j = idx[i / nocc] * nocc + i % nocc;
    if constexpr (Scatter)
        dst[j] += src[i];
    else
        dst[i] = src[j];
}

extern "C" int sycl_occupied_rows(double *dst, const double *src, const int *idx,
                                  int rows, int nocc, int scatter, cudaStream_t stream)
{
    if (rows == 0 || nocc == 0) return 0;
    auto threads = make_block(256);
    auto blocks = make_grid((rows * nocc + 255) / 256);
    if (scatter) {
        LAUNCH_KERNEL(occupied_rows_kernel<true>, blocks, threads, 0, stream,
                      dst, src, idx, rows, nocc);
    } else {
        LAUNCH_KERNEL(occupied_rows_kernel<false>, blocks, threads, 0, stream,
                      dst, src, idx, rows, nocc);
    }
    return cudaGetLastError() != cudaSuccess;
}

// Collect first- and second-derivative MGGA weights on the much smaller
// occupied-orbital index. The Python caller has already half-weighted the
// density and kinetic-energy terms for the symmetric gradient contraction.
__global__ static void occupied_mgga_kernel(double *out, const double *occ,
                                           const double *wv, int nocc, int ng)
{
    setup_context();
    int g = global_x;
    if (g >= ng) return;
    size_t i = size_t(blockIdx_y) * ng + g;
    size_t stride = size_t(nocc) * ng;
    double phi = occ[i];
    double sum = 2. * phi * wv[g];
#pragma unroll
    for (int k = 1; k <= 3; ++k) {
        double v = wv[k * ng + g];
        double d = occ[i + k * stride];
        sum += v * d;
        out[i + k * stride] = phi * v + d * wv[4 * ng + g];
    }
    out[i] = sum;
}

extern "C" int mgga_occupied_weights(double *out, const double *occ, const double *wv,
                                     int nocc, int ng, cudaStream_t stream)
{
    if (ng == 0 || nocc == 0) return 0;
    auto blocks = make_grid((ng + 255) / 256, nocc);
    auto threads = make_block(256);
    LAUNCH_KERNEL(occupied_mgga_kernel, blocks, threads, 0, stream,
                  out, occ, wv, nocc, ng);
    return cudaGetLastError() != cudaSuccess;
}

// Occupied orbitals are grouped by spin along the middle axis in
// phi[4][na + nb][ng]. Keep the operations for one spin in the same order
// as GDFTcontract_rho_mgga with identical bra and ket orbitals.
__global__ static void spin_occ_rho_kernel(double *rho, const double *phi,
                                            int na, int nb, int ng)
{
    setup_context();
    DECLARE_SHARED(double, buf, [32*16]);
    const int spin = blockIdx_y;
    const int g = global_x;
    const int begin = spin == 0 ? 0 : na;
    const int end = spin == 0 ? na : na + nb;
    const size_t stride = size_t(ng) * (na + nb);
    double v[5] = {};
    if (g < ng) {
        for (int i = begin + threadIdx_y; i < end; i += 16) {
            const double *p = phi + size_t(i) * ng + g;
            const double value = p[0];
            v[0] += value * value;
#pragma unroll
            for (int k = 1; k <= 3; ++k) {
                const double d = p[k * stride];
                v[k] += value * d;
                v[k] += value * d;
                v[4] += d * d;
            }
        }
    }
    v[4] *= .5;
    const int tid = threadIdx_x + 32 * threadIdx_y;
    for (int k = 0; k < 5; ++k) {
        buf[tid] = v[k];
        __syncthreads();
#pragma unroll
        for (int j = 8; j > 0; j >>= 1) {
            if (threadIdx_y < j) buf[tid] += buf[tid + 32 * j];
            __syncthreads();
        }
        if (threadIdx_y == 0 && g < ng) rho[(spin * 5 + k) * ng + g] = buf[tid];
    }
}

extern "C" int spin_occ_rho(double *rho, const double *phi, int na, int nb,
                              int ng, cudaStream_t stream)
{
    if (!ng) return 0;
    auto blocks = make_grid((ng + 31) / 32, 2);
    auto threads = make_block(32, 16);
    LAUNCH_KERNEL(spin_occ_rho_kernel, blocks, threads, 0, stream, rho, phi, na, nb, ng);
    return cudaGetLastError() != cudaSuccess;
}

__global__ static void spin_occ_weight_kernel(double *out, const double *phi,
                                               const double *wv, int na, int nb, int ng)
{
    setup_context();
    const int g = global_x;
    if (g >= ng) return;
    const int orb = blockIdx_y;
    const size_t i = size_t(orb) * ng + g;
    const size_t stride = size_t(na + nb) * ng;
    const double *w = wv + (orb < na ? 0 : 5 * ng);
    const double x = phi[i];
    double value = 2. * x * w[g];
#pragma unroll
    for (int k = 1; k <= 3; ++k) {
        const double a = w[k * ng + g];
        const double d = phi[i + k * stride];
        value += a * d;
        out[i + k * stride] = x * a + d * w[4 * ng + g];
    }
    out[i] = value;
}

extern "C" int spin_occ_weight(double *out, const double *phi, const double *wv,
                                 int na, int nb, int ng, cudaStream_t stream)
{
    if (!ng || !(na + nb)) return 0;
    auto blocks = make_grid((ng + 255) / 256, na + nb);
    auto threads = make_block(256);
    LAUNCH_KERNEL(spin_occ_weight_kernel, blocks, threads, 0, stream, out, phi, wv, na, nb, ng);
    return cudaGetLastError() != cudaSuccess;
}

// Reduce the derivative of each AO against the back-transformed orbital
// weights. xy, xz and yz contribute to two components each. For GGA the
// three derivative weights share the same occupied projection.
template<bool mgga>
static int projected_xc_gradient(const double *ao, const double *projected,
                                 const double *wv, double *out,
                                 int nao, int ng, cudaStream_t stream)
{
    constexpr size_t threads = 512;
    const size_t stride = size_t(nao) * ng;
    try {
        stream.parallel_for(sycl::nd_range<1>(nao * threads, threads),
                [=](sycl::nd_item<1> item) {
            const size_t row = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            double x = 0., y = 0., z = 0.;
            for (int g = lane; g < ng; g += threads) {
                const size_t p = row * ng + g;
                const double *a = ao + p;
                const double *w = projected + p;
                double b = w[0], bx, by, bz;
                if constexpr (mgga) {
                    bx = w[stride];
                    by = w[2*stride];
                    bz = w[3*stride];
                } else {
                    const double q = w[stride];
                    b += q * wv[g];
                    bx = q * wv[g + ng];
                    by = q * wv[g + 2*ng];
                    bz = q * wv[g + 3*ng];
                }
                const double xy = a[5*stride], xz = a[6*stride], yz = a[8*stride];
                x += a[stride]*b + a[4*stride]*bx + xy*by + xz*bz;
                y += a[2*stride]*b + xy*bx + a[7*stride]*by + yz*bz;
                z += a[3*stride]*b + xz*bx + yz*by + a[9*stride]*bz;
            }
            const auto group = item.get_group();
            x = sycl::reduce_over_group(group, x, sycl::plus<double>());
            y = sycl::reduce_over_group(group, y, sycl::plus<double>());
            z = sycl::reduce_over_group(group, z, sycl::plus<double>());
            if (lane == 0) {
                out[row*3] = x;
                out[row*3+1] = y;
                out[row*3+2] = z;
            }
        });
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL XC gradient error: %s\n", e.what());
        return 1;
    }
    return 0;
}

extern "C" int sycl_projected_xc_gradient(const double *ao, const double *projected,
                                           const double *wv, double *out,
                                           int nao, int ng, cudaStream_t stream)
{
    if (nao == 0) return 0;
    if (wv == nullptr) {
        return projected_xc_gradient<true>(ao, projected, wv, out, nao, ng, stream);
    }
    return projected_xc_gradient<false>(ao, projected, wv, out, nao, ng, stream);
}

// The input can be larger than 2^31 elements. Reduce directly from the
// compressed scale table or the FP32 fit, leaving only one float per group.
extern "C" int sycl_cderi_max(const float *values, size_t count, int scales,
                              float *partial, int groups, cudaStream_t stream)
{
    constexpr size_t threads = 256;
    size_t stride = size_t(groups) * threads;
    try {
        stream.parallel_for(sycl::nd_range<1>(stride, threads), [=](sycl::nd_item<1> item) {
            float local_max = 0.f;
            for (size_t i = item.get_global_linear_id(); i < count; i += stride) {
                float v = values[i];
                // A zero integral block has scale one and all integer entries zero.
                if (scales && v == 1.f) continue;
                local_max = sycl::isfinite(v) ? sycl::fmax(local_max, sycl::fabs(v))
                                               : std::numeric_limits<float>::infinity();
            }
            float result = sycl::reduce_over_group(item.get_group(), local_max,
                                                    sycl::maximum<float>());
            if (item.get_local_linear_id() == 0) partial[item.get_group_linear_id()] = result;
        });
    } catch (const sycl::exception &e) {
        fprintf(stderr, "SYCL error in CDERI scale reduction: %s\n", e.what());
        return 1;
    }
    return 0;
}

// Place all atom-centered grids in a single launch. Each row holds the
// atom's offset, point count and two device pointers to reusable templates.
__global__ static void place_atomic_grids(const uint64_t *table, const double *nuc,
                                          double *xyz, double *weights, int *owners,
                                          int natm, int n) {
    setup_context();
    const int i = blockIdx_y, k = blockIdx_x * blockDim_x + threadIdx_x;
    const uint64_t *spec = table + 4 * i;
    if (k >= spec[1]) return;
    const int j = int(spec[0]) + k;
    const double *r = reinterpret_cast<const double *>(spec[2]);
    const double *w = reinterpret_cast<const double *>(spec[3]);
    xyz[j] = r[3 * k] + nuc[i];
    xyz[j + n] = r[3 * k + 1] + nuc[i + natm];
    xyz[j + 2 * n] = r[3 * k + 2] + nuc[i + 2 * natm];
    weights[j] = w[k];
    owners[j] = i;
}

extern "C" int sycl_place_grids(const uint64_t *table, const double *nuc, double *xyz,
                                double *weights, int *owners, int natm, int n, int width,
                                cudaStream_t stream) {
    const auto blocks = make_grid((width + 255) / 256, natm);
    const auto threads = make_block(256);
    LAUNCH_KERNEL(place_atomic_grids, blocks, threads, 0, stream, table, nuc, xyz,
                  weights, owners, natm, n);
    return cudaGetLastError() != cudaSuccess;
}

#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>) && \
    __has_include(<sycl/ext/oneapi/experimental/device_architecture.hpp>)
#include "sparse_exchange.cuh"
#endif
#endif
