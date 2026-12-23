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

#define THREADS         16
#define RBLKSIZE        16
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

    DECLARE_SHARED(double, smax, [CBLKSIZE]);
    smax[tx] = fabs(val);
    __syncthreads();
    for (int s = CBLKSIZE >> 1; s > 0; s >>= 1) {
        if (tx < s) {
            double o = smax[tx + s];
            if (o > smax[tx]) smax[tx] = o;
        }
        __syncthreads();
    }
    double max_abs = smax[0];
    float sc = (max_abs > 0.0) ? (float)(max_abs / 32767.0) : 1.0f;
    double inv_sc = (max_abs > 0.0) ? (1.0 / (double)sc) : 0.0;
    if (tx == 0) {
        scales_out[(size_t)L * nblk_total + (size_t)b_global] = sc;
    }
    if (valid) {
        double scaled = val * inv_sc;
        int iv = (int)(scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5));
        if (iv > 32767) iv = 32767;
        if (iv < -32767) iv = -32767;
        q_out[(size_t)L * npairs_total + p_global] = (int16_t)iv;
    }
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
            double sc = (double)scales[row * Nblk + (size_t)bx];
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
            float sc = scales[row * Nblk + (size_t)bx];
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
            float sc = scales[row * Nblk + (size_t)bx];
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
            float sc = scales[row * Nblk + (size_t)bx];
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
            float sc = scales[row * Nblk + (size_t)bx];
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
    auto blocks = make_grid((npairs+CBLKSIZE-1)/CBLKSIZE, (aux1-aux0+RBLKSIZE-1)/RBLKSIZE);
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
