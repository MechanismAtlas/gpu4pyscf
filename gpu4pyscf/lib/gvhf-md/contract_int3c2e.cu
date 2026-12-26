/*
 * Copyright 2025-2026 The PySCF Developers. All Rights Reserved.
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
#include <assert.h>
#include "warp_size.h"
#include "gvhf-rys/vhf.cuh"
#include "gvhf-md/boys.cu"
#include "gvhf-md/md_j.cuh"

#define RT2_MAX         9
#define THREADS         256
#define L_AUX_MAX       6

// Full-wavefront lane mask for __shfl_*_sync warp reductions: 32 bits on wave32
// (NVIDIA / RDNA default) and 64 bits on wave64 (CDNA, or RDNA built with
// -mwavefrontsize64 -DWARP_SIZE=64). A 32-bit 0xffffffff literal on a 64-lane
// wavefront masks out lanes 32-63 and silently breaks the reduction.
#if WARP_SIZE == 64
#define WARP_FULL_MASK 0xffffffffffffffffULL
#else
#define WARP_FULL_MASK 0xffffffffU
#endif

template <int RT_SIZE, typename Real = double> __device__ inline
void iter_Rt_n(Real *Rt, Real rx, Real ry, Real rz, int l,
               int nsq_per_block, int gout_id, int gout_stride)
{
    setup_context();
    int nf2 = (l + 1) * (l + 2) / 2;
    int nf3 = nf2 * (l + 3) / 3;
    int offsets = nf3 * l / 4 - l; //l*(l+1)*(l+2)*(l+3)/24 - l;
    const uint16_t *p1 = c_Rt_idx + offsets;
    const int8_t *tuv_fac = c_Rt_tuv_fac + offsets;
    Real Rt_tmp[RT_SIZE];
    nf2 -= 1; // Drop the first element in Rt. It is assigned outside
    nf3 -= 1;
    for (int n = 0; n < RT_SIZE; ++n) {
        int i = n * gout_stride + gout_id;
        if (i >= nf3) break;
        Rt_tmp[n] = (Real)tuv_fac[i] * Rt[p1[i]*nsq_per_block];
        if (i < l) {
            Rt_tmp[n] += rz * Rt[i*nsq_per_block];
        } else if (i < nf2) {
            Rt_tmp[n] += ry * Rt[(i-l)*nsq_per_block];
        } else {
            Rt_tmp[n] += rx * Rt[(i-nf2)*nsq_per_block];
        }
    }
    __syncthreads();
    for (int n = 0; n < RT_SIZE; ++n) {
        int i = n * gout_stride + gout_id;
        if (i >= nf3) break;
        Rt[(i+1)*nsq_per_block] = Rt_tmp[n];
    }
}

/*
Et_base is generated using the recursion
def get_E_tensor(l):
    Et = np.zeros((l+1, l+1))
    pow_a = np.zeros((l+1, l+1), dtype=int)
    Et[0,0] = 1
    for i in range(1, l+1):
        Et[i,0] = Et[i-1,1]
        pow_a[i,0] = pow_a[i-1,1]
        for t in range(1, l+1):
            Et[i,t] = i/(2*t)*Et[i-1,t-1]
            pow_a[i,t] = pow_a[i-1,t-1] + 1

    for i, (ix, iy, iz) in enumerate((ix, iy, l-ix-iy) for ix in reversed(range(l+1)) for iy in reversed(range(l+1-ix))):
        for n, (t, u, v) in enumerate((t, u, v) for t in range(l+1) for u in range(l+1-t) for v in range(l+1-t-u)):
            if Et[ix,t] * Et[iy,u] * Et[iz,v] != 0:
                a_idx = pow_a[ix,t] + pow_a[iy,u] + pow_a[iz,v] - 1
                if a_idx >= 0:
                    print(f'out[{i}] += Rt[{n}] * aa[{a_idx}] * {Et[ix,t] * Et[iy,u] * Et[iz,v]};')
                else:
                    print(f'out[{i}] += Rt[{n}] * {Et[ix,t] * Et[iy,u] * Et[iz,v]};')
 */
template <int L, typename Real = double> __device__ inline
void _dot_Et(Real *out, Real *Rt, Real ai)
{
    Real aa[L+1];
    aa[0] = (Real).5 / ai;
#pragma unroll
    for (int n = 1; n < L; n++) {
        aa[n] = aa[n-1] * aa[0];
    }
    if constexpr (L == 0) {
        out[0] = Rt[0];
    } else if constexpr (L == 1) {
        out[0] = Rt[3] * aa[0];
        out[1] = Rt[2] * aa[0];
        out[2] = Rt[1] * aa[0];
    } else if constexpr (L == 2) {
        out[0] = Rt[0] * aa[0] + Rt[9] * aa[1];
        out[1] = Rt[8] * aa[1];
        out[2] = Rt[7] * aa[1];
        out[3] = Rt[0] * aa[0] + Rt[5] * aa[1];
        out[4] = Rt[4] * aa[1];
        out[5] = Rt[0] * aa[0] + Rt[2] * aa[1];
    } else if constexpr (L == 3) {
        out[0] = Rt[10] * aa[1] * 3 + Rt[19] * aa[2];
        out[1] = Rt[4] * aa[1] + Rt[18] * aa[2];
        out[2] = Rt[1] * aa[1] + Rt[17] * aa[2];
        out[3] = Rt[10] * aa[1] + Rt[15] * aa[2];
        out[4] = Rt[14] * aa[2];
        out[5] = Rt[10] * aa[1] + Rt[12] * aa[2];
        out[6] = Rt[4] * aa[1] * 3 + Rt[9] * aa[2];
        out[7] = Rt[1] * aa[1] + Rt[8] * aa[2];
        out[8] = Rt[4] * aa[1] + Rt[6] * aa[2];
        out[9] = Rt[1] * aa[1] * 3 + Rt[3] * aa[2];
    } else if constexpr (L == 4) {
        out[0] = Rt[0] * aa[1] * 3 + Rt[25] * aa[2] * 6 + Rt[34] * aa[3];
        out[1] = Rt[19] * aa[2] * 3 + Rt[33] * aa[3];
        out[2] = Rt[16] * aa[2] * 3 + Rt[32] * aa[3];
        out[3] = Rt[0] * aa[1] + Rt[9] * aa[2] + Rt[25] * aa[2] + Rt[30] * aa[3];
        out[4] = Rt[6] * aa[2] + Rt[29] * aa[3];
        out[5] = Rt[0] * aa[1] + Rt[2] * aa[2] + Rt[25] * aa[2] + Rt[27] * aa[3];
        out[6] = Rt[19] * aa[2] * 3 + Rt[24] * aa[3];
        out[7] = Rt[16] * aa[2] + Rt[23] * aa[3];
        out[8] = Rt[19] * aa[2] + Rt[21] * aa[3];
        out[9] = Rt[16] * aa[2] * 3 + Rt[18] * aa[3];
        out[10] = Rt[0] * aa[1] * 3 + Rt[9] * aa[2] * 6 + Rt[14] * aa[3];
        out[11] = Rt[6] * aa[2] * 3 + Rt[13] * aa[3];
        out[12] = Rt[0] * aa[1] + Rt[2] * aa[2] + Rt[9] * aa[2] + Rt[11] * aa[3];
        out[13] = Rt[6] * aa[2] * 3 + Rt[8] * aa[3];
        out[14] = Rt[0] * aa[1] * 3 + Rt[2] * aa[2] * 6 + Rt[4] * aa[3];
    } else if constexpr (L == 5) {
        out[0] = Rt[21] * aa[2] * 15 + Rt[46] * aa[3] * 10 + Rt[55] * aa[4];
        out[1] = Rt[6] * aa[2] * 3 + Rt[40] * aa[3] * 6 + Rt[54] * aa[4];
        out[2] = Rt[1] * aa[2] * 3 + Rt[37] * aa[3] * 6 + Rt[53] * aa[4];
        out[3] = Rt[21] * aa[2] * 3 + Rt[30] * aa[3] * 3 + Rt[46] * aa[3] + Rt[51] * aa[4];
        out[4] = Rt[27] * aa[3] * 3 + Rt[50] * aa[4];
        out[5] = Rt[21] * aa[2] * 3 + Rt[23] * aa[3] * 3 + Rt[46] * aa[3] + Rt[48] * aa[4];
        out[6] = Rt[6] * aa[2] * 3 + Rt[15] * aa[3] + Rt[40] * aa[3] * 3 + Rt[45] * aa[4];
        out[7] = Rt[1] * aa[2] + Rt[12] * aa[3] + Rt[37] * aa[3] + Rt[44] * aa[4];
        out[8] = Rt[6] * aa[2] + Rt[8] * aa[3] + Rt[40] * aa[3] + Rt[42] * aa[4];
        out[9] = Rt[1] * aa[2] * 3 + Rt[3] * aa[3] + Rt[37] * aa[3] * 3 + Rt[39] * aa[4];
        out[10] = Rt[21] * aa[2] * 3 + Rt[30] * aa[3] * 6 + Rt[35] * aa[4];
        out[11] = Rt[27] * aa[3] * 3 + Rt[34] * aa[4];
        out[12] = Rt[21] * aa[2] + Rt[23] * aa[3] + Rt[30] * aa[3] + Rt[32] * aa[4];
        out[13] = Rt[27] * aa[3] * 3 + Rt[29] * aa[4];
        out[14] = Rt[21] * aa[2] * 3 + Rt[23] * aa[3] * 6 + Rt[25] * aa[4];
        out[15] = Rt[6] * aa[2] * 15 + Rt[15] * aa[3] * 10 + Rt[20] * aa[4];
        out[16] = Rt[1] * aa[2] * 3 + Rt[12] * aa[3] * 6 + Rt[19] * aa[4];
        out[17] = Rt[6] * aa[2] * 3 + Rt[8] * aa[3] * 3 + Rt[15] * aa[3] + Rt[17] * aa[4];
        out[18] = Rt[1] * aa[2] * 3 + Rt[3] * aa[3] + Rt[12] * aa[3] * 3 + Rt[14] * aa[4];
        out[19] = Rt[6] * aa[2] * 3 + Rt[8] * aa[3] * 6 + Rt[10] * aa[4];
        out[20] = Rt[1] * aa[2] * 15 + Rt[3] * aa[3] * 10 + Rt[5] * aa[4];
    } else if constexpr (L == 6) {
        out[0] = Rt[0] * aa[2] * 15 + Rt[49] * aa[3] * 45 + Rt[74] * aa[4] * 15 + Rt[83] * aa[5];
        out[1] = Rt[34] * aa[3] * 15 + Rt[68] * aa[4] * 10 + Rt[82] * aa[5];
        out[2] = Rt[29] * aa[3] * 15 + Rt[65] * aa[4] * 10 + Rt[81] * aa[5];
        out[3] = Rt[0] * aa[2] * 3 + Rt[13] * aa[3] * 3 + Rt[49] * aa[3] * 6 + Rt[58] * aa[4] * 6 + Rt[74] * aa[4] + Rt[79] * aa[5];
        out[4] = Rt[8] * aa[3] * 3 + Rt[55] * aa[4] * 6 + Rt[78] * aa[5];
        out[5] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 3 + Rt[49] * aa[3] * 6 + Rt[51] * aa[4] * 6 + Rt[74] * aa[4] + Rt[76] * aa[5];
        out[6] = Rt[34] * aa[3] * 9 + Rt[43] * aa[4] * 3 + Rt[68] * aa[4] * 3 + Rt[73] * aa[5];
        out[7] = Rt[29] * aa[3] * 3 + Rt[40] * aa[4] * 3 + Rt[65] * aa[4] + Rt[72] * aa[5];
        out[8] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 3 + Rt[68] * aa[4] + Rt[70] * aa[5];
        out[9] = Rt[29] * aa[3] * 9 + Rt[31] * aa[4] * 3 + Rt[65] * aa[4] * 3 + Rt[67] * aa[5];
        out[10] = Rt[0] * aa[2] * 3 + Rt[13] * aa[3] * 6 + Rt[22] * aa[4] + Rt[49] * aa[3] * 3 + Rt[58] * aa[4] * 6 + Rt[63] * aa[5];
        out[11] = Rt[8] * aa[3] * 3 + Rt[19] * aa[4] + Rt[55] * aa[4] * 3 + Rt[62] * aa[5];
        out[12] = Rt[0] * aa[2] + Rt[2] * aa[3] + Rt[13] * aa[3] + Rt[15] * aa[4] + Rt[49] * aa[3] + Rt[51] * aa[4] + Rt[58] * aa[4] + Rt[60] * aa[5];
        out[13] = Rt[8] * aa[3] * 3 + Rt[10] * aa[4] + Rt[55] * aa[4] * 3 + Rt[57] * aa[5];
        out[14] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 6 + Rt[4] * aa[4] + Rt[49] * aa[3] * 3 + Rt[51] * aa[4] * 6 + Rt[53] * aa[5];
        out[15] = Rt[34] * aa[3] * 15 + Rt[43] * aa[4] * 10 + Rt[48] * aa[5];
        out[16] = Rt[29] * aa[3] * 3 + Rt[40] * aa[4] * 6 + Rt[47] * aa[5];
        out[17] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 3 + Rt[43] * aa[4] + Rt[45] * aa[5];
        out[18] = Rt[29] * aa[3] * 3 + Rt[31] * aa[4] + Rt[40] * aa[4] * 3 + Rt[42] * aa[5];
        out[19] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 6 + Rt[38] * aa[5];
        out[20] = Rt[29] * aa[3] * 15 + Rt[31] * aa[4] * 10 + Rt[33] * aa[5];
        out[21] = Rt[0] * aa[2] * 15 + Rt[13] * aa[3] * 45 + Rt[22] * aa[4] * 15 + Rt[27] * aa[5];
        out[22] = Rt[8] * aa[3] * 15 + Rt[19] * aa[4] * 10 + Rt[26] * aa[5];
        out[23] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 3 + Rt[13] * aa[3] * 6 + Rt[15] * aa[4] * 6 + Rt[22] * aa[4] + Rt[24] * aa[5];
        out[24] = Rt[8] * aa[3] * 9 + Rt[10] * aa[4] * 3 + Rt[19] * aa[4] * 3 + Rt[21] * aa[5];
        out[25] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 6 + Rt[4] * aa[4] + Rt[13] * aa[3] * 3 + Rt[15] * aa[4] * 6 + Rt[17] * aa[5];
        out[26] = Rt[8] * aa[3] * 15 + Rt[10] * aa[4] * 10 + Rt[12] * aa[5];
        out[27] = Rt[0] * aa[2] * 15 + Rt[2] * aa[3] * 45 + Rt[4] * aa[4] * 15 + Rt[6] * aa[5];
    }
}

// Dot the P-tensor of the aux basis (efg_phase-weighted auxvec, already cached
// at "auxvec") into Rt at Hermite index i (out of nf3ij), producing the
// ij-Cartesian component contribution of contract('ijP,P->ij', int3c2e, auxvec).
template <int L, typename Real = double> __device__ inline
void _dot_aux(Real& out, Real *Rt, Real *auxvec,
              const uint16_t *p1_ij, int nf3ij, int i, int nsp_per_block)
{
    if constexpr (L == 0) {
        out += Rt[p1_ij[0*nf3ij+i]*nsp_per_block] * auxvec[0];
    } else if constexpr (L == 1) {
        out += Rt[p1_ij[1*nf3ij+i]*nsp_per_block] * auxvec[1];
        out += Rt[p1_ij[2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[3*nf3ij+i]*nsp_per_block] * auxvec[3];
    } else if constexpr (L == 2) {
        out += Rt[p1_ij[0*nf3ij+i]*nsp_per_block] * auxvec[0];
        out += Rt[p1_ij[2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[5*nf3ij+i]*nsp_per_block] * auxvec[5];
        out += Rt[p1_ij[7*nf3ij+i]*nsp_per_block] * auxvec[7];
        out += Rt[p1_ij[8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[9*nf3ij+i]*nsp_per_block] * auxvec[9];
    } else if constexpr (L == 3) {
        out += Rt[p1_ij[ 1*nf3ij+i]*nsp_per_block] * auxvec[1];
        out += Rt[p1_ij[ 3*nf3ij+i]*nsp_per_block] * auxvec[3];
        out += Rt[p1_ij[ 4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[ 9*nf3ij+i]*nsp_per_block] * auxvec[9];
        out += Rt[p1_ij[10*nf3ij+i]*nsp_per_block] * auxvec[10];
        out += Rt[p1_ij[12*nf3ij+i]*nsp_per_block] * auxvec[12];
        out += Rt[p1_ij[14*nf3ij+i]*nsp_per_block] * auxvec[14];
        out += Rt[p1_ij[15*nf3ij+i]*nsp_per_block] * auxvec[15];
        out += Rt[p1_ij[17*nf3ij+i]*nsp_per_block] * auxvec[17];
        out += Rt[p1_ij[18*nf3ij+i]*nsp_per_block] * auxvec[18];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
    } else if constexpr (L == 4) {
        out += Rt[p1_ij[ 0*nf3ij+i]*nsp_per_block] * auxvec[0];
        out += Rt[p1_ij[ 2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[ 4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[ 9*nf3ij+i]*nsp_per_block] * auxvec[9];
        out += Rt[p1_ij[11*nf3ij+i]*nsp_per_block] * auxvec[11];
        out += Rt[p1_ij[13*nf3ij+i]*nsp_per_block] * auxvec[13];
        out += Rt[p1_ij[14*nf3ij+i]*nsp_per_block] * auxvec[14];
        out += Rt[p1_ij[16*nf3ij+i]*nsp_per_block] * auxvec[16];
        out += Rt[p1_ij[18*nf3ij+i]*nsp_per_block] * auxvec[18];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
        out += Rt[p1_ij[21*nf3ij+i]*nsp_per_block] * auxvec[21];
        out += Rt[p1_ij[23*nf3ij+i]*nsp_per_block] * auxvec[23];
        out += Rt[p1_ij[24*nf3ij+i]*nsp_per_block] * auxvec[24];
        out += Rt[p1_ij[25*nf3ij+i]*nsp_per_block] * auxvec[25];
        out += Rt[p1_ij[27*nf3ij+i]*nsp_per_block] * auxvec[27];
        out += Rt[p1_ij[29*nf3ij+i]*nsp_per_block] * auxvec[29];
        out += Rt[p1_ij[30*nf3ij+i]*nsp_per_block] * auxvec[30];
        out += Rt[p1_ij[32*nf3ij+i]*nsp_per_block] * auxvec[32];
        out += Rt[p1_ij[33*nf3ij+i]*nsp_per_block] * auxvec[33];
        out += Rt[p1_ij[34*nf3ij+i]*nsp_per_block] * auxvec[34];
    } else if constexpr (L == 5) {
        out += Rt[p1_ij[ 1*nf3ij+i]*nsp_per_block] * auxvec[1];
        out += Rt[p1_ij[ 3*nf3ij+i]*nsp_per_block] * auxvec[3];
        out += Rt[p1_ij[ 5*nf3ij+i]*nsp_per_block] * auxvec[5];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[10*nf3ij+i]*nsp_per_block] * auxvec[10];
        out += Rt[p1_ij[12*nf3ij+i]*nsp_per_block] * auxvec[12];
        out += Rt[p1_ij[14*nf3ij+i]*nsp_per_block] * auxvec[14];
        out += Rt[p1_ij[15*nf3ij+i]*nsp_per_block] * auxvec[15];
        out += Rt[p1_ij[17*nf3ij+i]*nsp_per_block] * auxvec[17];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
        out += Rt[p1_ij[20*nf3ij+i]*nsp_per_block] * auxvec[20];
        out += Rt[p1_ij[21*nf3ij+i]*nsp_per_block] * auxvec[21];
        out += Rt[p1_ij[23*nf3ij+i]*nsp_per_block] * auxvec[23];
        out += Rt[p1_ij[25*nf3ij+i]*nsp_per_block] * auxvec[25];
        out += Rt[p1_ij[27*nf3ij+i]*nsp_per_block] * auxvec[27];
        out += Rt[p1_ij[29*nf3ij+i]*nsp_per_block] * auxvec[29];
        out += Rt[p1_ij[30*nf3ij+i]*nsp_per_block] * auxvec[30];
        out += Rt[p1_ij[32*nf3ij+i]*nsp_per_block] * auxvec[32];
        out += Rt[p1_ij[34*nf3ij+i]*nsp_per_block] * auxvec[34];
        out += Rt[p1_ij[35*nf3ij+i]*nsp_per_block] * auxvec[35];
        out += Rt[p1_ij[37*nf3ij+i]*nsp_per_block] * auxvec[37];
        out += Rt[p1_ij[39*nf3ij+i]*nsp_per_block] * auxvec[39];
        out += Rt[p1_ij[40*nf3ij+i]*nsp_per_block] * auxvec[40];
        out += Rt[p1_ij[42*nf3ij+i]*nsp_per_block] * auxvec[42];
        out += Rt[p1_ij[44*nf3ij+i]*nsp_per_block] * auxvec[44];
        out += Rt[p1_ij[45*nf3ij+i]*nsp_per_block] * auxvec[45];
        out += Rt[p1_ij[46*nf3ij+i]*nsp_per_block] * auxvec[46];
        out += Rt[p1_ij[48*nf3ij+i]*nsp_per_block] * auxvec[48];
        out += Rt[p1_ij[50*nf3ij+i]*nsp_per_block] * auxvec[50];
        out += Rt[p1_ij[51*nf3ij+i]*nsp_per_block] * auxvec[51];
        out += Rt[p1_ij[53*nf3ij+i]*nsp_per_block] * auxvec[53];
        out += Rt[p1_ij[54*nf3ij+i]*nsp_per_block] * auxvec[54];
        out += Rt[p1_ij[55*nf3ij+i]*nsp_per_block] * auxvec[55];
    } else if constexpr (L == 6) {
        out += Rt[p1_ij[ 0*nf3ij+i]*nsp_per_block] * auxvec[0];
        out += Rt[p1_ij[ 2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[ 4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[10*nf3ij+i]*nsp_per_block] * auxvec[10];
        out += Rt[p1_ij[12*nf3ij+i]*nsp_per_block] * auxvec[12];
        out += Rt[p1_ij[13*nf3ij+i]*nsp_per_block] * auxvec[13];
        out += Rt[p1_ij[15*nf3ij+i]*nsp_per_block] * auxvec[15];
        out += Rt[p1_ij[17*nf3ij+i]*nsp_per_block] * auxvec[17];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
        out += Rt[p1_ij[21*nf3ij+i]*nsp_per_block] * auxvec[21];
        out += Rt[p1_ij[22*nf3ij+i]*nsp_per_block] * auxvec[22];
        out += Rt[p1_ij[24*nf3ij+i]*nsp_per_block] * auxvec[24];
        out += Rt[p1_ij[26*nf3ij+i]*nsp_per_block] * auxvec[26];
        out += Rt[p1_ij[27*nf3ij+i]*nsp_per_block] * auxvec[27];
        out += Rt[p1_ij[29*nf3ij+i]*nsp_per_block] * auxvec[29];
        out += Rt[p1_ij[31*nf3ij+i]*nsp_per_block] * auxvec[31];
        out += Rt[p1_ij[33*nf3ij+i]*nsp_per_block] * auxvec[33];
        out += Rt[p1_ij[34*nf3ij+i]*nsp_per_block] * auxvec[34];
        out += Rt[p1_ij[36*nf3ij+i]*nsp_per_block] * auxvec[36];
        out += Rt[p1_ij[38*nf3ij+i]*nsp_per_block] * auxvec[38];
        out += Rt[p1_ij[40*nf3ij+i]*nsp_per_block] * auxvec[40];
        out += Rt[p1_ij[42*nf3ij+i]*nsp_per_block] * auxvec[42];
        out += Rt[p1_ij[43*nf3ij+i]*nsp_per_block] * auxvec[43];
        out += Rt[p1_ij[45*nf3ij+i]*nsp_per_block] * auxvec[45];
        out += Rt[p1_ij[47*nf3ij+i]*nsp_per_block] * auxvec[47];
        out += Rt[p1_ij[48*nf3ij+i]*nsp_per_block] * auxvec[48];
        out += Rt[p1_ij[49*nf3ij+i]*nsp_per_block] * auxvec[49];
        out += Rt[p1_ij[51*nf3ij+i]*nsp_per_block] * auxvec[51];
        out += Rt[p1_ij[53*nf3ij+i]*nsp_per_block] * auxvec[53];
        out += Rt[p1_ij[55*nf3ij+i]*nsp_per_block] * auxvec[55];
        out += Rt[p1_ij[57*nf3ij+i]*nsp_per_block] * auxvec[57];
        out += Rt[p1_ij[58*nf3ij+i]*nsp_per_block] * auxvec[58];
        out += Rt[p1_ij[60*nf3ij+i]*nsp_per_block] * auxvec[60];
        out += Rt[p1_ij[62*nf3ij+i]*nsp_per_block] * auxvec[62];
        out += Rt[p1_ij[63*nf3ij+i]*nsp_per_block] * auxvec[63];
        out += Rt[p1_ij[65*nf3ij+i]*nsp_per_block] * auxvec[65];
        out += Rt[p1_ij[67*nf3ij+i]*nsp_per_block] * auxvec[67];
        out += Rt[p1_ij[68*nf3ij+i]*nsp_per_block] * auxvec[68];
        out += Rt[p1_ij[70*nf3ij+i]*nsp_per_block] * auxvec[70];
        out += Rt[p1_ij[72*nf3ij+i]*nsp_per_block] * auxvec[72];
        out += Rt[p1_ij[73*nf3ij+i]*nsp_per_block] * auxvec[73];
        out += Rt[p1_ij[74*nf3ij+i]*nsp_per_block] * auxvec[74];
        out += Rt[p1_ij[76*nf3ij+i]*nsp_per_block] * auxvec[76];
        out += Rt[p1_ij[78*nf3ij+i]*nsp_per_block] * auxvec[78];
        out += Rt[p1_ij[79*nf3ij+i]*nsp_per_block] * auxvec[79];
        out += Rt[p1_ij[81*nf3ij+i]*nsp_per_block] * auxvec[81];
        out += Rt[p1_ij[82*nf3ij+i]*nsp_per_block] * auxvec[82];
        out += Rt[p1_ij[83*nf3ij+i]*nsp_per_block] * auxvec[83];
    }
}

template <int LK, int RT_SIZE, typename Real = double> __device__ inline
void unrolled_contract_int3c2e(RysIntEnvVars& envs, Real *vj_out, const Real *dm_in,
                               double omega, int *shl_pair_offsets, uint32_t *bas_ij_idx,
                               int *pair_ij_loc, int *nsp_lookup, int kbase)
{
    setup_context();

    DECLARE_SHARED(int, shl_pair0);
    DECLARE_SHARED(int, shl_pair1);
    DECLARE_SHARED(int, order);
    DECLARE_SHARED(int, nf3ij);
    DECLARE_SHARED(int, kprim);
    DECLARE_SHARED(int, nsp_per_block);
    DECLARE_SHARED(int, Rt_stride);
    DECLARE_SHARED(double, rk, [3]);
    DECLARE_SHARED(double, ak);
    DECLARE_SHARED(double, ck);
    DYNAMIC_SHARED_PTR(char, shared_raw);
    Real *shared_memory = reinterpret_cast<Real *>(shared_raw);
    constexpr int lk = LK;
    constexpr int nfk = (lk + 1) * (lk + 2) / 2;
    constexpr int nf3k = nfk * (lk + 3) / 3;
    int sp_block_id = gridDim_y - blockIdx_y - 1;
    int ksh = gridDim_x - blockIdx_x - 1 + envs.nbas + kbase;
    int thread_id = threadIdx_x;
    int *bas = envs.bas;
    double *env = envs.env;
    if (thread_id == 0) {
        shl_pair0 = shl_pair_offsets[sp_block_id];
        shl_pair1 = shl_pair_offsets[sp_block_id+1];
    }
    __syncthreads();
    int bas_ij0 = bas_ij_idx[shl_pair0];
    int ish0 = bas_ij0 / envs.nbas;
    int jsh0 = bas_ij0 % envs.nbas;
    int li = bas[ANG_OF + ish0*BAS_SLOTS];
    int lj = bas[ANG_OF + jsh0*BAS_SLOTS];
    int lij = li + lj;
    if (thread_id == 0) {
        order = lij + lk;
        nf3ij = (lij+1)*(lij+2)*(lij+3) / 6;
        kprim = bas[ksh*BAS_SLOTS+NPRIM_OF];
        int rk_ptr = bas[ksh*BAS_SLOTS+PTR_BAS_COORD];
        rk[0] = env[rk_ptr+0];
        rk[1] = env[rk_ptr+1];
        rk[2] = env[rk_ptr+2];
        nsp_per_block = nsp_lookup[lij*(L_AUX_MAX+1)+lk];
        Rt_stride = blockDim_x / nsp_per_block;
    }
    __syncthreads();
    int sp_id = thread_id % nsp_per_block;
    int Rt_id = thread_id / nsp_per_block;

    Real *gamma_inc = shared_memory + sp_id;
    Real *Rt = shared_memory + (order+1) * nsp_per_block + sp_id;
    const uint16_t *p1_ij = Rt2_kl_ij + Rt2_idx_offsets[lij*RT2_MAX+lk];
    const int8_t *efg_phase = c_Rt2_efg_phase + Rt2_idx_offsets[lk];
    for (int kp = 0; kp < kprim; ++kp) {
        __syncthreads();
        if (thread_id == 0) {
            ck = env[bas[ksh*BAS_SLOTS+PTR_COEFF] + kp] * PI_FAC;
            ak = env[bas[ksh*BAS_SLOTS+PTR_EXP] + kp];
        }
        Real vj_xyz[nf3k];
#pragma unroll
        for (int n = 0; n < nf3k; ++n) {
            vj_xyz[n] = (Real)0;
        }
        for (int pair_ij = shl_pair0+sp_id; pair_ij < shl_pair1+sp_id; pair_ij += nsp_per_block) {
            __syncthreads();
            int bas_ij;
            if (pair_ij < shl_pair1) {
                bas_ij = bas_ij_idx[pair_ij];
            } else {
                bas_ij = bas_ij_idx[shl_pair0];
            }
            int ish = bas_ij / envs.nbas;
            int jsh = bas_ij % envs.nbas;
            double ai = env[bas[ish*BAS_SLOTS+PTR_EXP]];
            double aj = env[bas[jsh*BAS_SLOTS+PTR_EXP]];
            double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
            double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
            double aij = ai + aj;
            double xij = (ai * ri[0] + aj * rj[0]) / aij;
            double yij = (ai * ri[1] + aj * rj[1]) / aij;
            double zij = (ai * ri[2] + aj * rj[2]) / aij;
            Real xpq = (Real)(xij - rk[0]);
            Real ypq = (Real)(yij - rk[1]);
            Real zpq = (Real)(zij - rk[2]);
            Real rr = xpq*xpq + ypq*ypq + zpq*zpq;
            Real theta = (Real)(aij * ak / (aij + ak));
            if (Rt_id == 0) {
                Real fac = (Real)(ck/(aij*ak*sqrt(aij+ak)));
                if (pair_ij >= shl_pair1) {
                    fac = (Real)0;
                }
                boys_fn(gamma_inc, theta, rr, omega, fac, order, 0, nsp_per_block);
                Rt[0] = gamma_inc[order*nsp_per_block];
                if (order >= 1) {
                    Real _Rt_0 = Rt[0];
                    Rt[1*nsp_per_block] = zpq * _Rt_0;
                    Rt[2*nsp_per_block] = ypq * _Rt_0;
                    Rt[3*nsp_per_block] = xpq * _Rt_0;
                    Rt[0] = gamma_inc[(order-1)*nsp_per_block];
                }
                if (order >= 2) {
                    Real _Rt_0 = Rt[0];
                    Real _Rt_1 = Rt[1*nsp_per_block];
                    Real _Rt_2 = Rt[2*nsp_per_block];
                    Real _Rt_3 = Rt[3*nsp_per_block];
                    Rt[1*nsp_per_block] = zpq * _Rt_0;
                    Rt[2*nsp_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3*nsp_per_block] = ypq * _Rt_0;
                    Rt[4*nsp_per_block] = ypq * _Rt_1;
                    Rt[5*nsp_per_block] = ypq * _Rt_2 + _Rt_0;
                    Rt[6*nsp_per_block] = xpq * _Rt_0;
                    Rt[7*nsp_per_block] = xpq * _Rt_1;
                    Rt[8*nsp_per_block] = xpq * _Rt_2;
                    Rt[9*nsp_per_block] = xpq * _Rt_3 + _Rt_0;
                    Rt[0] = gamma_inc[(order-2)*nsp_per_block];
                }
                if (order >= 3) {
                    Real _Rt_0 = Rt[0];
                    Real _Rt_1 = Rt[1*nsp_per_block];
                    Real _Rt_2 = Rt[2*nsp_per_block];
                    Real _Rt_3 = Rt[3*nsp_per_block];
                    Real _Rt_4 = Rt[4*nsp_per_block];
                    Real _Rt_5 = Rt[5*nsp_per_block];
                    Real _Rt_6 = Rt[6*nsp_per_block];
                    Real _Rt_7 = Rt[7*nsp_per_block];
                    Real _Rt_8 = Rt[8*nsp_per_block];
                    Real _Rt_9 = Rt[9*nsp_per_block];
                    Rt[1 *nsp_per_block] = zpq * _Rt_0;
                    Rt[2 *nsp_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3 *nsp_per_block] = zpq * _Rt_2 + _Rt_1 * (Real)2;
                    Rt[4 *nsp_per_block] = ypq * _Rt_0;
                    Rt[5 *nsp_per_block] = ypq * _Rt_1;
                    Rt[6 *nsp_per_block] = ypq * _Rt_2;
                    Rt[7 *nsp_per_block] = ypq * _Rt_3 + _Rt_0;
                    Rt[8 *nsp_per_block] = ypq * _Rt_4 + _Rt_1;
                    Rt[9 *nsp_per_block] = ypq * _Rt_5 + _Rt_3 * (Real)2;
                    Rt[10*nsp_per_block] = xpq * _Rt_0;
                    Rt[11*nsp_per_block] = xpq * _Rt_1;
                    Rt[12*nsp_per_block] = xpq * _Rt_2;
                    Rt[13*nsp_per_block] = xpq * _Rt_3;
                    Rt[14*nsp_per_block] = xpq * _Rt_4;
                    Rt[15*nsp_per_block] = xpq * _Rt_5;
                    Rt[16*nsp_per_block] = xpq * _Rt_6 + _Rt_0;
                    Rt[17*nsp_per_block] = xpq * _Rt_7 + _Rt_1;
                    Rt[18*nsp_per_block] = xpq * _Rt_8 + _Rt_3;
                    Rt[19*nsp_per_block] = xpq * _Rt_9 + _Rt_6 * (Real)2;
                    Rt[0] = gamma_inc[(order-3)*nsp_per_block];
                }
            }
            for (int n = 4; n <= order; ++n) {
                __syncthreads();
                iter_Rt_n<RT_SIZE, Real>(Rt, xpq, ypq, zpq, n, nsp_per_block, Rt_id, Rt_stride);
                if (Rt_id == 0) {
                    Rt[0] = gamma_inc[(order-n)*nsp_per_block];
                }
            }
            __syncthreads();

            if (pair_ij < shl_pair1) {
                int ij_loc0 = pair_ij_loc[pair_ij];
                const Real *dm = dm_in + ij_loc0;
                for (int i = Rt_id; i < nf3ij; i += Rt_stride) {
                    Real dm_ij = dm[i];
#pragma unroll
                    for (int k = 0; k < nf3k; k++) {
                        int off = k * nf3ij;
                        Real s = Rt[p1_ij[off+i]*nsp_per_block];
                        vj_xyz[k] += s * dm_ij;
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < nf3k; k++) {
            vj_xyz[k] *= (Real)efg_phase[k];
        }

        __syncthreads();
        Real vj_aux[nfk];
        _dot_Et<LK, Real>(vj_aux, vj_xyz, (Real)ak);
        int *ao_loc = envs.ao_loc;
        int k0 = ao_loc[ksh] - ao_loc[envs.nbas];
        int lane = thread_id % WARP_SIZE;
        int wid  = thread_id / WARP_SIZE;
        constexpr int nwarps = THREADS / WARP_SIZE;  // 8 on wave32, 4 on wave64
#pragma unroll
        for (int k = 0; k < nfk; k++) {
            Real val = vj_aux[k];
#ifdef USE_SYCL
            val = sycl::reduce_over_group(item.get_group(), val, sycl::plus<Real>());
            if (thread_id == 0) {
                atomicAdd(vj_out+k0+k, val);
            }
#else
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(WARP_FULL_MASK, val, offset, WARP_SIZE);
            }
            if (lane == 0) {
                shared_memory[wid] = val;
            }
            __syncthreads();

            if (thread_id < nwarps) {
                val = shared_memory[thread_id];
                constexpr unsigned int mask = (1u << nwarps) - 1;
                for (int offset = nwarps/2; offset > 0; offset >>= 1) {
                    val += __shfl_down_sync(mask, val, offset, nwarps);
                }
                if (thread_id == 0) {
                    atomicAdd(vj_out+k0+k, val);
                }
            }
            __syncthreads();
#endif
        }
    }
}

#ifdef USE_SYCL
#include "gvhf-md/md_direct.cuh"

// The host provides consecutive ranges of pairs with identical total
// angular momentum. Validate all ranges before submitting any work.
// Return 1 only when the ordinary path can still run on untouched data.
extern "C" int sycl_charge_gradient(
    double *out, double *response, const double *dm, const double *aux,
    const RysIntEnvVars *envs, const uint32_t *pairs, const int *dm_loc,
    const int *loc, const int *aux_loc, double ak, int np, int nc,
    const int *ranges, int nranges, double *scratch, size_t capacity,
    cudaStream_t stream)
{
    if (!out || !response || !dm || !aux || !envs || !pairs || !dm_loc ||
        !loc || !aux_loc || !ranges || !scratch || !(ak > 0.) ||
        !sycl::isfinite(ak) || envs->nbas <= 0 || envs->nbas > 46340 ||
        !envs->bas || !envs->env || np <= 0 || np > (1 << 24) ||
        nc < 64 || nc > 16384 || capacity < size_t(24)*nc ||
        nranges < 1 || nranges > 128)
        return 1;
    int start = 0;
    for (int i = 0; i < nranges; ++i) {
        const int *r = ranges + 3*i;
        if (r[0] != start || r[1] <= start || r[1] > np || r[2] < 0 || r[2] > 6)
            return 1;
        start = r[1];
    }
    if (start != np) return 1;
    try {
        if (!stream.is_in_order() || !stream.get_device().ext_oneapi_architecture_is(
                sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc))
            return 1;
        stream.memset(scratch, 0, sizeof(double)*24*nc);
        md_direct::AuxArgs args = {out, scratch, dm, aux, loc, dm_loc, aux_loc};
        for (int i = nranges - 1; i >= 0; --i) {
            const int *r = ranges + 3*i;
#define CHARGE_CASE(L) case L: md_direct::charge_gradient<L>(stream, *envs, args, \
                                     pairs, r[0], r[1], nc, ak); break
            switch (r[2]) {
                CHARGE_CASE(0);
                CHARGE_CASE(1);
                CHARGE_CASE(2);
                CHARGE_CASE(3);
                CHARGE_CASE(4);
                CHARGE_CASE(5);
                CHARGE_CASE(6);
            }
#undef CHARGE_CASE
        }
        stream.parallel_for(sycl::range<1>(size_t(3)*nc), [=](sycl::id<1> it) {
            int j = it[0];
            double value = 0.;
            for (int r = 0; r < 8; ++r) value += scratch[r*3*nc + j];
            response[j] += value;
        });
    } catch (const std::exception &e) {
        fprintf(stderr, "sycl_charge_gradient failed (%s)\n", e.what());
        return 2;
    }
    return 0;
}
#endif

__global__ static
void contract_int3c2e_kernel(RysIntEnvVars envs, JKMatrix jk,
                             int *shl_pair_offsets, uint32_t *bas_ij_idx,
                             int *pair_ij_loc, int *nsp_lookup, int kbase)
{
    setup_context();
    int ksh = gridDim_x - blockIdx_x - 1 + envs.nbas + kbase;
    int lk = envs.bas[ANG_OF + ksh*BAS_SLOTS];
#ifdef USE_SYCL
    int p = shl_pair_offsets[gridDim_y - blockIdx_y - 1];
    if (jk.omega == 0 && lk <= md_direct::max_aux_l &&
        lk + md_direct::pair_order(envs, bas_ij_idx[p]) <= md_direct::max_order) return;
#endif
    switch (lk) {
    case 0: unrolled_contract_int3c2e<0,42,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, kbase); break;
    case 1: unrolled_contract_int3c2e<1,42,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, kbase); break;
    case 2: unrolled_contract_int3c2e<2,42,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, kbase); break;
    case 3: unrolled_contract_int3c2e<3,42,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, kbase); break;
    case 4: unrolled_contract_int3c2e<4,42,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, kbase); break;
    case 5: unrolled_contract_int3c2e<5,42,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, kbase); break;
    case 6: unrolled_contract_int3c2e<6,30,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, kbase); break;
    }
}

// IJ_SIZE bounds the number of (Rt_id-strided) ij Hermite components handled
// by a single thread; picked per LK to match the nsp_per_block/Rt_stride
// combinations produced by the host-side sizing formula in j_engine_3c2e.py.
template <int LK, int IJ_SIZE, int RT_SIZE, int LIJ_SHIFT = 0, typename Real = double> __device__ inline
void unroll_contract_auxvec(RysIntEnvVars& envs, Real *vj_out, const Real *auxvec,
                            double omega, int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc,
                            int *aux_loc, int *nsp_lookup)
{
    setup_context();

    DECLARE_SHARED(int, shl_pair0);
    DECLARE_SHARED(int, shl_pair1);
    DECLARE_SHARED(int, ksh0);
    DECLARE_SHARED(int, ksh1);
    DECLARE_SHARED(int, order);
    DECLARE_SHARED(int, nf3ij);
    DECLARE_SHARED(int, nsp_per_block);
    DECLARE_SHARED(int, Rt_stride);
    DYNAMIC_SHARED_PTR(char, shared_raw);
    Real *shared_memory = reinterpret_cast<Real *>(shared_raw);
    constexpr int lk = LK;
    constexpr int nfk = (lk + 1) * (lk + 2) / 2;
    constexpr int nf3k = nfk * (lk + 3) / 3;
    int sp_block_id = gridDim_x - blockIdx_x - 1;
    int ksh_block_id = gridDim_y - blockIdx_y - 1;
    int thread_id = threadIdx_x;
    int *bas = envs.bas;
    double *env = envs.env;
    if (thread_id == 0) {
        ksh0 = ksh_offsets[ksh_block_id];
        ksh1 = ksh_offsets[ksh_block_id+1];
        shl_pair0 = shl_pair_offsets[sp_block_id];
        shl_pair1 = shl_pair_offsets[sp_block_id+1];
    }
    __syncthreads();
    int bas_ij0 = bas_ij_idx[shl_pair0];
    int ish0 = bas_ij0 / envs.nbas;
    int jsh0 = bas_ij0 % envs.nbas;
    int li = bas[ANG_OF + ish0*BAS_SLOTS];
    int lj = bas[ANG_OF + jsh0*BAS_SLOTS];
    int lij = li + lj + LIJ_SHIFT;
    if (thread_id == 0) {
        order = lij + lk;
        nf3ij = (lij+1)*(lij+2)*(lij+3) / 6;
        nsp_per_block = nsp_lookup[lij*(L_AUX_MAX+1)+lk];
        Rt_stride = blockDim_x / nsp_per_block;
    }
    __syncthreads();
    int sp_id = thread_id % nsp_per_block;
    int Rt_id = thread_id / nsp_per_block;
    Real *auxvec_cache = shared_memory;
    Real *gamma_inc = auxvec_cache + nf3k + sp_id;
    Real *Rt = gamma_inc + (order+1) * nsp_per_block;
    const uint16_t *p1_ij = Rt2_kl_ij + Rt2_idx_offsets[lij*RT2_MAX+lk];
    const int8_t *efg_phase = c_Rt2_efg_phase + Rt2_idx_offsets[lk];

    for (int pair_ij = shl_pair0+sp_id; pair_ij < shl_pair1+sp_id; pair_ij += nsp_per_block) {
        Real vj_xyz[IJ_SIZE];
#pragma unroll
        for (int n = 0; n < IJ_SIZE; ++n) {
            vj_xyz[n] = (Real)0;
        }
        int bas_ij;
        if (pair_ij < shl_pair1) {
            bas_ij = bas_ij_idx[pair_ij];
        } else {
            bas_ij = bas_ij_idx[shl_pair0];
        }
        int ish = bas_ij / envs.nbas;
        int jsh = bas_ij % envs.nbas;
        double ai = env[bas[ish*BAS_SLOTS+PTR_EXP]];
        double aj = env[bas[jsh*BAS_SLOTS+PTR_EXP]];
        double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
        double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
        double aij = ai + aj;
        double xij = (ai * ri[0] + aj * rj[0]) / aij;
        double yij = (ai * ri[1] + aj * rj[1]) / aij;
        double zij = (ai * ri[2] + aj * rj[2]) / aij;

        for (int ksh = ksh0; ksh < ksh1; ++ksh) {
            __syncthreads();
            int k_loc0 = aux_loc[ksh - envs.nbas];
            if (thread_id < nf3k) {
                auxvec_cache[thread_id] = (Real)efg_phase[thread_id] *
                    auxvec[k_loc0+thread_id];
            }
            double *rk = env + bas[ksh*BAS_SLOTS+PTR_BAS_COORD];
            Real xpq = (Real)(xij - rk[0]);
            Real ypq = (Real)(yij - rk[1]);
            Real zpq = (Real)(zij - rk[2]);
            Real rr = xpq*xpq + ypq*ypq + zpq*zpq;
            int expk = bas[ksh*BAS_SLOTS+PTR_EXP];
            double ak = env[expk];
            Real theta = (Real)(aij * ak / (aij + ak));
            if (Rt_id == 0) {
                Real fac = (Real)(PI_FAC/(aij*ak*sqrt(aij+ak)));
                if (pair_ij >= shl_pair1) {
                    fac = (Real)0;
                }
                boys_fn(gamma_inc, theta, rr, omega, fac, order, 0, nsp_per_block);
                Rt[0] = gamma_inc[order*nsp_per_block];
                if (order >= 1) {
                    Real _Rt_0 = Rt[0];
                    Rt[1*nsp_per_block] = zpq * _Rt_0;
                    Rt[2*nsp_per_block] = ypq * _Rt_0;
                    Rt[3*nsp_per_block] = xpq * _Rt_0;
                    Rt[0] = gamma_inc[(order-1)*nsp_per_block];
                }
                if (order >= 2) {
                    Real _Rt_0 = Rt[0];
                    Real _Rt_1 = Rt[1*nsp_per_block];
                    Real _Rt_2 = Rt[2*nsp_per_block];
                    Real _Rt_3 = Rt[3*nsp_per_block];
                    Rt[1*nsp_per_block] = zpq * _Rt_0;
                    Rt[2*nsp_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3*nsp_per_block] = ypq * _Rt_0;
                    Rt[4*nsp_per_block] = ypq * _Rt_1;
                    Rt[5*nsp_per_block] = ypq * _Rt_2 + _Rt_0;
                    Rt[6*nsp_per_block] = xpq * _Rt_0;
                    Rt[7*nsp_per_block] = xpq * _Rt_1;
                    Rt[8*nsp_per_block] = xpq * _Rt_2;
                    Rt[9*nsp_per_block] = xpq * _Rt_3 + _Rt_0;
                    Rt[0] = gamma_inc[(order-2)*nsp_per_block];
                }
                if (order >= 3) {
                    Real _Rt_0 = Rt[0];
                    Real _Rt_1 = Rt[1*nsp_per_block];
                    Real _Rt_2 = Rt[2*nsp_per_block];
                    Real _Rt_3 = Rt[3*nsp_per_block];
                    Real _Rt_4 = Rt[4*nsp_per_block];
                    Real _Rt_5 = Rt[5*nsp_per_block];
                    Real _Rt_6 = Rt[6*nsp_per_block];
                    Real _Rt_7 = Rt[7*nsp_per_block];
                    Real _Rt_8 = Rt[8*nsp_per_block];
                    Real _Rt_9 = Rt[9*nsp_per_block];
                    Rt[1 *nsp_per_block] = zpq * _Rt_0;
                    Rt[2 *nsp_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3 *nsp_per_block] = zpq * _Rt_2 + _Rt_1 * (Real)2;
                    Rt[4 *nsp_per_block] = ypq * _Rt_0;
                    Rt[5 *nsp_per_block] = ypq * _Rt_1;
                    Rt[6 *nsp_per_block] = ypq * _Rt_2;
                    Rt[7 *nsp_per_block] = ypq * _Rt_3 + _Rt_0;
                    Rt[8 *nsp_per_block] = ypq * _Rt_4 + _Rt_1;
                    Rt[9 *nsp_per_block] = ypq * _Rt_5 + _Rt_3 * (Real)2;
                    Rt[10*nsp_per_block] = xpq * _Rt_0;
                    Rt[11*nsp_per_block] = xpq * _Rt_1;
                    Rt[12*nsp_per_block] = xpq * _Rt_2;
                    Rt[13*nsp_per_block] = xpq * _Rt_3;
                    Rt[14*nsp_per_block] = xpq * _Rt_4;
                    Rt[15*nsp_per_block] = xpq * _Rt_5;
                    Rt[16*nsp_per_block] = xpq * _Rt_6 + _Rt_0;
                    Rt[17*nsp_per_block] = xpq * _Rt_7 + _Rt_1;
                    Rt[18*nsp_per_block] = xpq * _Rt_8 + _Rt_3;
                    Rt[19*nsp_per_block] = xpq * _Rt_9 + _Rt_6 * (Real)2;
                    Rt[0] = gamma_inc[(order-3)*nsp_per_block];
                }
            }
            for (int n = 4; n <= order; ++n) {
                __syncthreads();
                iter_Rt_n<RT_SIZE, Real>(Rt, xpq, ypq, zpq, n, nsp_per_block, Rt_id, Rt_stride);
                if (Rt_id == 0) {
                    Rt[0] = gamma_inc[(order-n)*nsp_per_block];
                }
            }
            __syncthreads();

            if (pair_ij < shl_pair1) {
#pragma unroll
                for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                    if (i >= nf3ij) break;
                    _dot_aux<LK, Real>(vj_xyz[n], Rt, auxvec_cache, p1_ij, nf3ij, i,
                                       nsp_per_block);
                }
            }
        }

        if (pair_ij < shl_pair1) {
            int ij_loc0 = pair_ij_loc[pair_ij];
#pragma unroll
            for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                if (i >= nf3ij) break;
                atomicAdd(vj_out+ij_loc0+i, vj_xyz[n]);
            }
        }
    }
}

__global__ static
void contract_auxvec_kernel(RysIntEnvVars envs, JKMatrix jk,
                            int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc,
                            int *aux_loc, int *nsp_lookup)
{
    setup_context();
    int ksh_block_id = gridDim_y - blockIdx_y - 1;
    int ksh = ksh_offsets[ksh_block_id];
    int lk = envs.bas[ANG_OF + ksh*BAS_SLOTS];
#ifdef USE_SYCL
    int p = shl_pair_offsets[gridDim_x - blockIdx_x - 1];
    if (jk.omega == 0 && lk <= md_direct::max_aux_l &&
        lk + md_direct::pair_order(envs, bas_ij_idx[p]) <= md_direct::max_order) return;
#endif
    switch (lk) {
    case 0: unroll_contract_auxvec<0,35,35,0,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup); break;
    case 1: unroll_contract_auxvec<1,21,35,0,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup); break;
    case 2: unroll_contract_auxvec<2,15,35,0,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup); break;
    case 3: unroll_contract_auxvec<3,11,35,0,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup); break;
    case 4: unroll_contract_auxvec<4, 8,35,0,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup); break;
    case 5: unroll_contract_auxvec<5, 8,21,0,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup); break;
    case 6: unroll_contract_auxvec<6, 8,21,0,double>(envs, jk.vj, jk.dm, jk.omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup); break;
    }
}

static DEVICE_CONST int c_tuv_unshift_off[9] = {0,4,14,34,69,125,209,329,494};
static DEVICE_CONST uint8_t c_tuv_unshift_x[494] = {255,255,255,0,255,255,255,255,255,255,0,1,2,3,255,255,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119};
static DEVICE_CONST uint8_t c_tuv_unshift_y[494] = {255,255,0,255,255,255,255,0,1,2,255,255,3,255,255,255,255,255,0,1,2,3,4,5,255,255,255,6,7,8,255,255,9,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,255,255,255,255,10,11,12,13,14,15,255,255,255,16,17,18,255,255,19,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,255,255,255,255,255,15,16,17,18,19,20,21,22,23,24,255,255,255,255,25,26,27,28,29,30,255,255,255,31,32,33,255,255,34,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,255,255,255,255,255,255,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,255,255,255,255,255,36,37,38,39,40,41,42,43,44,45,255,255,255,255,46,47,48,49,50,51,255,255,255,52,53,54,255,255,55,255,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,255,255,255,255,255,255,255,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,255,255,255,255,255,255,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,255,255,255,255,255,64,65,66,67,68,69,70,71,72,73,255,255,255,255,74,75,76,77,78,79,255,255,255,80,81,82,255,255,83,255,255,255,255,255,255,255,255,255,255,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,255,255,255,255,255,255,255,255,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,255,255,255,255,255,255,255,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,255,255,255,255,255,255,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,255,255,255,255,255,100,101,102,103,104,105,106,107,108,109,255,255,255,255,110,111,112,113,114,115,255,255,255,116,117,118,255,255,119,255};
static DEVICE_CONST uint8_t c_tuv_unshift_z[494] = {255,0,255,255,255,0,1,255,2,255,255,3,255,255,255,0,1,2,255,3,4,255,5,255,255,6,7,255,8,255,255,9,255,255,255,0,1,2,3,255,4,5,6,255,7,8,255,9,255,255,10,11,12,255,13,14,255,15,255,255,16,17,255,18,255,255,19,255,255,255,0,1,2,3,4,255,5,6,7,8,255,9,10,11,255,12,13,255,14,255,255,15,16,17,18,255,19,20,21,255,22,23,255,24,255,255,25,26,27,255,28,29,255,30,255,255,31,32,255,33,255,255,34,255,255,255,0,1,2,3,4,5,255,6,7,8,9,10,255,11,12,13,14,255,15,16,17,255,18,19,255,20,255,255,21,22,23,24,25,255,26,27,28,29,255,30,31,32,255,33,34,255,35,255,255,36,37,38,39,255,40,41,42,255,43,44,255,45,255,255,46,47,48,255,49,50,255,51,255,255,52,53,255,54,255,255,55,255,255,255,0,1,2,3,4,5,6,255,7,8,9,10,11,12,255,13,14,15,16,17,255,18,19,20,21,255,22,23,24,255,25,26,255,27,255,255,28,29,30,31,32,33,255,34,35,36,37,38,255,39,40,41,42,255,43,44,45,255,46,47,255,48,255,255,49,50,51,52,53,255,54,55,56,57,255,58,59,60,255,61,62,255,63,255,255,64,65,66,67,255,68,69,70,255,71,72,255,73,255,255,74,75,76,255,77,78,255,79,255,255,80,81,255,82,255,255,83,255,255,255,0,1,2,3,4,5,6,7,255,8,9,10,11,12,13,14,255,15,16,17,18,19,20,255,21,22,23,24,25,255,26,27,28,29,255,30,31,32,255,33,34,255,35,255,255,36,37,38,39,40,41,42,255,43,44,45,46,47,48,255,49,50,51,52,53,255,54,55,56,57,255,58,59,60,255,61,62,255,63,255,255,64,65,66,67,68,69,255,70,71,72,73,74,255,75,76,77,78,255,79,80,81,255,82,83,255,84,255,255,85,86,87,88,89,255,90,91,92,93,255,94,95,96,255,97,98,255,99,255,255,100,101,102,103,255,104,105,106,255,107,108,255,109,255,255,110,111,112,255,113,114,255,115,255,255,116,117,255,118,255,255,119,255,255};

// Single-pass fused MD gradient kernel: computes BOTH vj_xyz_p1 (for ej_i/ej_j)
// AND ej_aux (for auxiliary basis gradient) from ONE Rt evaluation per (pair_ij, ksh)!
template <int LK, int IJ_SIZE, int RT_SIZE> __device__ inline
void unroll_contract_auxvec_p1_fused(RysIntEnvVars& envs, double *vj_out, double *ej_aux,
                                     const double *dm_xyz, const double *auxvec, double omega,
                                     int *shl_pair_offsets, int *ksh_offsets,
                                     uint32_t *bas_ij_idx, int *pair_ij_loc0,
                                     int *pair_ij_loc1, int *aux_loc, int *nsp_lookup)
{
    setup_context();

    DECLARE_SHARED(int, shl_pair0);
    DECLARE_SHARED(int, shl_pair1);
    DECLARE_SHARED(int, ksh0);
    DECLARE_SHARED(int, ksh1);
    DECLARE_SHARED(int, order);
    DECLARE_SHARED(int, nf3ij1);
    DECLARE_SHARED(int, nsp_per_block);
    DECLARE_SHARED(int, Rt_stride);
    DECLARE_SHARED(double, red_buf, [24]);
    DYNAMIC_SHARED_PTR(char, shared_raw);
    double *shared_memory = reinterpret_cast<double *>(shared_raw);
    constexpr int lk = LK;
    constexpr int nfk = (lk + 1) * (lk + 2) / 2;
    constexpr int nf3k = nfk * (lk + 3) / 3;
    constexpr int nwarps = THREADS / WARP_SIZE;
    int sp_block_id = gridDim_x - blockIdx_x - 1;
    int ksh_block_id = gridDim_y - blockIdx_y - 1;
    int thread_id = threadIdx_x;
    int lane = thread_id % WARP_SIZE;
    int wid  = thread_id / WARP_SIZE;
    int *bas = envs.bas;
    double *env = envs.env;
    if (thread_id == 0) {
        ksh0 = ksh_offsets[ksh_block_id];
        ksh1 = ksh_offsets[ksh_block_id+1];
        shl_pair0 = shl_pair_offsets[sp_block_id];
        shl_pair1 = shl_pair_offsets[sp_block_id+1];
    }
    __syncthreads();
    int bas_ij0 = bas_ij_idx[shl_pair0];
    int ish0 = bas_ij0 / envs.nbas;
    int jsh0 = bas_ij0 % envs.nbas;
    int li = bas[ANG_OF + ish0*BAS_SLOTS];
    int lj = bas[ANG_OF + jsh0*BAS_SLOTS];
    int lij0 = li + lj;
    int lij1 = lij0 + 1;
    if (thread_id == 0) {
        order = lij1 + lk;
        nf3ij1 = (lij1+1)*(lij1+2)*(lij1+3) / 6;
        nsp_per_block = nsp_lookup[lij1*(L_AUX_MAX+1)+lk];
        Rt_stride = blockDim_x / nsp_per_block;
    }
    __syncthreads();
    int sp_id = thread_id % nsp_per_block;
    int Rt_id = thread_id / nsp_per_block;
    double *auxvec_cache = shared_memory;
    double *gamma_inc = auxvec_cache + nf3k + sp_id;
    double *Rt = gamma_inc + (order+1) * nsp_per_block;
    const uint16_t *p1_ij = Rt2_kl_ij + Rt2_idx_offsets[lij1*RT2_MAX+lk];
    const int8_t *efg_phase = c_Rt2_efg_phase + Rt2_idx_offsets[lk];
    int uoff = c_tuv_unshift_off[lij0];
    const uint8_t *ux_tab = c_tuv_unshift_x + uoff;
    const uint8_t *uy_tab = c_tuv_unshift_y + uoff;
    const uint8_t *uz_tab = c_tuv_unshift_z + uoff;

    for (int pair_ij = shl_pair0+sp_id; pair_ij < shl_pair1+sp_id; pair_ij += nsp_per_block) {
        double vj_xyz[IJ_SIZE];
#pragma unroll
        for (int n = 0; n < IJ_SIZE; ++n) {
            vj_xyz[n] = 0.0;
        }
        int valid_pair = (pair_ij < shl_pair1);
        int bas_ij = valid_pair ? bas_ij_idx[pair_ij] : bas_ij_idx[shl_pair0];
        int ish = bas_ij / envs.nbas;
        int jsh = bas_ij % envs.nbas;
        double ai = env[bas[ish*BAS_SLOTS+PTR_EXP]];
        double aj = env[bas[jsh*BAS_SLOTS+PTR_EXP]];
        double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
        double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
        double aij = ai + aj;
        double xij = (ai * ri[0] + aj * rj[0]) / aij;
        double yij = (ai * ri[1] + aj * rj[1]) / aij;
        double zij = (ai * ri[2] + aj * rj[2]) / aij;
        const double *dm_p = (ej_aux != NULL && valid_pair) ? (dm_xyz + pair_ij_loc0[pair_ij]) : NULL;

        for (int ksh = ksh0; ksh < ksh1; ++ksh) {
            __syncthreads();
            int k_loc0 = aux_loc[ksh - envs.nbas];
            if (thread_id < nf3k) {
                auxvec_cache[thread_id] = efg_phase[thread_id] * auxvec[k_loc0+thread_id];
            }
            double *rk = env + bas[ksh*BAS_SLOTS+PTR_BAS_COORD];
            double xpq = xij - rk[0];
            double ypq = yij - rk[1];
            double zpq = zij - rk[2];
            double rr = xpq*xpq + ypq*ypq + zpq*zpq;
            double ak = env[bas[ksh*BAS_SLOTS+PTR_EXP]];
            double theta = aij * ak / (aij + ak);
            if (Rt_id == 0) {
                double fac = valid_pair ? (PI_FAC/(aij*ak*sqrt(aij+ak))) : 0.0;
                boys_fn(gamma_inc, theta, rr, omega, fac, order, 0, nsp_per_block);
                Rt[0] = gamma_inc[order*nsp_per_block];
                if (order >= 1) {
                    double _Rt_0 = Rt[0];
                    Rt[1*nsp_per_block] = zpq * _Rt_0;
                    Rt[2*nsp_per_block] = ypq * _Rt_0;
                    Rt[3*nsp_per_block] = xpq * _Rt_0;
                    Rt[0] = gamma_inc[(order-1)*nsp_per_block];
                }
                if (order >= 2) {
                    double _Rt_0 = Rt[0];
                    double _Rt_1 = Rt[1*nsp_per_block];
                    double _Rt_2 = Rt[2*nsp_per_block];
                    double _Rt_3 = Rt[3*nsp_per_block];
                    Rt[1*nsp_per_block] = zpq * _Rt_0;
                    Rt[2*nsp_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3*nsp_per_block] = ypq * _Rt_0;
                    Rt[4*nsp_per_block] = ypq * _Rt_1;
                    Rt[5*nsp_per_block] = ypq * _Rt_2 + _Rt_0;
                    Rt[6*nsp_per_block] = xpq * _Rt_0;
                    Rt[7*nsp_per_block] = xpq * _Rt_1;
                    Rt[8*nsp_per_block] = xpq * _Rt_2;
                    Rt[9*nsp_per_block] = xpq * _Rt_3 + _Rt_0;
                    Rt[0] = gamma_inc[(order-2)*nsp_per_block];
                }
                if (order >= 3) {
                    double _Rt_0 = Rt[0];
                    double _Rt_1 = Rt[1*nsp_per_block];
                    double _Rt_2 = Rt[2*nsp_per_block];
                    double _Rt_3 = Rt[3*nsp_per_block];
                    double _Rt_4 = Rt[4*nsp_per_block];
                    double _Rt_5 = Rt[5*nsp_per_block];
                    double _Rt_6 = Rt[6*nsp_per_block];
                    double _Rt_7 = Rt[7*nsp_per_block];
                    double _Rt_8 = Rt[8*nsp_per_block];
                    double _Rt_9 = Rt[9*nsp_per_block];
                    Rt[1 *nsp_per_block] = zpq * _Rt_0;
                    Rt[2 *nsp_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3 *nsp_per_block] = zpq * _Rt_2 + _Rt_1 * 2;
                    Rt[4 *nsp_per_block] = ypq * _Rt_0;
                    Rt[5 *nsp_per_block] = ypq * _Rt_1;
                    Rt[6 *nsp_per_block] = ypq * _Rt_2;
                    Rt[7 *nsp_per_block] = ypq * _Rt_3 + _Rt_0;
                    Rt[8 *nsp_per_block] = ypq * _Rt_4 + _Rt_1;
                    Rt[9 *nsp_per_block] = ypq * _Rt_5 + _Rt_3 * 2;
                    Rt[10*nsp_per_block] = xpq * _Rt_0;
                    Rt[11*nsp_per_block] = xpq * _Rt_1;
                    Rt[12*nsp_per_block] = xpq * _Rt_2;
                    Rt[13*nsp_per_block] = xpq * _Rt_3;
                    Rt[14*nsp_per_block] = xpq * _Rt_4;
                    Rt[15*nsp_per_block] = xpq * _Rt_5;
                    Rt[16*nsp_per_block] = xpq * _Rt_6 + _Rt_0;
                    Rt[17*nsp_per_block] = xpq * _Rt_7 + _Rt_1;
                    Rt[18*nsp_per_block] = xpq * _Rt_8 + _Rt_3;
                    Rt[19*nsp_per_block] = xpq * _Rt_9 + _Rt_6 * 2;
                    Rt[0] = gamma_inc[(order-3)*nsp_per_block];
                }
            }
            for (int n = 4; n <= order; ++n) {
                __syncthreads();
                iter_Rt_n<RT_SIZE, double>(Rt, xpq, ypq, zpq, n, nsp_per_block, Rt_id, Rt_stride);
                if (Rt_id == 0) {
                    Rt[0] = gamma_inc[(order-n)*nsp_per_block];
                }
            }
            __syncthreads();

            double gx = 0.0, gy = 0.0, gz = 0.0;
            if (valid_pair) {
#pragma unroll
                for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                    if (i >= nf3ij1) break;
                    double vk = 0.0;
                    _dot_aux<LK, double>(vk, Rt, auxvec_cache, p1_ij, nf3ij1, i, nsp_per_block);
                    vj_xyz[n] += vk;
                    if (dm_p != NULL) {
                        uint8_t ux = ux_tab[i];
                        uint8_t uy = uy_tab[i];
                        uint8_t uz = uz_tab[i];
                        if (ux != 255) gx -= dm_p[ux] * vk;
                        if (uy != 255) gy -= dm_p[uy] * vk;
                        if (uz != 255) gz -= dm_p[uz] * vk;
                    }
                }
            }
            if (ej_aux != NULL) {
#ifdef USE_SYCL
                double vx = sycl::reduce_over_group(item.get_group(), gx, sycl::plus<double>());
                double vy = sycl::reduce_over_group(item.get_group(), gy, sycl::plus<double>());
                double vz = sycl::reduce_over_group(item.get_group(), gz, sycl::plus<double>());
                if (thread_id == 0) {
                    int ka = bas[ksh*BAS_SLOTS+ATOM_OF] - envs.natm;
                    atomicAdd(ej_aux + ka*3 + 0, vx);
                    atomicAdd(ej_aux + ka*3 + 1, vy);
                    atomicAdd(ej_aux + ka*3 + 2, vz);
                }
#else
                for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                    gx += __shfl_down_sync(WARP_FULL_MASK, gx, offset, WARP_SIZE);
                    gy += __shfl_down_sync(WARP_FULL_MASK, gy, offset, WARP_SIZE);
                    gz += __shfl_down_sync(WARP_FULL_MASK, gz, offset, WARP_SIZE);
                }
                if (lane == 0) {
                    red_buf[wid] = gx;
                    red_buf[8 + wid] = gy;
                    red_buf[16 + wid] = gz;
                }
                __syncthreads();
                if (thread_id < nwarps) {
                    double vx = red_buf[thread_id];
                    double vy = red_buf[8 + thread_id];
                    double vz = red_buf[16 + thread_id];
                    constexpr unsigned int mask = (1u << nwarps) - 1;
                    for (int offset = nwarps/2; offset > 0; offset >>= 1) {
                        vx += __shfl_down_sync(mask, vx, offset, nwarps);
                        vy += __shfl_down_sync(mask, vy, offset, nwarps);
                        vz += __shfl_down_sync(mask, vz, offset, nwarps);
                    }
                    if (thread_id == 0) {
                        int ka = bas[ksh*BAS_SLOTS+ATOM_OF] - envs.natm;
                        atomicAdd(ej_aux + ka*3 + 0, vx);
                        atomicAdd(ej_aux + ka*3 + 1, vy);
                        atomicAdd(ej_aux + ka*3 + 2, vz);
                    }
                }
#endif
            }
        }

        if (valid_pair) {
            int ij_loc0 = pair_ij_loc1[pair_ij];
#pragma unroll
            for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                if (i >= nf3ij1) break;
                atomicAdd(vj_out+ij_loc0+i, vj_xyz[n]);
            }
        }
    }
}

__global__ static
void contract_auxvec_p1_fused_kernel(RysIntEnvVars envs, double *vj_out, double *ej_aux,
                                     const double *dm_xyz, const double *auxvec, double omega,
                                     int *shl_pair_offsets, int *ksh_offsets,
                                     uint32_t *bas_ij_idx, int *pair_ij_loc0,
                                     int *pair_ij_loc1, int *aux_loc, int *nsp_lookup)
{
    setup_context();
    int ksh_block_id = gridDim_y - blockIdx_y - 1;
    int ksh = ksh_offsets[ksh_block_id];
    int lk = envs.bas[ANG_OF + ksh*BAS_SLOTS];
#ifdef USE_SYCL
    int p = shl_pair_offsets[gridDim_x - blockIdx_x - 1];
    if (omega == 0 && lk <= md_direct::max_aux_l &&
        lk + md_direct::pair_order(envs, bas_ij_idx[p]) <= md_direct::max_order) return;
#endif
    switch (lk) {
    case 0: unroll_contract_auxvec_p1_fused<0,35,35>(envs, vj_out, ej_aux, dm_xyz, auxvec, omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc0, pair_ij_loc1, aux_loc, nsp_lookup); break;
    case 1: unroll_contract_auxvec_p1_fused<1,21,35>(envs, vj_out, ej_aux, dm_xyz, auxvec, omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc0, pair_ij_loc1, aux_loc, nsp_lookup); break;
    case 2: unroll_contract_auxvec_p1_fused<2,15,35>(envs, vj_out, ej_aux, dm_xyz, auxvec, omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc0, pair_ij_loc1, aux_loc, nsp_lookup); break;
    case 3: unroll_contract_auxvec_p1_fused<3,11,35>(envs, vj_out, ej_aux, dm_xyz, auxvec, omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc0, pair_ij_loc1, aux_loc, nsp_lookup); break;
    case 4: unroll_contract_auxvec_p1_fused<4, 8,35>(envs, vj_out, ej_aux, dm_xyz, auxvec, omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc0, pair_ij_loc1, aux_loc, nsp_lookup); break;
    case 5: unroll_contract_auxvec_p1_fused<5, 8,21>(envs, vj_out, ej_aux, dm_xyz, auxvec, omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc0, pair_ij_loc1, aux_loc, nsp_lookup); break;
    case 6: unroll_contract_auxvec_p1_fused<6, 8,21>(envs, vj_out, ej_aux, dm_xyz, auxvec, omega, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc0, pair_ij_loc1, aux_loc, nsp_lookup); break;
    }
}

extern "C" {
int contract_int3c2e_auxvec_p1_fused(double *vj, double *ej_aux,
                                     const double *dm_xyz, const double *auxvec,
                                     RysIntEnvVars *envs, int shm_size,
                                     int nbatches_shl_pair, int nbatches_ksh,
                                     int *shl_pair_offsets, int *ksh_offsets,
                                     uint32_t *bas_ij_idx, int *pair_ij_loc0,
                                     int *pair_ij_loc1, int *aux_loc,
                                     int *nsp_lookup, double omega, cudaStream_t stream)
{
    cudaFuncSetAttribute(contract_auxvec_p1_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    auto threads = make_block(THREADS, 1);
    auto blocks = make_grid(nbatches_shl_pair, nbatches_ksh);
#ifdef USE_SYCL
    if (omega == 0) {
        md_direct::AuxArgs args = {vj, ej_aux, dm_xyz, auxvec, pair_ij_loc1, pair_ij_loc0, aux_loc};
        LAUNCH_KERNEL(md_direct::ip1_kernel<2>, blocks, threads, 0, stream,
                      *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
        LAUNCH_KERNEL(md_direct::ip1_kernel<5>, blocks, threads, 0, stream,
                      *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
        LAUNCH_KERNEL(md_direct::ip1_kernel<6>, blocks, threads, 0, stream,
                      *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
        LAUNCH_KERNEL(md_direct::ip1_kernel<7>, blocks, threads, 0, stream,
                      *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
        LAUNCH_KERNEL(md_direct::ip1_kernel<8>, blocks, threads, 0, stream,
                      *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
    }
#endif
    LAUNCH_KERNEL(contract_auxvec_p1_fused_kernel, blocks, threads, shm_size, stream,
                  *envs, vj, ej_aux, dm_xyz, auxvec, omega,
                  shl_pair_offsets, ksh_offsets, bas_ij_idx,
                  pair_ij_loc0, pair_ij_loc1, aux_loc, nsp_lookup);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in contract_int3c2e_auxvec_p1_fused, error message = %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

// contract('ijP,ji->P', int3c2e, dm)
static int contract_dm_impl(bool radial, int npair, void *scratch, double *vj, double *dm, int n_dm, int naux,
                        RysIntEnvVars *envs, int shm_size,
                        int nbatches_shl_pair, int nksh,
                        int *shl_pair_offsets, uint32_t *bas_ij_idx,
                        int *pair_ij_loc, int *nsp_lookup, double omega, cudaStream_t stream)
{
    assert(n_dm == 1);
    JKMatrix jk = {vj, NULL, dm, n_dm, 0, omega};
    cudaFuncSetAttribute(contract_int3c2e_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    auto threads = make_block(THREADS, 1);
    auto blocks = make_grid(nksh, nbatches_shl_pair);
#ifdef USE_SYCL
    if (omega == 0) {
        auto centers = static_cast<md_direct::Pair *>(scratch);
        if (centers != nullptr) {
            auto groups = make_grid((npair + THREADS - 1) / THREADS);
            LAUNCH_KERNEL(md_direct::prepare_centers, groups, threads, 0, stream,
                          *envs, npair, bas_ij_idx, centers);
        }
        // Smaller groups improve occupancy for long pair lists. The
        // cooperative high-order fallback still uses its full layout.
        auto direct = make_block(npair >= 16384 ? 64 : 128, 1);
        if (radial) {
            LAUNCH_KERNEL(md_direct::dm_radial_kernel<2>, blocks, direct, 0, stream,
                          *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, centers);
            LAUNCH_KERNEL(md_direct::dm_radial_kernel<4>, blocks, direct, 0, stream,
                          *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, centers);
            LAUNCH_KERNEL(md_direct::dm_radial_kernel<6>, blocks, direct, 0, stream,
                          *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, centers);
        } else {
            LAUNCH_KERNEL(md_direct::dm_kernel<2>, blocks, direct, 0, stream,
                          *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, centers);
            LAUNCH_KERNEL(md_direct::dm_kernel<4>, blocks, direct, 0, stream,
                          *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, centers);
            LAUNCH_KERNEL(md_direct::dm_kernel<6>, blocks, direct, 0, stream,
                          *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, centers);
        }
        LAUNCH_KERNEL(md_direct::dm_kernel<7>, blocks, direct, 0, stream,
                      *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, centers);
        LAUNCH_KERNEL(md_direct::dm_kernel<8>, blocks, direct, 0, stream,
                      *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, centers);
    }
#endif
    LAUNCH_KERNEL( contract_int3c2e_kernel, blocks, threads, shm_size, stream,
                        *envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, 0);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in contract_int3c2e_dm, error message = %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int contract_int3c2e_dm(double *vj, double *dm, int n_dm, int naux,
                        RysIntEnvVars *envs, int shm_size,
                        int nbatches_shl_pair, int nksh,
                        int *shl_pair_offsets, uint32_t *bas_ij_idx,
                        int *pair_ij_loc, int *nsp_lookup, double omega, cudaStream_t stream)
{
    return contract_dm_impl(false, 0, nullptr, vj, dm, n_dm, naux, envs, shm_size,
                            nbatches_shl_pair, nksh, shl_pair_offsets, bas_ij_idx,
                            pair_ij_loc, nsp_lookup, omega, stream);
}

#ifdef USE_SYCL
int sycl_contract_dm_centers(int npair, double *scratch, double *vj, double *dm,
                             int n_dm, int naux, RysIntEnvVars *envs, int shm_size,
                             int nbatches_shl_pair, int nksh, int *shl_pair_offsets,
                             uint32_t *bas_ij_idx, int *pair_ij_loc, int *nsp_lookup,
                             double omega, cudaStream_t stream)
{
    return contract_dm_impl(false, npair, scratch, vj, dm, n_dm, naux, envs, shm_size,
                            nbatches_shl_pair, nksh, shl_pair_offsets, bas_ij_idx,
                            pair_ij_loc, nsp_lookup, omega, stream);
}

// orders is host-only and valid until submission returns. The first
// nbatches entries describe the pair list after any density screening.
// The remaining nk entries describe auxiliary shells in storage order.
int sycl_contract_dm_ordered(const int *orders, int size, int npair, double *scratch,
                            double *vj, double *dm, int n_dm, int naux,
                            RysIntEnvVars *envs, int shm_size, int nbatches, int nk,
                            int *sp, uint32_t *pairs, int *loc, int *lookup,
                            double omega, cudaStream_t stream)
{
    if (!orders || nbatches <= 0 || nk <= 0 || nbatches > size || nk != size - nbatches ||
        !scratch || npair < 256 || npair > (1 << 20) || !vj || !dm || n_dm != 1 ||
        !envs || !sp || !pairs || !loc || !lookup || naux < nk || omega != 0.)
        return 1;
    for (int i = 0; i < size; ++i)
        if (orders[i] < 0 || orders[i] > (i < nbatches ? 6 : 4)) return 1;

    JKMatrix jk = {vj, NULL, dm, 1, 0, omega};
    auto centers = reinterpret_cast<md_direct::Pair *>(scratch);
    auto threads = make_block(THREADS, 1);
    auto direct = make_block(npair >= 16384 ? 64 : 128, 1);
    auto prep = make_grid((npair + THREADS - 1) / THREADS);
    LAUNCH_KERNEL(md_direct::prepare_centers, prep, threads, 0, stream,
                  *envs, npair, pairs, centers);

    const int *aux = orders + nbatches;
    for (int k = 0, end; k < nk; k = end) {
        for (end = k + 1; end < nk && aux[end] == aux[k]; ++end) {}
        for (int p = 0, next; p < nbatches; p = next) {
            for (next = p + 1; next < nbatches && orders[next] == orders[p]; ++next) {}
            auto blocks = make_grid(end - k, next - p);
            auto offsets = sp + p;
            md_direct::select_orders(5 * orders[p] + aux[k], [&](auto tag) {
                constexpr int key = decltype(tag)::value;
                if constexpr (key / 5 + key % 5 <= md_direct::max_order) {
                    LAUNCH_KERNEL(md_direct::dm_ordered_kernel<key>, blocks, direct, 0, stream,
                                  *envs, jk, offsets, pairs, loc, centers, k, nk);
                } else {
                    LAUNCH_KERNEL(contract_int3c2e_kernel, blocks, threads, shm_size, stream,
                                  *envs, jk, offsets, pairs, loc, lookup, k);
                }
            });
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}


int sycl_contract_dm_radial(int npair, double *scratch, double *vj, double *dm,
                             int n_dm, int naux, RysIntEnvVars *envs, int shm_size,
                             int nbatches_shl_pair, int nksh, int *shl_pair_offsets,
                             uint32_t *bas_ij_idx, int *pair_ij_loc, int *nsp_lookup,
                             double omega, cudaStream_t stream)
{
    return contract_dm_impl(true, npair, scratch, vj, dm, n_dm, naux, envs, shm_size,
                            nbatches_shl_pair, nksh, shl_pair_offsets, bas_ij_idx,
                            pair_ij_loc, nsp_lookup, omega, stream);
}
#endif

// contract('ijP,P->ij', int3c2e, auxvec)
static int contract_auxvec_impl(void *shells, double *prefix,
                                double *vj, double *auxvec, int n_dm, int naux,
                                RysIntEnvVars *envs, int shm_size,
                                int nbatches_shl_pair, int nbatches_ksh,
                                int *shl_pair_offsets, int *ksh_offsets,
                                uint32_t *bas_ij_idx, int *pair_ij_loc, int *aux_loc,
                                int *nsp_lookup, double omega, cudaStream_t stream)
{
    assert(n_dm == 1);
    JKMatrix jk = {vj, NULL, auxvec, n_dm, 0, omega};
    cudaFuncSetAttribute(contract_auxvec_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    auto threads = make_block(THREADS, 1);
    auto blocks = make_grid(nbatches_shl_pair, nbatches_ksh);
#ifdef USE_SYCL
    if (omega == 0) {
        md_direct::AuxArgs args = {vj, nullptr, nullptr, auxvec, pair_ij_loc, nullptr, aux_loc};
        if (shells) {
            auto radial = make_block(64, 1);
            auto groups = make_grid((nbatches_ksh + 63) / 64);
            auto data = static_cast<md_direct::RadialShell *>(shells);
            LAUNCH_KERNEL(md_direct::prepare_radial, groups, radial, 0, stream,
                          *envs, args, ksh_offsets, data, prefix, nbatches_ksh);
            LAUNCH_KERNEL(md_direct::aux_radial_kernel<2>, blocks, radial, 0, stream,
                          *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx,
                          data, prefix);
            LAUNCH_KERNEL(md_direct::aux_radial_kernel<4>, blocks, radial, 0, stream,
                          *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx,
                          data, prefix);
            LAUNCH_KERNEL(md_direct::aux_radial_kernel<6>, blocks, radial, 0, stream,
                          *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx,
                          data, prefix);
        } else {
            LAUNCH_KERNEL(md_direct::aux_kernel<2>, blocks, threads, 0, stream,
                          *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
            LAUNCH_KERNEL(md_direct::aux_kernel<4>, blocks, threads, 0, stream,
                          *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
            LAUNCH_KERNEL(md_direct::aux_kernel<6>, blocks, threads, 0, stream,
                          *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
        }
        LAUNCH_KERNEL(md_direct::aux_kernel<7>, blocks, threads, 0, stream,
                      *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
        LAUNCH_KERNEL(md_direct::aux_kernel<8>, blocks, threads, 0, stream,
                      *envs, args, shl_pair_offsets, ksh_offsets, bas_ij_idx);
    }
#endif
    LAUNCH_KERNEL( contract_auxvec_kernel, blocks, threads, shm_size, stream,
                        *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc,
                        aux_loc, nsp_lookup);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in contract_int3c2e_auxvec, error message = %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int contract_int3c2e_auxvec(double *vj, double *auxvec, int n_dm, int naux,
                            RysIntEnvVars *envs, int shm_size,
                            int nbatches_shl_pair, int nbatches_ksh,
                            int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc, int *aux_loc,
                            int *nsp_lookup, double omega, cudaStream_t stream)
{
    return contract_auxvec_impl(nullptr, nullptr, vj, auxvec, n_dm, naux, envs, shm_size,
                                nbatches_shl_pair, nbatches_ksh, shl_pair_offsets, ksh_offsets,
                                bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, omega, stream);
}

#ifdef USE_SYCL
int sycl_contract_auxvec_radial(void *shells, double *prefix,
                                double *vj, double *auxvec, int n_dm, int naux,
                                RysIntEnvVars *envs, int shm_size,
                                int nbatches_shl_pair, int nbatches_ksh,
                                int *shl_pair_offsets, int *ksh_offsets,
                                uint32_t *bas_ij_idx, int *pair_ij_loc, int *aux_loc,
                                int *nsp_lookup, double omega, cudaStream_t stream)
{
    if (!shells || !prefix || omega != 0.) return 1;
    return contract_auxvec_impl(shells, prefix, vj, auxvec, n_dm, naux, envs, shm_size,
                                nbatches_shl_pair, nbatches_ksh, shl_pair_offsets, ksh_offsets,
                                bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, omega, stream);
}
#endif
}
