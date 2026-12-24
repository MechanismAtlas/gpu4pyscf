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

// Register-based Hermite contractions on PVC. Small angular momenta make
// up most of the batches. With one work item per shell pair, the Boys
// values, recurrence and contraction need no scratchpad or barriers.
// Keep the existing cooperative kernels for high orders and nonzero omega.
#pragma once
#include <math.h>
#include "rys/boys_small.cuh"

namespace md_direct {

// Split the high-order kernels so their private arrays never reduce
// occupancy in the common s and p channels. The largest supported
// auxiliary shell is i, as in the cooperative dispatch below.
constexpr int max_order = 8;
constexpr int max_aux_l = 6;

__device__ inline int pair_order(const RysIntEnvVars &envs, uint32_t ij)
{
    return envs.bas[(ij / envs.nbas) * BAS_SLOTS + ANG_OF]
         + envs.bas[(ij % envs.nbas) * BAS_SLOTS + ANG_OF];
}

constexpr int nterms(int l) { return (l+1)*(l+2)*(l+3)/6; }
struct Powers { int x, y, z; };

// Ordering used by _dm_to_Rt and _vec_to_Rt, including all degrees <= l.
constexpr Powers powers(int l, int idx)
{
    for (int x = 0; x <= l; ++x) {
        for (int y = 0; y <= l-x; ++y) {
            if (idx <= l-x-y) return {x, y, idx};
            idx -= l-x-y+1;
        }
    }
    return {};
}

constexpr int index(int l, int x, int y, int z)
{
    return nterms(l) - nterms(l-x) + y*(l-x+1) - y*(y-1)/2 + z;
}

struct Pair {
    double a, x, y, z;

    __device__ Pair(const RysIntEnvVars &envs, uint32_t ij)
    {
        const int *i = envs.bas + (ij / envs.nbas) * BAS_SLOTS;
        const int *j = envs.bas + (ij % envs.nbas) * BAS_SLOTS;
        const double *ri = envs.env + i[PTR_BAS_COORD];
        const double *rj = envs.env + j[PTR_BAS_COORD];
        const double ai = envs.env[i[PTR_EXP]];
        const double aj = envs.env[j[PTR_EXP]];
        a = ai + aj;
        x = (ai*ri[0] + aj*rj[0]) / a;
        y = (ai*ri[1] + aj*rj[1]) / a;
        z = (ai*ri[2] + aj*rj[2]) / a;
    }
};

// The same Gaussian product center appears in every auxiliary shell.
// Store only the active pairs, in their screened order for this density.
static_assert(sizeof(Pair) == 4 * sizeof(double));
__global__ static void prepare_centers(RysIntEnvVars envs, int npair,
                                        const uint32_t *pairs, Pair *centers)
{
    setup_context();
    int p = blockDim_x * blockIdx_x + threadIdx_x;
    if (p < npair) centers[p] = Pair(envs, pairs[p]);
}

// McMurchie-Davidson recurrence. Static indices let the compiler keep
// the Boys array in registers and eliminate common intermediate terms.
template<int X, int Y, int Z, int N = 0>
__device__ inline double hermite(const double *g, double x, double y, double z)
{
    if constexpr (X > 0) {
        double r = x * hermite<X-1,Y,Z,N+1>(g, x, y, z);
        if constexpr (X > 1) r += (X-1) * hermite<X-2,Y,Z,N+1>(g, x, y, z);
        return r;
    } else if constexpr (Y > 0) {
        double r = y * hermite<0,Y-1,Z,N+1>(g, x, y, z);
        if constexpr (Y > 1) r += (Y-1) * hermite<0,Y-2,Z,N+1>(g, x, y, z);
        return r;
    } else if constexpr (Z > 0) {
        double r = z * hermite<0,0,Z-1,N+1>(g, x, y, z);
        if constexpr (Z > 1) r += (Z-1) * hermite<0,0,Z-2,N+1>(g, x, y, z);
        return r;
    } else {
        return g[N];
    }
}

// Only auxiliary terms of the same parity as LK survive the one-center
// Hermite transform. They all have phase (-1)^LK.
// Keep the two recursion depths additive. A single recursion over
// the Cartesian product can exceed the compiler template depth.
template<bool DM, int L, int LK, int I, int K = 0>
__device__ inline void accumulate_row(double *out, const double *src, const double *g,
                                  double x, double y, double z)
{
    constexpr auto i = powers(L, I);
    constexpr auto k = powers(LK, K);
    if constexpr ((LK-k.x-k.y-k.z) % 2 == 0) {
        const double r = hermite<i.x+k.x,i.y+k.y,i.z+k.z>(g, x, y, z);
        if constexpr (DM) out[K] += r * src[I];
        else out[I] += r * (LK % 2 ? -src[K] : src[K]);
    }
    if constexpr (K+1 < nterms(LK)) {
        accumulate_row<DM,L,LK,I,K+1>(out, src, g, x, y, z);
    }
}

template<bool DM, int L, int LK, int I = 0>
__device__ inline void accumulate(double *out, const double *src, const double *g,
                                  double x, double y, double z)
{
    accumulate_row<DM,L,LK,I>(out, src, g, x, y, z);
    if constexpr (I+1 < nterms(L)) {
        accumulate<DM,L,LK,I+1>(out, src, g, x, y, z);
    }
}

template<bool DM, int L, int LK>
__device__ inline void contract(const Pair &p, const double *r, double ak, double ck,
                                const double *src, double *out)
{
    const double x = p.x-r[0], y = p.y-r[1], z = p.z-r[2];
    const double inv = sycl::rsqrt(p.a + ak);
    const double theta = (p.a * ak) * inv * inv;
    const double fac = ck * (1. / p.a) * (1. / ak) * inv;
    double g[L+LK+1];
    boys_small::evaluate<L+LK>(theta * (x*x+y*y+z*z), g);
    double scale = fac;
#pragma unroll
    for (int i=0; i<=L+LK; ++i) {
        g[i] *= scale;
        scale *= -2.*theta;
    }
    accumulate<DM,L,LK>(out, src, g, x, y, z);
}

// Reduce over all primitive pairs assigned to this work group. The
// auxiliary contraction coefficients are applied once per primitive.
template<int L, int LK>
__device__ inline void density(const RysIntEnvVars &envs, const JKMatrix &jk,
                               int p0, int p1, int k, const uint32_t *pairs, const int *loc,
                               const Pair *centers)
{
    setup_context();
    const int *b = envs.bas + k*BAS_SLOTS;
    const double *r = envs.env + b[PTR_BAS_COORD];
    const int addr = envs.ao_loc[k] - envs.ao_loc[envs.nbas];
    constexpr int ncart = (LK+1)*(LK+2)/2;
    for (int kp = 0; kp < b[NPRIM_OF]; ++kp) {
        const double ak = envs.env[b[PTR_EXP]+kp];
        const double ck = envs.env[b[PTR_COEFF]+kp] * PI_FAC;
        double v[nterms(LK)] = {};
        for (int p = p0+threadIdx_x; p < p1; p += blockDim_x) {
            Pair center = centers ? centers[p] : Pair(envs, pairs[p]);
            contract<true,L,LK>(center, r, ak, ck, jk.dm + loc[p], v);
        }
        double out[ncart];
        _dot_Et<LK>(out, v, ak);
#pragma unroll
        for (int j = 0; j < ncart; ++j) {
            double val = sycl::reduce_over_group(item.get_group(), out[j], sycl::plus<double>());
            if (threadIdx_x == 0) atomicAdd(jk.vj + addr + j, LK % 2 ? -val : val);
        }
    }
}

template<int L, int I = 0>
__device__ inline void derivative(const double *v, const double *d,
                                  double &x, double &y, double &z)
{
    constexpr auto i = powers(L+1, I);
    if constexpr (i.x > 0) x -= v[I] * d[index(L, i.x-1, i.y, i.z)];
    if constexpr (i.y > 0) y -= v[I] * d[index(L, i.x, i.y-1, i.z)];
    if constexpr (i.z > 0) z -= v[I] * d[index(L, i.x, i.y, i.z-1)];
    if constexpr (I+1 < nterms(L+1)) derivative<L,I+1>(v, d, x, y, z);
}

// The ordinary contraction writes V_J in the Hermite basis. For its first
// derivative we need one extra order and, optionally, the response of the
// auxiliary centers. In that case even masked lanes enter the reductions.
struct AuxArgs {
    double *out, *response;
    const double *dm, *aux;
    const int *loc, *dm_loc, *aux_loc;
};

template<bool Grad, int L, int LK>
__device__ inline void auxiliary(const RysIntEnvVars &envs, const AuxArgs &args,
                                 int p0, int p1, int k0, int k1, const uint32_t *pairs)
{
    setup_context();
    constexpr int order = L + int(Grad);
    constexpr int count = nterms(order);
    for (int t = p0; t < p1; t += blockDim_x) {
        const int p = t + threadIdx_x;
        const bool valid = p < p1;
        if (!Grad && !valid) break;
        Pair center(envs, pairs[valid ? p : p0]);
        double sum[count] = {};
        const int *b = envs.bas + k0*BAS_SLOTS;
        for (int k = k0; k < k1;) {
            const int atom = b[ATOM_OF];
            double v[count] = {};
            // All primitives on one atom have the same displacement. The
            // response is linear in the contracted Hermite vector, so sum
            // it before differentiating and reducing over the shell pairs.
            do {
                const double *r = envs.env + b[PTR_BAS_COORD];
                const double ak = envs.env[b[PTR_EXP]];
                const double *a = args.aux + args.aux_loc[k-envs.nbas];
                contract<false,order,LK>(center, r, ak, PI_FAC, a, Grad ? v : sum);
                ++k;
                b += BAS_SLOTS;
            } while (Grad && k < k1 && b[ATOM_OF] == atom);
            if constexpr (Grad) {
#pragma unroll
                for (int j = 0; j < count; ++j) sum[j] += v[j];
                if (args.response) {
                    double gx = 0., gy = 0., gz = 0.;
                    if (valid) derivative<L>(v, args.dm + args.dm_loc[p], gx, gy, gz);
                    auto group = item.get_group();
                    gx = sycl::reduce_over_group(group, gx, sycl::plus<double>());
                    gy = sycl::reduce_over_group(group, gy, sycl::plus<double>());
                    gz = sycl::reduce_over_group(group, gz, sycl::plus<double>());
                    if (group.leader()) {
                        double *dest = args.response + 3*(atom - envs.natm);
                        atomicAdd(dest, gx);
                        atomicAdd(dest+1, gy);
                        atomicAdd(dest+2, gz);
                    }
                }
            }
        }
        if (valid) {
            double *dest = args.out + args.loc[p];
#pragma unroll
            for (int j = 0; j < count; ++j) atomicAdd(dest+j, sum[j]);
        }
    }
}

// Separate entry points prevent rare high-order batches from determining
// register pressure on the common s/p pairs. Each block is homogeneous in
// l_ij and l_k. Only one of the entry points owns any given block.
template<int Min, int Max, int L = 0, int LK = 0, class F>
__device__ inline void dispatch(int lij, int lk, const F &op)
{
    if constexpr (L+LK >= Min && LK <= max_aux_l) {
        if (lij == L && lk == LK) {
            op(std::integral_constant<int, L>{}, std::integral_constant<int, LK>{});
            return;
        }
    }
    if constexpr (L+LK < Max) {
        dispatch<Min,Max,L,LK+1>(lij, lk, op);
    } else if constexpr (L < Max) {
        dispatch<Min,Max,L+1,0>(lij, lk, op);
    }
}

template<int Limit>
__global__ static void dm_kernel(RysIntEnvVars envs, JKMatrix jk, int *sp,
                                 uint32_t *pairs, int *loc, const Pair *centers)
{
    setup_context();
    const int p = gridDim_y - blockIdx_y - 1;
    const int k = gridDim_x - blockIdx_x - 1 + envs.nbas;
    const int lij = pair_order(envs, pairs[sp[p]]);
    const int lk = envs.bas[k*BAS_SLOTS + ANG_OF];
    constexpr int first = Limit == 2 ? 0 : (Limit >= 7 ? Limit : Limit-1);
    dispatch<first,Limit>(lij, lk, [&](auto i, auto j) {
        density<i.value,j.value>(envs, jk, sp[p], sp[p+1], k, pairs, loc, centers);
    });
}

template<int Limit>
__global__ static void aux_kernel(RysIntEnvVars envs, AuxArgs args, int *sp,
                                  int *ks, uint32_t *pairs)
{
    setup_context();
    const int p = gridDim_x - blockIdx_x - 1;
    const int k = gridDim_y - blockIdx_y - 1;
    const int lij = pair_order(envs, pairs[sp[p]]);
    const int lk = envs.bas[ks[k]*BAS_SLOTS + ANG_OF];
    constexpr int first = Limit == 2 ? 0 : (Limit >= 7 ? Limit : Limit-1);
    dispatch<first,Limit>(lij, lk, [&](auto i, auto j) {
        auxiliary<false,i.value,j.value>(envs, args, sp[p], sp[p+1],
                                         ks[k], ks[k+1], pairs);
    });
}

template<int Limit>
__global__ static void ip1_kernel(RysIntEnvVars envs, AuxArgs args, int *sp,
                                  int *ks, uint32_t *pairs)
{
    setup_context();
    const int p = gridDim_x - blockIdx_x - 1;
    const int k = gridDim_y - blockIdx_y - 1;
    const int lij = pair_order(envs, pairs[sp[p]]);
    const int lk = envs.bas[ks[k]*BAS_SLOTS + ANG_OF];
    constexpr int first = Limit >= 6 ? Limit : Limit-2;
    dispatch<first,Limit>(lij, lk, [&](auto i, auto j) {
        auxiliary<true,i.value,j.value>(envs, args, sp[p], sp[p+1],
                                        ks[k], ks[k+1], pairs);
    });
}

} // namespace md_direct
