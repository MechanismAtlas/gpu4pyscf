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


// The large-t branch of boys_small::evaluate gives
//   g_n = const * (p.a * ak)^(-3/2) / r * (2n-1)!! * (-1/r^2)^n
// including all prefactors. At fixed center and order the entire Hermite
// contraction depends on the primitive exponent only through ak^(-3/2).
// The last exponent of each tight prefix can represent that entire prefix.
struct RadialShell {
    double xyz[3], exponent, reciprocal;
    int end, offset;
};

__device__ inline void prefix_block(const RysIntEnvVars &envs, const AuxArgs &args, int k0, int k1,
                                    RadialShell *shells, double *prefix) {
    int start = k0;
    while (start < k1) {
        const int *b0 = envs.bas + start * BAS_SLOTS;
        const double *r = envs.env + b0[PTR_BAS_COORD];
        int l = b0[ANG_OF], end = start;
        double prior = 0.;
        // Split at every exponent inversion. Inputs need no special ordering.
        while (end < k1) {
            const int *b = envs.bas + end * BAS_SLOTS;
            double ak = envs.env[b[PTR_EXP]];
            if (end != start &&
                (b[PTR_BAS_COORD] != b0[PTR_BAS_COORD] || b[ANG_OF] != l || ak > prior))
                break;
            prior = ak;
            ++end;
        }
        for (int k = start; k < end; ++k) {
            const int *b = envs.bas + k * BAS_SLOTS;
            const double ak = envs.env[b[PTR_EXP]];
            const int i = k - envs.nbas;
            const int off = args.aux_loc[i];
            shells[i] = RadialShell{{r[0], r[1], r[2]}, ak, 1. / ak, end - envs.nbas, off};
            const double f = k == start ? 0. : ak / shells[i - 1].exponent;
            const double scale = f * sqrt(f);
            const int prev = k == start ? 0 : shells[i - 1].offset;
            for (int u = 0; u < nterms(l); ++u) {
                const auto h = powers(l, u);
                if ((l - h.x - h.y - h.z) % 2 != 0) continue;
                double val = args.aux[off + u];
                if (k != start) val += scale * prefix[prev + u];
                prefix[off + u] = val;
            }
        }
        start = end;
    }
}

template <int L, int LK>
__device__ inline void grouped_pair(const Pair &center, double *sum, const double *aux,
                                    const RadialShell *shells, const double *prefix, int k0,
                                    int k1) {
    constexpr double limit = .125 * boys_small::bin_count<L + LK> * (1. + 1.e-12);
    // Leave a rounding margin at the asymptotic transition.
    const double inv = 1. / center.a;
    for (int k = k0; k < k1;) {
        const auto &first = shells[k];
        const int end = first.end;
        const double x = center.x - first.xyz[0];
        const double y = center.y - first.xyz[1];
        const double z = center.z - first.xyz[2];
        const double cutoff = (x * x + y * y + z * z) / limit - inv;
        int last = k;
        // 1/theta = 1/p.a + 1/ak. Only skip if the entire prefix uses
        // the same asymptotic branch as the original Boys evaluation.
        while (last + 1 < end && shells[last + 1].reciprocal <= cutoff)
            ++last;
        for (int j = last; j < end; ++j) {
            const auto &s = shells[j];
            const double *v = (j == last ? prefix : aux) + s.offset;
            contract<false, L, LK>(center, first.xyz, s.exponent, PI_FAC, v, sum);
        }
        k = end;
    }
}

static_assert(sizeof(RadialShell) == 6 * sizeof(double));

__global__ static void prepare_radial(RysIntEnvVars envs, AuxArgs args, const int *ks,
                                      RadialShell *shells, double *prefix, int n) {
    setup_context();
    int k = blockIdx_x * blockDim_x + threadIdx_x;
    if (k < n && envs.bas[ks[k] * BAS_SLOTS + ANG_OF] <= 2) {
        prefix_block(envs, args, ks[k], ks[k + 1], shells, prefix);
    }
}

template <int Limit>
__global__ static void aux_radial_kernel(RysIntEnvVars envs, AuxArgs args, const int *sp,
                                         const int *ks, const uint32_t *pairs,
                                         const RadialShell *shells, const double *prefix) {
    setup_context();
    int p = gridDim_x - blockIdx_x - 1;
    int k = gridDim_y - blockIdx_y - 1;
    int lij = pair_order(envs, pairs[sp[p]]);
    int lk = envs.bas[ks[k] * BAS_SLOTS + ANG_OF];
    constexpr int first = Limit == 2 ? 0 : Limit - 1;
    dispatch<first, Limit>(lij, lk, [&](auto i, auto j) {
        constexpr int l = i.value;
        constexpr int a = j.value;
        if constexpr (a <= 2) {
            constexpr int count = nterms(l);
            for (int t = sp[p] + threadIdx_x; t < sp[p + 1]; t += blockDim_x) {
                const Pair center(envs, pairs[t]);
                double sum[count] = {};
                grouped_pair<l, a>(center, sum, args.aux, shells, prefix, ks[k] - envs.nbas,
                                   ks[k + 1] - envs.nbas);
                double *dest = args.out + args.loc[t];
#pragma unroll
                for (int v = 0; v < count; ++v)
                    atomicAdd(dest + v, sum[v]);
            }
            return;
        }
        auxiliary<false, l, a>(envs, args, sp[p], sp[p + 1], ks[k], ks[k + 1], pairs);
    });
}

// Evaluate two consecutive same-center shells. The diffuse one is always
// needed. Its asymptotic contribution also gives the tight one after
// rescaling. Separate the primitive normalization from _dot_Et so even
// a zero contraction coefficient is safe.
template <int L, int LK>
__device__ inline void density_pair(const Pair &p, const double *r, double tight, double diffuse,
                                    double ratio, const double *dm, double *sum_tight,
                                    double *sum_diffuse) {
    constexpr int count = nterms(LK);
    constexpr double limit = .125 * boys_small::bin_count<L + LK> * (1. + 1.e-12);
    const double x = p.x - r[0], y = p.y - r[1], z = p.z - r[2];
    const bool far = (x * x + y * y + z * z) * (p.a * diffuse) >= limit * (p.a + diffuse);
    double tmp[count] = {};
    contract<true, L, LK>(p, r, diffuse, PI_FAC, dm, tmp);
#pragma unroll
    for (int i = 0; i < count; ++i)
        sum_diffuse[i] += tmp[i];
    if (far) {
#pragma unroll
        for (int i = 0; i < count; ++i)
            sum_tight[i] += tmp[i] * ratio;
    } else {
        contract<true, L, LK>(p, r, tight, PI_FAC, dm, sum_tight);
    }
}

__device__ inline bool siblings(const RysIntEnvVars &envs, int k, int nk) {
    if (k + 1 >= envs.nbas + nk) return false;
    const int *t = envs.bas + k * BAS_SLOTS;
    const int *d = t + BAS_SLOTS;
    return t[PTR_BAS_COORD] == d[PTR_BAS_COORD] && t[ANG_OF] == d[ANG_OF] && t[NPRIM_OF] == 1 &&
           d[NPRIM_OF] == 1 && envs.env[t[PTR_EXP]] >= envs.env[d[PTR_EXP]];
}

template <int L, int LK>
__device__ inline void density_double(const RysIntEnvVars &envs, const JKMatrix &jk, int p0, int p1,
                                      int k, const uint32_t *pairs, const int *loc,
                                      const Pair *centers) {
    setup_context();
    const int *t = envs.bas + k * BAS_SLOTS;
    const int *d = t + BAS_SLOTS;
    const double *r = envs.env + t[PTR_BAS_COORD];
    const double tight = envs.env[t[PTR_EXP]];
    const double diffuse = envs.env[d[PTR_EXP]];
    const double w = diffuse / tight;
    const double ratio = w * sqrt(w);
    constexpr int ncart = (LK + 1) * (LK + 2) / 2;
    double vt[nterms(LK)] = {}, vd[nterms(LK)] = {};
    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        Pair center = centers ? centers[p] : Pair(envs, pairs[p]);
        density_pair<L, LK>(center, r, tight, diffuse, ratio, jk.dm + loc[p], vt, vd);
    }
    double ot[ncart], od[ncart];
    _dot_Et<LK>(ot, vt, tight);
    _dot_Et<LK>(od, vd, diffuse);
    const double ct = envs.env[t[PTR_COEFF]] * (LK % 2 ? -1. : 1.);
    const double cd = envs.env[d[PTR_COEFF]] * (LK % 2 ? -1. : 1.);
    const int at = envs.ao_loc[k] - envs.ao_loc[envs.nbas];
    const int ad = envs.ao_loc[k + 1] - envs.ao_loc[envs.nbas];
#pragma unroll
    for (int i = 0; i < ncart; ++i) {
        double rt = sycl::reduce_over_group(item.get_group(), ot[i], sycl::plus<double>());
        double rd = sycl::reduce_over_group(item.get_group(), od[i], sycl::plus<double>());
        if (threadIdx_x == 0) {
            atomicAdd(jk.vj + at + i, rt * ct);
            atomicAdd(jk.vj + ad + i, rd * cd);
        }
    }
}

// For a fixed product center the Boys table switches to its large-T
// branch monotonically with the auxiliary exponent. In that branch
// the only remaining exponent dependence before the Cartesian transform
// is a common inverse 3/2 power. Start at the most diffuse shell. Reuse
// each term only when both exponents are safely past the switch.
template <int L, int A>
__device__ inline void four_density(const RysIntEnvVars &envs, const JKMatrix &jk, int p0, int p1,
                                    int k, const int *loc, const Pair *centers) {
    setup_context();
    constexpr int n = nterms(A), nc = (A + 1) * (A + 2) / 2;
    constexpr double bound = .125 * boys_small::bin_count<L + A> * (1. + 1.e-12);
    const int *b = envs.bas + k * BAS_SLOTS;
    const double *r = envs.env + b[PTR_BAS_COORD];
    double a[4], weight[3];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        a[j] = envs.env[b[j * BAS_SLOTS + PTR_EXP]];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        double f = a[j + 1] / a[j];
        weight[j] = f * sycl::sqrt(f);
    }
    double q[4][n] = {};
    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        const Pair c = centers[p];
        const double *v = jk.dm + loc[p];
        const double x = c.x - r[0], y = c.y - r[1], z = c.z - r[2];
        const double test = (x * x + y * y + z * z) * c.a;
        double t[n] = {};
        contract<true, L, A>(c, r, a[3], PI_FAC, v, t);
#pragma unroll
        for (int i = 0; i < n; ++i)
            q[3][i] += t[i];
#pragma unroll
        for (int j = 2; j >= 0; --j) {
            if (test * a[j + 1] >= bound * (c.a + a[j + 1])) {
#pragma unroll
                for (int i = 0; i < n; ++i)
                    t[i] *= weight[j];
            } else {
#pragma unroll
                for (int i = 0; i < n; ++i)
                    t[i] = 0.;
                contract<true, L, A>(c, r, a[j], PI_FAC, v, t);
            }
#pragma unroll
            for (int i = 0; i < n; ++i)
                q[j][i] += t[i];
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        double z[nc];
        _dot_Et<A>(z, q[j], a[j]);
        const double w = envs.env[b[j * BAS_SLOTS + PTR_COEFF]] * (A % 2 ? -1. : 1.);
        const int address = envs.ao_loc[k + j] - envs.ao_loc[envs.nbas];
#pragma unroll
        for (int i = 0; i < nc; ++i) {
            double val = sycl::reduce_over_group(item.get_group(), z[i], sycl::plus<double>());
            if (threadIdx_x == 0) atomicAdd(jk.vj + address + i, val * w);
        }
    }
}

// A launch covers contiguous runs of pair batches and auxiliary shells
// with fixed angular orders. Pair offsets still refer to the full lists.
// In particular, do not span a run boundary with a radial contraction.
template <int key>
__global__ static void dm_ordered_kernel(RysIntEnvVars envs, JKMatrix jk, const int *offsets,
                                        const uint32_t *pairs, const int *loc,
                                        const Pair *centers, int base, int nk) {
    setup_context();
    constexpr int l = key / 5, a = key % 5;
    int p = gridDim_y - blockIdx_y - 1;
    int u = gridDim_x - blockIdx_x - 1;
    int k = envs.nbas + base + u;
    if constexpr (a <= 1 && l + a <= 6) {
        int first = k - (u & 3);
        if ((u & ~3) + 3 < gridDim_x && siblings(envs, first, nk) &&
            siblings(envs, first + 1, nk) && siblings(envs, first + 2, nk)) {
            if (!(u & 3))
                four_density<l, a>(envs, jk, offsets[p], offsets[p + 1], k, loc, centers);
            return;
        }
    }
    if constexpr (a <= 2 && l + a <= 6) {
        if ((u | 1) < gridDim_x && siblings(envs, k - (u & 1), nk)) {
            if (!(u & 1))
                density_double<l, a>(envs, jk, offsets[p], offsets[p + 1], k, pairs, loc, centers);
            return;
        }
    }
    density<l, a>(envs, jk, offsets[p], offsets[p + 1], k, pairs, loc, centers);
}

template <int I = 0, typename F>
static void select_orders(int key, const F &launch) {
    if (key == I) {
        launch(std::integral_constant<int, I>{});
    } else if constexpr (I < 34) {
        select_orders<I + 1>(key, launch);
    }
}


template <int Limit>
__global__ static void dm_radial_kernel(RysIntEnvVars envs, JKMatrix jk, int *sp, uint32_t *pairs,
                                        int *loc, const Pair *centers) {
    setup_context();
    int p = gridDim_y - blockIdx_y - 1;
    int u = gridDim_x - blockIdx_x - 1;
    int k = u + envs.nbas;
    const int lij = pair_order(envs, pairs[sp[p]]);
    const int lk = envs.bas[k * BAS_SLOTS + ANG_OF];
    constexpr int first = Limit == 2 ? 0 : Limit - 1;
    dispatch<first, Limit>(lij, lk, [&](auto i, auto j) {
        constexpr int l = i.value;
        constexpr int a = j.value;
        if constexpr (a <= 2) {
            if (siblings(envs, k - (u & 1), gridDim_x)) {
                if ((u & 1) == 0)
                    density_double<l, a>(envs, jk, sp[p], sp[p + 1], k, pairs, loc, centers);
                return;
            }
        }
        density<l, a>(envs, jk, sp[p], sp[p + 1], k, pairs, loc, centers);
    });
}
// A group handles 128 AO pairs and visits the external charges in
// blocks. The eight subgroups visit the blocks in different orders
// to spread the atomic updates over the response array. L is the
// total angular momentum of a pair. The auxiliary functions are all
// uncontracted s shells with one common exponent.
template<int L>
static void charge_gradient(sycl::queue &queue, RysIntEnvVars envs, AuxArgs args,
                            const uint32_t *pairs, int first, int last, int nc,
                            double ak)
{
    constexpr int order = L + 1, count = nterms(order);
    constexpr int width = 128, lanes = 16;
    int batch = nc < 512 ? 48 : 192;
    int nk = (nc + batch - 1) / batch;
    size_t rows = (last - first + width - 1) / width;
    sycl::nd_range<2> range({size_t(nk), rows*width}, {1, width});
    queue.parallel_for(range, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        int row = it.get_group(1), group = sg.get_group_linear_id();
        int lo = first + row*width + group*lanes;
        if (lo >= last) return;
        // Even the masked lanes of a partial subgroup enter the reductions.
        int p = lo + sg.get_local_linear_id();
        bool valid = p < last;
        int u = valid ? p : lo;
        int block = (int(it.get_group(0)) + 17*row + 11*group) % nk;
        int k0 = block * batch;
        int k1 = k0 + batch < nc ? k0 + batch : nc;
        // Eight partial sums per charge keep short lists from contending.
        double *partial = args.response + ((17*row + group) % 8) * (3*nc);
        Pair center(envs, pairs[u]);
        double inv = sycl::rsqrt(center.a + ak);
        double theta = (center.a * ak) * inv * inv;
        double factor = PI_FAC * (1./center.a) * (1./ak) * inv;
        const double *d = args.dm + args.dm_loc[u];
        double sum[count] = {};
        for (int k = k0; k < k1; ++k) {
            const int *b = envs.bas + (envs.nbas + k)*BAS_SLOTS;
            const double *r = envs.env + b[PTR_BAS_COORD];
            double x = center.x - r[0], y = center.y - r[1], z = center.z - r[2];
            double g[order+1], v[count] = {};
            boys_small::evaluate<order>(theta * (x*x + y*y + z*z), g);
            double scale = factor;
#pragma unroll
            for (int i = 0; i <= order; ++i) {
                g[i] *= scale;
                scale *= -2.*theta;
            }
            accumulate<false,order,0>(v, args.aux + args.aux_loc[k], g, x, y, z);
#pragma unroll
            for (int j = 0; j < count; ++j) sum[j] += v[j];
            double dx = 0., dy = 0., dz = 0.;
            if (valid) derivative<L>(v, d, dx, dy, dz);
            dx = sycl::reduce_over_group(sg, dx, sycl::plus<double>());
            dy = sycl::reduce_over_group(sg, dy, sycl::plus<double>());
            dz = sycl::reduce_over_group(sg, dz, sycl::plus<double>());
            if (sg.leader()) {
                double *dest = partial + 3*(b[ATOM_OF] - envs.natm);
                atomicAdd(dest, dx);
                atomicAdd(dest + 1, dy);
                atomicAdd(dest + 2, dz);
            }
        }
        if (valid) {
            double *dest = args.out + args.loc[p];
#pragma unroll
            for (int j = 0; j < count; ++j) atomicAdd(dest + j, sum[j]);
        }
    });
}
} // namespace md_direct
