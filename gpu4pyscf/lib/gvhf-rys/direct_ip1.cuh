// Licensed under the Apache License, Version 2.0.
#pragma once

#include "direct_rys.cuh"

namespace direct_ip1 {
using direct_rys::Axis;
using direct_rys::cart;
using direct_rys::integrate;
using direct_rys::ncart;
using direct_rys::Powers;

// Contract derivatives with the packed density before reducing.
struct Grad {
    double ix, iy, iz, jx, jy, jz;
};

template <int LI, int LJ, int LK, int ID>
__device__ __forceinline__ void point(Grad &out, const Axis &x, const Axis &y, const Axis &z,
                                      double ai2, double aj2, const double *dm) {
    constexpr int ni = ncart(LI), nj = ncart(LJ);
    constexpr auto i = cart(LI, ID % ni);
    constexpr auto j = cart(LJ, (ID / ni) % nj);
    constexpr auto k = cart(LK, ID / (ni * nj));
    double u = x.g<i.x, j.x, k.x>(), v = y.g<i.y, j.y, k.y>(), w = z.g<i.z, j.z, k.z>();
    x.grad<i.x, j.x, k.x>(out.ix, out.jx, ai2, aj2, dm[ID] * v * w);
    y.grad<i.y, j.y, k.y>(out.iy, out.jy, ai2, aj2, dm[ID] * u * w);
    z.grad<i.z, j.z, k.z>(out.iz, out.jz, ai2, aj2, dm[ID] * u * v);
}

// Expand the Cartesian contraction in storage order. The balanced
// expansion keeps template depth logarithmic even for f shells.
template <int LI, int LJ, int LK, int Begin = 0, int End = ncart(LI) * ncart(LJ) * ncart(LK)>
__device__ __forceinline__ void accumulate(Grad &out, const Axis &x, const Axis &y, const Axis &z,
                                           double ai2, double aj2, const double *dm) {
    if constexpr (End - Begin == 1) {
        point<LI, LJ, LK, Begin>(out, x, y, z, ai2, aj2, dm);
    } else {
        constexpr int mid = (Begin + End) / 2;
        accumulate<LI, LJ, LK, Begin, mid>(out, x, y, z, ai2, aj2, dm);
        accumulate<LI, LJ, LK, mid, End>(out, x, y, z, ai2, aj2, dm);
    }
}

// Collect the terms that multiply a given one-dimensional derivative.
// A Cartesian triple has the same derivative for every partition of the
// remaining powers between the two transverse coordinates.
template<int D>
constexpr int along(Powers p) {
    return D == 0 ? p.x : (D == 1 ? p.y : p.z);
}

template<int LI, int LJ, int LK, int D>
struct Sections {
    static constexpr int ni = ncart(LI), nij = ni * ncart(LJ);
    static constexpr int n = nij * ncart(LK);
    static constexpr int groups = (LI + 1) * (LJ + 1) * (LK + 1);

    struct Table {
        int start[groups+1];
        int ids[n];
    };
    static constexpr Table group() {
        Table order{};
        int ends[groups] = {};
        for (int q = 0; q < n; ++q)
            ++order.start[key(q) + 1];
        for (int k = 0; k < groups; ++k) {
            order.start[k+1] += order.start[k];
            ends[k] = order.start[k];
        }
        for (int q = 0; q < n; ++q)
            order.ids[ends[key(q)]++] = q;
        return order;
    }
    static constexpr int key(int q) {
        return along<D>(cart(LI, q % ni)) + (LI + 1) *
            (along<D>(cart(LJ, q % nij / ni)) + (LJ + 1) * along<D>(cart(LK, q / nij)));
    }
    static constexpr Table table = group();

    template<int Q>
    __device__ static __forceinline__ double product(const Axis &b, const Axis &c,
                                                      const double *dm) {
        constexpr int id = table.ids[Q];
        constexpr auto i = cart(LI, id % ni);
        constexpr auto j = cart(LJ, id % nij / ni);
        constexpr auto k = cart(LK, id / nij);
        constexpr int u = (D+1)%3, v = (D+2)%3;
        double g = b.g<along<u>(i), along<u>(j), along<u>(k)>();
        double h = c.g<along<v>(i), along<v>(j), along<v>(k)>();
        return dm[id] * (g*h);
    }

    template<int Begin, int End>
    __device__ static __forceinline__ double contract(const Axis &b, const Axis &c,
                                                       const double *dm) {
        if constexpr (End == Begin+1) {
            return product<Begin>(b,c,dm);
        } else {
            constexpr int mid = (Begin+End)/2;
            return contract<Begin,mid>(b,c,dm) + contract<mid,End>(b,c,dm);
        }
    }

    template<int Start=0, int End=groups>
    __device__ static __forceinline__ void reduce(double &di, double &dj, const Axis &a,
                                                  const Axis &b, const Axis &c,
                                                  double ai, double aj, const double *dm) {
        if constexpr (End == Start+1) {
            constexpr int i = Start % (LI+1);
            constexpr int j = Start / (LI+1) % (LJ+1);
            constexpr int k = Start / (LI+1) / (LJ+1);
            double v = contract<table.start[Start],table.start[End]>(b,c,dm);
            a.grad<i,j,k>(di,dj,ai,aj,v);
        } else {
            constexpr int mid = (Start+End)/2;
            reduce<Start,mid>(di,dj,a,b,c,ai,aj,dm);
            reduce<mid,End>(di,dj,a,b,c,ai,aj,dm);
        }
    }
};

template<int LI, int LJ, int LK>
__device__ __forceinline__ void factor(Grad &out, const Axis &x, const Axis &y, const Axis &z,
                                        double ai, double aj, const double *dm) {
    Sections<LI,LJ,LK,0>::reduce(out.ix, out.jx, x, y, z, ai, aj, dm);
    Sections<LI,LJ,LK,1>::reduce(out.iy, out.jy, y, z, x, ai, aj, dm);
    Sections<LI,LJ,LK,2>::reduce(out.iz, out.jz, z, x, y, ai, aj, dm);
}


struct Work {
    double *out, *aux;
    const double *density;
    const uint32_t *indices;
    const int *pairs, *ksh, *loc;
    int offset, count;
    double tol;
    int stripe_mask, pitch;
    template <int LI, int LJ, int LK>
    __device__ inline void apply(const RysIntEnvVars &envs, const RysDesc &rys, int lo, int hi,
                                 int start, int end) const;
};

template <int LI, int LJ, int LK>
__device__ inline void Work::apply(const RysIntEnvVars &envs, const RysDesc &rys, int lo, int hi,
                                   int start, int end) const {
    setup_context();
    constexpr int nij = ncart(LI) * ncart(LJ), nf = nij * ncart(LK);
    // Consecutive lanes traverse the fastest-varying shell index.
    constexpr int lanes = 16;
    const int step = blockDim_x / lanes;
    // Adjacent groups of lanes usually update the same few atoms. Spread
    // their atomics over independent copies, reduced after all batches.
    const int stripe = (blockIdx_x * step + threadIdx_x / lanes) & stripe_mask;
    const size_t base = (size_t)stripe * pitch;
    const int nbas = envs.nbas;
    const int *bas = envs.bas;
    const double *env = envs.env;
    const int nksh = end - start;
    const int ao0 = envs.ao_loc[start] - envs.ao_loc[nbas] - offset;
    for (int p = lo + threadIdx_x / lanes; p < hi; p += step) {
        int ij = indices[p], ish = ij / nbas, jsh = ij - nbas * ish;
        if (ish < jsh) {
            continue;
        }
        const int *i = bas + ish * BAS_SLOTS, *j = bas + jsh * BAS_SLOTS;
        const double *ri = env + i[PTR_BAS_COORD], *rj = env + j[PTR_BAS_COORD];
        double dx = rj[0] - ri[0], dy = rj[1] - ri[1], dz = rj[2] - ri[2];
        double d2 = dx * dx + dy * dy + dz * dz;
        const double *row = density + (size_t)loc[p] * count + ao0;
        Grad sum = {};
        bool used = false;
        const int first = threadIdx_x % lanes;
        for (int k = first; k < nksh; k += lanes) {
            double dm[nf], max_abs = 0.;
#pragma unroll
            for (int n = 0; n < nf; ++n) {
                dm[n] = row[(n % nij) * count + (n / nij) * nksh + k];
                max_abs = max(max_abs, fabs(dm[n]));
            }
            if (max_abs <= tol) {
                continue;
            }
            const int *b = bas + (k + start) * BAS_SLOTS;

            Grad total = {};
            integrate<LI, LJ, LK, true>(rys, env, i, j, b, ri, dx, dy, dz, d2, ish == jsh ? .5 : 1.,
                                        [&](const Axis &ax, const Axis &ay, const Axis &az,
                                            double ai2, double aj2, double weight) {
                                            Grad g = {};
                                            if constexpr (nf >= 15)
                                                factor<LI, LJ, LK>(g, ax, ay, az, ai2, aj2, dm);
                                            else
                                                accumulate<LI, LJ, LK>(g, ax, ay, az, ai2, aj2, dm);
                                            total.ix += weight * g.ix;
                                            total.iy += weight * g.iy;
                                            total.iz += weight * g.iz;
                                            total.jx += weight * g.jx;
                                            total.jy += weight * g.jy;
                                            total.jz += weight * g.jz;
                                        });
            // Translational invariance supplies the auxiliary derivative.
            if (aux != nullptr) {
                double *aa = aux + base + 3 * (b[ATOM_OF] - envs.natm);
                atomicAdd(aa, -total.ix - total.jx);
                atomicAdd(aa + 1, -total.iy - total.jy);
                atomicAdd(aa + 2, -total.iz - total.jz);
            }
            used = true;
            sum.ix += total.ix;
            sum.iy += total.iy;
            sum.iz += total.iz;
            sum.jx += total.jx;
            sum.jy += total.jy;
            sum.jz += total.jz;
        }
        if (used) {
            double *ia = out + base + 3 * i[ATOM_OF], *ja = out + base + 3 * j[ATOM_OF];
            atomicAdd(ia, sum.ix);
            atomicAdd(ia + 1, sum.iy);
            atomicAdd(ia + 2, sum.iz);
            atomicAdd(ja, sum.jx);
            atomicAdd(ja + 1, sum.jy);
            atomicAdd(ja + 2, sum.jz);
        }
    }
}

using Kernels = direct_rys::Dispatch<
    direct_rys::Classes<Work, 0, 1, 2, 3, 4, 100, 101, 102, 103, 110, 111, 200, 201, 210, 300, 301,
                        310>,
    direct_rys::Classes<Work, 104, 112, 113, 202, 203, 204, 211, 220, 302, 311, 320>,
    direct_rys::Classes<Work, 114, 212, 221, 303, 304, 330>,
    direct_rys::Classes<Work, 213, 222, 312, 321>, direct_rys::Classes<Work, 214, 313, 331>,
    direct_rys::Classes<Work, 223, 322>>;
} // namespace direct_ip1
