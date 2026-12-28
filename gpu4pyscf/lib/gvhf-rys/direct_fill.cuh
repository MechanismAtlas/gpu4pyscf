// Licensed under the Apache License, Version 2.0.
#pragma once

#include "direct_rys.cuh"

namespace direct_fill {
using direct_rys::Axis;
using direct_rys::cart;
using direct_rys::integrate;
using direct_rys::ncart;
using direct_rys::Powers;

// Solid harmonics, with the normalization and order of the general
// cart2sph transform in fill_int3c2e.cu. Only s, p, d, f AO shells.
constexpr double coeff(int l, int m, int n) {
    if (l <= 1)
        return m == n ? 1. : 0.;
    if (l * l + m == 4 && n == 1)
        return 1.092548430592079070;
    if (l * l + m == 5 && n == 4)
        return 1.092548430592079070;
    if (l * l + m == 6 && n == 0)
        return -0.315391565252520002;
    if (l * l + m == 6 && n == 3)
        return -0.315391565252520002;
    if (l * l + m == 6 && n == 5)
        return 0.630783130505040012;
    if (l * l + m == 7 && n == 2)
        return 1.092548430592079070;
    if (l * l + m == 8 && n == 0)
        return 0.546274215296039535;
    if (l * l + m == 8 && n == 3)
        return -0.546274215296039535;
    if (l * l + m == 9 && n == 1)
        return 1.770130769779930531;
    if (l * l + m == 9 && n == 6)
        return -0.590043589926643510;
    if (l * l + m == 10 && n == 4)
        return 2.890611442640554055;
    if (l * l + m == 11 && n == 1)
        return -0.457045799464465739;
    if (l * l + m == 11 && n == 6)
        return -0.457045799464465739;
    if (l * l + m == 11 && n == 8)
        return 1.828183197857862944;
    if (l * l + m == 12 && n == 2)
        return -1.119528997770346170;
    if (l * l + m == 12 && n == 7)
        return -1.119528997770346170;
    if (l * l + m == 12 && n == 9)
        return 0.746352665180230782;
    if (l * l + m == 13 && n == 0)
        return -0.457045799464465739;
    if (l * l + m == 13 && n == 3)
        return -0.457045799464465739;
    if (l * l + m == 13 && n == 5)
        return 1.828183197857862944;
    if (l * l + m == 14 && n == 2)
        return 1.445305721320277020;
    if (l * l + m == 14 && n == 7)
        return -1.445305721320277020;
    if (l * l + m == 15 && n == 0)
        return 0.590043589926643510;
    if (l * l + m == 15 && n == 3)
        return -1.770130769779930530;
    return 0.;
}

// The output layout is (spherical j, spherical i, Cartesian k).
template <int I, int J, int K, int ID, int END>
__device__ __forceinline__ void moments(double *out, const Axis &x, const Axis &y, const Axis &z,
                                        double fac) {
    if constexpr (END - ID > 1) {
        constexpr int m = (ID + END) / 2;
        moments<I, J, K, ID, m>(out, x, y, z, fac);
        moments<I, J, K, m, END>(out, x, y, z, fac);
    } else {
        constexpr Powers i = cart(I, ID / ncart(K) % ncart(I));
        constexpr Powers j = cart(J, ID / ncart(K) / ncart(I));
        constexpr Powers k = cart(K, ID % ncart(K));
        out[ID] += fac * x.g<i.x, j.x, k.x>() * y.g<i.y, j.y, k.y>() * z.g<i.z, j.z, k.z>();
    }
}
template <int LI, int LJ, int LK, int M, int N = 0>
__device__ __forceinline__ double project(const double *cart) {
    constexpr int ni = 2 * LI + 1, nk = ncart(LK);
    constexpr int i = M / nk % ni, j = M / nk / ni, k = M % nk;
    if constexpr (N == ncart(LI) * ncart(LJ)) {
        return 0.;
    } else {
        constexpr double a = coeff(LI, i, N % ncart(LI)) * coeff(LJ, j, N / ncart(LI));
        double x = 0.;
        if constexpr (a != 0.)
            x = cart[N * nk + k] * a;
        return x + project<LI, LJ, LK, M, N + 1>(cart);
    }
}
template <int I, int J, int K, int ID, int END>
__device__ __forceinline__ void store(double *out, const double *cart, int stride) {
    if constexpr (END - ID > 1) {
        constexpr int m = (ID + END) / 2;
        store<I, J, K, ID, m>(out, cart, stride);
        store<I, J, K, m, END>(out, cart, stride);
    } else {
        out[ID / ncart(K) * stride + ID % ncart(K)] = project<I, J, K, ID>(cart);
    }
}
struct Work {
    static constexpr int segment = 0; // Integral fills use the full rectangular grid.
    double *out;
    const uint32_t *indices;
    const int *pairs, *ksh, *loc;
    int offset, count, pair_offset;
    template <int LI, int LJ, int LK>
    __device__ inline void apply(const RysIntEnvVars &envs, const RysDesc &rys, int lo, int hi,
                                 int start, int end) const;
};

template <int LI, int LJ, int LK>
__device__ inline void Work::apply(const RysIntEnvVars &envs, const RysDesc &rys, int lo, int hi,
                                   int start, int end) const {
    setup_context();
    constexpr int nf = ncart(LI) * ncart(LJ) * ncart(LK);
    const int nbas = envs.nbas;
    const int *bas = envs.bas;
    const double *env = envs.env;
    int width = end - start;
    int ao0 = envs.ao_loc[start] - envs.ao_loc[nbas] - offset;
    for (int t = threadIdx_x; t < (hi - lo) * width; t += blockDim_x) {
        int p = lo + t / width, k = t % width;
        uint32_t ij = indices[p];
        int ish = int(ij / uint32_t(nbas)), jsh = int(ij - uint32_t(nbas) * uint32_t(ish));
        const int *i = bas + ish * BAS_SLOTS, *j = bas + jsh * BAS_SLOTS;
        const double *ri = env + i[PTR_BAS_COORD], *rj = env + j[PTR_BAS_COORD];
        double dx = rj[0] - ri[0], dy = rj[1] - ri[1], dz = rj[2] - ri[2];
        double d2 = dx * dx + dy * dy + dz * dz;
        const int *b = bas + (k + start) * BAS_SLOTS;

        double vals[nf] = {};
        integrate<LI, LJ, LK, false>(
            rys, env, i, j, b, ri, dx, dy, dz, d2, 1.,
            [&](const Axis &ax, const Axis &ay, const Axis &az, double, double, double weight) {
                moments<LI, LJ, LK, 0, nf>(vals, ax, ay, az, weight);
            });
        double *row = out + size_t(loc[p] - pair_offset) * count + ao0 + k * ncart(LK);
        store<LI, LJ, LK, 0, (2 * LI + 1) * (2 * LJ + 1) * ncart(LK)>(row, vals, count);
    }
}

using Kernels = direct_rys::Dispatch<
    direct_rys::Classes<Work, 0, 1, 2, 3, 4, 100, 101, 102, 110, 111, 200, 201, 210, 300>,
    direct_rys::Classes<Work, 5, 103, 104, 112, 202, 203, 211, 220, 301, 302, 310>,
    direct_rys::Classes<Work, 105, 113, 204, 212, 311, 320>,
    direct_rys::Classes<Work, 114, 213, 221, 303>, direct_rys::Classes<Work, 205, 312, 330>,
    direct_rys::Classes<Work, 115, 214, 304, 305>, direct_rys::Classes<Work, 222, 313, 321>,
    direct_rys::Classes<Work, 215, 314>, direct_rys::Classes<Work, 223, 322>,
    direct_rys::Classes<Work, 331, 224>>;
} // namespace direct_fill
