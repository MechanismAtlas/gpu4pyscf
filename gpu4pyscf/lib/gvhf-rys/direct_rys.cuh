// Licensed under the Apache License, Version 2.0.
#pragma once
#include "rys/boys_small.cuh"

// Shared primitive contraction and shell-class dispatch for the PVC
// three-center integrals. Each lane owns one (i,j,k) shell triplet and
// accumulates moments in registers. Keep large Cartesian products in
// separate kernels so they cannot increase register use for small ones.
namespace direct_rys {
constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
struct Powers {
    int x, y, z;
};
constexpr Powers cart(int l, int idx) {
    for (int x = l; x >= 0; --x) {
        if (idx <= l - x) {
            return {x, l - x - idx, idx};
        }
        idx -= l - x + 1;
    }
    return {};
}

// One-axis Gaussian moments. The i and j coordinates have a shared
// fluctuation about their respective centers. Their covariance with the
// auxiliary coordinate is b00. Raising one index therefore couples to
// each of the three lower moments with its own multiplicity.
struct Axis {
    double p, q, r, b10, b00, b01;
    template <int I, int J, int K> __device__ __forceinline__ double g() const {
        if constexpr (I > 0) {
            double v = p * g<I - 1, J, K>();
            if constexpr (I > 1) {
                v += (I - 1) * b10 * g<I - 2, J, K>();
            }
            if constexpr (J > 0) {
                v += J * b10 * g<I - 1, J - 1, K>();
            }
            if constexpr (K > 0) {
                v += K * b00 * g<I - 1, J, K - 1>();
            }
            return v;
        } else if constexpr (J > 0) {
            double v = q * g<0, J - 1, K>();
            if constexpr (J > 1) {
                v += (J - 1) * b10 * g<0, J - 2, K>();
            }
            if constexpr (K > 0) {
                v += K * b00 * g<0, J - 1, K - 1>();
            }
            return v;
        } else if constexpr (K > 0) {
            double v = r * g<0, 0, K - 1>();
            if constexpr (K > 1) {
                v += (K - 1) * b01 * g<0, 0, K - 2>();
            }
            return v;
        } else {
            return 1.;
        }
    }
    // Differentiate at a fixed primitive exponent. For center A this
    // gives 2*a*g(i+1,j,k) - i*g(i-1,j,k), and likewise for B.
    template <int I, int J, int K>
    __device__ __forceinline__ void grad(double &di, double &dj, double ai2, double aj2,
                                         double w) const {
        double vi = ai2 * g<I + 1, J, K>();
        if constexpr (I > 0) {
            vi -= I * g<I - 1, J, K>();
        }
        double vj = aj2 * g<I, J + 1, K>();
        if constexpr (J > 0) {
            vj -= J * g<I, J - 1, K>();
        }
        di += w * vi;
        dj += w * vj;
    }
};
__device__ __forceinline__ Axis axis(double d, double pq, double frac, double wa, double wk,
                                     double b10, double b00, double b01) {
    double h = d * frac - pq * wa;
    return {h, h - d, pq * wk, b10, b00, b01};
}

// For the erf component use u = a*v in the Boys integral. Recover one
// or two roots by matching the first two or four moments, respectively.
template <int N>
__device__ __forceinline__ void low_order(double x, double a, double ratio, double scale,
                                          double *rw) {
    static_assert(N == 1 || N == 2);
    double p = a * a;
    double f[4], g[4];
    boys_small::evaluate<2*N-1>(x, f);
    boys_small::evaluate<2*N-1>(p * x, g);
    // Use normalized moments so even a very small global scale is safe.
    double sr = 1. / fmax(1., ratio);
    double l = a * (ratio - 1.) * sr;
    double m0 = sr * f[0] + l * g[0], m1 = sr * f[1] + l * p * g[1];
    if constexpr (N == 1) {
        rw[0] = m1 / m0;
        rw[1] = m0 * scale;
    } else {
        double m2 = sr * f[2] + l * p * p * g[2], m3 = sr * f[3] + l * p * p * p * g[3];
        // The degree-two orthogonal polynomial is r^2 - s r + v.
        double inv = 1. / (m0 * m2 - m1 * m1);
        double s = (m0 * m3 - m1 * m2) * inv;
        double v = (m1 * m3 - m2 * m2) * inv;
        double d = sqrt(fmax(0., s * s - 4 * v));
        double r1 = .5 * (s + d);
        double w0 = (r1 * m0 - m1) / d;
        rw[0] = .5 * (s - d);
        rw[1] = w0 * scale;
        rw[2] = r1;
        rw[3] = (m0 - w0) * scale;
    }
}

// Three Gaussian nodes for the combined short- and long-range measure.
// Use y=(1+x)u^2 to keep the recurrence coefficients of order one.
// The monic recursion uses P1=y-u, P2=y^2-s*y+v,
// P3=(y-A)P2-B*P1. Integrating each Lagrange polynomial gives its weight.
__device__ __forceinline__ void cubic(double x, double a, double ratio, double scale, double *rw) {
    double f[6], g[6];
    double p = a * a;
    boys_small::evaluate<5>(x, f);
    boys_small::evaluate<5>(p * x, g);
    double sr = 1. / fmax(1., ratio), l = a * (ratio - 1.) * sr;
    double t = 1. + x;
    double m[6];
    double d = 1.;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        m[k] = d * (sr * f[k] + l * g[k]);
        d *= t;
        l *= p;
    }
    double u = m[1] / m[0];
    double h1 = m[2] - m[1] * u;
    double s = (m[3] - u * m[2]) / h1;
    double v = u * s - m[2] / m[0];
    double h2 = m[4] - s * m[3] + v * m[2];
    double A = (m[5] - s * m[4] + v * m[3]) / h2 - s;
    double B = h2 / h1;
    // Depress the cubic to z^3 - 3*z - 2*r = 0.
    double c = (s + A) / 3.;
    double coef = v + A * s - B;
    double w = c * c - coef / 3.;
    double e = sqrt(fmax(0., w));
    double r = (c * (c * c - .5 * coef) + .5 * (A * v - B * u)) / (e * w);
    // Reflect the cubic if necessary. For |r| <= 1 the largest
    // positive root lies in [sqrt(3), 2], away from the other two.
    // Two Halley steps from the secant seed suffice in double precision.
    double vabs = fmin(1., fabs(r));
    double z = 1.73205080756887729353 + .26794919243112270647 * vabs;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        double residual = (z * z - 3.) * z - 2. * vabs;
        double slope = 3. * (z * z - 1.);
        z -= residual * slope / (slope * slope - 3. * z * residual);
    }
    double rr = e * z;
    double delta = sqrt(fmax(0., 12. * w - 3. * rr * rr));
    double r0 = c + (r < 0. ? -rr : -.5 * (rr + delta));
    double r1 = c + (r < 0. ? .5 : -.5) * (rr - delta);
    double r2 = c + (r < 0. ? .5 * (rr + delta) : rr);
    double w0 = (m[2] - m[1] * (r1 + r2) + m[0] * (r1 * r2)) / ((r0 - r1) * (r0 - r2));
    double w2 = (m[2] - m[1] * (r0 + r1) + m[0] * (r0 * r1)) / ((r2 - r0) * (r2 - r1));
    rw[0] = r0 / t;
    rw[1] = w0 * scale;
    rw[2] = r1 / t;
    rw[3] = (m[0] - w0 - w2) * scale;
    rw[4] = r2 / t;
    rw[5] = w2 * scale;
}

// The derivative raises one Cartesian index. Both paths use the same
// mixed Rys quadrature, coefficient normalization and primitive screen.
template <int LI, int LJ, int LK, bool Derivative, class Accumulate>
__device__ __forceinline__ void integrate(const RysDesc &rys, const double *env, const int *i,
                                          const int *j, const int *b, const double *ri, double dx,
                                          double dy, double dz, double d2, double symmetry,
                                          Accumulate add) {
    constexpr int nroots = (LI + LJ + LK + int(Derivative)) / 2 + 1;
    const double *rk = env + b[PTR_BAS_COORD];
    for (int ip = 0; ip < i[NPRIM_OF]; ++ip) {
        double ai = env[i[PTR_EXP] + ip], ci = env[i[PTR_COEFF] + ip];
        for (int jp = 0; jp < j[NPRIM_OF]; ++jp) {
            double aj = env[j[PTR_EXP] + jp], a = ai + aj, frac = aj / a;
            double kab = ai * frac * d2;
            if (kab > 48.) {
                continue;
            }
            double cij = PI_FAC * ci * env[j[PTR_COEFF] + jp] * exp(-kab) * symmetry;
            double x = ri[0] + dx * frac - rk[0], y = ri[1] + dy * frac - rk[1],
                   z = ri[2] + dz * frac - rk[2];
            double rr = x * x + y * y + z * z;
            for (int kp = 0; kp < b[NPRIM_OF]; ++kp) {
                double ak = env[b[PTR_EXP] + kp], theta = a * ak / (a + ak);
                double f = cij * env[b[PTR_COEFF] + kp] / (a * ak * sqrt(a + ak));
                double rw[2 * nroots];
                double low = rys.omega / sqrt(rys.omega * rys.omega + theta);
                if constexpr (nroots <= 3) {
                    double ratio = rys.rsh->ord[nroots].lr_sr_ratio;
                    // Stay in the well-conditioned positive-measure regime.
                    // Bound x as the cubic rescales moments by up to (1+x)^5.
                    if (ratio >= .2 && ratio <= 7. && (nroots < 3 || theta * rr < 1e24)) {
                        if constexpr (nroots == 3) {
                            cubic(theta * rr, low, ratio, rys.factor, rw);
                        } else {
                            low_order<nroots>(theta * rr, low, ratio, rys.factor, rw);
                        }
                    } else {
                        mixed_rys_roots(*rys.rsh, nroots, theta * rr, low, rys.factor, rw, 1, 1, 0);
                    }
                } else {
                    mixed_rys_roots(*rys.rsh, nroots, theta * rr, low, rys.factor, rw, 1, 1, 0);
                }
#pragma unroll 1
                for (int r = 0; r < nroots; ++r) {
                    double s = rw[2 * r] / (a + ak), wa = ak * s, wk = a * s;
                    double b10 = .5 / a * (1. - wa), b01 = .5 / ak * (1. - wk), b00 = .5 * s;
                    Axis ax = axis(dx, x, frac, wa, wk, b10, b00, b01);
                    Axis ay = axis(dy, y, frac, wa, wk, b10, b00, b01);
                    Axis az = axis(dz, z, frac, wa, wk, b10, b00, b01);

                    add(ax, ay, az, 2 * ai, 2 * aj, f * rw[2 * r + 1]);
                }
            }
        }
    }
}

// Key digits are li, lj, lk. The same class list drives both the
// specialized launches and the exclusions from the general kernel.
template <class T, int... Keys> struct Classes {
    using Work = T;
    __device__ static bool contains(int key) { return ((key == Keys) || ...); }
    __device__ static void dispatch(int key, const RysIntEnvVars &envs, const RysDesc &rys,
                                    const Work &work, int p0, int p1, int k0, int k1) {
        ((key == Keys ? work.template apply<Keys / 100, Keys / 10 % 10, Keys % 10>(envs, rys, p0,
                                                                                   p1, k0, k1)
                      : void()),
         ...);
    }
};

template <class Group>
__global__ static void direct_kernel(RysIntEnvVars envs, RysDesc rys, typename Group::Work w) {
    setup_context();
    int key, p0, p1, k0, k1;
    if (w.segment) {
        // Classified on the host. The original auxiliary bounds determine
        // the Cartesian row pitch even when this block uses just a slice.
        const int *job = w.pairs + 4 * blockIdx_x;
        int j = job[2] & 65535;
        key = job[2] >> 16;
        p0 = job[0];
        p1 = job[1];
        k0 = w.ksh[j];
        k1 = w.ksh[j + 1];
    } else {
        int x = gridDim_x - blockIdx_x - 1, y = gridDim_y - blockIdx_y - 1;
        p0 = w.pairs[x];
        p1 = w.pairs[x + 1];
        k0 = w.ksh[y];
        k1 = w.ksh[y + 1];
        if (p0 >= p1 || k0 >= k1) {
            return;
        }
        int ij = w.indices[p0];
        int li = envs.bas[(ij / envs.nbas) * BAS_SLOTS + ANG_OF];
        int lj = envs.bas[(ij % envs.nbas) * BAS_SLOTS + ANG_OF];
        int lk = envs.bas[k0 * BAS_SLOTS + ANG_OF];
        if (lk >= 10 || lj >= 10) {
            return;
        }
        key = li * 100 + lj * 10 + lk;
    }
    Group::dispatch(key, envs, rys, w, p0, p1, k0, k1);
}

template <class... Groups> struct Dispatch {
    static constexpr int group_count = sizeof...(Groups);
    static int group_index(int key) {
        bool matches[] = {Groups::contains(key)...};
        for (int i = 0; i < group_count; ++i) {
            if (matches[i])
                return i;
        }
        return group_count;
    }
    template <class Work>
    static void launch_plan(RysIntEnvVars &envs, const RysDesc &rys, Work w, const int *plan,
                            const int *jobs, cudaStream_t stream) {
        // One launch per register footprint. The fold consumes the same
        // class order used by group_index on the host.
        auto next = [&](auto group) {
            if (plan[1]) {
                w.pairs = jobs + 4 * plan[0];
                w.segment = plan[3];
                launch_one<decltype(group)>(envs, rys, w, plan[1], 1, plan[2], stream);
            }
            plan += 4;
        };
        (next(Groups{}), ...);
    }
    __device__ static bool handles(int li, int lj, int lk) {
        int key = 100 * li + 10 * lj + lk;
        return lk < 10 && lj < 10 && (Groups::contains(key) || ...);
    }
    template <class Group>
    static void launch_one(RysIntEnvVars &envs, const RysDesc &rys, typename Group::Work w,
                           int npairs, int naux, int lanes, cudaStream_t stream) {
        auto blocks = make_grid(npairs, naux);
        auto threads = make_block(lanes);
        LAUNCH_KERNEL(direct_kernel<Group>, blocks, threads, 0, stream, envs, rys, w);
    }
    template <class Work>
    static void launch(RysIntEnvVars &envs, const RysDesc &rys, Work w, int npairs, int naux,
                       int lanes, cudaStream_t stream) {
        (launch_one<Groups>(envs, rys, w, npairs, naux, lanes, stream), ...);
    }
};
} // namespace direct_rys
