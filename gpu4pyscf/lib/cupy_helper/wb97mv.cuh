#pragma once

/*
 * Semilocal wB97M-V energy and first derivatives in FP64.
 * Coefficients from Mardirossian and Head-Gordon, J. Chem. Phys. 144,
 * 214110 (2016), Table III. Density, sigma and tau screening follow
 * the Libxc 7 conventions used by PySCF.
 *
 * The restricted expressions below are functions of n, |grad n|^2
 * and tau. The short-range exchange includes omega = 0.3. No Laplacian,
 * exact exchange, or nonlocal correlation terms enter this kernel.
 */
namespace wb_rks {
// Closed-shell semilocal part of wB97M-V. The exact exchange and VV10
// operators are evaluated separately. Energy carries e and d e/d log(rho).
struct Energy {
    double e, d;
};

__device__ static inline Energy pw92(double r, double a, double h, double b, double c, double d,
                                     double e) {
    const double v = sycl::sqrt(r);
    const double p = b * v, q = c * r, t = d * r * v, z = e * r * r;
    const double u = p + q + t + z;
    const double w = 2. * a * u;
    const double f = sycl::log(1. + 1. / w);
    const double g = 1. + h * r;
    const double j = (.5 * p + q + 1.5 * t + 2. * z) / u;
    return {-2. * a * g * f, (2. * a / 3.) * (h * r * f - g * j / (1. + w))};
}

__device__ static inline Energy short_range_lda(double k) {
    const double a = .15 / k;
    double val, der;
    if (a >= 1.35) {
        // y=1/(4a^2). Taylor series of the short-range attenuation.
        // Each power y^i has log-density derivative 2i/3 times itself.
        const double y = .25 / (a * a);
        val = 0.;
        der = 0.;
        double f = 1.;
#pragma unroll
        for (int i = 1; i <= 8; i++) {
            f *= y / (i + 2);
            val += f / (2 * i + 1);
            der += f;
            f = -f;
        }
    } else {
        const double x = a * a;
        const double z = sycl::expm1(-.25 / x);
        const double u = 1.7724538509055160273 * sycl::erf(.5 / a);
        val = 1. - (8. / 3.) * a * (u + 2. * a * ((1. - 2. * x) * z - .5));
        der = 1. - 8. * x * (1. + 4. * x * z);
    }
    const double l = -.23873241463784300365 * k;
    return {l * val, l / 3. * der};
}

struct Potential {
    double e, n, g, t;
};

__device__ static inline Potential wb97mv(double n, double gx, double gy, double gz, double tau) {
    if (n < 1.e-13) {
        return {0., 0., 0., 0.};
    }
    // Evaluate partial derivatives at the clipped arguments, as in Libxc.
    const double sig = gx * gx + gy * gy + gz * gz;
    double sigma = sig > 2.1544346900318936e-35 ? sig : 2.1544346900318936e-35;
    tau = tau > 1.e-20 ? tau : 1.e-20;
    if (sigma > 8. * n * tau) {
        sigma = 8. * n * tau;
    }
    const double v = sycl::cbrt(n);
    const double r = .62035049089940001667 / v;
    const double k = 3.09366772628013593097 * v;
    const double t0 = .3 * k * k * n;
    const double w = (t0 - tau) / (t0 + tau);
    // For each spin n_s=n/2. Thus x_s^2 = 2^(2/3) sigma / n^(8/3).
    const double x2factor = 1.58740105196819947475 / (n * n * v * v);
    const double x2 = sigma * x2factor;
    const double ix = 1. / (1. + .004 * x2), is = 1. / (1. + .2 * x2), io = 1. / (1. + .006 * x2);
    const double x = .004 * x2 * ix, s = .2 * x2 * is, o = .006 * x2 * io;
    const double w2 = w * w, w3 = w2 * w, w4 = w2 * w2, w5 = w4 * w, w6 = w4 * w2;
    const double s2 = s * s, s3 = s * s2, s4 = s2 * s2;
    // Enhancement polynomials for exchange, same-spin and opposite-spin
    // correlation. w is the kinetic energy density variable.
    const double fx = .85 + 1.007 * x + .259 * w;
    const double fs = .443 - 1.437 * s4 - 4.535 * w - 3.39 * w2 + 4.278 * w4 * s3;
    const double fo = 1. + 1.358 * w + w2 * (2.924 - 8.812 * o) + w6 * (9.142 * o - 1.39);
    Energy ex = {0., 0.}, ess = {0., 0.};
    if (n > 2.e-13) {
        ex = short_range_lda(k);
        ess = pw92(1.25992104989487316477 * r, .01554535, .20548, 14.1189, 6.1977, 3.3662, .62517);
    }
    Energy ec = pw92(r, .0310907, .21370, 7.5957, 3.5876, 1.6382, .49294);
    const double eos = ec.e - ess.e;
    const double exc = fx * ex.e + fs * ess.e + fo * eos;
    const double de = fx * ex.d + fs * ess.d + fo * (ec.d - ess.d);
    const double dw = .259 * ex.e + ess.e * (-4.535 - 6.78 * w + 17.112 * w3 * s3) +
                      eos * (1.358 + 2. * w * (2.924 - 8.812 * o) + 6. * w5 * (9.142 * o - 1.39));
    const double dx = ex.e * 1.007 * .004 * ix * ix +
                      ess.e * (-5.748 * s3 + 12.834 * w4 * s2) * .2 * is * is +
                      eos * (-8.812 * w2 + 9.142 * w6) * .006 * io * io;
    // dx = d exc/d(x_s^2), dt = d exc/d tau. Return the derivatives of
    // n * exc, with the gradient coefficient ready to multiply grad(n).
    const double dt = -2. * t0 * dw / ((t0 + tau) * (t0 + tau));
    return {exc, exc + de - (8. / 3.) * x2 * dx - (5. / 3.) * tau * dt, 2. * n * x2factor * dx,
            n * dt};
}

__global__ static void xc(double *wv, double *exc, double *den, const double *rho,
                          const double *weights, int n) {
    setup_context();
    const int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= n) {
        return;
    }
    double a = rho[i], x = rho[i + n], y = rho[i + 2 * n], z = rho[i + 3 * n], t = rho[i + 4 * n];
    auto f = wb97mv(a, x, y, z, t);
    const double g = weights ? weights[i] : 1.;
    // The integration path symmetrizes the AO matrix afterwards.
    // For gradients, return unweighted first derivatives as-is.
    const double h = weights ? .5 * g : 1.;
    if (weights) {
        den[i] = a * g;
    }
    exc[i] = weights ? a * g * f.e : f.e;
    wv[i] = h * f.n;
    wv[n + i] = g * f.g * x;
    wv[2 * n + i] = g * f.g * y;
    wv[3 * n + i] = g * f.g * z;
    wv[4 * n + i] = h * f.t;
}
} // namespace wb_rks
extern "C" int sycl_wb97mv(double *wv, double *exc, double *den, const double *rho,
                           const double *weights, int n, cudaStream_t stream) {
    if (n == 0) {
        return 0;
    }
    auto blocks = make_grid((n + 127) / 128);
    auto threads = make_block(128);
    LAUNCH_KERNEL(wb_rks::xc, blocks, threads, 0, stream, wv, exc, den, rho, weights, n);
    return cudaGetLastError() != cudaSuccess;
}

// Spin-resolved short-range exchange and Stoll decomposition of PW92.
namespace wb_uks {
using wb_rks::Energy;
using wb_rks::Potential;
using wb_rks::pw92;
using wb_rks::short_range_lda;

struct Spin {
    double n, tau, x2, scale, u, e, dn, dx, du;
    // e is energy per volume. dn is its density derivative holding
    // x^2 and u fixed. dx and du differentiate with respect to those.
    Energy same; // fully polarized PW92 at this spin density
};
__device__ static inline Spin evaluate_spin(double n, double gx, double gy, double gz, double tau) {
    const double v = sycl::cbrt(n);
    const double k = 3.897777089720753869 * v;
    const double raw = gx * gx + gy * gy + gz * gz;
    const double lower = raw > 2.1544346900318936e-35 ? raw : 2.1544346900318936e-35;
    tau = tau > 1.e-20 ? tau : 1.e-20;
    const double sigma = lower > 8. * n * tau ? 8. * n * tau : lower;
    const double scale = 1. / (n * n * v * v);
    const double x2 = sigma * scale, u = (.3 * k * k * n) / tau;
    const double iw = 1. / (u + 1.), w = (u - 1.) * iw;
    const double ix = 1. / (1. + .004 * x2), is = 1. / (1. + .2 * x2);
    const double x = .004 * x2 * ix, s = .2 * x2 * is;
    const double w2 = w * w, w3 = w * w2, w4 = w2 * w2;
    const double s2 = s * s, s3 = s2 * s, s4 = s2 * s2;
    const double fx = .85 + 1.007 * x + .259 * w;
    const double fs = .443 - 1.437 * s4 - 4.535 * w - 3.39 * w2 + 4.278 * w4 * s3;
    const Energy ex = short_range_lda(k);
    const Energy ss =
        pw92(.62035049089940001667 / v, .01554535, .20548, 14.1189, 6.1977, 3.3662, .62517);
    const double e = fx * ex.e + fs * ss.e;
    const double dn = e + fx * ex.d + fs * ss.d;
    const double dx = n * (ex.e * 1.007 * .004 * ix * ix +
                           ss.e * (-5.748 * s3 + 12.834 * w4 * s2) * .2 * is * is);
    const double du =
        n * (.259 * ex.e + ss.e * (-4.535 - 6.78 * w + 17.112 * w3 * s3)) * 2. * iw * iw;
    return {n, tau, x2, scale, u, n * e, dn, dx, du, ss};
}

__device__ static inline Potential deriv(const Spin &s, double fo, double ec, double dx,
                                         double du) {
    const double a = s.dx + dx;
    const double b = (s.du + du) * s.u;
    const double n = s.dn + fo * (ec - s.same.e - s.same.d) + (5. * b - 8. * s.x2 * a) / (3. * s.n);
    return {0., n, 2. * s.scale * a, -b / s.tau};
}

__device__ static inline double interaction(const Spin &a, const Spin &b, Potential &va,
                                            Potential &vb) {
    const double n = a.n + b.n, z = (a.n - b.n) / n;
    const double z2 = z * z, z4 = z2 * z2;
    const double r = .62035049089940001667 / sycl::cbrt(n);
    const double p = 2. * a.n / n, q = 2. * b.n / n;
    const double cp = sycl::cbrt(p), cq = sycl::cbrt(q);
    const double fi = 1. / .51984209978974632953;
    const double f = (p * cp + q * cq - 2.) * fi;
    const double fz = (4. / 3.) * (cp - cq) * fi;
    const Energy c0 = pw92(r, .0310907, .21370, 7.5957, 3.5876, 1.6382, .49294);
    const Energy c1 = pw92(r, .01554535, .20548, 14.1189, 6.1977, 3.3662, .62517);
    const Energy c2 = pw92(r, .0168869, .11125, 10.357, 3.6231, .88026, .49671);
    const double h = 1. / 1.70992093416136561756;
    const double diff = c1.e - c0.e + h * c2.e, comb = z4 * diff - h * c2.e;
    const double e = c0.e + f * comb;
    const double en = e + c0.d + f * (z4 * (c1.d - c0.d + h * c2.d) - h * c2.d);
    const double ez = fz * comb + f * 4. * z2 * z * diff;
    const double eos = n * e - a.n * a.same.e - b.n * b.same.e;
    // The opposite-spin kinetic variable is the harmonic mean of
    // tau_s / n_s^(5/3), represented here by the two reciprocals.
    const double iw = 1. / (a.u + b.u + 2.);
    const double w = (a.u + b.u - 2.) * iw, w2 = w * w, w5 = w2 * w2 * w, w6 = w5 * w;
    const double oi = 1. / (1. + .003 * (a.x2 + b.x2)), o = .003 * (a.x2 + b.x2) * oi;
    const double fo = 1. + 1.358 * w + w2 * (2.924 - 8.812 * o) + w6 * (9.142 * o - 1.39);
    const double dx = eos * (-8.812 * w2 + 9.142 * w6) * .003 * oi * oi;
    const double du =
        eos * (1.358 + 2. * w * (2.924 - 8.812 * o) + 6. * w5 * (9.142 * o - 1.39)) * 4. * iw * iw;
    va = deriv(a, fo, en + q * ez, dx, du);
    vb = deriv(b, fo, en - p * ez, dx, du);
    return (a.e + b.e + eos * fo) / n;
}

__device__ static inline void point(const double *rho, double *vxc, double *exc, int n, int i) {
    const double *other = rho + 5 * n;
    Potential va = {}, vb = {};
    double e = 0.;
    if (rho[i] + other[i] >= 1.e-13) {
        // The minority-density test in evaluate puts both densities
        // strictly above Libxc's single-spin cutoff here.
        const Spin a =
            evaluate_spin(rho[i], rho[i + n], rho[i + 2 * n], rho[i + 3 * n], rho[i + 4 * n]);
        const Spin b = evaluate_spin(other[i], other[i + n], other[i + 2 * n], other[i + 3 * n],
                                     other[i + 4 * n]);
        e = interaction(a, b, va, vb);
    }
    exc[i] = e;
    vxc[i] = va.n;
    vxc[5 * n + i] = vb.n;
    for (int j = 1; j <= 3; ++j) {
        vxc[j * n + i] = va.g * rho[j * n + i];
        vxc[(j + 5) * n + i] = vb.g * other[j * n + i];
    }
    vxc[4 * n + i] = va.t;
    vxc[9 * n + i] = vb.t;
}

__global__ static void evaluate(double *vxc, double *exc, const double *rho, int *tail, int n) {
    setup_context();
    const int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= n) {
        return;
    }
    const double a = rho[i], b = rho[i + 5 * n];
    const double minority = a < b ? a : b;
    if (a + b >= 1.e-13 && (minority <= 2.e-10 || minority < 1.e-4 * (a + b))) {
        // Very small minority densities use Libxc directly. The spin
        // polarization used by the reference loses precision near ±1.
        using Count = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                       sycl::access::address_space::global_space>;
        const int j = Count(tail[0]).fetch_add(1);
        tail[j + 1] = i;
        return;
    }
    point(rho, vxc, exc, n, i);
}

// Gather or scatter the selected grid columns of one or more contiguous rows.
__global__ static void sparse_io(double *large, double *small, const int *tail, int n, int size,
                                 int rows, int write) {
    setup_context();
    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= size * rows) {
        return;
    }
    const int y = idx / size;
    const int pos = tail[1 + idx - y * size] + y * n;
    if (write) {
        large[pos] = small[idx];
    } else {
        small[idx] = large[pos];
    }
}
} // namespace wb_uks
extern "C" int sycl_wb97mv_uks(double *vxc, double *exc, const double *rho, int *tail, int n,
                               cudaStream_t stream) {
    if (n == 0) {
        return 0;
    }
    auto blocks = make_grid((n + 127) / 128);
    auto threads = make_block(128);
    LAUNCH_KERNEL(wb_uks::evaluate, blocks, threads, 0, stream, vxc, exc, rho, tail, n);
    return cudaGetLastError() != cudaSuccess;
}

extern "C" int sycl_wb97mv_sparse(double *large, double *small, const int *tail, int n, int size,
                                  int rows, int write, cudaStream_t stream) {
    if (size == 0) {
        return 0;
    }
    auto blocks = make_grid((size * rows + 127) / 128);
    auto threads = make_block(128);
    LAUNCH_KERNEL(wb_uks::sparse_io, blocks, threads, 0, stream, large, small, tail, n, size, rows,
                  write);
    return cudaGetLastError() != cudaSuccess;
}
