#pragma once

/*
 * Restricted semilocal wB97M-V energy and first derivatives in FP64.
 * Coefficients from Mardirossian and Head-Gordon, J. Chem. Phys. 144,
 * 214110 (2016), Table III. Density, sigma and tau screening follow
 * the unpolarized Libxc 7 conventions used by PySCF.
 *
 * The spin-symmetric expressions below are functions of n, |grad n|^2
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
