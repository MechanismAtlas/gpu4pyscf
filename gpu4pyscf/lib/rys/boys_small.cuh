// Licensed under the Apache License, Version 2.0.
#pragma once

// F_m(t) = integral_0^1 u^(2m) exp(-t u^2) du. Tabulate a single order
// in each bin, then obtain the lower orders by downward recurrence.
namespace boys_small {
// Keep the original table for orders through six. Higher orders
// need a larger argument before switching to the asymptotic series.
template <int M> constexpr int bin_count = M <= 6 ? 400 : 512;
constexpr double h2 = 1. / 256.; // square of the half-width 1/16

template <int M> struct Table {
    static constexpr int bins = bin_count<M>;
    double coeff[bins][8];
    double decay[bins];

    constexpr Table() : coeff{}, decay{} {
        double base = .93941306281347578612; // exp(-1/16)
        double e = base;
        for (int b = 0; b < bins; ++b) {
            if (b && b % 8 == 0) {
                base *= .36787944117144232160; // exp(-1)
                e = base;
            }
            // Positive series for F_(M+8) at the center, t < 64.
            double t = .125*b + .0625;
            double f = 1.;
            for (int k = 160; k > 0; --k) f = 1. + f * t / (M + 8.5 + k);
            f *= e / (2*M + 17);
            double a = f / 40320.;
            for (int k = 7; k >= 0; --k) {
                f = (e + 2.*t*f) / (2*(M+k) + 1);
                coeff[b][k] = f;
            }
            double factorial = 1.;
            for (int k = 2; k < 8; ++k) {
                factorial *= k;
                coeff[b][k] /= factorial;
            }
            // Economize the eighth-degree Taylor polynomial on [-h,h]
            // by subtracting a*h^8*T_8(u/h)/128, with |T_8| <= 1.
            coeff[b][6] += 2.*a*h2;
            coeff[b][4] -= 1.25*a*h2*h2;
            coeff[b][2] += .25*a*h2*h2*h2;
            coeff[b][0] -= a*h2*h2*h2*h2/128.;
            decay[b] = e;
            e *= .88249690258459540286; // exp(-1/8)
        }
    }
};
template <int M> static constexpr Table<M> values{};

template <int M>
__device__ __forceinline__ void evaluate(double t, double *g) {
    static_assert(M >= 0 && M <= 9);
    constexpr int bins = bin_count<M>;
    if (t >= .125*bins) {
        double r = 1. / t;
        g[0] = .88622692545275801365 * sqrt(r);
#pragma unroll
        for (int i = 1; i <= M; ++i) g[i] = ((i-.5)*r) * g[i-1];
        return;
    }
    int b = int(8.*t);
    const double *c = values<M>.coeff[b];
    double u = (.125*b + .0625) - t;
    double v = u*u;
    double p = fma(c[7], u, c[6]), q = fma(c[5], u, c[4]);
    double r = fma(c[3], u, c[2]), s = fma(c[1], u, c[0]);
    g[M] = fma(fma(p, v, q), v*v, fma(r, v, s));
    // Apply the same reduction to exp(u). The constant rounds to 1.
    constexpr double x = 2.*h2 / 40320., y = 1.25*h2*h2 / 40320.;
    constexpr double z = .25*h2*h2*h2 / 40320.;
    double p1 = fma(u, 1./5040., 1./720.+x), q1 = fma(u, 1./120., 1./24.-y);
    double r1 = fma(u, 1./6., .5+z);
    double e = values<M>.decay[b] * fma(fma(p1, v, q1), v*v, fma(r1, v, 1.+u));
#pragma unroll
    for (int i = M-1; i >= 0; --i) g[i] = fma(2.*t, g[i+1], e) / (2*i+1);
}
} // namespace boys_small
