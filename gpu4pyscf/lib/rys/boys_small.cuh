// Licensed under the Apache License, Version 2.0.
#pragma once

// Boys moments F_m(x) = integral_0^1 u^(2m) exp(-x u^2) du.
// Tabulate a single high order and recover the lower orders by downward
// recurrence. This avoids long, divergent series in small integral kernels.
namespace boys_small {
constexpr int bins = 100;
constexpr int terms = 12;
template <int Order> struct Table {
    double row[bins][terms+1];

    // exp(-t) times the positive series for F_(Order+terms-1)(t).
    // For the last bin (t=49.75) the tail after 160 terms is below 1e-30.
    constexpr Table() : row{} {
        double e = .77880078307140486825; // exp(-1/4)
        for (int i = 0; i < bins; ++i) {
            double t = .5*i + .25;
            constexpr int m = Order + terms-1;
            double f = 1.;
            for (int k = 160; k > 0; --k) {
                f = 1. + f * t / (m + .5 + k);
            }
            f *= e / (2*m+1);
            for (int k = terms-1; k >= 0; --k) {
                row[i][k] = f;
                f = (e + 2.*t*f) / (2*(Order+k)-1);
            }
            double factorial = 1.;
            for (int k = 2; k < terms; ++k) {
                factorial *= k;
                row[i][k] /= factorial;
            }
            row[i][terms] = e;
            e *= .60653065971263342360; // exp(-1/2)
        }
    }
};
template <int Order> static constexpr Table<Order> values{};

template <int Order>
__device__ __forceinline__ void evaluate(double t, double *g) {
    static_assert(Order >= 1 && Order <= 6);
    if (t >= .5*bins) {
        double inv = 1. / t;
        g[0] = .88622692545275801365 * sqrt(inv);
#pragma unroll
        for (int i = 1; i <= Order; ++i) {
            g[i] = ((i-.5)*inv) * g[i-1];
        }
        return;
    }
    int bin = int(2.*t);
    const double *v = values<Order>.row[bin];
    double u = (.5*bin + .25) - t;
    double f = v[terms-1], e = 1.;
#pragma unroll
    for (int k = terms-2; k >= 0; --k) {
        f = fma(f, u, v[k]);
        e = fma(e, u/(k+1.), 1.);
    }
    e *= v[terms];
    g[Order] = f;
#pragma unroll
    for (int k = Order-1; k >= 0; --k) {
        g[k] = fma(2.*t, g[k+1], e) / (2*k+1);
    }
}
} // namespace boys_small
