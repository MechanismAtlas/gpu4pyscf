// Licensed under the Apache License, Version 2.0.
#include "sycl/sycl_device.hpp"

extern "C" void onemkl_dgemm(int, int, long, long, long, double, const double *, long,
                             const double *, long, double, double *, long);

// Device-side solve of the small constrained Pulay system.
namespace pulay {
constexpr int max_history = 8;
constexpr int width = max_history + 1;

// The Gram matrix is in fixed-pitch storage. Entries of order one in the
// first row impose the constraint sum(c) = 1. The active part is at most
// 9 by 9. On an unreliable solve, return the newest input without mixing.
inline bool coefficients(const double *gram, int size, double *weights) {
    if (size < 1 || size > max_history) return false;
    if (size == 1) {
        weights[0] = 1.;
        return true;
    }
    double a[width][width + 1];
    double scale = 0.;
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            double g = gram[i * max_history + j];
            double mag = g < 0 ? -g : g;
            if (!(mag < 1.e100)) return false;
            if (mag > scale) scale = mag;
        }
    }
    if (!(scale > 1.e-300)) return false;
    double inv_scale = 1. / scale;
    a[0][0] = 0.;
    for (int i = 1; i <= size; ++i) {
        a[i][0] = a[0][i] = 1.;
        for (int j = 1; j <= size; ++j)
            a[i][j] = gram[(i - 1) * max_history + j - 1] * inv_scale;
    }
    for (int i = 0; i <= size; ++i)
        a[i][size + 1] = i == 0 ? 1. : 0.;
    for (int j = 0; j <= size; ++j) {
        int row = j;
        double maxabs = 0.;
        for (int i = j; i <= size; ++i) {
            double v = a[i][j];
            double mag = v < 0 ? -v : v;
            if (mag > maxabs) {
                row = i;
                maxabs = mag;
            }
        }
        if (!(maxabs > 1.e-14)) return false;
        if (row != j) {
            for (int k = j; k <= size + 1; ++k) {
                double t = a[j][k];
                a[j][k] = a[row][k];
                a[row][k] = t;
            }
        }
        for (int i = j + 1; i <= size; ++i) {
            double v = a[i][j] / a[j][j];
            for (int k = j + 1; k <= size + 1; ++k)
                a[i][k] -= v * a[j][k];
        }
    }
    double x[width];
    for (int i = size; i >= 0; --i) {
        double v = a[i][size + 1];
        for (int j = i + 1; j <= size; ++j)
            v -= a[i][j] * x[j];
        x[i] = v / a[i][i];
    }
    double sum = 0.;
    for (int i = 0; i < size; ++i) {
        double c = x[i + 1];
        if (!(c > -1.e5 && c < 1.e5)) return false;
        sum += c;
        double r = x[0] * scale;
        for (int j = 0; j < size; ++j)
            r += gram[i * max_history + j] * x[j + 1];
        if (!(r < 1.e-10 * scale && r > -1.e-10 * scale)) return false;
    }
    if (!(sum > 1. - 1.e-10 && sum < 1. + 1.e-10)) return false;
    for (int i = 0; i < size; ++i)
        weights[i] = x[i + 1];
    return true;
}

constexpr int group = 128;
constexpr int slices = 192;
struct History {
    double gram[max_history * max_history];
    double weights[max_history];
    double partial[max_history * slices];
    double unmixed;
};

inline int lower_row(int k) {
    int row = (int)((sycl::sqrt(8.f * float(k) + 1.f) - 1.f) * .5f);
    if (row * (row + 1) / 2 > k) --row;
    if ((row + 1) * (row + 2) / 2 <= k) ++row;
    return row;
}

// Inputs are row-major S, F, the retained orthogonalizer X and the
// coefficient matrix of occupied orbitals C. Form
//     X^T(SDF-FDS)X = 2 (L R^T - R L^T)
// where L=X^T S C and R=X^T F^T C. The leading dimension of C can
// include the virtual orbitals. All submissions use the active queue.
int run(sycl::queue &q, const double *s, const double *f, const double *x, const double *c, int n,
        int m, int occ, int ldc, int count, int at, double *saved, double *errors, History *state,
        double *work, double *out) {
    // saved and errors are packed [history, triangle], with at the
    // circular slot to replace. The caller owns all work and state.
    int nf = n * (n + 1) / 2, ne = m * (m + 1) / 2;
    double *tmp = work, *left = tmp + n * occ, *right = left + m * occ;
    double *prod = right + m * occ, *err = errors + at * ne;
    onemkl_dgemm(0, 0, occ, n, n, 1., c, ldc, s, n, 0., tmp, occ);
    onemkl_dgemm(0, 1, occ, m, n, 1., tmp, occ, x, m, 0., left, occ);
    onemkl_dgemm(0, 1, occ, n, n, 1., c, ldc, f, n, 0., tmp, occ);
    onemkl_dgemm(0, 1, occ, m, n, 1., tmp, occ, x, m, 0., right, occ);
    onemkl_dgemm(1, 0, m, m, occ, 1., right, occ, left, occ, 0., prod, m);

    int nwork = ((nf + group - 1) / group) * group;
    q.parallel_for(sycl::nd_range<1>(nwork, group), [=](sycl::nd_item<1> it) {
        int k = it.get_global_linear_id();
        if (k >= nf) return;
        int i = lower_row(k), j = k - i * (i + 1) / 2;
        saved[at * nf + k] = f[i * n + j];
        if (k < ne) err[k] = 2. * (prod[i * m + j] - prod[j * m + i]);
    });
    q.parallel_for(sycl::nd_range<1>(count * slices * group, group),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       int block = it.get_group(0), i = block / slices,
                           t = it.get_local_linear_id();
                       const double *v = errors + i * ne;
                       double acc = 0.;
                       for (int k = (block % slices) * group + t; k < ne; k += slices * group)
                           acc = sycl::fma(err[k], v[k], acc);
                       acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<double>());
                       if (!t) state->partial[block] = acc;
                   });
    q.parallel_for(sycl::nd_range<1>(count * group, group),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       int i = it.get_group(0), t = it.get_local_linear_id();
                       double acc = 0.;
                       for (int k = t; k < slices; k += group)
                           acc += state->partial[i * slices + k];
                       acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<double>());
                       if (!t) {
                           state->gram[i * max_history + at] = acc;
                           state->gram[at * max_history + i] = acc;
                       }
                   });
    q.single_task([=]() {
        bool ok = coefficients(state->gram, count, state->weights);
        if (!ok) {
            for (int j = 0; j < count; ++j)
                state->weights[j] = (j == at);
        }
        state->unmixed = ok ? 0. : 1.;
    });
    q.parallel_for(sycl::nd_range<1>(nwork, group), [=](sycl::nd_item<1> it) {
        int k = it.get_global_linear_id();
        if (k >= nf) return;
        double v = 0.;
        for (int i = 0; i < count; ++i)
            v += saved[i * nf + k] * state->weights[i];
        int r = lower_row(k), j = k - r * (r + 1) / 2;
        out[r * n + j] = v;
        if (r != j) out[j * n + r] = v;
    });
    return 0;
}
} // namespace pulay
extern "C" int onemkl_pulay(const double *s, const double *f, const double *x, const double *c,
                            int n, int m, int occ, int ldc, int count, int at, double *saved,
                            double *errors, double *state, double *work, double *out) {
    using namespace pulay;
    if (!s || !f || !x || !c || !saved || !errors || !state || !work || !out || n > 4096 || n < m ||
        occ >= m || occ < 1 || ldc < occ || ldc > 4096 || count > max_history || at < 0 ||
        at >= count)
        return 1;
    try {
        auto &q = *sycl_get_queue();
        if (!q.is_in_order()) return 2;
        return run(q, s, f, x, c, n, m, occ, ldc, count, at, saved, errors,
                   reinterpret_cast<History *>(state), work, out);
    } catch (...) {
        return 3;
    }
}
extern "C" int onemkl_pulay_size() { return sizeof(pulay::History) / sizeof(double); }
