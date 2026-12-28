// Licensed under the Apache License, Version 2.0.
#pragma once
#include <cstdint>
#include <cmath>
#include <exception>
#include <type_traits>

// Each subgroup owns 64 rows and up to 1024 columns. Visit one triangle
// of the blocks, evaluating both directions of each off-diagonal pair
// from the same squared distance and denominator. On the diagonal, use
// the full 64 x 64 square and discard the column contributions.
namespace vv10_pairs {
constexpr int lanes = 16, rows = 4 * lanes, columns = 1024;
constexpr int subgroups = 4;

struct Point {
    double x, y, z, omega, kappa, weight;
};

struct Sum {
    double u, w, e;
    void add(const Sum &v) {
        u += v.u;
        w += v.w;
        e += v.e;
    }
    Sum reduce(sycl::sub_group sg) const {
        return {sycl::reduce_over_group(sg, u, sycl::plus<double>()),
                sycl::reduce_over_group(sg, w, sycl::plus<double>()),
                sycl::reduce_over_group(sg, e, sycl::plus<double>())};
    }
};

// Keep the extra Cartesian sums out of the fixed-grid kernel.
struct MovingSum {
    double u, w, e, x, y, z;
    void add(const MovingSum &v) {
        u += v.u;
        w += v.w;
        e += v.e;
        x += v.x;
        y += v.y;
        z += v.z;
    }
    MovingSum reduce(sycl::sub_group sg) const {
        return {sycl::reduce_over_group(sg, u, sycl::plus<double>()),
                sycl::reduce_over_group(sg, w, sycl::plus<double>()),
                sycl::reduce_over_group(sg, e, sycl::plus<double>()),
                sycl::reduce_over_group(sg, x, sycl::plus<double>()),
                sycl::reduce_over_group(sg, y, sycl::plus<double>()),
                sycl::reduce_over_group(sg, z, sycl::plus<double>())};
    }
};

struct Grid {
    const double *xyz, *weight, *omega, *kappa;
    int n;

    Point read(int i) const {
        if (i >= n)
            return {0., 0., 0., 1., 1., 0.};
        return {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], omega[i], kappa[i], weight[i]};
    }
};

// Linear scan avoids a range check for every quartet. With
// |x| <= 2^12 and omega <= 2^32, squared distances are below 2^28.
// Thus 2^-60 <= g <= 2^61 and each product of four denominators is
// in [2^-716, 2^736]. The padding point also satisfies these bounds.
static inline void check_bounds(sycl::queue &q, Grid grid, void *work) {
    using Flag = unsigned;
    auto *bad = static_cast<Flag *>(work);
    q.memset(bad, 0, sizeof(Flag));
    q.parallel_for(sycl::range<1>(grid.n), [=](sycl::id<1> id) {
        auto p = grid.read(int(id[0]));
        bool bounded = sycl::fabs(p.x) <= 0x1p12 && sycl::fabs(p.y) <= 0x1p12
                       && sycl::fabs(p.z) <= 0x1p12 && p.omega >= 0. && p.omega <= 0x1p32
                       && p.kappa >= 0x1p-60 && p.kappa <= 0x1p60;
        // The weighted kernel divides by the target weight once per point.
        // Retain the two original kernels for zero or extreme weights and
        // for quartets outside the exponent bounds, respectively.
        bool weighted = sycl::fabs(p.weight) >= 0x1p-100 && sycl::fabs(p.weight) <= 0x1p40;
        if (!bounded || !weighted) {
            sycl::atomic_ref<Flag, sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*bad)
                .fetch_max(bounded ? 1u : 2u);
        }
    });
}

// Scale the reciprocal estimate on [1, 2) by an exact power of two.
// The unweighted path retains the original pair of Newton corrections.
static inline double weighted_seed(double d) {
    // Extract the high 32 bits portably (independent of vector lane order).
    // The native reciprocal of a normalized input is a positive normal float.
    // Combine the two exponents and retain its high 20 fraction bits.
    // 2 * binary64_bias - binary32_bias = 1919.
    std::uint64_t u = sycl::bit_cast<std::uint64_t>(d);
    std::uint32_t hi = static_cast<std::uint32_t>(u >> 32);
    float m = sycl::bit_cast<float>(((hi & 0xfffffu) << 3) | 0x3f800000u);
    auto bits = sycl::bit_cast<std::uint32_t>(sycl::native::recip(m));
    auto top = 0x77f00000u - (hi & 0x7ff00000u) + (bits >> 3);
    return sycl::bit_cast<double>(std::uint64_t(top) << 32);
}

template <bool weighted>
static inline double reciprocal(double d) {
    if constexpr (weighted) {
        // For a = 1 - d*x the updated relative residual is a^3
        // before rounding. PVC seed residuals are below 2^-19.
        double x = weighted_seed(d);
        double a = sycl::fma(-d, x, 1.);
        return sycl::fma(x, sycl::fma(a, a, a), x);
    } else {
        using U = std::uint64_t;
        U u = sycl::bit_cast<U>(d);
        U exponent = (U(2046) << 52) - (u & (U(2047) << 52));
        auto bits = static_cast<std::uint32_t>(u >> 29);
        float m = sycl::bit_cast<float>((bits & 0x7fffffu) | 0x3f800000u);
        double x = sycl::native::recip(m) * sycl::bit_cast<double>(exponent);
        x = sycl::fma(x, sycl::fma(-d, x, 1.), x);
        return sycl::fma(x, sycl::fma(-d, x, 1.), x);
    }
}

// The denominator is g_i g_j (g_i + g_j). Factor the product of
// four denominators as in the full VV10 kernel. Invalid tail entries
// have zero quadrature weight and finite positive g.
template <bool bounded, bool weighted, typename SumType>
static inline SumType interact(const Point (&a)[4], Point b, SumType (&out)[4]) {
    double rr[4], g[4], h[4], d[4], inv[4], pair[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        double x = a[k].x - b.x, y = a[k].y - b.y, z = a[k].z - b.z;
        rr[k] = sycl::fma(x, x, sycl::fma(y, y, z * z));
        g[k] = sycl::fma(a[k].omega, rr[k], a[k].kappa);
        h[k] = sycl::fma(b.omega, rr[k], b.kappa);
        pair[k] = g[k] * h[k];
        d[k] = pair[k] * (g[k] + h[k]);
    }
    double d01 = d[0] * d[1], d23 = d[2] * d[3], prod = d01 * d23;
    if (bounded || (prod > 1e-250 && prod < 1e250)) {
        double r = reciprocal<weighted>(prod), r01 = r * d23, r23 = r * d01;
        inv[0] = r01 * d[1];
        inv[1] = r01 * d[0];
        inv[2] = r23 * d[3];
        inv[3] = r23 * d[2];
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            inv[k] = 1. / d[k];
    }
    SumType result = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        double s = g[k] + h[k];
        if constexpr (weighted) {
            // Share the pair energy ri*rj/d in both directions. The two
            // derivative factors are (s*h+g*h)/d and (s*g+g*h)/d.
            // With the checked weights and denominators, en and fac
            // have magnitudes in [2^-568,2^438] for real grid points.
            double en = (a[k].weight * b.weight) * inv[k];
            double fac = en * inv[k], wf = fac * rr[k];
            double ci = sycl::fma(s, h[k], pair[k]);
            double cj = sycl::fma(s, g[k], pair[k]);
            out[k].u = sycl::fma(fac, ci, out[k].u);
            result.u = sycl::fma(fac, cj, result.u);
            out[k].w = sycl::fma(wf, ci, out[k].w);
            result.w = sycl::fma(wf, cj, result.w);
            out[k].e += en;
            result.e += en;
            continue;
        }
        double ei = b.weight * inv[k], ej = a[k].weight * inv[k];
        double ui, uj;
        if constexpr (bounded && std::is_same_v<SumType, Sum>) {
            // Reuse g*h from the denominator for both derivatives:
            // (s+g)*h = s*h + g*h, and (s+h)*g = s*g + g*h.
            ui = ei * (sycl::fma(s, h[k], pair[k]) * inv[k]);
            uj = ej * (sycl::fma(s, g[k], pair[k]) * inv[k]);
        } else {
            ui = ei * (s + g[k]) * h[k] * inv[k];
            uj = ej * (s + h[k]) * g[k] * inv[k];
        }
        if constexpr (std::is_same_v<SumType, MovingSum>) {
            // Differentiate the pair separation. Each point receives
            // the opposite of the other's coordinate derivative.
            double f = 3. * ei * ej * (a[k].omega * (s + g[k]) * h[k]
                                     + b.omega * (s + h[k]) * g[k]);
            double x = f * (a[k].x - b.x);
            double y = f * (a[k].y - b.y);
            double z = f * (a[k].z - b.z);
            out[k].add({ui, ui * rr[k], ei, x, y, z});
            result.add({uj, uj * rr[k], ej, -x, -y, -z});
        } else {
            out[k].u += ui;
            out[k].w = sycl::fma(ui, rr[k], out[k].w);
            out[k].e += ei;
            result.u += uj;
            result.w = sycl::fma(uj, rr[k], result.w);
            result.e += ej;
        }
    }
    return result;
}

// Fixed-grid scalar energy plus two pointwise responses. Here u stores
// D = E + (kappa/6) U. For each ordered pair, g = kappa + omega*r^2,
// s = g + h, so g(1/g+1/s) + h(1/h+1/s) = 3. The signed double sum
// therefore satisfies sum(q E/2) = (2/3) sum(q (D + omega W/6)).
// This identity is for a scalar integral only. A grid derivative or a
// pointwise energy density still needs the original three fields.
struct FixedSum {
    double u, w;
    void add(const FixedSum &v) {
        u += v.u;
        w += v.w;
    }
    FixedSum reduce(sycl::sub_group sg) const {
        return {sycl::reduce_over_group(sg, u, sycl::plus<double>()),
                sycl::reduce_over_group(sg, w, sycl::plus<double>())};
    }
};
static_assert(sizeof(FixedSum) == 2 * sizeof(double));

template <typename Out, typename Raw>
static inline Out fields(const Point &p, const Raw &sum) {
    if constexpr (std::is_same_v<Out, FixedSum>)
        return {sycl::fma(p.kappa * (1. / 6.), sum.u, -sum.e), sum.w};
    else
        return sum;
}


template <typename SumType>
static void evaluate(sycl::queue &q, double *u, double *w, double *e, Grid grid, SumType *work,
                     int stripe, double *shift = nullptr) {
    int n = grid.n;
    int nr = (n + rows - 1) / rows, nc = (n + columns - 1) / columns;
    const size_t capacity = size_t(stripe) * (size_t(n) + size_t(rows) * nc);
    constexpr bool fixed = std::is_same_v<SumType, FixedSum>;
    constexpr bool moving = std::is_same_v<SumType, MovingSum>;
    constexpr int components = fixed ? 2 : 3;
    using Raw = std::conditional_t<fixed, Sum, SumType>;
    const bool adaptive = !moving && n >= 8192 && n <= 2000000 &&
                          stripe >= 16 && stripe <= 128;
    // No column gets a contribution from its own or a later row.
    // Column 0 of row 0 is therefore unused across all stripes. Keep
    // the scan flag there and select the kernel without a host wait.
    unsigned *bad = nullptr;
    if (n >= 8192 && std::is_same_v<SumType, Sum>) {
        bad = reinterpret_cast<unsigned *>(work);
        check_bounds(q, grid, bad);
    }
    // Compact the live suffix of the triangle in the same allocation.
    // Reuse the freed prefix for more rows in the later launches.
    for (int first = 0; first < nr;) {
        int begin = first * rows, c0 = begin / columns;
        int pitch = adaptive ? ((n - begin + 7) / 8) * 8 : n;
        int height = std::min(nr - first, stripe);
        if (adaptive) {
            size_t size = size_t(pitch) + size_t(rows) * (nc - c0);
            height = std::min(nr - first, int(std::min(size_t(256), capacity / size)));
        }
        auto planes = reinterpret_cast<double *>(work);
        auto by_row = work + size_t(height) * pitch;
        int ng = height * (nc - c0);
        int groups = (ng + subgroups - 1) / subgroups;
        sycl::nd_range<1> range{sycl::range<1>(groups * subgroups * lanes),
                                sycl::range<1>(subgroups * lanes)};
        auto launch = [&](auto tag) {
            constexpr unsigned mode = decltype(tag)::value;
            constexpr bool bounded = mode < 2, weighted = mode == 0;
            q.parallel_for(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int id = it.get_global_linear_id(), job = id / lanes, lane = id % lanes;
                if (job >= ng || (bad && *bad != mode))
                    return;
                int row = job % height, col = c0 + job / height;
                int i0 = (first + row) * rows, j0 = col * columns;
                if (j0 + columns <= i0)
                    return;
                auto sg = it.get_sub_group();
                Point a[4];
                Raw left[4] = {};
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    a[k] = grid.read(i0 + lane + k * lanes);
                for (int start = sycl::max(i0, j0); start < sycl::min(n, j0 + columns);
                     start += lanes) {
                    int j = start + lane;
                    Point b = grid.read(j);
                    SumType right = {};
#pragma unroll 3
                    for (int l = 0; l < lanes; ++l) {
                        Point other{sycl::select_from_group(sg, b.x, l),
                                    sycl::select_from_group(sg, b.y, l),
                                    sycl::select_from_group(sg, b.z, l),
                                    sycl::select_from_group(sg, b.omega, l),
                                    sycl::select_from_group(sg, b.kappa, l),
                                    sycl::select_from_group(sg, b.weight, l)};
                        Raw pair = interact<bounded, weighted>(a, other, left);
                        SumType x = fields<SumType>(other, pair).reduce(sg);
                        if (lane == l)
                            right = x;
                    }
                    if (j >= i0 + rows && j < n) {
                        if constexpr (!moving) {
                            size_t offset = size_t(components * row) * pitch + (j - begin);
                            planes[offset] = right.u;
                            planes[offset + pitch] = right.w;
                            if constexpr (!fixed)
                                planes[offset + 2 * pitch] = right.e;
                        } else {
                            work[size_t(row) * n + j] = right;
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    by_row[(size_t(col - c0) * height + row) * rows + lane + k * lanes] =
                        fields<SumType>(a[k], left[k]);
            });
        };
        if constexpr (fixed) {
            launch(std::integral_constant<unsigned, 0>{});
        } else {
            if constexpr (!moving) {
                if (bad) {
                    launch(std::integral_constant<unsigned, 0>{});
                    launch(std::integral_constant<unsigned, 1>{});
                }
            }
            launch(std::integral_constant<unsigned, 2>{});
        }
        // Earlier rows contribute to a column. The row owning i and
        // all later columns contribute to i in the second reduction.
        q.parallel_for(sycl::range<1>(n - first * rows), [=](sycl::id<1> id) {
            int i = first * rows + int(id[0]);
            SumType sum = {};
            int end = sycl::min(i / rows - first, height);
            for (int row = 0; row < end; ++row) {
                if constexpr (!moving) {
                    size_t offset = size_t(components * row) * pitch + (i - begin);
                    sum.u += planes[offset];
                    sum.w += planes[offset + pitch];
                    if constexpr (!fixed)
                        sum.e += planes[offset + 2 * pitch];
                } else {
                    sum.add(work[size_t(row) * n + i]);
                }
            }
            u[i] = (first ? u[i] : 0.) + 1.5 * sum.u;
            w[i] = (first ? w[i] : 0.) + 1.5 * sum.w;
            if constexpr (!fixed)
                e[i] = (first ? e[i] : 0.) - 1.5 * sum.e;
            if constexpr (std::is_same_v<SumType, MovingSum>) {
                shift[3 * i] = (first ? shift[3 * i] : 0.) + sum.x;
                shift[3 * i + 1] = (first ? shift[3 * i + 1] : 0.) + sum.y;
                shift[3 * i + 2] = (first ? shift[3 * i + 2] : 0.) + sum.z;
            }
        });
        sycl::nd_range<1> reduce{sycl::range<1>(height * rows * lanes), sycl::range<1>(256)};
        q.parallel_for(reduce, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int id = it.get_global_linear_id(), idx = id / lanes, lane = id % lanes;
            int i = first * rows + idx;
            if (i >= n)
                return;
            SumType sum = {};
            for (int col = i / columns + lane; col < nc; col += lanes)
                sum.add(by_row[size_t(col - c0) * height * rows + idx]);
            sum = sum.reduce(it.get_sub_group());
            if (lane == 0) {
                u[i] += 1.5 * sum.u;
                w[i] += 1.5 * sum.w;
                if constexpr (!fixed)
                    e[i] -= 1.5 * sum.e;
                // This row is complete. Later stripes only update higher rows.
                if constexpr (!moving) {
                    if (fixed || (bad && *bad == 0)) {
                        double inv = 1. / grid.weight[i];
                        u[i] *= inv;
                        w[i] *= inv;
                        if constexpr (!fixed)
                            e[i] *= inv;
                    }
                } else {
                    shift[3 * i] += sum.x;
                    shift[3 * i + 1] += sum.y;
                    shift[3 * i + 2] += sum.z;
                }
            }
        });
        first += height;
    }
}
} // namespace vv10_pairs

extern "C" size_t VXC_vv10_pair_workspace(int n) {
    using namespace vv10_pairs;
    return sizeof(Sum) * (size_t(n) + size_t(rows) * ((n + columns - 1) / columns));
}

extern "C" int VXC_vv10_pairs(double *u, double *w, double *e, const double *xyz, const double *rw,
                              const double *omega, const double *kappa, int n, void *work,
                              int stripe, cudaStream_t stream) {
    if (n <= 0 || stripe <= 0)
        return 1;
    try {
        vv10_pairs::evaluate(stream, u, w, e, {xyz, rw, omega, kappa, n},
                             static_cast<vv10_pairs::Sum *>(work), stripe);
    } catch (const sycl::exception &err) {
        fprintf(stderr, "SYCL VV10 pair evaluation failed: %s\n", err.what());
        return 2;
    }
    return 0;
}

extern "C" size_t VXC_vv10_move_workspace(int n) {
    using namespace vv10_pairs;
    return sizeof(MovingSum) * (size_t(n) + size_t(rows) * ((n + columns - 1) / columns));
}

extern "C" int VXC_vv10_move(double *u, double *w, double *e, double *shift, const double *xyz,
                            const double *rw, const double *omega, const double *kappa,
                            int n, void *work, int stripe, cudaStream_t stream) {
    if (n <= 0 || stripe <= 0 || !shift)
        return 1;
    try {
        vv10_pairs::evaluate(stream, u, w, e, {xyz, rw, omega, kappa, n},
                             static_cast<vv10_pairs::MovingSum *>(work), stripe, shift);
    } catch (const sycl::exception &err) {
        fprintf(stderr, "SYCL VV10 grid response failed: %s\n", err.what());
        return 2;
    }
    return 0;
}

// Fixed-grid VV10 uses one stable, signed list in both the scalar and
// potential calculation. The original order, cutoffs and pointwise energies
// are preserved. Each group counts its contributions before the global scan.
namespace vv10_grid {
constexpr int group = 128;
constexpr int max_rows = 2000000;
inline bool valid(int n, int stride)
{
    return n > 0 && n <= max_rows && stride > 0 && stride <= INT32_MAX / n;
}
inline size_t blocks(int n) { return (size_t(n) + group - 1) / group; }
static void classify(sycl::queue &q, int n, const double *rho, int ps, const double *weight, int ws,
                     double cutoff, int *lookup, int *prefix, int *host)
{
    int b = int(blocks(n));
    q.parallel_for(sycl::nd_range<1>(b * group, group),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       int i = it.get_global_linear_id();
                       int keep =
                           i < n && rho[i * ps] >= cutoff && sycl::fabs(weight[i * ws]) > 1.e-14;
                       int used =
                           sycl::inclusive_scan_over_group(it.get_group(), keep, sycl::plus<int>());
                       if (i < n)
                           lookup[i] = keep ? used - 1 : -1;
                       if (it.get_local_linear_id() == group - 1)
                           prefix[it.get_group_linear_id()] = used;
                   });
    q.parallel_for(sycl::nd_range<1>(group, group),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       int lane = it.get_local_linear_id(), carry = 0;
                       for (int base = 0; base < b; base += group) {
                           int j = base + lane, count = j < b ? prefix[j] : 0;
                           int used = sycl::inclusive_scan_over_group(it.get_group(), count,
                                                                      sycl::plus<int>());
                           if (j < b)
                               prefix[j] = carry + used - count;
                           carry += sycl::group_broadcast(it.get_group(), used, size_t(group - 1));
                       }
                       if (lane == 0)
                           prefix[b] = carry;
                   });
    q.memcpy(host, prefix + b, sizeof(int)).wait_and_throw();
}
static void gather(sycl::queue &q, int n, int m, int *lookup, const int *prefix, const double *rho,
                   const double *xyz, const double *weight, int rs, int ps, int xs, int ax, int ws,
                   double pref, double cf, double *out)
{
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> item) {
        int i = item[0], pos = lookup[i];
        if (pos < 0)
            return;
        int j = prefix[i / group] + pos;
        if (j < 0 || j >= m)
            return;
        lookup[i] = j;
        auto p = rho + size_t(i) * ps;
        double r = p[0], sigma = 0.;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            double v = p[size_t(k + 1) * rs];
            sigma += v * v;
            out[3 * j + k] = xyz[size_t(i) * xs + size_t(k) * ax];
        }
        const double inverse = 1. / r;
        const double r2 = inverse * inverse, r4 = r2 * r2, r5 = inverse * r4;
        const double gamma2 = sigma * sigma;
        constexpr double a = 4.0 / 3.0 * 3.141592653589793238462643383279502884;
        double omega = sycl::sqrt(cf * gamma2 * r4 + a * r);
        double inv = 1. / omega;
        out[3 * m + j] = r * weight[i * ws];
        out[4 * m + j] = omega;
        out[5 * m + j] = pref * sycl::pow(r, 1. / 6.);
        out[6 * m + j] = r;
        out[7 * m + j] = pref * (1. / 6.) * sycl::pow(r, -5. / 6.);
        out[8 * m + j] = .5 * (a - 4. * cf * gamma2 * r5) * inv;
        out[9 * m + j] = cf * sigma * r4 * inv;
    });
}
template <bool scalar = false>
static void scatter(sycl::queue &q, int n, int m, const int *lookup, const double *packed,
                    const double *u, const double *w, const double *e, double beta, double *out)
{
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> item) {
        int i = item[0], j = lookup[i];
        double x = 0., y = 0., z = 0.;
        if (j >= 0 && j < m) {
            double r = packed[6 * m + j], dk = packed[7 * m + j];
            double dn = packed[8 * m + j], dg = packed[9 * m + j];
            if constexpr (scalar) {
                double omega = packed[4 * m + j];
                x = beta + (2. / 3.) * sycl::fma(omega * (1. / 6.), w[j], u[j]);
                y = beta + u[j] + r * (dn * w[j]);
            } else {
                x = beta + .5 * e[j];
                y = beta + e[j] + r * (dk * u[j] + dn * w[j]);
            }
            z = r * dg * w[j];
        }
        out[i] = x;
        out[n + i] = y;
        out[2 * n + i] = z;
    });
}
// These internal calls run on one in-order queue. Index and fields are
// private scratch. Decline unsupported layouts before submitting any work.
template <class A, class B> static bool overlap(const A *a, size_t n, const B *b, size_t m)
{
    uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x <= y ? y - x < n * sizeof(A) : x - y < m * sizeof(B);
}
static bool contiguous(const void *p, size_t width) { return p && uintptr_t(p) % width == 0; }
} // namespace vv10_grid

extern "C" int VXC_vv10_index(int n, const double *rho, int ps, const double *weights, int ws,
                              double cutoff, int *index, size_t size, int *host, cudaStream_t q)
{
    using namespace vv10_grid;
    if (!q.is_in_order() || !valid(n, ps) || !valid(n, ws) || !host || !contiguous(rho, 8) ||
        !contiguous(weights, 8) || !contiguous(index, 4) || size < size_t(n) + blocks(n) + 1 ||
        !std::isfinite(cutoff) || cutoff <= 0.)
        return 1;
    if (overlap(index, size, rho, size_t(n - 1) * ps + 1) ||
        overlap(index, size, weights, size_t(n - 1) * ws + 1))
        return 1;
    try {
        classify(q, n, rho, ps, weights, ws, cutoff, index, index + n, host);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "SYCL VV10 index failed: %s\n", e.what());
        return 2;
    }
}

// Ten compact double fields. Coordinates are packed as consecutive triples,
// then signed source, omega, kappa, density, and the three derivatives.
extern "C" int VXC_vv10_gather(int n, int m, int *index, size_t size, const double *rho,
                               const double *xyz, const double *weight, int rs, int ps, int xs,
                               int ax, int ws, double pref, double cf, double *packed, size_t words,
                               cudaStream_t q)
{
    using namespace vv10_grid;
    if (!q.is_in_order() || !valid(n, ps) || !valid(n, xs) || !valid(n, ws) || m < 1 || m > n ||
        rs <= 0 || ax <= 0 || !contiguous(index, 4) || !contiguous(rho, 8) || !contiguous(xyz, 8) ||
        !contiguous(weight, 8) || !contiguous(packed, 8) || size < size_t(n) + blocks(n) + 1 ||
        words < size_t(10) * m || !std::isfinite(pref) || !std::isfinite(cf) || pref <= 0. ||
        cf <= 0.)
        return 1;
    const size_t nr = size_t(n - 1) * ps + size_t(3) * rs + 1;
    const size_t nx = size_t(n - 1) * xs + size_t(2) * ax + 1;
    const size_t nw = size_t(n - 1) * ws + 1;
    if (nr > INT32_MAX || nx > INT32_MAX || overlap(index, size, packed, words) ||
        overlap(index, size, rho, nr) || overlap(index, size, xyz, nx) ||
        overlap(index, size, weight, nw) || overlap(packed, words, rho, nr) ||
        overlap(packed, words, xyz, nx) || overlap(packed, words, weight, nw))
        return 1;
    try {
        gather(q, n, m, index, index + n, rho, xyz, weight, rs, ps, xs, ax, ws, pref, cf, packed);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "SYCL VV10 gather failed: %s\n", e.what());
        return 2;
    }
}

extern "C" int VXC_vv10_scatter(int n, int m, const int *index, size_t size, const double *packed,
                                size_t words, double beta, double *out, size_t extent,
                                cudaStream_t q)
{
    using namespace vv10_grid;
    if (!q.is_in_order() || m < 1 || m > n || n > max_rows || !contiguous(index, 4) ||
        !contiguous(packed, 8) || !contiguous(out, 8) || !std::isfinite(beta) ||
        size < size_t(n) + blocks(n) + 1 || words < size_t(13) * m || extent < size_t(3) * n ||
        overlap(out, extent, index, size) || overlap(out, extent, packed, words))
        return 1;
    try {
        scatter(q, n, m, index, packed, packed + 10 * m, packed + 11 * m, packed + 12 * m, beta,
                out);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "SYCL VV10 scatter failed: %s\n", e.what());
        return 2;
    }
}

// Work fits inside the existing three-field budget, including the final
// response. The scan must succeed before any pair or output writes.
extern "C" int VXC_vv10_scalar(int n, int m, const int *index, size_t slots, double *packed,
                               size_t words, double beta, void *work, size_t bytes, int stripe,
                               double *out, size_t extent, cudaStream_t q)
{
    using namespace vv10_pairs;
    using namespace vv10_grid;
    if (!q.is_in_order() || m < 1 || m > n || n > max_rows || stripe < 16 || stripe > 128 ||
        !contiguous(index, 4) || !contiguous(packed, 8) || !contiguous(out, 8) ||
        !contiguous(work, 8) || !std::isfinite(beta) || slots < size_t(n) + blocks(n) + 1 ||
        words < size_t(12) * m || extent < size_t(3) * n)
        return 1;
    const size_t capacity = size_t(stripe) * (m + size_t(rows) * ((m + columns - 1) / columns));
    auto *pairs = static_cast<FixedSum *>(work);
    if (bytes < sizeof(FixedSum) * capacity || overlap(packed, words, index, slots) ||
        overlap(packed, words, out, extent) || overlap(packed, words, pairs, capacity) ||
        overlap(index, slots, out, extent) || overlap(index, slots, pairs, capacity) ||
        overlap(out, extent, pairs, capacity))
        return 1;
    try {
        Grid grid{packed, packed + 3 * m, packed + 4 * m, packed + 5 * m, m};
        check_bounds(q, grid, work);
        auto *status = static_cast<unsigned *>(work);
        q.parallel_for(sycl::range<1>(m), [=](sycl::id<1> id) {
            int i = id[0];
            double r = packed[6 * m + i], dk = packed[7 * m + i], k = packed[5 * m + i];
            if (!(r > 0. && r <= 0x1p60 &&
                  sycl::fabs(sycl::fma(r, dk, -k * (1. / 6.))) <= k * 0x1p-46 &&
                  sycl::fabs(packed[8 * m + i]) <= 0x1p100 &&
                  sycl::fabs(packed[9 * m + i]) <= 0x1p100))
                sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*status)
                    .fetch_max(1u);
        });
        unsigned bad = 0;
        q.memcpy(&bad, status, sizeof(unsigned)).wait_and_throw();
        if (bad)
            return 1;
        double *d = packed + 10 * m, *w = packed + 11 * m;
        evaluate(q, d, w, nullptr, grid, pairs, stripe);
        scatter<true>(q, n, m, index, packed, d, w, nullptr, beta, out);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "SYCL VV10 fixed-grid response failed: %s\n", e.what());
        return 2;
    }
}
