// Licensed under the Apache License, Version 2.0.
#pragma once
#include <cstdint>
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
    // PVC puts the high word of a double in element 1. The native
    // reciprocal of a normalized input is a positive normal float.
    // Combine the two exponents and retain its high 20 fraction bits.
    // 2 * binary64_bias - binary32_bias = 1919.
    auto hi = sycl::bit_cast<sycl::uint2>(d)[1];
    float m = sycl::bit_cast<float>(((hi & 0xfffffu) << 3) | 0x3f800000u);
    auto bits = sycl::bit_cast<std::uint32_t>(sycl::native::recip(m));
    auto top = 0x77f00000u - (hi & 0x7ff00000u) + (bits >> 3);
    return sycl::bit_cast<double>(sycl::uint2(0u, top));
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

template <typename SumType>
static void evaluate(sycl::queue &q, double *u, double *w, double *e, Grid grid, SumType *work,
                     int stripe, double *shift = nullptr) {
    int n = grid.n;
    int nr = (n + rows - 1) / rows, nc = (n + columns - 1) / columns;
    const size_t capacity = size_t(stripe) * (size_t(n) + size_t(rows) * nc);
    const bool adaptive = std::is_same_v<SumType, Sum> && n >= 8192 && n <= 2000000 &&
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
                SumType left[4] = {};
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
                        SumType x = interact<bounded, weighted>(a, other, left).reduce(sg);
                        if (lane == l)
                            right = x;
                    }
                    if (j >= i0 + rows && j < n) {
                        if constexpr (std::is_same_v<SumType, Sum>) {
                            // Keep all three columns contiguous. Entry zero
                            // of the first column is still the scan flag.
                            size_t offset = size_t(3 * row) * pitch + (j - begin);
                            planes[offset] = right.u;
                            planes[offset + pitch] = right.w;
                            planes[offset + 2 * pitch] = right.e;
                        } else {
                            work[size_t(row) * n + j] = right;
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    by_row[(size_t(col - c0) * height + row) * rows + lane + k * lanes] = left[k];
            });
        };
        if constexpr (std::is_same_v<SumType, Sum>) {
            if (bad) {
                launch(std::integral_constant<unsigned, 0>{});
                launch(std::integral_constant<unsigned, 1>{});
            }
        }
        launch(std::integral_constant<unsigned, 2>{});
        // Earlier rows contribute to a column. The row owning i and
        // all later columns contribute to i in the second reduction.
        q.parallel_for(sycl::range<1>(n - first * rows), [=](sycl::id<1> id) {
            int i = first * rows + int(id[0]);
            SumType sum = {};
            int end = sycl::min(i / rows - first, height);
            for (int row = 0; row < end; ++row) {
                if constexpr (std::is_same_v<SumType, Sum>) {
                    size_t offset = size_t(3 * row) * pitch + (i - begin);
                    sum.add({planes[offset], planes[offset + pitch], planes[offset + 2 * pitch]});
                } else {
                    sum.add(work[size_t(row) * n + i]);
                }
            }
            u[i] = (first ? u[i] : 0.) + 1.5 * sum.u;
            w[i] = (first ? w[i] : 0.) + 1.5 * sum.w;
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
                e[i] -= 1.5 * sum.e;
                // This row is complete. Later stripes only update higher rows.
                if constexpr (std::is_same_v<SumType, Sum>) {
                    if (bad && *bad == 0) {
                        double inv = 1. / grid.weight[i];
                        u[i] *= inv;
                        w[i] *= inv;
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
