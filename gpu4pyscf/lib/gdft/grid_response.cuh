// Licensed under the Apache License, Version 2.0.
#pragma once

// Reduce over orbitals as well as over grid points for moving-grid response.
// Each subgroup follows contiguous grid points on 32 consecutive AO rows.
namespace grid_motion {
template <bool mgga>
static void partials(sycl::queue &q, const double *ao, const double *projected, const double *wv,
                     double *row_sums, double *grid_sums, int nao, int ng) {
    constexpr int rows = 32;
    int nj = (ng + 15) / 16;
    int ni = (nao + rows - 1) / rows;
    size_t stride = size_t(nao) * ng;
    size_t nt = size_t(ni) * nj * 16;
    q.parallel_for(sycl::nd_range<1>(((nt + 127) / 128) * 128, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       auto sg = it.get_sub_group();
                       size_t id = it.get_global_linear_id();
                       int i = id / (16 * nj), j = (id / 16) % nj;
                       int g = j * 16 + int(id % 16);
                       if (i >= ni)
                           return;
                       double sx = 0., sy = 0., sz = 0.;
#pragma unroll 2
                       for (int row = i * rows; row < sycl::min(nao, (i + 1) * rows); ++row) {
                           double x = 0., y = 0., z = 0.;
                           if (g < ng) {
                               size_t p = size_t(row) * ng + g;
                               const double *a = ao + p, *w = projected + p;
                               double b = w[0], bx, by, bz;
                               if constexpr (mgga) {
                                   bx = w[stride];
                                   by = w[2 * stride];
                                   bz = w[3 * stride];
                               } else {
                                   double v = w[stride];
                                   b += v * wv[g];
                                   bx = v * wv[g + ng];
                                   by = v * wv[g + 2 * ng];
                                   bz = v * wv[g + 3 * ng];
                               }
                               const double xy = a[5 * stride], xz = a[6 * stride],
                                            yz = a[8 * stride];
                               x = a[stride] * b + a[4 * stride] * bx + xy * by + xz * bz;
                               y = a[2 * stride] * b + xy * bx + a[7 * stride] * by + yz * bz;
                               z = a[3 * stride] * b + xz * bx + yz * by + a[9 * stride] * bz;
                           }
                           sx += x;
                           sy += y;
                           sz += z;
                           x = sycl::reduce_over_group(sg, x, sycl::plus<double>());
                           y = sycl::reduce_over_group(sg, y, sycl::plus<double>());
                           z = sycl::reduce_over_group(sg, z, sycl::plus<double>());
                           if (sg.leader()) {
                               size_t o = size_t(row) * 3 * nj + j;
                               row_sums[o] = x;
                               row_sums[o + nj] = y;
                               row_sums[o + 2 * nj] = z;
                           }
                       }
                       if (g < ng) {
                           size_t o = size_t(i) * 3 * ng + g;
                           grid_sums[o] = sx;
                           grid_sums[o + ng] = sy;
                           grid_sums[o + 2 * ng] = sz;
                       }
                   });
}
static void reduce(sycl::queue &q, const double *row_sums, const double *grid_sums, double *out,
                   double *grid, int nao, int ng) {
    int nj = (ng + 15) / 16, ni = (nao + 31) / 32;
    q.parallel_for(sycl::nd_range<1>(size_t(nao) * 3 * 128, 128), [=](sycl::nd_item<1> it) {
        int row = it.get_group_linear_id(), k = it.get_local_linear_id();
        double sum = 0.;
        for (int j = k; j < nj; j += 128)
            sum += row_sums[size_t(row) * nj + j];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<double>());
        if (k == 0)
            out[row] = sum;
    });
    q.parallel_for(sycl::range<1>(3 * ng), [=](sycl::id<1> it) {
        int id = it[0];
        double sum = 0.;
        for (int i = 0; i < ni; ++i)
            sum += grid_sums[size_t(i) * 3 * ng + id];
        grid[3 * (id % ng) + id / ng] += 2. * sum;
    });
}
} // namespace grid_motion

extern "C" int GDFT_xc_grid_response(const double *ao, const double *projected, const double *wv,
                                     double *out, double *grid, double *work, int nao, int ng,
                                     cudaStream_t stream) {
    if (nao <= 0 || ng <= 0)
        return 1;
    try {
        double *gs = work + size_t(nao) * 3 * ((ng + 15) / 16);
        if (wv == nullptr)
            grid_motion::partials<true>(stream, ao, projected, wv, work, gs, nao, ng);
        else
            grid_motion::partials<false>(stream, ao, projected, wv, work, gs, nao, ng);
        grid_motion::reduce(stream, work, gs, out, grid, nao, ng);
    } catch (const sycl::exception &err) {
        fprintf(stderr, "XC motion kernel: %s\n", err.what());
        return 2;
    }
    return 0;
}

// Contract the moving Becke partition in one work group per set of points.
namespace moving_weights {
struct Pair {
    double t, a;
    // t = inverse center distance, a = radius adjustment
    double switch_ij(double rdiff) const {
        double m = rdiff * t;
        double y = m + a * (1. - m * m);
        double u = .5 * (3. - y * y) * y;
        double v = .5 * (3. - u * u) * u;
        return .5 - .25 * (3. - v * v) * v;
    }
    // dlog(s_ij) and dlog(s_ji) have opposite signs.
    // wi,wj include the derivative of the normalized atomic product.
    double response(double m, double wi, double wj) const {
        double y = m + a * (1. - m * m);
        double u = .5 * (3. - y * y) * y;
        double v = .5 * (3. - u * u) * u;
        double s = .5 - .25 * (3. - v * v) * v;
        double ds = -1.6875 * (1. - 2. * a * m) * (1. - y * y) * (1. - u * u) * (1. - v * v);
        if (s < 1.e-14)
            return -ds * wj * t / (1. - s);
        if (s > 1. - 1.e-14)
            return ds * wi * t / s;
        return ds * t * (wi - s * (wi + wj)) / (s * (1. - s));
    }
};
struct Vec {
    double x, y, z;
};
inline Vec sub(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline double n2(Vec a) { return a.x * a.x + a.y * a.y + a.z * a.z; }
inline Vec mul(double f, Vec a) { return {f * a.x, f * a.y, f * a.z}; }
inline Vec add(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec dw(int i, double ri, double wi, const double *r, const double *w, const Pair *p,
              const Vec *a, Vec x, int n) {
    Vec g = {};
    double c = 0.;
    for (int j = 0; j < n; ++j) {
        const Pair f = p[j * n + i];
        double m = f.t * (ri - r[j]);
        double b = f.response(m, wi, w[j]);
        c += b;
        g = add(g, mul(b * m * f.t, sub(a[j], a[i])));
    }
    return add(g, mul(ri > 1.e-14 ? c / ri : 0., sub(a[i], x)));
}
} // namespace moving_weights
extern "C" int GDFT_becke_response(double *out, const double *q_xyz, const double *rhs,
                                   const double *weights, const int *owner, const double *atom,
                                   const double *parameters, int ng, int n, cudaStream_t stream) {
    using namespace moving_weights;
    if (n < 1 || n > 512 || ng < 1)
        return 1;
    int pitch = (n + 15) / 16 * 16;
    int count = sycl::max(1, 128 / pitch);
    int block = pitch * count;
    int ngroup = (ng + count - 1) / count;
    const Vec *a = reinterpret_cast<const Vec *>(atom);
    const Vec *coords = reinterpret_cast<const Vec *>(q_xyz);
    const Pair *p = reinterpret_cast<const Pair *>(parameters);
    Vec *force = reinterpret_cast<Vec *>(out);
    try {
        stream.submit([&](sycl::handler &h) {
            sycl::local_accessor<double, 1> numbers(2 * block + (block / 16) * 3, h);
            h.parallel_for(
                sycl::nd_range<1>(size_t(ngroup) * size_t(block), size_t(block)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    int local = it.get_local_linear_id();
                    int k = local / pitch;
                    int i = local - k * pitch;
                    int g = it.get_group_linear_id() * count + k;
                    int own = g < ng ? owner[g] : -1;
                    bool active = own >= 0 && own < n && weights[g] != 0. && rhs[g] != 0.;
                    auto buf = numbers.template get_multi_ptr<sycl::access::decorated::no>().get();
                    double *r = buf + k * pitch;
                    double *w = r + block;
                    double *t = buf + 2 * block + 3 * k * (pitch / 16);
                    Vec x = active ? coords[g] : Vec{};
                    double ri = (active && i < n) ? sycl::sqrt(n2(sub(x, a[i]))) : 0.;
                    r[i] = ri;
                    it.barrier(sycl::access::fence_space::local_space);
                    double prod = 0.;
                    if (i < n && active) {
                        prod = 2.;
                        for (int j = 0; j < n; ++j)
                            prod *= p[j * n + i].switch_ij(ri - r[j]);
                    }
                    double slice = sycl::reduce_over_group(sg, prod, sycl::plus<double>());
                    if (i % 16 == 0)
                        t[i / 16] = slice;
                    it.barrier(sycl::access::fence_space::local_space);
                    double total = 0.;
                    for (int j = 0; j < pitch / 16; ++j)
                        total += t[j];
                    double wi = (active && total > 1.e-14)
                                    ? weights[g] * rhs[g] * ((own == i) - prod / total)
                                    : 0.;
                    w[i] = wi;
                    it.barrier(sycl::access::fence_space::local_space);
                    Vec v = {};
                    if (i != own && i < n && active)
                        v = dw(i, ri, wi, r, w, p, a, x, n);
                    Vec sum = {sycl::reduce_over_group(sg, v.x, sycl::plus<double>()),
                               sycl::reduce_over_group(sg, v.y, sycl::plus<double>()),
                               sycl::reduce_over_group(sg, v.z, sycl::plus<double>())};
                    if (i % 16 == 0) {
                        t[3 * (i / 16)] = sum.x;
                        t[3 * (i / 16) + 1] = sum.y;
                        t[3 * (i / 16) + 2] = sum.z;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (i == own) {
                        for (int j = 0; j < pitch / 16; ++j) {
                            v.x -= t[3 * j];
                            v.y -= t[3 * j + 1];
                            v.z -= t[3 * j + 2];
                        }
                    }
                    if (i < n && g < ng)
                        force[size_t(g) * size_t(n) + size_t(i)] = v;
                });
        });
        return 0;
    } catch (const sycl::exception &err) {
        fprintf(stderr, "SYCL Becke response failed: %s\n", err.what());
        return 2;
    }
}
