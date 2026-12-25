#pragma once

#include "wb97mv_rks.cuh"
#ifdef GPU4PYSCF_PVC_RKS
#include "rks_project.cuh"
#endif

// Restricted single-tile MGGA integration. All memory remains owned by the
// caller. Panel boundaries and the order of AO accumulation match block_loop.
namespace rks_grid {
struct Panel {
    int points, rows;
    const int *idx;
    int *shell, *ao_loc;
    const int *offsets;
};

struct Work {
    double *coords, *weights, *coeff, *potential, *density, *energy;
    double *ao, *coeff_block, *orbitals, *wv, *rho, *action;
    uint16_t *ah, *al, *bh, *bl;
    float *matrix;
};

static_assert(sizeof(Panel) == 8 + 4 * sizeof(void *));
static_assert(sizeof(Work) == 17 * sizeof(void *));

extern "C" void onemkl_dgemm(int, int, long, long, long, double, const double *, long,
                             const double *, long, double, double *, long);
extern "C" void onemkl_bfgemm_f32(int, int, long, long, long, float, const void *, long,
                                  const void *, long, float, float *, long);
extern "C" int sycl_occupied_rows(double *, const double *, const int *, int, int, int,
                                  cudaStream_t);
extern "C" int mgga_bf16_pair(uint16_t *, uint16_t *, uint16_t *, uint16_t *,
                               const double *, const double *, int, int, cudaStream_t);
extern "C" int sycl_wb97mv(double *, double *, double *, const double *, const double *, int,
                            cudaStream_t);

// The original interface supplies only the panel buffers. The extended
// interface also reports their capacities and optional force workspaces.
struct Projection {
    double *weighted, *projected, *gradient;
    size_t orbital_size, weight_size;
};

static_assert(sizeof(Projection) == 5 * sizeof(void *));

// Contract the projected weights with the first and second AO derivatives.
// Value and first derivatives can be interleaved by orbital. Hessians are
// always six contiguous planes (xx, xy, xz, yy, yz, zz). Only one work
// group writes each AO within a panel. Panels run on the in-order queue.
template<bool packed>
static void add_gradient(sycl::queue &q, const Work &w, const Panel &p, const Projection &f)
{
    constexpr int threads = 512;
    int n = p.rows, g = p.points;
    size_t plane = size_t(n) * g;
    size_t row = packed ? 4 * g : g;
    size_t step = packed ? g : plane;
    q.parallel_for(sycl::nd_range<1>(size_t(n) * threads, threads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int i = it.get_group_linear_id(), lane = it.get_local_linear_id();
            auto deriv = w.ao + i * row;
            auto hess = w.ao + 4 * plane + size_t(i) * g;
            auto weight = f.projected + i * row;
            double x = 0., y = 0., z = 0.;
            for (int t = lane; t < g; t += threads) {
                auto a = deriv + t, h = hess + t;
                double v = weight[t], vx = weight[t + step];
                double vy = weight[t + 2 * step], vz = weight[t + 3 * step];
                double xy = h[plane], xz = h[2 * plane], yz = h[4 * plane];
                x += a[step] * v + h[0] * vx + xy * vy + xz * vz;
                y += a[2 * step] * v + xy * vx + h[3 * plane] * vy + yz * vz;
                z += a[3 * step] * v + xz * vx + yz * vy + h[5 * plane] * vz;
            }
            x = sycl::reduce_over_group(it.get_group(), x, sycl::plus<double>());
            y = sycl::reduce_over_group(it.get_group(), y, sycl::plus<double>());
            z = sycl::reduce_over_group(it.get_group(), z, sycl::plus<double>());
            if (lane == 0) {
                auto dst = f.gradient + size_t(3) * p.idx[i];
                dst[0] += x;
                dst[1] += y;
                dst[2] += z;
            }
        });
}

// Use the same FP64 reduction tree as GDFTcontract_rho_mgga. For the
// occupied action the four derivative planes form a single large DGEMM.
// When building the full potential, preserve the usual component-major
// layout so the split-BF16 weight packer can consume it directly.
template<bool action>
static void density(sycl::queue &q, const Work &w, int ng, int nocc, int offset)
{
    constexpr int width = 32, lanes = 16, block = width * lanes;
    sycl::nd_range<1> range{sycl::range<1>((ng + width - 1) / width * block),
                            sycl::range<1>(block)};
    const size_t row = action ? size_t(4) * ng : ng;
    const size_t step = action ? ng : size_t(nocc) * ng;
    q.submit([&](sycl::handler &cgh) {
        constexpr int planes = action ? 1 : 5;
        sycl::local_accessor<double, 1> sums(sycl::range<1>(planes * block), cgh);
        cgh.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = item.get_local_linear_id();
            const int g = int(item.get_group_linear_id()) * width + tid % width;
            const int lane = tid / width;
            double v[5] = {};
            if (g < ng) {
                for (int i = lane; i < nocc; i += lanes) {
                    auto p = w.orbitals + i * row + g;
                    double a = p[0];
                    v[0] += a * a;
#pragma unroll
                    for (int k = 1; k <= 3; ++k) {
                        double d = p[k * step];
                        v[k] += a * d;
                        v[k] += a * d;
                        v[4] += d * d;
                    }
                }
                v[4] *= .5;
            }
            for (int first = 0; first < 5; first += planes) {
#pragma unroll
                for (int k = 0; k < planes; ++k)
                    sums[tid + k * block] = v[first + k];
                for (int j = lanes / 2; j > 0; j >>= 1) {
                    item.barrier(sycl::access::fence_space::local_space);
                    if (lane < j) {
#pragma unroll
                        for (int k = 0; k < planes; ++k)
                            sums[tid + k * block] += sums[tid + k * block + j * width];
                    }
                }
                if (lane == 0) {
#pragma unroll
                    for (int k = 0; k < planes; ++k)
                        v[first + k] = sums[tid + k * block];
                }
                if constexpr (planes == 1)
                    item.barrier(sycl::access::fence_space::local_space);
            }
            if (lane || g >= ng) return;
            if constexpr (action) {
                auto f = wb_rks::wb97mv(v[0], v[1], v[2], v[3], v[4]);
                const double wt = w.weights[offset + g];
                w.density[offset + g] = v[0] * wt;
                w.energy[offset + g] = v[0] * wt * f.e;
                w.wv[g] = (.5 * wt) * f.n;
#pragma unroll
                for (int k = 1; k <= 3; ++k)
                    w.wv[k * ng + g] = wt * f.g * v[k];
                w.wv[4 * ng + g] = (.5 * wt) * f.t;
            } else {
#pragma unroll
                for (int k = 0; k < 5; ++k)
                    w.rho[k * ng + g] = v[k];
            }
        });
    });
}

template<bool packed>
static void occupied_weights(sycl::queue &q, const Work &w, int ng, int nocc, double *out)
{
    q.parallel_for(sycl::range<1>(size_t(ng) * nocc), [=](sycl::id<1> id) {
        int i = id[0], g = i % ng;
        int base = packed ? (i / ng) * (4 * ng) + g : i;
        int step = packed ? ng : nocc * ng;
        double value = w.orbitals[base];
        double sum = 2. * value * w.wv[g];
#pragma unroll
        for (int k = 1; k < 4; ++k) {
            double v = w.wv[k * ng + g];
            double d = w.orbitals[base + k * step];
            sum += v * d;
            out[base + k * step] = value * v + d * w.wv[4 * ng + g];
        }
        out[base] = sum;
    });
}

static int potential(sycl::queue &queue, const Work &w, const Panel &panel, int nao)
{
    const int g = panel.points, n = panel.rows;
    if (mgga_bf16_pair(w.bh, w.bl, w.ah, w.al, w.ao, w.wv, n, g, queue))
        return 1;
    auto multiply = [&](float alpha, const uint16_t *b, const uint16_t *a, float beta) {
        onemkl_bfgemm_f32(1, 0, n, n, g, alpha, b, g, a, g, beta, w.matrix, n);
    };
    // For the three kinetic terms the other cross term is recovered by
    // the transpose sum, as in the Python driver.
    for (int k = 1; k < 4; ++k) {
        size_t start = size_t(k) * n * g;
        multiply(.5f, w.bh + start, w.ah + start, k == 1 ? 0.f : 1.f);
        multiply(1.f, w.bh + start, w.al + start, 1.f);
    }
    multiply(1.f, w.bh, w.ah, 1.f);
    multiply(1.f, w.bl, w.ah, 1.f);
    multiply(1.f, w.bh, w.al, 1.f);
    const int *idx = panel.idx;
    queue.parallel_for(sycl::range<1>(size_t(n) * n), [=](sycl::id<1> id) {
        int i = id[0];
        w.potential[size_t(idx[i / n]) * nao + idx[i % n]] += double(w.matrix[i]);
    });
    return 0;
}

template<bool action>
static int integrate(sycl::queue &queue, const GTOValEnvVars &env, const int *bas,
                     const int *global, int runs, int nao, int occ, int count,
                     const Panel *panels, const Work &w, int grid_step, int axis_step,
                     const Projection &f)
{
    int pos = 0;
    for (int i = 0; i < count; ++i) {
        const Panel &p = panels[i];
        const int n = p.rows, g = p.points;
        if (n <= 0 || n > nao || g <= 0) return 1;
        BasOffsets data{};
        data.gridx = w.coords + size_t(pos) * grid_step;
        data.ngrids = g;
        data.nbas = p.offsets[runs];
        data.ao_loc = p.ao_loc;
        data.bas_indices = p.shell;
        data.nao = n;
        data.data = w.ao;
        auto eval = f.gradient ? spherical_ao<true, action> : spherical_ao<false, action>;
        if (!eval(queue, data, env, global, p.offsets, runs, bas, grid_step, axis_step))
            return 1;
        if (sycl_occupied_rows(w.coeff_block, w.coeff, p.idx, n, occ, 0, queue))
            return 1;
        const int ld = action ? 4 * g : g;
        for (int k = 0; k < (action ? 1 : 4); ++k) {
            onemkl_dgemm(0, 1, ld, occ, n, 1., w.ao + size_t(k) * g * n, ld, w.coeff_block,
                         occ, 0., w.orbitals + size_t(k) * g * occ, ld);
        }
        density<action>(queue, w, g, occ, pos);
        if constexpr (!action) {
            if (sycl_wb97mv(w.wv, w.energy + pos, w.density + pos, w.rho, w.weights + pos,
                            g, queue))
                return 1;
        }
        if (f.gradient) {
            occupied_weights<action>(queue, w, g, occ, f.weighted);
            for (int k = 0; k < (action ? 1 : 4); ++k) {
                onemkl_dgemm(0, 0, ld, n, occ, 1., f.weighted + size_t(k) * g * occ, ld,
                             w.coeff_block, occ, 0., f.projected + size_t(k) * g * n, ld);
            }
            add_gradient<action>(queue, w, p, f);
        }
        if constexpr (action) {
            bool done = false;
#ifdef GPU4PYSCF_PVC_RKS
            done = pvc::try_project(queue, w.ao, w.orbitals, w.action, w.wv, w.potential,
                                    p.idx, n, occ, g, f.orbital_size, f.weight_size);
#endif
            if (!done) {
                if (!f.gradient)
                    occupied_weights<true>(queue, w, g, occ, w.action);
                auto weights = f.gradient ? f.weighted : w.action;
                onemkl_dgemm(1, 0, occ, n, ld, 1., weights, ld, w.ao, ld, 0., w.coeff_block, occ);
                if (sycl_occupied_rows(w.potential, w.coeff_block, p.idx, n, occ, 1, queue))
                    return 1;
            }
        } else if (potential(queue, w, p, nao)) {
            return 1;
        }
        pos += g;
    }
    return 0;
}
} // namespace rks_grid

extern "C" int GDFT_rks_integrate(cudaStream_t queue, const GTOValEnvVars *env, const int *bas,
                               const int *global, int runs, int nao, int occ, int count,
                               const rks_grid::Panel *panels, const rks_grid::Work *work,
                               int grid_step, int axis_step, const rks_grid::Projection *extra)
{
    if (!queue.is_in_order() || runs < 1 || runs > SphericalRuns::capacity ||
        occ < 1 || count < 1 || grid_step <= 0 || axis_step <= 0)
        return 1;
    try {
        if (!extra || (extra->gradient && (!extra->weighted || !extra->projected)))
            return 1;
        auto run = work->action ? rks_grid::integrate<true> : rks_grid::integrate<false>;
        return run(queue, *env, bas, global, runs, nao, occ, count, panels, *work,
                   grid_step, axis_step, *extra);
    } catch (const std::exception &e) {
        fprintf(stderr, "SYCL error in GDFT_rks_integrate: %s\n", e.what());
        return 1;
    }
}

extern "C" int GDFT_rks_panels(cudaStream_t queue, const GTOValEnvVars *env, const int *bas,
                               const int *global, int runs, int nao, int occ, int count,
                               const rks_grid::Panel *panels, const rks_grid::Work *work,
                               int grid_step, int axis_step)
{
    const rks_grid::Projection extra{};
    return GDFT_rks_integrate(queue, env, bas, global, runs, nao, occ, count, panels, work,
                              grid_step, axis_step, &extra);
}
