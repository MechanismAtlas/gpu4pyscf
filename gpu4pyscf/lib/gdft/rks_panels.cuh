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

#ifdef GPU4PYSCF_PVC_RKS
// The leaves are the same 16 strided FP64 sums as GDFTcontract_rho_mgga.
// Each lane computes one subtree in registers in the original pair order.
// Only the top levels need local memory. Evaluate XC in the final lane for
// both dense and occupied products, avoiding the intermediate rho array.
namespace orbital_tree {
struct Node {
    double v[5];
};

template<int stride>
static inline Node sum(const double *base, int occ, int first, size_t row, size_t step)
{
    if constexpr (stride == 16) {
        Node x{};
        for (int i = first; i < occ; i += stride) {
            const double *p = base + i * row;
            double a = p[0];
            x.v[0] += a * a;
#pragma unroll
            for (int k = 1; k <= 3; ++k) {
                double d = p[k * step];
                x.v[k] += a * d;
                x.v[k] += a * d;
                x.v[4] += d * d;
            }
        }
        x.v[4] *= .5;
        return x;
    } else {
        Node x = sum<2 * stride>(base, occ, first, row, step);
        Node y = sum<2 * stride>(base, occ, first + stride, row, step);
#pragma unroll
        for (int k = 0; k < 5; ++k)
            x.v[k] += y.v[k];
        return x;
    }
}

template<int lanes>
static void submit(sycl::queue &q, const Work &w, int ng, int occ, int offset, bool packed)
{
    constexpr int width = 32;
    static_assert(lanes == 2 || lanes == 4 || lanes == 8);
    constexpr int block = width * lanes;
    sycl::nd_range<1> range{sycl::range<1>((ng + width - 1) / width * block),
                            sycl::range<1>(block)};
    const size_t row = packed ? size_t(4) * ng : ng;
    const size_t step = packed ? ng : size_t(occ) * ng;
    q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<double, 1> buf(sycl::range<1>(5 * block), cgh);
        cgh.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = item.get_local_linear_id();
            const int g = int(item.get_group_linear_id()) * width + tid % width;
            const int lane = tid / width;
            Node x{};
            if (g < ng)
                x = sum<lanes>(w.orbitals + g, occ, lane, row, step);
            // Each lane deposits at most once in a private, disjoint slot.
            // All lanes reach each barrier, including those outside the grid.
#pragma unroll
            for (int j = lanes / 2; j > 0; j >>= 1) {
                if (lane >= j && lane < 2 * j) {
#pragma unroll
                    for (int k = 0; k < 5; ++k)
                        buf[tid + k * block] = x.v[k];
                }
                item.barrier(sycl::access::fence_space::local_space);
                if (lane < j) {
#pragma unroll
                    for (int k = 0; k < 5; ++k)
                        x.v[k] += buf[tid + j * width + k * block];
                }
            }
            if (lane || g >= ng) return;
            auto f = wb_rks::wb97mv(x.v[0], x.v[1], x.v[2], x.v[3], x.v[4]);
            const double wt = w.weights[offset + g];
            w.density[offset + g] = x.v[0] * wt;
            w.energy[offset + g] = x.v[0] * wt * f.e;
            w.wv[g] = (.5 * wt) * f.n;
#pragma unroll
            for (int k = 1; k <= 3; ++k)
                w.wv[k * ng + g] = wt * f.g * x.v[k];
            w.wv[4 * ng + g] = (.5 * wt) * f.t;
        });
    });
}
} // namespace orbital_tree

// One to three barriers. Use more lanes per grid point for large
// orbital spaces to shorten the serial sum in each leaf.
static void fused_density(sycl::queue &q, const Work &w, int ng, int occ, int offset, bool packed)
{
    if (occ <= 80)
        orbital_tree::submit<2>(q, w, ng, occ, offset, packed);
    else if (occ <= 160)
        orbital_tree::submit<4>(q, w, ng, occ, offset, packed);
    else
        orbital_tree::submit<8>(q, w, ng, occ, offset, packed);
}
#else
// Use the same FP64 reduction tree as GDFTcontract_rho_mgga. For the
// occupied action and wide full products the four derivative planes
// form a single large DGEMM. Both layouts use the same point order.
template<bool action>
static void density(sycl::queue &q, const Work &w, int ng, int nocc, int offset, bool packed)
{
    constexpr int width = 32, lanes = 16, block = width * lanes;
    sycl::nd_range<1> range{sycl::range<1>((ng + width - 1) / width * block),
                            sycl::range<1>(block)};
    const size_t row = packed ? size_t(4) * ng : ng;
    const size_t step = packed ? ng : size_t(nocc) * ng;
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
#endif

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

#ifdef GPU4PYSCF_PVC_RKS
// Combine nine split-BF16 products into four by stacking common operands.
// The signed kinetic weight belongs to BH only. The transpose sum recovers
// the second kinetic cross term. All panel buffers keep their original size.
namespace mgga_pack {
static bool aligned_panel(const Work &w, int nao, int n, int g)
{
    // All vector offsets must fit in signed 32-bit indices.
    return nao <= 4096 && n > 0 && n <= nao &&
           g > 0 && g <= 65536 && g % 16 == 0 &&
           !((uintptr_t(w.ao) | uintptr_t(w.wv)) % 16) &&
           !((uintptr_t(w.ah) | uintptr_t(w.al) | uintptr_t(w.bh) |
              uintptr_t(w.bl) | uintptr_t(w.matrix)) % 4);
}

inline uint16_t rounded(float x)
{
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline void split(double x, uint16_t &h, uint16_t &l)
{
    float a = static_cast<float>(x);
    h = rounded(a);
    l = rounded(a - sycl::bit_cast<float>(uint32_t(h) << 16));
}

// Packing changes only the reads of the AO array. The stacked and
// component products retain their own operand layouts and term order.
template<bool stacked>
static void pack(sycl::queue &q, const Work &w, int n, int g, bool packed)
{
    constexpr int group = stacked ? 64 : 128, height = 4;
    // Stacked AH has rows of 3g kinetic entries, then a separate n by g
    // value block. AL and BH have rows of 4g in (x,y,z,value) order.
    // BL contains only the n by g value residual.
    const size_t value = stacked ? size_t(n) * 3 * g : 0;
    using Pair = sycl::vec<double, 2>;
    using Bits = sycl::vec<uint16_t, 2>;
    int cols = g / 2;
    int tiles = (cols + group - 1) / group;
    size_t blocks = size_t(tiles) * ((n + height - 1) / height);
    q.parallel_for(sycl::nd_range<1>(blocks * group, group),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int b = it.get_group_linear_id(), j = (b % tiles) * group + it.get_local_linear_id();
            if (j >= cols) return;
            int first = b / tiles * height;
            auto read = [](const double *p, int k) {
                Pair a;
                a.load(k, p);
                return a;
            };
            Pair v[4], root = read(w.wv, 4 * cols + j);
            Bits sign;
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                sign[x] = root[x] < 0. ? 0x8000u : 0u;
                root[x] = sycl::sqrt(sycl::fabs(root[x]));
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = read(w.wv, k * cols + j);
#pragma unroll 1
            for (int row = first; row < n && row < first + height; ++row) {
                int slot = row * cols + j;
                int base = row * 4 * cols + j;
                int tau = row * 3 * cols + j;
                int origin = packed ? base : slot, step = packed ? cols : n * cols;
                int scalar = stacked ? base + 3 * cols : slot;
                Pair a = read(w.ao, origin), sum = a * v[0];
                Bits h, l;
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    uint16_t ah, al;
                    split(a[x], ah, al);
                    h[x] = ah;
                    l[x] = al;
                }
                h.store(slot, w.ah + value);
                l.store(scalar, w.al);
#pragma unroll
                for (int k = 1; k < 4; ++k) {
                    int pos = stacked ? base + (k - 1) * cols : slot + k * n * cols;
                    a = read(w.ao, origin + k * step);
                    sum += a * v[k];
                    Pair d = a * root;
#pragma unroll
                    for (int x = 0; x < 2; ++x) {
                        uint16_t ah, al;
                        split(d[x], ah, al);
                        h[x] = ah;
                        l[x] = al;
                    }
                    h.store(stacked ? tau + (k - 1) * cols : pos, w.ah);
                    l.store(pos, w.al);
                    Bits signed_high = h ^ sign;
                    signed_high.store(pos, w.bh);
                }
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    uint16_t bh, bl;
                    split(sum[x], bh, bl);
                    h[x] = bh;
                    l[x] = bl;
                }
                h.store(scalar, w.bh);
                l.store(slot, w.bl);
            }
        });
}

static void stacked_products(const Work &w, int n, int g)
{
    // First reduce the three high kinetic planes with their half factor.
    // Leave the leading value and its right residual at the original g.
    // The four left residuals share the last product with unit factor.
    const int ld = 4 * g;
    const int tk = 3 * g;
    auto high = w.ah + size_t(n) * tk;
    auto result = w.matrix;
    onemkl_bfgemm_f32(1, 0, n, n, tk, .5f, w.bh, ld, w.ah, tk, 0.f, result, n);
    onemkl_bfgemm_f32(1, 0, n, n, g, 1.f, w.bh + tk, ld, high, g, 1.f, result, n);
    onemkl_bfgemm_f32(1, 0, n, n, g, 1.f, w.bl, g, high, g, 1.f, result, n);
    onemkl_bfgemm_f32(1, 0, n, n, ld, 1.f, w.bh, ld, w.al, ld, 1.f, result, n);
}
} // namespace mgga_pack
#endif

static void component_products(const Work &w, int n, int g)
{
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
}

static int potential(sycl::queue &queue, const Work &w, const Panel &panel, int nao, bool packed)
{
    const int g = panel.points, n = panel.rows;
    bool stacked = false;
#ifdef GPU4PYSCF_PVC_RKS
    stacked = nao > 1600 && g <= 4096 && mgga_pack::aligned_panel(w, nao, n, g);
    if (stacked) {
        mgga_pack::pack<true>(queue, w, n, g, packed);
        mgga_pack::stacked_products(w, n, g);
    } else if (packed) {
        mgga_pack::pack<false>(queue, w, n, g, true);
    }
#endif
    if (!stacked) {
        if (!packed && mgga_bf16_pair(w.bh, w.bl, w.ah, w.al, w.ao, w.wv, n, g, queue))
            return 1;
        component_products(w, n, g);
    }
    const int *idx = panel.idx;
    queue.parallel_for(sycl::range<1>(size_t(n) * n), [=](sycl::id<1> id) {
        int i = id[0];
        w.potential[size_t(idx[i / n]) * nao + idx[i % n]] += double(w.matrix[i]);
    });
    return 0;
}

#ifdef GPU4PYSCF_PVC_RKS
namespace pvc {
// Form C^T AO directly for short occupied spaces. The gather and all four
// derivative planes cost two launches. Each work item handles 16 grid
// points and 36 orbitals. Keep more than 8/9 of one or two tiles busy.
static bool try_forward(sycl::queue &q, const Work &w, const Projection &f, const int *idx,
                        int n, int occ, int g, int nao)
{
    using namespace sycl::ext::intel::esimd;
    constexpr int width = 36, group = 8;
    if (nao > 1600 || n < 1 || n > nao || occ < 1 || occ > 2 * width ||
        g < 256 || g > 65536 || g % 16 || size_t(4) * occ * g > f.orbital_size)
        return false;
    const int tiles = (occ + width - 1) / width;
    if (9 * occ <= 8 * width * tiles) return false;
    // A single orbital tile has little parallel work across columns.
    // On short grid panels oneMKL is competitive, especially when the
    // four derivative planes already share a single action product.
    if (tiles == 1 && g < (w.action ? 20480 : 8192)) return false;

    // The action weights or the four uint16 AO planes are unused until
    // after density reduction. Reuse them on this in-order queue.
    const bool packed = w.action != nullptr;
    auto buf = packed ? w.action : reinterpret_cast<double *>(w.ah);
    const int padded = (n + 3) / 4 * 4, count = tiles * padded * width;
    const size_t available = packed ? f.weight_size : size_t(n) * g;
    if (!buf || !w.ao || !w.orbitals || !w.coeff || !w.coeff_block || !idx ||
        (uintptr_t(buf) | uintptr_t(w.ao) | uintptr_t(w.orbitals)) % 64 ||
        size_t(count) > available)
        return false;

    // The gradient needs a second, ordinary coefficient block for its
    // reverse projection. Each unpadded entry is written exactly once.
    auto coeff = w.coeff, plain = f.gradient ? w.coeff_block : nullptr;
    q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> it) {
        int i = it[0], k = i / width % padded, j = i / (width * padded) * width + i % width;
        bool valid = k < n && j < occ;
        double value = valid ? coeff[size_t(idx[k]) * occ + j] : 0.;
        buf[i] = value;
        if (plain && valid) plain[size_t(k) * occ + j] = value;
    });

    const int ld = packed ? 4 * g : g, columns = ld / 16;
    const int jobs = (packed ? 1 : 4) * columns * tiles;
    auto ao = w.ao, phi = w.orbitals;
    q.parallel_for(sycl::nd_range<1>((jobs + group - 1) / group * group, group),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            int id = item.get_global_linear_id();
            if (id >= jobs) return;
            int plane = id / (columns * tiles), x = (id / tiles) % columns * 16;
            int base = id % tiles * width;
            auto a = ao + size_t(plane) * n * ld;
            auto c = buf + base * padded;
            auto out = phi + size_t(plane) * occ * ld;
            unsigned pitch = unsigned(ld) * 8u - 1u;
            auto cache = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
            auto aligned = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                      cache_hint_L2<cache_hint::cached>};
            simd<double, 16> acc[width];
#pragma unroll
            for (int j = 0; j < width; ++j) acc[j] = 0.;
            for (int k = 0; k < padded; k += 4) {
                // Four 36-column rows span 144 doubles, aligned to 64 B.
                auto p = c + k * width;
                simd<double, 144> values;
                values.select<64, 1>(0) = block_load<double, 64>(p, aligned);
                values.select<64, 1>(64) = block_load<double, 64>(p + 64, aligned);
                values.select<16, 1>(128) = block_load<double, 16>(p + 128, aligned);
                simd<double, 16> v[4];
                if (k + 3 < n) {
                    auto left = load_2d<double, 8, 4>(a, pitch, n - 1, pitch, x, k, cache);
                    auto right = load_2d<double, 8, 4>(a, pitch, n - 1, pitch, x + 8, k, cache);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        v[r].select<8, 1>(0) = left.select<8, 1>(r * 8);
                        v[r].select<8, 1>(8) = right.select<8, 1>(r * 8);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (k + r < n)
                            v[r] = block_load<double, 16>(a + size_t(k + r) * ld + x, aligned);
                        else
                            v[r] = 0.;
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int j = 0; j < width; ++j) {
                        double b = values[r * width + j];
                        acc[j] += v[r] * b;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < width; ++j)
                if (base + j < occ)
                    block_store<double, 16>(out + size_t(base + j) * ld + x, acc[j]);
        });
    return true;
}
} // namespace pvc
#endif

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
        // Interleave value and first derivatives by AO for one projection
        // per direction. The Hessian keeps its six component planes.
        bool packed = action;
#ifdef GPU4PYSCF_PVC_RKS
        if constexpr (!action)
            packed = nao >= 1024 && occ >= 96 && g >= 256 &&
                     mgga_pack::aligned_panel(w, nao, n, g);
#endif
        auto eval = f.gradient ? (packed ? spherical_ao<true, true> : spherical_ao<true, false>)
                               : (packed ? spherical_ao<false, true> : spherical_ao<false, false>);
        if (!eval(queue, data, env, global, p.offsets, runs, bas, grid_step, axis_step))
            return 1;
        bool projected = false;
#ifdef GPU4PYSCF_PVC_RKS
        if (packed == action)
            projected = pvc::try_forward(queue, w, f, p.idx, n, occ, g, nao);
#endif
        const int ld = packed ? 4 * g : g;
        if (!projected) {
            if (sycl_occupied_rows(w.coeff_block, w.coeff, p.idx, n, occ, 0, queue))
                return 1;
            for (int k = 0; k < (packed ? 1 : 4); ++k) {
                onemkl_dgemm(0, 1, ld, occ, n, 1., w.ao + size_t(k) * g * n, ld, w.coeff_block,
                             occ, 0., w.orbitals + size_t(k) * g * occ, ld);
            }
        }
#ifdef GPU4PYSCF_PVC_RKS
        fused_density(queue, w, g, occ, pos, packed);
#else
        density<action>(queue, w, g, occ, pos, packed);
        if constexpr (!action) {
            if (sycl_wb97mv(w.wv, w.energy + pos, w.density + pos, w.rho, w.weights + pos,
                            g, queue))
                return 1;
        }
#endif
        if (f.gradient) {
            auto weight = packed ? occupied_weights<true> : occupied_weights<false>;
            weight(queue, w, g, occ, f.weighted);
            for (int k = 0; k < (packed ? 1 : 4); ++k) {
                onemkl_dgemm(0, 0, ld, n, occ, 1., f.weighted + size_t(k) * g * occ, ld,
                             w.coeff_block, occ, 0., f.projected + size_t(k) * g * n, ld);
            }
            auto add = packed ? add_gradient<true> : add_gradient<false>;
            add(queue, w, p, f);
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
        } else if (potential(queue, w, p, nao, packed)) {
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
