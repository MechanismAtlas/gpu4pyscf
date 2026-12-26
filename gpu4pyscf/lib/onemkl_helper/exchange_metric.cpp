// Licensed under the Apache License, Version 2.0.
// FP64 three-center exchange fit for Intel Data Center GPU Max.
// C is a sparse Cartesian -> local auxiliary basis transformation. U is
// upper triangular in that basis. Evaluate (J3c C) U in panels of AO pairs.
// Do not use this screened operation for J or general density fitting.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <limits>

extern "C" void *sycl_get_queue_ptr();

namespace {
using namespace sycl::ext::intel::esimd;

constexpr int block = 32;
constexpr int span_k = 8;
constexpr int parts = 32/span_k;
constexpr int max_rows = 16384;
constexpr int max_aux = 7168;
// Absolute allowance per eight-term inner product. The sum of omitted
// contributions is bounded by ceil(n/8) times this value per entry,
// before int16 packing. Only terms in the triangular prefix contribute.
constexpr double threshold = 5.e-9 / parts;

bool layout(int n, int pitch) {
    return n > 0 && n <= max_aux && pitch == (n+31)/32*32 + 64;
}

bool aligned(const void *p) {
    return reinterpret_cast<std::uintptr_t>(p) % 64 == 0;
}

// U is reused over all AO batches. Store groups of 16 adjacent columns
// together so a cache line never spans two loads of the ESIMD kernel.
void pack_inverse(sycl::queue &q, const double *u, double *packed, double *bound,
                  int n, int pitch) {
    q.parallel_for(sycl::range<1>(size_t(pitch)*pitch), [=](sycl::id<1> pos) {
        int i = pos[0] / pitch, j = pos[0] % pitch;
        double v = (j < n && i <= j) ? u[i*n+j] : 0.;
        packed[(j/16*pitch+i)*16+j%16] = v;
    });
    int nb = (n+31)/32, nk = nb*parts;
    q.parallel_for(sycl::nd_range<1>(size_t(nb)*nk*32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int id = it.get_group(0), j = id/nk, k = id%nk;
            int col = j*32 + it.get_local_id(0);
            double value = 0.;
            if (k/parts <= j && col < n) {
#pragma unroll 8
                for (int r = 0; r < span_k; ++r) {
                    int a = span_k*k + r;
                    if (a <= col) value += sycl::fabs(u[a*n+col]);
                }
            }
            if (!sycl::isfinite(value)) value = std::numeric_limits<double>::infinity();
            double largest = sycl::reduce_over_group(it.get_group(), value, sycl::maximum<double>());
            if (!it.get_local_id(0)) bound[id] = largest;
        });
}

// C is stored by column with a negative terminator. Lanes visit columns in
// increasing length and source address order, then scatter the 8-row results
// into the order used by the Cholesky decomposition. Zero-fill both edges.
template<bool full>
void gather(sycl::queue &q, const double *raw, const int *ix, const double *wt,
            const int *perm, int width, int cart, double *packed, double *peak,
            int rows, int n, int pitch) {
    constexpr int wg = 64;
    int nr = (rows+31)/32, outer = (pitch+wg-1)/wg;
    q.parallel_for(sycl::nd_range<1>(size_t(nr)*4*outer*wg, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int task = it.get_group(0), lane = it.get_local_linear_id();
            int c = task%outer*wg + lane, row = task/outer*8;
            if (c >= pitch) return;
            int col = c < n ? perm[c] : c;
            sycl::vec<double,8> u(0.);
            double hi = 0.;
            if (c < n && row < rows) {
                for (int b = 0; b < width; ++b) {
                    int a = ix[b*n+c];
                    if (a < 0) break;
                    double t = wt[b*n+c];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (full || row+j < rows) u[j] += t * raw[size_t(row+j)*cart+a];
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    double x = sycl::fabs(u[j]);
                    hi = sycl::isfinite(x) ? sycl::fmax(hi, x)
                                           : std::numeric_limits<double>::infinity();
                }
            }
            int dest = row/8*pitch + col;
            peak[dest] = hi;
            *reinterpret_cast<sycl::vec<double,8>*>(packed + dest*8) = u;
        });
}

// A block involves 32 AO pairs, 32 output auxiliaries and eight terms.
// For each term retain the maximum in each operand. The sum of their
// products bounds every dot product in the block, including ragged edges.
// The first plane is the original maximum column sum bound.
void term_bounds(sycl::queue &q, const double *packed, double *bound, int n, int pitch) {
    int nb = (n+31)/32, nk = nb*parts;
    q.parallel_for(sycl::nd_range<1>(size_t(nb)*nk*32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int id = it.get_group(0), j = id/nk, k = id%nk;
            int col = j*32+it.get_local_id(0);
#pragma unroll
            for (int p = 0; p < span_k; ++p) {
                int row = k*span_k+p;
                double a = sycl::fabs(packed[(col/16*pitch+row)*16+col%16]);
                if (!sycl::isfinite(a)) a = std::numeric_limits<double>::infinity();
                double mx = sycl::reduce_over_group(it.get_group(), a, sycl::maximum<double>());
                if (!it.get_local_id(0)) bound[(p+1)*nb*nk+id] = mx;
            }
        });
}


// Keep the four 8-row maxima separate for each inner coordinate until
// after merging the four row groups into the 32-row output block.
void term_peaks(sycl::queue &q, const double *peak, double *values, int rows, int pitch) {
    int nr = (rows+31)/32, stride = pitch/span_k;
    q.parallel_for(sycl::nd_range<1>(size_t(nr)*stride*16, 16),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int id = it.get_group_linear_id(), lane = it.get_local_linear_id();
            int r = id/stride, k = id%stride;
            int start = r*4*pitch + k*span_k + lane%8 + lane/8*pitch;
            double v = sycl::fmax(peak[start], peak[start+2*pitch]);
            v = sycl::fmax(v, sycl::permute_group_by_xor(it.get_sub_group(), v, 8));
            if (lane < span_k) values[lane*nr*stride+id] = v;
        });
}

// For all entries of output block (r,j), the omitted absolute sum for
// k is at most sum_p max_i|B[i,p]| max_l|U[p,l]|. Take the tighter of
// that bound and max|B| max_l sum_p|U[p,l]|. All sums are nonnegative.
// Search a common cutoff, always testing the total of *all* terms that
// would be discarded. This reallocates but never increases the original
// triangular allowance. Reserve more than the FP64 roundoff of all the
// products and reductions, including up to ceil(max_aux/8) inner blocks.
void select_terms(sycl::queue &q, const double *bound, const double *values, unsigned *masks,
                  int rows, int n, int pitch) {
    constexpr int wg = 64, groups = wg/16;
    constexpr int steps = (max_aux/span_k + 2*wg-1)/(2*wg);
    constexpr int count = 4;
    int nr = (rows+31)/32, nb = (n+31)/32, nk = nb*parts, stride = pitch/span_k;
    int words = (nk+31)/32;
    q.parallel_for(sycl::nd_range<1>(size_t(nr)*nb*wg, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int b = it.get_group_linear_id(), j = b%nb, r = b/nb;
            int id = it.get_local_linear_id(), lane = id%16;
            int used = sycl::min((n+span_k-1)/span_k, (j+1)*parts);
            double pairs[2*steps], acc[count] = {};
            constexpr double bins[count] = {6, 24, 96, 384};
            constexpr double base = threshold * (1.-1.e-10);
#pragma unroll
            for (int w = 0; w < steps; ++w) {
                int first = (w*groups+id/16)*32+lane;
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    int k = first+16*x;
                    double z = 0.;
                    if (k < used) {
                        double peak = 0.;
#pragma unroll
                        for (int i = 0; i < span_k; ++i) {
                            double v = values[i*nr*stride+r*stride+k];
                            double u = bound[(i+1)*nb*nk+j*nk+k];
                            peak = sycl::fmax(peak, v);
                            z = sycl::fma(v, u, z);
                        }
                        double col = bound[j*nk+k];
                        z = sycl::isfinite(peak) && sycl::isfinite(col)
                            ? sycl::fmin(z, peak*col) : std::numeric_limits<double>::infinity();
                    }
                    pairs[2*w+x] = z;
#pragma unroll
                    for (int l = 0; l < count; ++l)
                        if (z <= base*bins[l]) acc[l] += z;
                }
            }
            double budget = base*used, limit = base, hi = 1024*base;
#pragma unroll
            for (int l = 0; l < count; ++l) {
                double sum = sycl::reduce_over_group(it.get_group(), acc[l], sycl::plus<double>());
                if (sum <= budget) limit = base*bins[l];
                else hi = sycl::fmin(hi, base*bins[l]);
            }
#pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                double mid = (limit+hi)*.5, sum = 0.;
#pragma unroll
                for (int l = 0; l < 2*steps; ++l)
                    if (pairs[l] <= mid) sum += pairs[l];
                sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<double>());
                if (sum <= budget) limit = mid;
                else hi = mid;
            }
#pragma unroll
            for (int w = 0; w < steps; ++w) {
                int word = w*groups+id/16;
                unsigned bits = (pairs[2*w] <= limit ? 0 : 1u << lane)
                              | (pairs[2*w+1] <= limit ? 0 : 1u << (lane+16));
                unsigned mask = sycl::reduce_over_group(it.get_sub_group(), bits, sycl::bit_or<unsigned>());
                if (!lane && word < words) masks[b*words+word] = mask;
            }
        });
}

// For each output block (r,j), a set bit k selects all of B[r,k] U[k,j].
// max|B| times the maximum absolute column sum of U bounds each entry.
// All work-items of a subgroup consume the same output word.
void select_blocks(sycl::queue &q, const double *peak, double *magnitudes,
                   const double *bound, unsigned *masks, int rows, int n, int pitch, bool aggregate) {
    int nr = (rows+31)/32, nb = (n+31)/32, stride = pitch/span_k;
    int nk = nb*parts, words = (nk+31)/32;
    q.parallel_for(sycl::nd_range<1>(size_t(nr)*stride*16, 16),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int tile = it.get_group(0), lane = it.get_local_linear_id();
            // Sixteen lanes cover four rows of eight peaks in two reads.
            int start = tile/stride*4*pitch + tile%stride*span_k
                        + lane%span_k + (lane/span_k)*pitch;
            double z = 0.;
#pragma unroll
            for (int k = 0; k < 4; k += 2) z = sycl::fmax(z, peak[start+k*pitch]);
            double mx = sycl::reduce_over_group(it.get_group(), z, sycl::maximum<double>());
            if (!lane) magnitudes[tile] = mx;
        });

    if (!aggregate) {
        q.parallel_for(sycl::nd_range<1>(((size_t(nr)*nb*words+7)/8)*128, 128),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int id = it.get_global_linear_id()/16;
                if (id >= nr*nb*words) return;
                int b = id/words, j = b%nb, r = b/nb;
                int lane = it.get_local_linear_id()%16;
                unsigned flags = 0;
#pragma unroll
                for (int bit = lane; bit < 32; bit += 16) {
                    int k = (id%words)*32 + bit;
                    if (k/parts <= j && !(magnitudes[r*stride+k]*bound[j*nk+k] <= threshold))
                        flags |= 1u << bit;
                }
                auto active = sycl::reduce_over_group(it.get_sub_group(), flags, sycl::bit_or<unsigned>());
                if (!lane) masks[id] = active;
            });
        return;
    }

    // Reduce the bounds for one output tile over the triangular prefix.
    // Try three cutoffs, accepting only a set of omitted slices whose sum
    // fits the original allowance. Mask generation and multiplication
    // use the same FP64 operands as the individual test above.
    constexpr int threads = 64;
    constexpr int groups = threads/16;
    constexpr int steps = (max_aux/span_k + 2*threads - 1)/(2*threads);
    q.parallel_for(sycl::nd_range<1>(size_t(nr)*nb*threads, threads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int b = it.get_group_linear_id(), j = b % nb, r = b / nb;
            int id = it.get_local_linear_id(), lane = id % 16;
            int used = sycl::min((n+span_k-1)/span_k, (j+1)*parts);
            double pairs[2*steps], low = 0., mid = 0., high = 0.;
#pragma unroll
            for (int w = 0; w < steps; ++w) {
                int base = (w*groups+id/16)*32+lane;
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    int k = base+16*x;
                    double z = 0.;
                    if (k < used) z = magnitudes[r*stride+k] * bound[j*nk+k];
                    pairs[2*w+x] = z;
                    if (z <= threshold*8.) low += z;
                    if (z <= threshold*48.) mid += z;
                    if (z <= threshold*192.) high += z;
                }
            }
            // A column block can only receive inner products from its
            // triangular prefix. The new allowance never exceeds the sum
            // of the individual allowances in that prefix, including tails.
            double budget = (1.-1.e-10) * used * threshold;
            low = sycl::reduce_over_group(it.get_group(), low, sycl::plus<double>());
            mid = sycl::reduce_over_group(it.get_group(), mid, sycl::plus<double>());
            high = sycl::reduce_over_group(it.get_group(), high, sycl::plus<double>());
            double limit = threshold * (high <= budget ? 192. : mid <= budget ? 48. :
                                        low <= budget ? 8. : 1.);
#pragma unroll
            for (int w = 0; w < steps; ++w) {
                int word = w*groups+id/16;
                unsigned bits = (pairs[2*w] <= limit ? 0 : 1u << lane)
                              | (pairs[2*w+1] <= limit ? 0 : 1u << (lane+16));
                unsigned mask = sycl::reduce_over_group(it.get_sub_group(), bits,
                                                        sycl::bit_or<unsigned>());
                if (!lane && word < words) masks[b*words+word] = mask;
            }
        });
}

// One ESIMD work-item accumulates 32x32 outputs. The workgroup order
// sweeps four adjacent column groups in reverse triangular order for L2
// reuse. The inputs are padded, and the surface stores clip both tails.
void multiply(sycl::queue &q, const unsigned *masks, const double *a,
              const double *b, double *out, int rows, int n, int pitch) {
    constexpr int group = 4;
    constexpr int panel = group*block;
    int mb = (rows+panel-1)/panel;
    int nb = (n+panel-1)/panel;
    q.parallel_for(sycl::nd_range<2>({size_t(mb)*group, size_t(nb)*group}, {group, group}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            int task = it.get_group(0)*nb + it.get_group(1);
            int span = group*mb;
            int base = task/span*group;
            int width = nb-base < group ? nb-base : group;
            int v = base + (task%span)%width;
            int u = (task%span)/width;
            int m = (u*group + it.get_local_id(0))*block;
            int j = ((nb-1-v)*group + it.get_local_id(1))*block;
            if (m >= rows || j >= n) return;
            simd<double,128> sums[4][2];
#pragma unroll
            for (int x = 0; x < 4; ++x)
#pragma unroll
                for (int y = 0; y < 2; ++y) sums[x][y] = 0.;

            auto props = properties{alignment<64>, cache_hint_L1<cache_hint::cached>,
                                    cache_hint_L2<cache_hint::cached>};
            int blocks = (n+31)/32, words = (blocks*parts+31)/32;
            auto ptr = masks + ((m/32)*blocks + j/32)*words;
            for (int iw = 0; iw <= (j+31)/(32*span_k); ++iw) {
                unsigned enabled = ptr[iw];
                while (enabled) {
                    int bit = __builtin_ctz(enabled);
                    enabled &= enabled-1;
                    int k = (iw*32 + bit)*span_k;
                    simd<double,64> left[4];
                    simd<double,128> right[2];
#pragma unroll
                    for (int x = 0; x < 4; ++x)
                        left[x] = block_load<double,64>(b + (m+x*8)*pitch + k*8, props);
#pragma unroll
                    for (int y = 0; y < 2; ++y) {
                        auto src = a + (j+16*y)*pitch + k*16;
                        right[y].select<64,1>(0) = block_load<double,64>(src, props);
                        right[y].select<64,1>(64) = block_load<double,64>(src+64, props);
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p)
#pragma unroll
                        for (int x = 0; x < 4; ++x)
#pragma unroll
                            for (int y = 0; y < 2; ++y) {
                                simd<double,16> vec = right[y].select<16,1>(p*16);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    double s = left[x][p*8+r];
                                    sums[x][y].select<16,1>(r*16) += vec * s;
                                }
                            }
                }
            }

            unsigned bytes = n*8-1, last = rows-1;
#pragma unroll
            for (int x = 0; x < 4; ++x)
#pragma unroll
                for (int y = 0; y < 2; ++y) {
                    simd<double,64> lo, hi;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        lo.select<8,1>(8*r) = sums[x][y].select<8,1>(r*16);
                        hi.select<8,1>(8*r) = sums[x][y].select<8,1>(r*16+8);
                    }
                    store_2d<double,8,8>(out, bytes, last, bytes, j+16*y, m+8*x, lo);
                    store_2d<double,8,8>(out, bytes, last, bytes, j+16*y+8, m+8*x, hi);
                }
        });
}
}  // namespace

extern "C" int exchange_pack_inverse(const double *u, double *packed, double *bound,
                                     int n, int pitch) {
    if (!u || !packed || !bound || !aligned(packed) || !layout(n, pitch)) return 1;
    try {
        auto q = static_cast<sycl::queue*>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        pack_inverse(*q, u, packed, bound, n, pitch);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Packing exchange metric failed: %s\n", e.what());
        return 3;
    }
}

// Nine consecutive nb by nk planes, starting with maximum column sums.
// Use this entry with exchange_project_terms only.
extern "C" int exchange_pack_terms(const double *u, double *packed, double *bound,
                                    int n, int pitch) {
    int rc = exchange_pack_inverse(u, packed, bound, n, pitch);
    if (rc) return rc;
    try {
        auto q = static_cast<sycl::queue*>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        term_bounds(*q, packed, bound, n, pitch);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Bounding exchange terms failed: %s\n", e.what());
        return 3;
    }
}

// Same-support auxiliary coordinates. All index tables are private to a
// single fit and are consumed synchronously before their storage is reused.
extern "C" int exchange_coordinate_gram(const double *u, const int *pairs, double *g,
                                         int n, int count, int ucap, int pcap, int gcap) {
    if (!u || !pairs || !g || !aligned(u) || !aligned(pairs) || !aligned(g) ||
        n <= 0 || n > max_aux || count <= 0 || count > 16*n || ucap < n*n ||
        pcap < 2*count || gcap < count || u == g) return 1;
    try {
        auto q = static_cast<sycl::queue*>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        constexpr int wg = 128;
        q->parallel_for(sycl::nd_range<1>(size_t(count)*wg, wg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int t = it.get_group_linear_id(), lane = it.get_local_linear_id();
                int i = pairs[2*t], j = pairs[2*t+1];
                if (i < 0 || i >= n || j < 0 || j >= n) {
                    if (!lane) g[t] = std::numeric_limits<double>::quiet_NaN();
                    return;
                }
                int start = i > j ? i : j;
                double sum = 0.;
                for (int k = start/16*16 + lane; k < n; k += wg) {
                    if (k >= start) sum = sycl::fma(u[i*n+k], u[j*n+k], sum);
                }
                sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<double>());
                if (!lane) g[t] = sum;
            });
        q->wait_and_throw();
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Exchange coordinate Gram matrix failed: %s\n", e.what());
        return 3;
    }
}

extern "C" int exchange_coordinate_mix(const double *u, const int *idx, const double *wt,
                                        double *dst, int n, int width, int ucap, int icap,
                                        int wcap, int dcap) {
    if (!u || !idx || !wt || !dst || u == dst || !aligned(u) || !aligned(idx) ||
        !aligned(wt) || !aligned(dst) || n <= 0 || n > max_aux || width <= 0 ||
        width > 16 || ucap < n*n || icap < width*n || wcap < width*n || dcap < n*n)
        return 1;
    try {
        auto q = static_cast<sycl::queue*>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        constexpr int wg = 128;
        int blocks = (n+wg-1)/wg;
        q->parallel_for(sycl::nd_range<1>(size_t(n)*blocks*wg, wg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int id = it.get_group_linear_id();
                int i = id/blocks, j = id%blocks*wg + it.get_local_linear_id();
                if (j >= n) return;
                double x = 0.;
                if (j >= i) {
                    for (int d = 0; d < width; ++d) {
                        int h = idx[d*n+i];
                        if (h == -1) break;
                        if (h < i || h >= n) {
                            x = std::numeric_limits<double>::quiet_NaN();
                            break;
                        }
                        if (h <= j) x = sycl::fma(wt[d*n+i], u[h*n+j], x);
                    }
                }
                dst[i*n+j] = x;
            });
        q->wait_and_throw();
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Exchange coordinate product failed: %s\n", e.what());
        return 3;
    }
}

enum class Screening { individual, aggregate, terms };

static int project(const double *raw, const int *ix, const double *wt,
                   const int *perm, const double *inverse, const double *bound,
                   double *packed, double *peak, double *magnitudes,
                   unsigned *masks, double *out, int width, int cart,
                   int rows, int n, int pitch, Screening mode) {
    if (!raw || !ix || !wt || !perm || !inverse || !bound || !packed || !peak ||
        !magnitudes || !masks || !out || !aligned(packed) || !aligned(inverse) ||
        !aligned(out) || !layout(n, pitch) || width <= 0 || width > 128 || cart <= 0 ||
        rows <= 0 || rows > max_rows) return 1;
    try {
        auto q = static_cast<sycl::queue*>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        // For a whole number of vectors the outer row check also
        // covers the last load. Keep that check for the 32-row padding.
        if (rows % 8 == 0)
            gather<true>(*q, raw, ix, wt, perm, width, cart, packed, peak, rows, n, pitch);
        else
            gather<false>(*q, raw, ix, wt, perm, width, cart, packed, peak, rows, n, pitch);
        if (mode == Screening::terms) {
            term_peaks(*q, peak, magnitudes, rows, pitch);
            select_terms(*q, bound, magnitudes, masks, rows, n, pitch);
        } else {
            select_blocks(*q, peak, magnitudes, bound, masks, rows, n, pitch,
                          mode == Screening::aggregate);
        }
        multiply(*q, masks, inverse, packed, out, rows, n, pitch);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Projecting three-center exchange integrals failed: %s\n", e.what());
        return 3;
    }
}

extern "C" int exchange_project(const double *raw, const int *ix, const double *wt,
                                const int *perm, const double *inverse, const double *bound,
                                double *packed, double *peak, double *magnitudes,
                                unsigned *masks, double *out, int width, int cart,
                                int rows, int n, int pitch) {
    return project(raw, ix, wt, perm, inverse, bound, packed, peak, magnitudes,
                   masks, out, width, cart, rows, n, pitch, Screening::individual);
}

extern "C" int exchange_project_bounded(const double *raw, const int *ix, const double *wt,
                                        const int *perm, const double *inverse, const double *bound,
                                        double *packed, double *peak, double *magnitudes,
                                        unsigned *masks, double *out, int width, int cart,
                                        int rows, int n, int pitch) {
    return project(raw, ix, wt, perm, inverse, bound, packed, peak, magnitudes,
                   masks, out, width, cart, rows, n, pitch, Screening::aggregate);
}

// magnitudes needs eight planes of ceil(rows/32) by pitch/8 doubles.
extern "C" int exchange_project_terms(const double *raw, const int *ix, const double *wt,
                                      const int *perm, const double *inverse, const double *bound,
                                      double *packed, double *peak, double *magnitudes,
                                      unsigned *masks, double *out, int width, int cart,
                                      int rows, int n, int pitch) {
    return project(raw, ix, wt, perm, inverse, bound, packed, peak, magnitudes,
                   masks, out, width, cart, rows, n, pitch, Screening::terms);
}
