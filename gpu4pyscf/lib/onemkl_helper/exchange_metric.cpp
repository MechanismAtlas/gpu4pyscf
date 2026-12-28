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
template<class Offset>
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
                // All columns share these source rows. For a partial vector
                // read row zero in the unused lanes, then clear them below.
                Offset base[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    base[j] = Offset(row+j < rows ? row+j : 0) * cart;
                for (int b = 0; b < width; ++b) {
                    int a = ix[b*n+c];
                    if (a < 0) break;
                    double t = wt[b*n+c];
#pragma unroll
                    for (int j = 0; j < 8; ++j) u[j] += t * raw[base[j]+a];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (row+j >= rows) u[j] = 0.;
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
// Reuse each eight-value inverse bound for two adjacent row blocks.
// The independent reductions keep the order and budget of each row. For
// an odd tail the second reduction uses the last row and makes no store.
void select_terms(sycl::queue &q, const double *bound, const double *values, unsigned *masks,
                  int rows, int n, int pitch) {
    constexpr int wg = 64, groups = wg/16;
    constexpr int steps = (max_aux/span_k + 2*wg-1)/(2*wg);
    constexpr int count = 4;
    int nr = (rows+31)/32, nb = (n+31)/32, nk = nb*parts, stride = pitch/span_k;
    int words = (nk+31)/32;
    q.parallel_for(sycl::nd_range<1>(size_t((nr+1)/2)*nb*wg, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int b = it.get_group_linear_id(), j = b%nb, r = 2*(b/nb);
            int id = it.get_local_linear_id(), lane = id%16;
            int used = sycl::min((n+span_k-1)/span_k, (j+1)*parts);
            double pairs[2][2*steps], acc[2][count] = {};
            constexpr double bins[count] = {6, 24, 96, 384};
            constexpr double base = threshold * (1.-1.e-10);
#pragma unroll
            for (int w = 0; w < steps; ++w) {
                int first = (w*groups+id/16)*32+lane;
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    int k = first+16*x;
                    double z[2] = {};
                    if (k < used) {
                        double peak[2] = {};
#pragma unroll
                        for (int i = 0; i < span_k; ++i) {
                            double u = bound[(i+1)*nb*nk+j*nk+k];
#pragma unroll
                            for (int a = 0; a < 2; ++a) {
                                int row = sycl::min(r+a, nr-1);
                                double v = values[(i*nr+row)*stride+k];
                                peak[a] = sycl::fmax(peak[a], v);
                                z[a] = sycl::fma(v, u, z[a]);
                            }
                        }
                        double col = bound[j*nk+k];
#pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            z[a] = sycl::isfinite(peak[a]) && sycl::isfinite(col)
                                ? sycl::fmin(z[a], peak[a]*col)
                                : std::numeric_limits<double>::infinity();
                        }
                    }
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        pairs[a][2*w+x] = z[a];
#pragma unroll
                        for (int l = 0; l < count; ++l)
                            if (z[a] <= base*bins[l]) acc[a][l] += z[a];
                    }
                }
            }
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                double budget = base*used, limit = base, hi = 1024*base;
#pragma unroll
                for (int l = 0; l < count; ++l) {
                    double sum = sycl::reduce_over_group(it.get_group(), acc[a][l], sycl::plus<double>());
                    if (sum <= budget) limit = base*bins[l];
                    else hi = sycl::fmin(hi, base*bins[l]);
                }
#pragma unroll
                for (int iter = 0; iter < 3; ++iter) {
                    double mid = (limit+hi)*.5, sum = 0.;
#pragma unroll
                    for (int l = 0; l < 2*steps; ++l)
                        if (pairs[a][l] <= mid) sum += pairs[a][l];
                    sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<double>());
                    if (sum <= budget) limit = mid;
                    else hi = mid;
                }
#pragma unroll
                for (int w = 0; w < steps; ++w) {
                    int word = w*groups+id/16;
                    unsigned bits = (pairs[a][2*w] <= limit ? 0 : 1u << lane)
                                  | (pairs[a][2*w+1] <= limit ? 0 : 1u << (lane+16));
                    unsigned mask = sycl::reduce_over_group(it.get_sub_group(), bits, sycl::bit_or<unsigned>());
                    if (!lane && r+a < nr && word < words)
                        masks[((r+a)*nb+j)*words+word] = mask;
                }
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

// Rows sharing a workgroup can have very different amounts of work.
// Rank 32-row blocks within each strip of 128 blocks by the popcount of
// their screening masks. Use one ranking per band of output columns,
// preserving locality within a strip and leaving each dot product intact.
constexpr int band = 32;
constexpr int strip = 128;

const unsigned *order_rows(sycl::queue &q, const unsigned *masks, double *magnitudes,
                           int rows, int n) {
    int nr = (rows+block-1)/block;
    int nc = (n+block-1)/block;
    int words = (nc*parts+31)/32;
    int jobs = nr*((nc+band-1)/band);
    // select_terms has consumed the nr*pitch doubles on this in-order
    // queue. Two unsigned words per (row block, band) fit in this space.
    static_assert(2*sizeof(unsigned) <= sizeof(double));
    static_assert(max_rows <= 512*block);
    auto keys = reinterpret_cast<unsigned*>(magnitudes);
    auto order = keys + jobs;
    constexpr int wg = 64;
    q.parallel_for(sycl::nd_range<1>(size_t(jobs)*wg, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int i = it.get_group_linear_id();
            int row = i%nr, start = (i/nr)*band;
            int width = nc-start < band ? nc-start : band;
            auto p = masks + (row*nc+start)*words;
            int lane = it.get_local_linear_id();
            unsigned count = 0;
            for (int k = lane; k < width*words; k += wg) count += sycl::popcount(p[k]);
            unsigned sum = sycl::reduce_over_group(it.get_group(), count, sycl::plus<unsigned>());
            // Nine bits for the row make every key distinct, even on empty strips.
            if (!lane) keys[i] = (sum << 9) | (511u-row);
        });
    q.parallel_for(sycl::nd_range<1>(size_t((jobs+wg-1)/wg)*wg, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int i = it.get_group_linear_id()*wg + it.get_local_linear_id();
            if (i >= jobs) return;
            int row = i%nr, base = i-row;
            int first = (row/strip)*strip;
            int end = nr-first < strip ? nr : first+strip;
            unsigned key = keys[i];
            int rank = first;
            for (int r = first; r < end; ++r) rank += keys[base+r] > key;
            order[base+rank] = row;
        });
    return order;
}

// Each ESIMD work-item owns one 32x32 output block. Sweep column groups
// in reverse triangular order for L2 reuse. The terms path uses shorter
// workgroups and a wider sweep. Surface stores clip both tails.
template<bool ordered>
void multiply(sycl::queue &q, const unsigned *masks, const double *a,
              const double *b, double *out, int rows, int n, int pitch,
              const unsigned *order = nullptr) {
    constexpr int height = 4, width = ordered ? 2 : 4;
    constexpr int sweep = ordered ? 24 : 4;
    int mb = (rows+height*block-1)/(height*block);
    int nb = (n+width*block-1)/(width*block);
    q.parallel_for(sycl::nd_range<2>({size_t(mb)*height, size_t(nb)*width}, {height, width}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            int task = it.get_group(0)*nb + it.get_group(1);
            int span = sweep*mb;
            int base = task/span*sweep;
            int count = nb-base < sweep ? nb-base : sweep;
            int v = base + (task%span)%count;
            int u = (task%span)/count;
            int rank = u*height + it.get_local_id(0);
            int col = (nb-1-v)*width + it.get_local_id(1);
            int nr = (rows+block-1)/block;
            if (rank >= nr || col*block >= n) return;
            int row = rank;
            if constexpr (ordered) {
                unsigned id = order[(col/band)*nr+rank];
                if (id >= unsigned(nr)) return;
                row = int(id);
            }
            int m = row*block, j = col*block;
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

// Reorder only the common product axis within 32-term blocks. Read the
// original upper triangle before permuting it, then rebuild both bounds
// on the new eight-term groups. Return the applied order for verification.
extern "C" int exchange_pack_by_field(const double *u, const int *order, double *packed,
                                       double *bound, int *check, int n, int pitch,
                                       int un, int on, int pn, int bn, int cn) {
    if (!layout(n, pitch) || !aligned(packed)) return 1;
    int nb = (n+31)/32, nk = nb*parts;
    if (un != n*n || on != n || pn != pitch*pitch || bn != 9*nb*nk || cn != n) return 1;
    const void *ptr[] = {u, order, packed, bound, check};
    size_t bytes[] = {8ul*un, 4ul*on, 8ul*pn, 8ul*bn, 4ul*cn};
    for (int i = 0; i < 5; ++i) {
        if (!ptr[i] || uintptr_t(ptr[i]) % (i == 1 || i == 4 ? 4 : 8)) return 1;
        for (int j = 0; j < i; ++j) {
            uintptr_t a = uintptr_t(ptr[i]), b = uintptr_t(ptr[j]);
            if (a >= b ? a-b < bytes[j] : b-a < bytes[i]) return 1;
        }
    }
    try {
        auto q = static_cast<sycl::queue*>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        int span = pitch/span_k;
        q->parallel_for(sycl::nd_range<1>(size_t(pitch)*span, 32),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int b = it.get_group_linear_id(), lane = it.get_local_linear_id();
                int j = b/span, k = b%span, col = j*32+lane;
                int base = (col/16*pitch)*16+col%16;
                int entry = j*nk+k;
                double sum = 0.;
#pragma unroll
                for (int p = 0; p < span_k; ++p) {
                    int h = span_k*k+p;
                    double value = 0.;
                    if (h < n && col < n) {
                        int src = order[h];
                        bool valid = unsigned(src) < unsigned(n) && src/32 == h/32;
                        if (valid && src <= col) value = u[src*n+col];
                        if (!col) check[h] = valid ? src : -1;
                    }
                    packed[base+16*h] = value;
                    double d = sycl::isfinite(value) ? sycl::fabs(value)
                                                     : std::numeric_limits<double>::infinity();
                    sum += d;
                    double hi = sycl::reduce_over_group(it.get_group(), d, sycl::maximum<double>());
                    if (!lane && j < nb && k < nk) bound[(p+1)*nb*nk+entry] = hi;
                }
                double hi = sycl::reduce_over_group(it.get_group(), sum, sycl::maximum<double>());
                if (!lane && j < nb && k < nk) bound[entry] = hi;
            });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Packing reordered exchange metric failed: %s\n", e.what());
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
        // Source columns are in [0, cart). Bound the complete offset,
        // including the final column of the last valid row.
        if (rows <= std::numeric_limits<int>::max() / cart)
            gather<int>(*q, raw, ix, wt, perm, width, cart, packed, peak, rows, n, pitch);
        else
            gather<size_t>(*q, raw, ix, wt, perm, width, cart, packed, peak, rows, n, pitch);
        if (mode == Screening::terms) {
            term_peaks(*q, peak, magnitudes, rows, pitch);
            select_terms(*q, bound, magnitudes, masks, rows, n, pitch);
            auto order = order_rows(*q, masks, magnitudes, rows, n);
            multiply<true>(*q, masks, inverse, packed, out, rows, n, pitch, order);
        } else {
            select_blocks(*q, peak, magnitudes, bound, masks, rows, n, pitch,
                          mode == Screening::aggregate);
            multiply<false>(*q, masks, inverse, packed, out, rows, n, pitch);
        }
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

// A scale covers four consecutive AO pairs. Each workgroup reads 64
// pairs across 16 auxiliary indices, transposes the groups in local
// memory and writes 16 consecutive int16 values per lane. Four scale
// groups per lane keep each read contiguous along the auxiliary axis.
namespace {
struct QuantizedGroup {
    int16_t value[4];
    float scale;
};

struct ExchangePanel {
    int16_t *out;
    float *scales;
    double *boundary;
    const double *src;
    int n, pairs, nscale, initial, offset, rows, blocks;

    QuantizedGroup quantize(int aux, int group) const {
        const int row = group * 4 - offset;
        double x[4], peak = 0.;
        if (row >= 0 && row + 4 <= rows) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = src[size_t(row+i)*n+aux];
                peak = sycl::fmax(peak, sycl::fabs(x[i]));
            }
        } else {
            // The previous panel supplied a prefix of this block.
            // Unused entries of the final block have value zero.
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int j = row + i;
                x[i] = j < 0 ? boundary[(j+offset)*n+aux] :
                       j < rows ? src[size_t(j)*n+aux] : 0.;
                peak = sycl::fmax(peak, sycl::fabs(x[i]));
            }
        }
        QuantizedGroup result;
        result.scale = peak > 0. ? float(peak / 32767.) : 1.f;
        double inv = peak > 0. && result.scale > 0.f ? 1. / double(result.scale) : 0.;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            double z = x[i] * inv;
            // Keep a nonfinite source observable without converting it to int.
            if (!sycl::isfinite(z)) {
                result.scale = std::numeric_limits<float>::quiet_NaN();
                z = 0.;
            }
            int d = int(z + (z >= 0. ? .5 : -.5));
            result.value[i] = int16_t(sycl::max(-32767, sycl::min(32767, d)));
        }
        return result;
    }

    void store(int aux, int group, const QuantizedGroup *v) const {
        int pair = initial + 4*group;
        float *s = scales + size_t(aux)*nscale + pair/4;
        sycl::vec<float,4> y;
#pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = v[j].scale;
        if (uintptr_t(s) % 16 == 0) {
            *reinterpret_cast<sycl::vec<float,4>*>(s) = y;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) s[j] = y[j];
        }
        if (pair >= pairs) return;
        int16_t *p = out + size_t(aux)*pairs + pair;
        if (pair + 16 <= pairs && uintptr_t(p) % 16 == 0) {
#pragma unroll
            for (int j = 0; j < 16; j += 8) {
                sycl::vec<int16_t,8> a;
#pragma unroll
                for (int i = 0; i < 8; ++i) a[i] = v[(j+i)/4].value[i%4];
                *reinterpret_cast<sycl::vec<int16_t,8>*>(p+j) = a;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (pair+i < pairs) p[i] = v[i/4].value[i%4];
        }
    }
};

void quantize_panel(sycl::queue &q, ExchangePanel a) {
    const int outer = (a.n+15)/16;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<QuantizedGroup,1> tile(sycl::range<1>(16*17), h);
        h.parallel_for(sycl::nd_range<1>(size_t(outer)*a.blocks*64, 64),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int b = it.get_group_linear_id(), t = it.get_local_linear_id();
                int aux0 = b/a.blocks*16, g0 = b%a.blocks*16;
                int col = t%16, row = t/16*4;
                if (aux0 + col < a.n) {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        tile[(row+i)*17+col] = a.quantize(aux0+col, g0+row+i);
                }
                it.barrier(sycl::access::fence_space::local_space);
                int j = t/4, k = t%4*4;
                if (aux0 + j < a.n) {
                    QuantizedGroup value[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) value[i] = tile[(k+i)*17+j];
                    a.store(aux0+j, g0+k, value);
                }
            });
    });
}
}  // namespace

extern "C" int exchange_pack_panel(int16_t *out, float *scales, double *boundary,
                                    const double *values, int n, int pairs, int nscale,
                                    int first, int rows, int64_t qcap, int64_t scap,
                                    int64_t bcap, int64_t vcap) {
    if (!out || !scales || !boundary || !values || n <= 0 || n > max_aux ||
        uintptr_t(out)%2 || uintptr_t(scales)%4 || uintptr_t(boundary)%8 ||
        uintptr_t(values)%8 || pairs <= 0 || pairs > (1<<30) ||
        rows <= 0 || rows > (1<<20) || first < 0 || first > pairs-rows ||
        nscale != 16*((pairs+63)/64) || qcap < int64_t(n)*pairs ||
        scap < int64_t(n)*nscale || bcap < 64*n || vcap < int64_t(n)*rows)
        return 1;
    int off = first%64, end = first+rows;
    int blocks = (off+rows+(end == pairs ? 63 : 0))/64;
    try {
        auto q = static_cast<sycl::queue*>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 1;
        if (blocks)
            quantize_panel(*q, {out, scales, boundary, values, n, pairs, nscale,
                                first-off, off, rows, blocks});
        // All reads of the old partial block precede this update.
        if (end < pairs && end%64) {
            int kept = blocks ? 0 : off;
            int take = end%64 - kept;
            q->memcpy(boundary + kept*n, values + size_t(rows-take)*n, size_t(take)*n*8);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Packing exchange panel failed: %s\n", e.what());
        return 2;
    }
}

namespace exchange_derivative_map {
inline bool overlaps(const void *a, size_t m, const void *b, size_t n) {
    uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x >= y ? x-y < n : y-x < m;
}
}  // namespace exchange_derivative_map

// The gradient uses the unscaled inverse before any exchange screening.
// Its lower triangle must be exactly zero to omit work in the row strips.
extern "C" int exchange_derivative_map_upper(const double *u, double *bad,
                                       int n, int nu, int flags) {
    if (!u || !bad || uintptr_t(u)%8 || uintptr_t(bad)%8 || n < 1 || n > max_aux ||
        nu < n*n || flags < n ||
        exchange_derivative_map::overlaps(u, size_t(n)*n*8, bad, size_t(n)*8)) return 1;
    try {
        auto *q = static_cast<sycl::queue *>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        q->parallel_for(sycl::nd_range<1>(size_t(n)*64, 64),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int i = it.get_group_linear_id(), lane = it.get_local_linear_id();
                double invalid = 0.;
                for (int j = lane; j < n; j += 64) {
                    double x = u[i*n+j];
                    if (!sycl::isfinite(x) || (j < i && x != 0.) || (j == i && x <= 0.))
                        invalid = 1.;
                }
                double any = sycl::reduce_over_group(it.get_group(), invalid, sycl::maximum<double>());
                if (!lane) bad[i] = any;
            });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Checking the upper exchange factor failed (%s)\n", e.what());
        return 3;
    }
}

// Apply the sparse Cartesian map after the dense triangular product.
// Each thread owns up to eight occupied pairs in one output row.
extern "C" int exchange_derivative_map_rows(const int *start, const int *col, const double *weight,
                                      const double *input, double *out, int n, int m, int k,
                                      int nnz, int ns, int nc, int nw, int nx, int ny) {
    if (!start || !col || !weight || !input || !out || input == out ||
        n < 1 || n > max_aux || m < 1 || m > 12288 || k < 1 || k > 65536 ||
        nnz < 1 || nnz > 128*m || ns < m+1 || nc < nnz || nw < nnz ||
        nx < n*k || ny < m*k || uintptr_t(start)%4 || uintptr_t(col)%4 ||
        uintptr_t(weight)%8 || uintptr_t(input)%8 || uintptr_t(out)%8) return 1;
    size_t bytes = size_t(m)*k*8;
    if (exchange_derivative_map::overlaps(out, bytes, start, size_t(m+1)*4) ||
        exchange_derivative_map::overlaps(out, bytes, col, size_t(nnz)*4) ||
        exchange_derivative_map::overlaps(out, bytes, weight, size_t(nnz)*8) ||
        exchange_derivative_map::overlaps(out, bytes, input, size_t(n)*k*8)) return 1;
    constexpr int lanes = 64, width = 8;
    int blocks = (k+width*lanes-1)/(width*lanes);
    try {
        auto *q = static_cast<sycl::queue *>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        q->parallel_for(sycl::nd_range<1>(size_t(m)*blocks*lanes, lanes),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int id = it.get_group_linear_id(), r = id/blocks;
                int t = id%blocks*width*lanes + it.get_local_linear_id();
                int lo = start[r], hi = start[r+1];
                double z[width] = {};
                bool bad = lo < 0 || hi < lo || hi > nnz || hi-lo > 128;
                if (!bad) {
                    for (int i = lo; i < hi; ++i) {
                        int x = col[i];
                        if (x < 0 || x >= n) {
                            bad = true;
                            break;
                        }
                        double w = weight[i];
#pragma unroll
                        for (int j = 0; j < width; ++j) {
                            int f = t + j*lanes;
                            if (f < k) z[j] = sycl::fma(w, input[x*k+f], z[j]);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < width; ++j) {
                    int f = t + j*lanes;
                    if (f < k)
                        out[r*k+f] = bad ? std::numeric_limits<double>::quiet_NaN() : z[j];
                }
            });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Applying the exchange gradient map failed (%s)\n", e.what());
        return 3;
    }
}

namespace exchange_derivative_map {
constexpr int lanes = 64;
constexpr double root2 = 1.4142135623730950488;
// Assign workgroups to lower triangular 16x16 tiles. With at most 361
// occupied orbitals, the tile row is below 32.
inline int tile_row(int group) {
    int row = 0;
#pragma unroll
    for (int p = 16; p; p /= 2) {
        int r = row+p;
        if (r*(r+1)/2 <= group) row = r;
    }
    return row;
}

// Pack the mean of both contraction orders. In the reverse direction
// fill the full matrix and weight the off-diagonal entries for SYRK.
template<bool Pack>
void pairs(sycl::queue &q, double *full, double *packed, int batch, int occ) {
    int k = occ*(occ+1)/2, nb = (occ+15)/16, count = nb*(nb+1)/2;
    q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<double,1> tile(sycl::range<1>(16*17), cgh);
        cgh.parallel_for(sycl::nd_range<1>(size_t(batch)*count*lanes, lanes),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int g = it.get_group_linear_id(), lane = it.get_local_linear_id();
                int b = g/count, job = g%count, r = tile_row(job), c = job-r*(r+1)/2;
                int base = b*occ*occ;
                double v[4];
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    int x = lane/16+4*d, y = lane%16;
                    int i = 16*r+x, j = 16*c+y;
                    int t = 16*r+y, u = 16*c+x;
                    if constexpr (Pack) {
                        tile[x*17+y] = u < occ && t < occ ? full[base+u*occ+t] : 0.;
                        v[d] = i < occ && i >= j ? full[base+i*occ+j] : 0.;
                    } else {
                        v[d] = i < occ && i >= j ? packed[b*k+i*(i+1)/2+j] : 0.;
                        tile[x*17+y] = v[d];
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    int x = lane/16+4*d, y = lane%16;
                    int i = 16*r+x, j = 16*c+y, p = b*k+i*(i+1)/2+j;
                    double z = tile[y*17+x];
                    if constexpr (Pack) {
                        if (i < occ && i >= j) packed[p] = .5*(v[d]+z);
                    } else {
                        if (i < occ && i >= j) {
                            full[base+i*occ+j] = v[d];
                            if (i != j) packed[p] = root2*v[d];
                        }
                        int t = 16*r+y, u = 16*c+x;
                        if (t < occ && t > u) full[base+u*occ+t] = z;
                    }
                }
            });
    });
}
}  // namespace exchange_derivative_map

extern "C" int exchange_derivative_map_pairs(double *full, double *packed, int batch, int occ,
                                       int nf, int np, int pack) {
    if (!full || !packed || full == packed || batch < 1 || batch > 12288 ||
        occ < 1 || occ > 361 || nf < batch*occ*occ || np < batch*(occ*(occ+1)/2) ||
        uintptr_t(full)%8 || uintptr_t(packed)%8 || (pack != 0 && pack != 1) ||
        exchange_derivative_map::overlaps(full, size_t(batch)*occ*occ*8, packed,
                                          size_t(batch)*occ*(occ+1)*4)) return 1;
    try {
        auto *q = static_cast<sycl::queue *>(sycl_get_queue_ptr());
        if (!q || !q->is_in_order()) return 2;
        if (pack)
            exchange_derivative_map::pairs<true>(*q, full, packed, batch, occ);
        else
            exchange_derivative_map::pairs<false>(*q, full, packed, batch, occ);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Converting occupied pairs failed (%s)\n", e.what());
        return 3;
    }
}
