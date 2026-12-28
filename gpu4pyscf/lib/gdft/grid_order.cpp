// Licensed under the Apache License, Version 2.0.
// A stable balanced spatial split. All physical quadrature data stays in FP64.
// Only index order depends on the sampled covariance and on the integer key.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <algorithm>

namespace grid_order {
using namespace sycl;
using I = int32_t;
constexpr I W = 256, H = 128;
// At a given depth of the tree every split has a known input range.
// The same formula gives both child limits, including a partial last
// block. A singleton range can have an empty left child.
struct Range {
    I lo, mid, hi;
};
inline Range range_for(I id, I groups, I pages, I step, I n) {
    return {id * pages / groups * step, (2 * id + 1) * pages / (2 * groups) * step,
            min(n, (id + 1) * pages / groups * step)};
}
inline I bucket(I pos, I groups, I pages, I step) {
    return ((pos / step + 1) * groups - 1) / pages;
}
// Repeat the same stable split inside each 16384-point panel. A full
// panel has 64 children. The final panel may have fewer, including one.
// Pass the subdivision as a type distinct from the whole-grid step.
struct Subdivision {
    I level;
};
inline Range range_for(I id, I groups, I pages, Subdivision split, I) {
    I full = pages / 64, first = full * split.level;
    if (id < first) {
        I size = 16384 / split.level;
        return {id * size, id * size + size / 2, (id + 1) * size};
    }
    I left = pages % 64, p = id - first, count = groups - first;
    I lo = p * left / count, hi = (p + 1) * left / count;
    I mid = hi == lo + 1 ? lo : (2 * p + 1) * left / (2 * count);
    I base = full * 16384;
    return {base + lo * W, base + mid * W, base + hi * W};
}
inline I bucket(I pos, I groups, I pages, Subdivision split) {
    I full = pages / 64, first = full * split.level;
    if (pos < full * 16384)
        return pos / (16384 / split.level);
    return first + ((pos / W - full * 64 + 1) * (groups - first) - 1) / (pages % 64);
}

struct Plane {
    double x, y, z, bias;
    I cut, remaining;
};
// Estimate spatial spread from an evenly spaced sample. The plane
// only affects the grouping. All points, including repeated coordinates,
// take part in the exact count and the stable partition below.
template<class Step>
void planes(queue &q, I groups, I pages, Step step, I n, const double *x, const I *idx, Plane *plan) {
    q.parallel_for(
        nd_range<1>(size_t(groups) * W, W), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto team = it.get_group();
            I p = it.get_group_linear_id(), i = it.get_local_linear_id();
            auto r = range_for(p, groups, pages, step, n);
            constexpr I samples = 2048;
            double sx = 0., sy = 0., sz = 0., xx = 0., xy = 0., xz = 0., yy = 0., yz = 0., zz = 0.;
            for (I j = i; j < samples; j += W) {
                I k = idx[r.lo + int(int64_t(2 * j + 1) * (r.hi - r.lo) / (2 * samples))];
                double a = x[k], b = x[k + n], c = x[k + 2 * n];
                sx += a;
                sy += b;
                sz += c;
                xx += a * a;
                xy += a * b;
                xz += a * c;
                yy += b * b;
                yz += b * c;
                zz += c * c;
            }
            auto mean = [&](double v) {
                return reduce_over_group(team, v, plus<double>()) / samples;
            };
            sx = mean(sx);
            sy = mean(sy);
            sz = mean(sz);
            xx = mean(xx) - sx * sx;
            xy = mean(xy) - sx * sy;
            xz = mean(xz) - sx * sz;
            yy = mean(yy) - sy * sy;
            yz = mean(yz) - sy * sz;
            zz = mean(zz) - sz * sz;
            double a = xx >= yy && xx >= zz, b = yy > xx && yy >= zz, c = 1. - a - b;
            // Refine the normal along the difference of the two centers.
            {
                for (I s = 0; s < 3; ++s) {
                    double u = 0., v = 0., w = 0.;
                    for (I j = i; j < samples; j += W) {
                        I k = idx[r.lo + int(int64_t(2 * j + 1) * (r.hi - r.lo) / (2 * samples))];
                        double f = x[k] - sx, g = x[k + n] - sy, h = x[k + 2 * n] - sz;
                        double sign = (a * f + b * g + c * h) > 0. ? 1. : -1.;
                        u += sign * f;
                        v += sign * g;
                        w += sign * h;
                    }
                    u = mean(u);
                    v = mean(v);
                    w = mean(w);
                    double f = rsqrt(fmax(1.e-30, u * u + v * v + w * w));
                    a = u * f;
                    b = v * f;
                    c = w * f;
                }
            }
            double var =
                a * a * xx + b * b * yy + c * c * zz + 2. * (a * b * xy + a * c * xz + b * c * yz);
            double scale = H * .2 * rsqrt(fmax(var, 1.e-24));
            a *= scale;
            b *= scale;
            c *= scale;
            if (!i)
                plan[p] = {a, b, c, H * .5 - a * sx - b * sy - c * sz, 0, 0};
        });
}
// Bin projections locally, then accumulate one histogram per range.
template<class Step>
void counts(queue &q, I groups, I pages, Step step, I n, const double *x, const I *idx,
            const Plane *plan, uint8_t *codes, I *hist, I *totals) {
    const I blocks = (n + W - 1) / W;
    q.memset(totals, 0, size_t(groups) * H * sizeof(I));
    q.submit([&](handler &h) {
        local_accessor<I, 1> hgram(range<1>(H), h);
        h.parallel_for(nd_range<1>(size_t(blocks) * W, W),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                           I tid = it.get_local_linear_id(), block = it.get_group_linear_id();
                           I j = block * W + tid, p = bucket(block * W, groups, pages, step);
                           if (tid < H)
                               hgram[tid] = 0;
                           group_barrier(it.get_group());
                           if (j < n) {
                               I k = idx[j];
                               Plane t = plan[p];
                               double v = t.x * x[k] + t.y * x[k + n] + t.z * x[k + 2 * n] + t.bias;
                               I key = I(fmax(0., fmin(v, H - 1.)));
                               codes[j] = key;
                               atomic_ref<I, memory_order::relaxed, memory_scope::work_group,
                                          access::address_space::local_space>(hgram[key])
                                   .fetch_add(1);
                           }
                           group_barrier(it.get_group());
                           if (tid < H) {
                               I val = hgram[tid];
                               hist[block * H + tid] = val;
                               if (val)
                                   atomic_ref<I, memory_order::relaxed, memory_scope::device,
                                              access::address_space::global_space>(
                                       totals[p * H + tid])
                                       .fetch_add(val);
                           }
                       });
    });
}
// Locate the bin that contains the exact split. A prefix over groups
// counts the points below the bin and the ties taken by earlier groups.
template<class Step>
void cut(queue &q, I groups, I pages, Step step, I n, Plane *plan, const I *totals, const I *hist,
         I *starts, I *ties) {
    q.parallel_for(
        nd_range<1>(size_t(groups) * H, H), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            I p = it.get_group_linear_id(), k = it.get_local_linear_id();
            auto r = range_for(p, groups, pages, step, n);
            I count = totals[p * H + k];
            I prefix = exclusive_scan_over_group(it.get_group(), count, plus<I>());
            I want = r.mid - r.lo;
            if ((want > 0 && prefix < want && prefix + count >= want) || (want == 0 && k == 0)) {
                plan[p].cut = k;
                plan[p].remaining = want - prefix;
            }
        });
    I blocks = (n + W - 1) / W;
    q.parallel_for(nd_range<1>(size_t(blocks) * H, H),
                   [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       I b = it.get_group_linear_id(), k = it.get_local_linear_id();
                       I p = bucket(b * W, groups, pages, step);
                       I mark = plan[p].cut, val = hist[b * H + k];
                       I before = reduce_over_group(it.get_group(), k < mark ? val : 0, plus<I>());
                       if (!k)
                           starts[b] = before;
                       if (k == mark)
                           ties[b] = val;
                   });
    q.parallel_for(nd_range<1>(size_t(groups) * W, W),
                   [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       I p = it.get_group_linear_id(), k = it.get_local_linear_id();
                       auto r = range_for(p, groups, pages, step, n);
                       I want = plan[p].remaining, base = 0, seen = 0, last = (r.hi + W - 1) / W;
                       auto team = it.get_group();
                       for (I j = r.lo / W; j < last; j += W) {
                           I b = j + k, l = b < last ? starts[b] : 0, t = b < last ? ties[b] : 0;
                           I prev = exclusive_scan_over_group(team, l, plus<I>()) + base;
                           I equal = exclusive_scan_over_group(team, t, plus<I>()) + seen;
                           base += reduce_over_group(team, l, plus<I>());
                           seen += reduce_over_group(team, t, plus<I>());
                           if (b < last) {
                               starts[b] = prev + min(want, equal);
                               ties[b] = want - equal;
                           }
                       }
                   });
}
// Break ties by the incoming rank, then scatter the two subsequences
// in their original order. No atomic cursor can perturb that order.
template<class Step>
void distribute(queue &q, I groups, I pages, Step step, I n, const Plane *plan, const uint8_t *codes,
                const I *starts, const I *ties, const I *idx, I *out) {
    I blocks = (n + W - 1) / W;
    q.parallel_for(nd_range<1>(size_t(blocks) * W, W),
                   [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       I b = it.get_group_linear_id(), j = it.get_global_linear_id(),
                         p = bucket(b * W, groups, pages, step);
                       auto r = range_for(p, groups, pages, step, n);
                       I mark = plan[p].cut, key = j < n ? codes[j] : H;
                       auto team = it.get_group();
                       I rank = exclusive_scan_over_group(team, I(key == mark), plus<I>());
                       I take = key < mark || (key == mark && rank < ties[b]);
                       I left = starts[b] + exclusive_scan_over_group(team, take, plus<I>());
                       if (j < n)
                           out[take ? r.lo + left : r.mid + (j - r.lo) - left] = idx[j];
                   });
}
} // namespace grid_order
// Scratch contains per-range planes and totals, the bin of each point,
// local histograms, two prefix arrays and an alternate permutation.
// Bounded dimensions keep all index and byte counts within signed int.
static int grid_scratch(int n, int step) {
    using namespace grid_order;
    int pages = (n + step - 1) / step, blocks = (n + W - 1) / W;
    return int(pages * sizeof(Plane) + blocks * W + sizeof(I) * (blocks * (H + 2) + pages * H + n));
}

extern "C" int GDFT_grid_order_bytes(int n, int step) {
    if (n <= 0 || n > (1 << 23) || step < 2048 || step > 65536 || step % grid_order::W)
        return 0;
    return grid_scratch(n, step);
}

int subpanel_scratch(int n) {
    return n > 16384 && n <= (1 << 22) && n % 256 == 0 ? grid_scratch(n, 256) : 0;
}

static int order_grid(int n, int step, const double *x, int *out, int *work, int bytes,
                      void *queue_ptr, bool nested) {
    using namespace grid_order;
    int required = nested ? subpanel_scratch(n) : GDFT_grid_order_bytes(n, step);
    if (!required || bytes < required || !x || !out || !work ||
        reinterpret_cast<uintptr_t>(work) % alignof(Plane))
        return 1;
    int pages = (n + step - 1) / step, blocks = (n + W - 1) / W;
    auto q = static_cast<sycl::queue *>(queue_ptr);
    if (!q || !q->is_in_order())
        return 2;
    try {
        auto plan = reinterpret_cast<Plane *>(work);
        auto key = reinterpret_cast<uint8_t *>(plan + pages);
        auto hist = reinterpret_cast<int *>(key + blocks * W);
        auto totals = hist + blocks * H;
        auto starts = totals + pages * H;
        auto ties = starts + blocks;
        auto next = ties + blocks;
        int levels = nested ? 6 : 0;
        for (int g = 1; !nested && g < pages; g *= 2)
            ++levels;
        int *a = levels % 2 ? next : out, *b = levels % 2 ? out : next;
        q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { a[i[0]] = i[0]; });
        auto partition = [&](int g, auto depth) {
            planes(*q, g, pages, depth, n, x, a, plan);
            counts(*q, g, pages, depth, n, x, a, plan, key, hist, totals);
            cut(*q, g, pages, depth, n, plan, totals, hist, starts, ties);
            distribute(*q, g, pages, depth, n, plan, key, starts, ties, a, b);
            std::swap(a, b);
        };
        if (nested) {
            for (int d = 1; d < 64; d *= 2)
                partition(pages / 64 * d + std::min(pages % 64, d), Subdivision{d});
        } else {
            for (int g = 1; g < pages; g *= 2)
                partition(g, step);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Sorting the quadrature grid failed: %s\n", e.what());
        return 3;
    }
}

extern "C" int GDFT_grid_order(int n, int step, const double *x, int *out, int *work, int bytes,
                               void *queue_ptr) {
    return order_grid(n, step, x, out, work, bytes, queue_ptr, false);
}

int order_subpanels(int n, const double *x, int *out, int *work, int bytes, void *queue_ptr) {
    return order_grid(n, 256, x, out, work, bytes, queue_ptr, true);
}

// Temporary coordinates for the existing balanced split. Pull the low-density
// tails of the spatial distribution towards nearby atoms. A positive rational
// weight with length scale 10 bohr approximates a Gaussian without exp. Keep a
// fraction of each displacement to avoid collapsing points onto a center.
// The returned array is a sort key only. No physical grid entry is replaced.
extern "C" int GDFT_grid_center_keys(int n, const double *xyz, int step, int axis, size_t span,
                                      int atoms, const double *centers, size_t words,
                                      double *out, size_t count, void *queue_ptr) {
    if (n < 1 || n > (1 << 23) || atoms < 1 || atoms > 512 ||
        !((step == 1 && axis == n) || (step == 3 && axis == 1)) ||
        !xyz || !centers || !out || !queue_ptr ||
        span < size_t(n) * 3 || count < size_t(n) * 3 || words < size_t(atoms) * 3 ||
        (uintptr_t(xyz) | uintptr_t(centers) | uintptr_t(out)) % alignof(double))
        return 1;
    auto overlaps = [&](const double *src, size_t len) {
        uintptr_t a = uintptr_t(src), b = uintptr_t(out);
        return a <= b ? b - a < len * sizeof(double) : a - b < size_t(n) * 3 * sizeof(double);
    };
    if (overlaps(xyz, size_t(n) * 3) || overlaps(centers, size_t(atoms) * 3))
        return 1;
    try {
        auto &q = *static_cast<sycl::queue *>(queue_ptr);
        if (!q.is_in_order()) return 1;
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> item) {
            int i = item[0];
            const double *p = xyz + size_t(i) * step;
            double a = p[0], b = p[axis], c = p[2 * axis];
            double x = 0., y = 0., z = 0., norm = 0.;
            for (int j = 0; j < atoms; ++j) {
                double dx = centers[3 * j] - a;
                double dy = centers[3 * j + 1] - b;
                double dz = centers[3 * j + 2] - c;
                double r = (dx * dx + dy * dy + dz * dz) * (1. / 100.);
                double v = 1. + r * .125;
                v *= v;
                v *= v;
                v *= v;
                double w = 1. / v;
                norm += w;
                x += w * dx;
                y += w * dy;
                z += w * dz;
            }
            double factor = norm > 0x1p-120 ? (32. / 33.) / norm : 0.;
            out[i] = a + x * factor;
            out[n + i] = b + y * factor;
            out[2 * n + i] = c + z * factor;
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Computing spatial keys failed: %s\n", e.what());
        return 2;
    }
}
