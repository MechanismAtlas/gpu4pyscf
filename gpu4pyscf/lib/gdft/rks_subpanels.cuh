// Licensed under the Apache License, Version 2.0.
#pragma once

// FP64 restricted occupied products on a single centered level-3 grid.
// Reorder points only within their original panels, screen using the same
// threshold, then group equal-length 256-point subpanels by active AO width.
// Density and energy are scattered to the original grid indices. Recompute
// all five signed weights and any requested gradient at every density.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

extern "C" void *sycl_get_queue_ptr();
extern "C" int GDFT_grid_center_keys(int, const double *, int, int, size_t, int, const double *, size_t,
                                     double *, size_t, void *);
extern "C" int onemkl_rks_batch(void *, int, int, long, long, long, const double *, const double *,
                                double *, long) __attribute__((weak));
int subpanel_scratch(int n);
int order_subpanels(int n, const double *x, int *out, int *work, int bytes, void *queue_ptr);

namespace rks_grid::subpanels {

using Index = std::int32_t;
using Rank = std::int16_t;
using Byte = std::uint8_t;
using Size = std::size_t;
static constexpr Index block = 16384, width = 256, batch = 64, align = 256;
static constexpr Size aligned(Size x) {
    return (x + (align - 1)) & ~(Size(align) - 1);
}
struct Sizes {
    Index n, nao, occ, nsh;
    Index windows() const { return n / width; }
    Index parents() const { return (n + block - 1) / block; }
    bool supported() const {
        return n > block && n <= (1 << 22) && n % width == 0 && nao >= 768 && nao <= 1600 && occ > 0 &&
               occ <= 160 && nsh > 0 && nsh <= nao;
    }
};
struct Job {
    Index start, count, pitch, shell, rows, tasks;
    Size slots() const { return Size(pitch) * count; }
    Size points() const { return Size(width) * count; }
};
struct Plan {
    std::vector<Job> jobs;
    Size permutation = 0, codes = 0, offsets = 0, lookup = 0, rank = 0;
    Size xyz = 0, phi = 0, orbital_bytes = 0;
    Size tasks = 0, rows = 0, ao_limit = 0, projection_limit = 0;
    Index peak = 0;
    Size metadata_bytes() const { return xyz; }
    bool fit(const Sizes &s) const {
        return phi + orbital_bytes <= 8 * Size(block) * std::max(s.nao, 4 * s.occ);
    }
};
enum Status { success, declined, bad_descriptor, failed };
struct Input {
    const Index *perm, *ao, *cuts, *sh;
    const Byte *mask;
    Size shell_count;
};
inline Status prepare(const Sizes &s, const Input &m, Plan &out, std::vector<Index> &seq) {
    if (!s.supported())
        return declined;
    const Index np = s.parents(), nz = s.windows(), nb = s.nsh, n = s.nao;
    if (!m.ao || !m.cuts || !m.sh || !m.mask || !m.perm || m.ao[0] || m.ao[nb] != n || m.cuts[0] ||
        m.shell_count > Size(np) * nb || m.cuts[np] != Index(m.shell_count))
        return bad_descriptor;
    Index du[1600];
    for (Index i = 0; i < nb; ++i) {
        if (m.ao[i + 1] <= m.ao[i] || m.ao[i + 1] > n)
            return bad_descriptor;
        du[i] = m.ao[i + 1] - m.ao[i];
        if (du[i] > 7 || !(du[i] & 1))
            return declined;
    }
    // The host permutation must be a bijection inside every parent.
    // The union of the child masks must reproduce each original shell list.
    std::vector<Index> widths(nz), active(nz);
    seq.resize(nz);
    Byte bits[block];
    out = Plan{};
    for (Index p = 0; p < np; ++p) {
        const Index first = p * batch, stop = std::min(first + batch, nz);
        const Index points = (stop - first) * width;
        std::memset(bits, 0, points);
        for (Index i = first * width; i < stop * width; ++i) {
            Index item = m.perm[i];
            if (item < first * width || item >= stop * width || bits[item - first * width]++)
                return bad_descriptor;
        }
        if (m.cuts[p + 1] < m.cuts[p] || m.cuts[p + 1] > m.cuts[np])
            return bad_descriptor;
        Byte cover[1600] = {};
        for (Index j = first; j < stop; ++j) {
            auto a = m.mask + Size(j) * nb;
            Index width0 = 0, used = 0;
            for (Index i = 0; i < nb; ++i) {
                if (a[i] > 1)
                    return bad_descriptor;
                width0 += du[i] * a[i];
                used += a[i];
                cover[i] |= a[i];
            }
            if (!width0)
                return declined;
            widths[j] = width0;
            active[j] = used;
            seq[j] = j;
        }
        if (m.cuts[p] < 0 || m.cuts[p + 1] - m.cuts[p] > nb)
            return bad_descriptor;
        Index off = m.cuts[p], ni = 0;
        for (Index i = 0; i < nb; ++i)
            if (cover[i]) {
                if (off >= m.cuts[p + 1] || m.sh[off++] != i)
                    return declined;
                ni += du[i];
            }
        if (off != m.cuts[p + 1])
            return declined;
        out.peak = std::max(out.peak, ni);
        out.ao_limit = std::max(out.ao_limit, Size(ni) * points);
        // Reserve the normal forward projection and partials in the prefix.
        const Size partials =
            Size((ni + 47) / 48) * 48 * ((s.occ + 15) / 16) * 16 * ((4 * points + 1023) / 1024);
        out.projection_limit = std::max({out.projection_limit, 4 * Size(points) * s.occ, partials});
    }
    std::stable_sort(seq.begin(), seq.end(), [&](Index a, Index b) { return widths[a] < widths[b]; });
    // Do not grow any panel or the number of launches. Each job uses a
    // common pitch and enough room for both packed coefficients and orbitals.
    out.jobs.reserve(np);
    for (Index j = 0; j < nz;) {
        Job cur{j, 0, 0, Index(out.tasks), Index(out.rows), 0};
        Index cum = 0;
        for (Index k = 1; k <= std::min(batch, nz - j); ++k) {
            Index id = seq[j + k - 1], top = widths[id], pitch = (top + 15) & ~15;
            auto fits = [&](Index h) {
                return h <= out.peak && Size(h) * width * k <= out.ao_limit && k * h <= 4 * block;
            };
            if (!fits(pitch)) {
                if (!fits(top))
                    break;
                pitch = top;
            }
            cur.count = k;
            cur.pitch = pitch;
            cum += active[id] - widths[id];
            cur.tasks = cum + pitch * k;
        }
        if (!cur.count || cur.tasks <= 0)
            return declined;
        out.rows += cur.slots();
        out.tasks += cur.tasks;
        out.orbital_bytes =
            std::max(out.orbital_bytes, aligned(8 * (4 * cur.points() + cur.slots()) * s.occ));
        out.jobs.push_back(cur);
        j += cur.count;
    }
    if (out.jobs.size() > Size(np))
        return declined;
    // One byte offset per region in the existing orbital workspace.
    // Geometry metadata | coordinates | orbitals and coefficients | outputs.
    out.codes = aligned(4 * Size(s.n));
    out.offsets = out.codes + aligned(4 * out.tasks);
    out.lookup = out.offsets + aligned(4 * out.tasks);
    out.rank = out.lookup + aligned(4 * out.rows);
    out.xyz = out.rank + aligned(2 * Size(nz) * n);
    out.phi = out.xyz + aligned(8 * 4 * block);
    return out.fit(s) ? success : declined;
}
// Shell tasks encode (child, shell) and the destination AO offset.
//
// lookup maps each local AO to a global row for coefficient gathering.
// rank is the inverse map, with -1 for absent rows and no padding reads.
inline void fill(const Sizes &s, const Input &m, const Plan &a, const std::vector<Index> &seq,
                 Byte *base) {
    auto at = [&](Size k) { return reinterpret_cast<Index *>(base + k); };
    auto perm = at(a.permutation), code = at(a.codes), loc = at(a.offsets), idx = at(a.lookup);
    auto ranks = reinterpret_cast<Rank *>(base + a.rank);
    for (auto job : a.jobs) {
        Index h = job.shell;
        for (Index b = 0; b < job.count; ++b) {
            Index j = job.start + b, src = seq[j], start = job.rows + b * job.pitch;
            std::memcpy(perm + Size(j) * width, m.perm + Size(src) * width, width * sizeof(Index));
            auto keep = m.mask + Size(src) * s.nsh;
            Rank *rank = ranks + Size(j) * s.nao;
            std::fill(rank, rank + s.nao, Rank(-1));
            Index c = 0;
            for (Index sh = 0; sh < s.nsh; ++sh)
                if (keep[sh]) {
                    code[h] = (b << 16) | sh;
                    loc[h++] = b * job.pitch + c;
                    for (Index v = m.ao[sh]; v < m.ao[sh + 1]; ++v) {
                        rank[v] = Rank(c);
                        idx[start + c++] = v;
                    }
                }
            if (c > job.pitch)
                throw std::logic_error("invalid subpanel pitch");
            for (; c < job.pitch; c++) {
                code[h] = (b << 16) | 65535;
                loc[h++] = b * job.pitch + c;
                idx[start + c] = -1;
            }
        }
        if (h != job.shell + job.tasks)
            throw std::logic_error("descriptor ownership changed");
    }
}

struct Frame {
    // coords, weights, coeff, V, density, E, AO, coeff,
    // orbitals, XC, radial table, actions, reverse, gradient.
    double *a[14];
    Size words[14];
};
struct Config {
    Sizes s;
    int natm, nruns, step, axis;
    const int *bas, *atm, *runs, *ao, *cuts, *sh;
    const double *env, *centers;
    Size words[8];
    double cutoff;
};
struct Context {
    Sizes s;
    Index natm, step, axis;
    std::vector<Index> bas, runs;
    std::vector<Byte> metadata;
    Plan plan;
    Size v, rho, exc, grad, end;
    const double *xyz, *weights;
    GTOValEnvVars original;
    Size env_size;
    const sycl::queue *owner;
};
static_assert(sizeof(Config) == 168 && sizeof(Frame) == 224);
static constexpr Size imax = 2147483647;
struct Region {
    uintptr_t begin, end;
    bool init(const void *v, Size count, Size unit) {
        auto start = reinterpret_cast<uintptr_t>(v);
        if (!start || !count || count > imax || start % unit ||
            count > (std::numeric_limits<uintptr_t>::max() - start) / unit)
            return false;
        begin = start;
        end = start + count * unit;
        return true;
    }
    bool overlaps(Region b) const { return begin < b.end && b.begin < end; }
};
static bool frame_ok(const Frame &f, const Sizes &s, const GTOValEnvVars &e, Size env_size) {
    if (reinterpret_cast<uintptr_t>(f.a[8]) % 64)
        return false;
    bool grad = f.a[13] != nullptr;
    Size n = s.nao, o = s.occ, N = s.n;
    Size need[] = {3 * N,
                   N,
                   n * o,
                   n * o,
                   N,
                   N,
                   1,
                   n * o,
                   Size(block) * std::max(n, 4 * o),
                   5 * block,
                   7 * Size(s.nsh),
                   4 * o * block,
                   1,
                   3 * n};
    Region region[19]{};
    if (!region[14].init(e.bas_atom, s.nsh, 4) || !region[15].init(e.bas_exp, s.nsh, 4) ||
        !region[16].init(e.bas_coeff, s.nsh, 4) || !region[17].init(e.env, env_size, 8) ||
        !region[18].init(e.atom_coordx, Size(3) * e.natm, 8))
        return false;
    for (Index i = 14; i < 19; ++i)
        for (Index j = 14; j < i; ++j)
            if (region[i].overlaps(region[j]))
                return false;
    for (Index i = 0; i < 14; ++i) {
        if (i >= 12 && !grad) {
            if (f.a[i] || f.words[i])
                return false;
            continue;
        }
        if (need[i] > f.words[i] || !region[i].init(f.a[i], f.words[i], 8))
            return false;
        for (Index j = 0; j < i; ++j)
            if (region[i].overlaps(region[j]))
                return false;
        for (Index j = 14; j < 19; ++j)
            if (region[i].overlaps(region[j]))
                return false;
    }
    return true;
}
static bool shape(const Config &c) {
    auto s = c.s;
    if (!s.supported() || c.natm < 1 || c.natm > 512 || c.nruns < 1 || c.nruns > 32 ||
        !(c.cutoff >= -80 && c.cutoff <= 0) || Size(s.nsh) * s.windows() > imax / 128 ||
        !((c.step == 1 && c.axis == s.n) || (c.step == 3 && c.axis == 1)))
        return false;
    const void *p[] = {c.bas, c.atm, c.runs, c.ao, c.cuts, c.sh, c.env, c.centers};
    Size lengths[] = {8 * Size(s.nsh),       6 * Size(c.natm), Size(c.nruns) + 1, Size(s.nsh) + 1,
                      Size(s.parents()) + 1, c.words[5],       c.words[6],        3 * Size(c.natm)};
    if (c.words[5] > Size(s.parents()) * s.nsh || c.words[6] > (1u << 23))
        return false;
    Region input[8]{};
    for (int i = 0; i < 8; ++i) {
        if (c.words[i] != lengths[i] || !input[i].init(p[i], c.words[i], i < 6 ? 4 : 8))
            return false;
        for (int j = 0; j < i; ++j)
            if (input[j].overlaps(input[i]))
                return false;
    }
    auto end = c.words[6];
    if (c.runs[0] || c.runs[c.nruns] != s.nsh || c.ao[0] || c.ao[s.nsh] != s.nao || c.cuts[0] ||
        c.cuts[s.parents()] != Index(c.words[5]))
        return false;
    for (int i = 0; i < c.natm; ++i) {
        int off = c.atm[i * 6 + 1];
        if (off < 0 || Size(off) + 3 > end)
            return false;
        for (int j = 0; j < 3; ++j)
            if (!std::isfinite(c.centers[i * 3 + j]) || c.centers[i * 3 + j] != c.env[off + j])
                return false;
    }
    for (int i = 0; i < c.nruns; ++i) {
        int a = c.runs[i], b = c.runs[i + 1];
        if (a < 0 || a >= b || b > s.nsh)
            return false;
        for (int j = a; j < b; ++j) {
            auto t = c.bas + 8 * j;
            if (t[0] < 0 || t[0] >= c.natm || t[1] < 0 || t[1] > 3 || t[2] < 1 || t[2] > 256 ||
                t[1] != c.bas[8 * a + 1] || t[2] != c.bas[8 * a + 2] || t[3] != 1 || c.ao[j] < 0 ||
                c.ao[j + 1] > s.nao || Index(2 * t[1] + 1) != int64_t(c.ao[j + 1]) - c.ao[j] ||
                t[5] < 0 || t[6] < 0 || Size(t[5]) + t[2] > end || Size(t[6]) + t[2] > end)
                return false;
        }
    }
    return true;
}
// The shared workspace is used for the sort OR the shape-specific mask.
// Keys and perm survive the sort. Reuse keys for the three spatial planes.
struct InitSpans {
    Size centers, keys, perm, work, bas, atm, env, mask, end;
    Index bytes;
    explicit InitSpans(const Config &c) {
        auto s = c.s;
        centers = 0;
        keys = aligned(8 * c.words[7]);
        perm = keys + aligned(24 * Size(s.n));
        work = perm + aligned(4 * Size(s.n));
        bytes = subpanel_scratch(s.n);
        bas = work;
        atm = bas + aligned(4 * c.words[0]);
        env = atm + aligned(4 * c.words[1]);
        mask = env + aligned(8 * c.words[6]);
        end = std::max(work + aligned(bytes), mask + aligned(Size(s.windows()) * s.nsh));
    }
};
static int geometry(sycl::queue &q, const Config &c, const Frame &f, const InitSpans &z, Index *perm,
                    Byte *mask) {
    const Size n = c.s.n;
    auto base = reinterpret_cast<Byte *>(f.a[8]);
    auto x = f.a[0];
    auto centers = reinterpret_cast<double *>(base + z.centers);
    auto y = reinterpret_cast<double *>(base + z.keys);
    auto idx = reinterpret_cast<int *>(base + z.perm);
    q.memcpy(centers, c.centers, 8 * c.words[7]);
    if (GDFT_grid_center_keys(c.s.n, x, c.step, c.axis, f.words[0], c.natm, centers, c.words[7], y,
                              3 * n, &q))
        return failed;
    if (order_subpanels(c.s.n, y, idx, reinterpret_cast<int *>(base + z.work), z.bytes, &q))
        return failed;
    const int step = c.step, axis = c.axis;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> j) {
        // Never dereference an unvalidated device permutation out of range.
        // The full permutation is checked on the host before any result is used.
        const int k = idx[j[0]];
        auto at = x + size_t(k >= 0 && k < int(n) ? k : 0) * step;
        y[j[0]] = at[0];
        y[n + j[0]] = at[axis];
        y[2 * n + j[0]] = at[2 * axis];
    });
    auto bas = reinterpret_cast<int *>(base + z.bas);
    auto atm = reinterpret_cast<int *>(base + z.atm);
    auto env = reinterpret_cast<double *>(base + z.env);
    auto bits = reinterpret_cast<int8_t *>(base + z.mask);
    auto len = Size(c.s.windows()) * c.s.nsh;
    q.memcpy(bas, c.bas, c.words[0] * 4);
    q.memcpy(atm, c.atm, c.words[1] * 4);
    q.memcpy(env, c.env, c.words[6] * 8);
    q.memset(bits, -1, len);
    if (GDFTscreen_index_bounded(bits, c.cutoff, y, c.s.n, width, atm, c.natm, bas, c.s.nsh, env, q))
        return failed;
    q.memcpy(perm, idx, 4 * n);
    q.memcpy(mask, bits, len);
    return success;
}
// Only called if an operation raised. Drain pending copies before releasing
// any of their owners. No exception may escape through the C ABI.
static void drain(sycl::queue &q) noexcept {
    try {
        q.wait();
    } catch (...) {
        std::fprintf(stderr, "SYCL subpanel queue wait also failed\n");
    }
}
static int install(sycl::queue &q, const GTOValEnvVars &env, const Config &c, const Frame &f,
                   Context &ctx) {
    auto s = c.s;
    InitSpans z(c);
    if (!z.bytes || z.end > 8 * f.words[8])
        return declined;
    std::vector<Index> perm(s.n);
    std::vector<Byte> mask(Size(s.windows()) * s.nsh);
    // Drain before destroying host vector owners on all exceptional paths.
    int err = failed;
    try {
        err = geometry(q, c, f, z, perm.data(), mask.data());
        q.wait_and_throw();
    } catch (...) {
        drain(q);
        std::fprintf(stderr, "SYCL subpanel geometry submission failed\n");
        return failed;
    }
    if (err)
        return err;
    auto &p = ctx.plan;
    Input m{perm.data(), c.ao, c.cuts, c.sh, mask.data(), c.words[5]};
    std::vector<Index> order;
    auto state = prepare(s, m, p, order);
    if (state != success)
        return state;
    ctx.v = p.phi + p.orbital_bytes;
    ctx.rho = ctx.v + aligned(8 * Size(s.nao) * s.occ);
    ctx.exc = ctx.rho + aligned(8 * Size(s.n));
    ctx.grad = ctx.exc + aligned(8 * Size(s.n));
    ctx.end = ctx.grad + aligned(24 * Size(s.nao));
    if (ctx.end > 8 * f.words[8] || ctx.v < 8 * p.projection_limit)
        return declined;
    ctx.s = s;
    ctx.natm = c.natm;
    ctx.step = c.step;
    ctx.axis = c.axis;
    ctx.bas.assign(c.bas, c.bas + c.words[0]);
    ctx.runs.assign(c.runs, c.runs + c.words[2]);
    ctx.xyz = f.a[0];
    ctx.weights = f.a[1];
    ctx.original = env;
    ctx.env_size = c.words[6];
    ctx.owner = &q;
    ctx.metadata.resize(p.metadata_bytes());
    fill(s, m, p, order, ctx.metadata.data());
    return success;
}
static bool env_ok(const Sizes &s, Index m, const GTOValEnvVars &e) {
    return e.natm == m && e.nbas == s.nsh && e.env && e.atom_coordx && e.bas_atom && e.bas_exp &&
           e.bas_coeff;
}
static bool fits(const Context &ctx, const Frame &f) {
    auto &p = ctx.plan;
    bool grad = f.a[13] != nullptr;
    if (ctx.end > 8 * f.words[8])
        return false;
    Size required = (grad ? 67 : 64) * (p.ao_limit / 16);
    return f.words[6] >= required && (!grad || f.words[12] >= 4 * Size(block) * p.peak);
}

// Give each active shell a work group. The packed AO and gradient
// arithmetic matches the spherical first and second derivatives in
// nr_eval_gto.cu. A fully masked row contributes exactly zero.
static constexpr int grain = width;
template <bool gradient>
static void apply_shells(sycl::queue &q, Job z, const int *code, const int *loc, const double *points,
                         const double *env, const staged_ao::Shell *shells, double *data,
                         const double *projected, double *partials) {
    constexpr int W = 128;
    q.parallel_for(
        sycl::nd_range<1>(size_t(z.tasks) * W, W),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int t = it.get_group_linear_id(), lane = it.get_local_linear_id();
            int word = code[t], b = word & 65535, offset = loc[t];
            if (b == 65535) {
                if constexpr (!gradient) {
#pragma unroll
                    for (int d = 0; d < 8; ++d)
                        data[size_t(4 * grain) * offset + lane + d * W] = 0.;
                }
                return;
            }
            auto s = shells[b];
            auto coord = points + (word >> 16) * (4 * grain);
            auto a = env + s.exp, c = env + s.coeff;
            auto sg = it.get_sub_group();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int g = lane + h * W;
                double x = coord[g] - s.x, y = coord[grain + g] - s.y, z = coord[2 * grain + g] - s.z;
                double xx = x * x, yy = y * y, zz = z * z, rr = xx + yy + zz;
                double radial = s.c0 * sycl::exp(-s.a0 * rr), slope = radial * s.a0;
                double curvature = slope * s.a0;
                for (int ip = 1; ip < s.nprim; ++ip) {
                    double term = c[ip] * sycl::exp(-a[ip] * rr);
                    radial += term;
                    slope += term * a[ip];
                    if constexpr (gradient)
                        curvature += (term * a[ip]) * a[ip];
                }
                slope *= -2.;
                curvature *= 4.;
                auto put = [=](int k, double factor, double p, double dx, double dy, double dz,
                               double dxx = 0., double dxy = 0., double dxz = 0., double dyy = 0.,
                               double dyz = 0., double dzz = 0.) {
                    size_t i = offset + k;
                    double amp = radial * factor, grad = slope * factor * p;
                    if constexpr (!gradient) {
                        auto o = data + i * 4 * grain + g;
                        o[0] = amp * p;
                        o[grain] = amp * dx + grad * x;
                        o[2 * grain] = amp * dy + grad * y;
                        o[3 * grain] = amp * dz + grad * z;
                    } else {
                        auto ptr = projected + i * 4 * grain + g;
                        double b = ptr[0], ax = ptr[grain], ay = ptr[2 * grain], az = ptr[3 * grain];
                        double u = slope * factor, v = curvature * factor * p;
                        double dot = x * ax + y * ay + z * az, d = dx * ax + dy * ay + dz * az;
                        double dp = amp * b + u * dot, dr = grad * b + u * d + v * dot;
                        double fx =
                            dx * dp + x * dr + grad * ax + amp * (dxx * ax + dxy * ay + dxz * az);
                        double fy =
                            dy * dp + y * dr + grad * ay + amp * (dxy * ax + dyy * ay + dyz * az);
                        double fz =
                            dz * dp + z * dr + grad * az + amp * (dxz * ax + dyz * ay + dzz * az);
                        fx = sycl::reduce_over_group(sg, fx, sycl::plus<double>());
                        fy = sycl::reduce_over_group(sg, fy, sycl::plus<double>());
                        fz = sycl::reduce_over_group(sg, fz, sycl::plus<double>());
                        if (sg.get_local_linear_id() == 0) {
                            auto dst = partials + i * 48 + g / 16;
                            dst[0] = fx;
                            dst[16] = fy;
                            dst[32] = fz;
                        }
                    }
                };
                shell_harmonics(put, s.angular, x, y, z, xx, yy, zz);
            }
        });
}
static void gather_gradient(sycl::queue &q, int n, Job z, const Rank *rank, const double *partial,
                            double *out) {
    constexpr int W = 128;
    q.parallel_for(sycl::nd_range<1>(size_t(n) * W, W),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       int i = it.get_group_linear_id(), lane = it.get_local_linear_id();
                       double x = 0., y = 0., w = 0.;
                       for (int a = lane; a < 16 * z.count; a += W) {
                           int b = a / 16, r = rank[b * n + i];
                           if (r >= 0) {
                               auto p = partial + size_t(b * z.pitch + r) * 48 + (a % 16);
                               x += p[0];
                               y += p[16];
                               w += p[32];
                           }
                       }
                       x = sycl::reduce_over_group(it.get_group(), x, sycl::plus<double>());
                       y = sycl::reduce_over_group(it.get_group(), y, sycl::plus<double>());
                       w = sycl::reduce_over_group(it.get_group(), w, sycl::plus<double>());
                       if (lane == 0) {
                           out[3 * i] += x;
                           out[3 * i + 1] += y;
                           out[3 * i + 2] += w;
                       }
                   });
}
static void gather_action(sycl::queue &q, int n, int o, Job z, const Rank *rank, const double *fragment,
                          double *out) {
    q.parallel_for(sycl::range<1>(size_t(n) * o), [=](sycl::id<1> id) {
        int i = id[0] / o, k = id[0] % o;
        double sum = 0.;
        for (int b = 0; b < z.count; ++b) {
            int r = rank[b * n + i];
            if (r >= 0)
                sum += fragment[size_t(b * z.pitch + r) * o + k];
        }
        out[i * o + k] += sum;
    });
}

// Forward orbital action, optional derivative projection and reverse
// action all use fully packed column-major FP64 matrices without padding
// between consecutive child blocks.
static void multiply(sycl::queue &q, int ta, int tb, long m, long n, long k, const double *a,
                     const double *b, double *c, long count) {
    if (count == 1) {
        onemkl_dgemm(ta, tb, m, n, k, 1., a, ta ? k : m, b, tb ? n : k, 0., c, m);
    } else if (onemkl_rks_batch(&q, ta, tb, m, n, k, a, b, c, count)) {
        throw std::runtime_error("subpanel dgemm failed");
    }
}

static int evaluate(sycl::queue &q, const GTOValEnvVars &env, const int *bas, const int *runs, int nr,
                    const Sizes &s, const Plan &p, const Byte *source, int step, int axis, Work w,
                    double *projected, double *gradient) {
    int o = s.occ, n = s.nao;
    constexpr int ld = 4 * grain;
    auto stage = reinterpret_cast<staged_ao::Shell *>(w.rho);
    if (!staged_ao::prepare(q, env, bas, runs, nr, stage))
        return bad_descriptor;
    auto base = reinterpret_cast<Byte *>(w.orbitals);
    q.memcpy(base, source, p.metadata_bytes());
    w.orbitals = reinterpret_cast<double *>(base + p.phi);
    auto xyz = reinterpret_cast<double *>(base + p.xyz);
    q.memset(w.potential, 0, 8 * size_t(n) * o);
    if (gradient)
        q.memset(gradient, 0, 8 * 3 * size_t(n));
    auto ii = [&](size_t i) { return reinterpret_cast<const Index *>(base + i); };
    for (Job z : p.jobs) {
        int pitch = z.pitch;
        const int *id = ii(p.permutation) + size_t(z.start) * grain;
        const int *codes = ii(p.codes) + z.shell, *offsets = ii(p.offsets) + z.shell;
        const int *lookup = ii(p.lookup) + z.rows;
        const Rank *ranks = reinterpret_cast<const Rank *>(base + p.rank) + size_t(z.start) * n;
        double *packed = w.orbitals + 4 * z.points() * o;
        const double *c = w.coeff, *x = w.coords;
        q.parallel_for(sycl::range<1>(z.points()), [=](sycl::id<1> k) {
            int j = k[0], a = j / grain, g = j % grain;
            auto v = x + size_t(id[j]) * step;
            auto store = xyz + size_t(a) * ld + g;
            store[0] = v[0];
            store[grain] = v[axis];
            store[2 * grain] = v[2 * axis];
        });
        apply_shells<false>(q, z, codes, offsets, xyz, env.env, stage, w.ao, nullptr, nullptr);
        q.parallel_for(sycl::range<1>(z.slots() * o), [=](sycl::id<1> k) {
            int j = k[0], r = lookup[j / o];
            packed[j] = r < 0 ? 0. : c[r * o + j % o];
        });
        multiply(q, 0, 1, ld, o, pitch, w.ao, packed, w.orbitals, z.count);
        if (o <= 80)
            orbital_tree::submit<2, true>(q, w, grain, o, 0, true, id, z.count);
        else
            orbital_tree::submit<4, true>(q, w, grain, o, 0, true, id, z.count);
        occupied_weights<true, true>(q, w, grain, o, w.action, z.count);
        if (gradient) {
            multiply(q, 0, 0, ld, pitch, o, w.action, packed, projected, z.count);
            auto partial = w.ao + ld * z.slots();
            apply_shells<true>(q, z, codes, offsets, xyz, env.env, stage, nullptr, projected, partial);
            gather_gradient(q, n, z, ranks, partial, gradient);
        }
        // The packed coefficients and orbitals are consumed before this
        // launch. The first B*pitch*occ outputs may now reuse that storage.
        multiply(q, 1, 0, o, pitch, ld, w.action, w.ao, w.orbitals, z.count);
        gather_action(q, n, o, z, ranks, w.orbitals, w.potential);
    }
    return 0;
}

// The arrays are borrowed for this call. The plan persists on the host only,
// is released by the owner at SCF exit, and contains no density or orbitals.
static int apply(sycl::queue &q, const GTOValEnvVars &env, const Context &ctx, const Frame &f) {
    const auto &s = ctx.s;
    if (ctx.owner != &q || ctx.xyz != f.a[0] || ctx.weights != f.a[1] || ctx.original.env != env.env ||
        ctx.original.atom_coordx != env.atom_coordx || ctx.original.bas_atom != env.bas_atom ||
        ctx.original.bas_exp != env.bas_exp || ctx.original.bas_coeff != env.bas_coeff ||
        !env_ok(s, ctx.natm, env))
        return declined;
    auto x = f.a;
    if (!frame_ok(f, s, env, ctx.env_size))
        return bad_descriptor;
    if (!fits(ctx, f))
        return declined;
    auto at = [&](Size k) { return x[8] + k / sizeof(double); };
    Work w{};
    w.coords = x[0];
    w.weights = x[1];
    w.coeff = x[2];
    w.potential = at(ctx.v);
    w.density = at(ctx.rho);
    w.energy = at(ctx.exc);
    w.ao = x[6];
    w.coeff_block = x[7];
    w.orbitals = x[8];
    w.wv = x[9];
    w.rho = x[10];
    w.action = x[11];
    auto grad = x[13] ? at(ctx.grad) : nullptr;
    int rc = evaluate(q, env, ctx.bas.data(), ctx.runs.data(), Index(ctx.runs.size()) - 1, s, ctx.plan,
                      ctx.metadata.data(), ctx.step, ctx.axis, w, x[12], grad);
    // Publish only after all kernels complete. There is no recovery from
    // a failed kernel by replaying on possibly corrupted device arrays.
    q.wait_and_throw();
    if (rc)
        return rc;
    q.memcpy(x[3], w.potential, 8 * Size(s.nao) * s.occ);
    q.memcpy(x[4], w.density, 8 * Size(s.n));
    q.memcpy(x[5], w.energy, 8 * Size(s.n));
    if (grad)
        q.memcpy(x[13], grad, 24 * Size(s.nao));
    q.wait_and_throw();
    return success;
}

extern "C" int GDFT_rks_subpanels(void *queue, const GTOValEnvVars *env, const Config *config,
                                  const Frame *f, Context **slot) {
    if (!queue || !env || !f || !slot || bool(config) == bool(*slot))
        return bad_descriptor;
    auto &q = *static_cast<sycl::queue *>(queue);
    try {
        if (!onemkl_rks_batch || !q.is_in_order() || queue != sycl_get_queue_ptr())
            return declined;
        if (config) {
            const Config &c = *config;
            if (!shape(c) || !env_ok(c.s, c.natm, *env))
                return declined;
            if (!frame_ok(*f, c.s, *env, c.words[6]))
                return bad_descriptor;
            try {
                auto ptr = std::make_unique<Context>();
                int rc = install(q, *env, c, *f, *ptr);
                if (rc)
                    return rc;
                *slot = ptr.release();
            } catch (const std::bad_alloc &) {
                // Only host planning is optional. Geometry submissions
                // have their own failure boundary and drain before exit.
                return declined;
            }
        }
        return apply(q, *env, **slot, *f);
    } catch (const std::exception &e) {
        drain(q);
        std::fprintf(stderr, "SYCL subpanel integration failed (%s)\n", e.what());
    } catch (...) {
        drain(q);
        std::fprintf(stderr, "SYCL subpanel integration failed\n");
    }
    return failed;
}

extern "C" int GDFT_release_subpanels(Context **slot) {
    if (!slot)
        return bad_descriptor;
    delete *slot;
    *slot = nullptr;
    return success;
}
} // namespace rks_grid::subpanels
