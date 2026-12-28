// Occupied action of a change in the signed meta-GGA weights. The energy,
// density, and force always come from the current full grid integration.
#pragma once
#ifdef GPU4PYSCF_PVC_RKS
#include <algorithm>
#include <cstdint>

extern "C" void *sycl_get_queue_ptr();
extern "C" void onemkl_hgemm_f32(int, int, long, long, long, float, const void *, long,
                                 const void *, long, float, float *, long);

namespace rks_grid {
namespace field {
struct Buffers {
    // Work, the three optional gradient arrays, then the dense FP64 temporary.
    void *ptr[21];
    size_t size[21];
};
struct Reference {
    double *v, *weights;            // host, written on capture
    const int *idx;                // host, sorted to original
    const double *overlap;         // device, original AO order
    size_t matrix, terms, indices, metric;
};

// Python supplies these two descriptors as flat arrays of np.uintp.
static_assert(sizeof(size_t) == sizeof(uintptr_t));
static_assert(sizeof(Buffers) == 42 * sizeof(uintptr_t));
static_assert(sizeof(Reference) == 8 * sizeof(uintptr_t));

inline sycl::half scaled(double value, unsigned *invalid)
{
    if (sycl::fabs(value) <= 65504.) return sycl::half(float(value));
    sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*invalid).fetch_or(1u);
    return sycl::half(0.f);
}

// Each row of the packed array contains value, dx, dy and dz in that order.
// Combine both terms of the action before converting to half. Scale the AO
// by 2^6 and the difference by 2^20, undoing both exactly in the GEMM.
static void apply(sycl::queue &q, const Work &w, const Panel &p, int occ,
                  const double *prior, unsigned *invalid)
{
    const int n = p.rows, g = p.points, ld = 4 * g;
    auto a = reinterpret_cast<sycl::half *>(w.al);
    auto b = reinterpret_cast<sycl::half *>(w.bh);
    q.parallel_for(sycl::range<1>(size_t(n + occ) * g), [=](sycl::id<1> id) {
        int row = id[0] / g, j = id[0] % g;
        if (row < n) {
            int i = row * ld + j;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                a[i + k*g] = scaled(w.ao[i + k*g] * 0x1p6, invalid);
        } else {
            int i = (row - n) * ld + j;
            double v = w.orbitals[i];
            double sum = 2. * v * (w.wv[j] - prior[j]);
            double tau = w.wv[4*g + j] - prior[4*g + j];
#pragma unroll
            for (int k = 1; k < 4; ++k) {
                double coeff = w.wv[k*g + j] - prior[k*g + j];
                double d = w.orbitals[i + k*g];
                sum += coeff * d;
                b[i + k*g] = scaled((v * coeff + d * tau) * 0x1p20, invalid);
            }
            b[i] = scaled(sum * 0x1p20, invalid);
        }
    });
    onemkl_hgemm_f32(1, 0, occ, n, ld, 0x1p-26f, b, ld, a, ld, 0.f, w.matrix, occ);
    auto idx = p.idx;
    q.parallel_for(sycl::range<1>(size_t(n) * occ), [=](sycl::id<1> id) {
        int i = id[0];
        w.potential[size_t(idx[i / occ]) * occ + i % occ] += double(w.matrix[i]);
    });
}

// X = sqrt(2) C, Q = S X/2, Q^T X = I. For D = (V - Vref) X, form
// H = D - Q (X^T D)/2. The ordinary transpose addition after integration
// completes Vref + H Q^T + Q H^T. Only the virtual block stays fixed.
static void complete(sycl::queue &q, const Work &w, const double *s,
                     const int *idx, int n, int occ)
{
    auto tmp = w.coeff_block;
    auto orig = reinterpret_cast<double *>(w.bh);
    auto dual = reinterpret_cast<double *>(w.al);
    auto inner = orig + size_t(n) * occ;
    q.parallel_for(sycl::range<1>(size_t(n) * occ), [=](sycl::id<1> id) {
        int i = id[0];
        tmp[size_t(idx[i / occ]) * occ + i % occ] = w.coeff[i];
    });
    onemkl_dgemm(0, 0, occ, n, n, .5, tmp, occ, s, n, 0., orig, occ);
    q.parallel_for(sycl::range<1>(size_t(n) * occ), [=](sycl::id<1> id) {
        int i = id[0];
        dual[i] = orig[size_t(idx[i / occ]) * occ + i % occ];
        tmp[i] = w.potential[i];
    });
    onemkl_dgemm(0, 1, occ, occ, n, 1., w.potential, occ, w.coeff, occ, 0., inner, occ);
    onemkl_dgemm(0, 0, occ, n, occ, -.5, inner, occ, dual, occ, 1., tmp, occ);
    onemkl_dgemm(1, 0, n, n, occ, 1., dual, occ, tmp, occ, .5,
                 reinterpret_cast<double *>(w.ah), n);
}


// No allocation. Validate the entire layout before the first submission.
// Both paths keep the density, energy and any gradient at the end of the
// FP32 product array, interpreted as FP64. The largest panel may be last.
struct Layout {
    size_t matrix, terms, length, tail;
};

static bool layout(const GTOValEnvVars &env, const int *global, int runs, int n,
                   int occ, int count, const Panel *panels, const Buffers &a,
                   int sx, int ax, const Reference &r, Layout &out)
{
    constexpr int block = 4096;
    if (!env.env || !env.atom_coordx || !env.bas_atom || !env.bas_exp ||
        !env.bas_coeff || env.nbas < 1 || env.nbas > 65536 || env.natm <= 0 ||
        !global || !panels || runs <= 0 || runs > SphericalRuns::capacity ||
        global[0] || global[runs] != env.nbas || n < 3072 || n > 4096 ||
        occ < 200 || occ > 352 || occ % 32 || count < 1 || count > 4096)
        return false;
    for (int i = 0; i < runs; ++i) if (global[i] >= global[i+1]) return false;
    bool grad = a.ptr[19] != nullptr;
    size_t ao = 0, widest = 0, length = 0;
    for (int i = 0; i < count; ++i) {
        const auto &p = panels[i];
        int g = p.points;
        if (g < 256 || g > block || g % 16 || (i + 1 < count && g != block) ||
            !p.idx || !p.shell || !p.ao_loc || !p.offsets || p.rows < 1 ||
            p.rows > n || p.offsets[0] || p.offsets[runs] <= 0 ||
            p.offsets[runs] > env.nbas) return false;
        for (int j = 0; j < runs; ++j)
            if (p.offsets[j] > p.offsets[j+1]) return false;
        ao = std::max(ao, size_t(p.rows) * (4*g + (grad ? 3*((g+15)/16) : 0)));
        widest = std::max(widest, size_t(p.rows));
        length += g;
    }
    if (!((sx == 3 && ax == 1) || (sx == 1 && ax == int(length)))) return false;
    const size_t cap = size_t(n)*block, no = size_t(n)*occ, nn = size_t(n)*n;
    const size_t terms = 5 * length, outputs = 2 * length + (grad ? 3*n : 0);
    if (outputs >= nn/2) return false;
    const size_t tail = (nn/2 - outputs) / 8 * 8;
    if (widest*widest > 2*tail || widest*occ > 2*tail ||
        nn > cap || widest*block + terms > cap || terms + no + n + 1 > nn ||
        no + size_t(occ)*occ > cap) return false;

    // Word counts, in the element type of each buffer. Also check the
    // retained host arrays and original overlap against every live span.
    const size_t need[] = {3*length, length, no, nn, length, length, ao, no,
        size_t(4)*occ*block, 5*block, size_t(7)*env.nbas, 0, 4*cap, 4*cap,
        4*cap, cap, nn, grad ? size_t(4)*occ*block : 0, grad ? 4*widest*block : 0,
        grad ? size_t(3)*n : 0, nn};
    uintptr_t lo[25]{}, hi[25]{};
    auto add = [&](int k, const void *p, size_t size, size_t bytes, size_t align) {
        lo[k] = uintptr_t(p);
        if (!p || lo[k] % align || size > (UINTPTR_MAX - lo[k]) / bytes) return false;
        hi[k] = lo[k] + size * bytes;
        for (int j = 0; j < k; ++j)
            if (lo[k] < hi[j] && lo[j] < hi[k]) return false;
        return true;
    };
    for (int k = 0; k < 21; ++k) {
        if (!need[k]) {
            if (a.ptr[k] || a.size[k]) return false;
            continue;
        }
        size_t bytes = k == 16 ? 4 : (k >= 12 && k <= 15 ? 2 : 8);
        size_t align = (k == 6 || k == 9 || k == 16) ? 16 : 8;
        if (a.size[k] < need[k] || !add(k, a.ptr[k], a.size[k], bytes, align))
            return false;
    }
    if (r.matrix != nn || r.terms != terms || r.indices != size_t(n) || r.metric != nn ||
        !add(21, r.v, nn, 8, 8) || !add(22, r.weights, terms, 8, 8) ||
        !add(23, r.idx, n, 4, 4) || !add(24, r.overlap, nn, 8, 8)) return false;
    bool seen[4096]{};
    for (int i = 0; i < n; ++i) {
        int j = r.idx[i];
        if (j < 0 || j >= n || seen[j]) return false;
        seen[j] = true;
    }
    out = {nn, terms, length, tail};
    return true;
}
} // namespace field
} // namespace rks_grid


// Return 1 to use the ordinary path, without publishing any outputs.
// Once a native operation fails the caller must abort the calculation.
extern "C" int GDFT_rks_field(void *stream, const GTOValEnvVars *env, const int *bas,
                              const int *global, int runs, int n, int occ, int count,
                              const rks_grid::Panel *panels, const rks_grid::field::Buffers *args,
                              int sx, int ax, const rks_grid::field::Reference *reference,
                              int capture)
{
    using namespace rks_grid;
    if (!stream || !env || !bas || !args || !reference || stream != sycl_get_queue_ptr() ||
        (capture != 0 && capture != 1)) return 1;
    auto &q = *static_cast<sycl::queue *>(stream);
    const auto &a = *args;
    const auto &r = *reference;
    field::Layout l{};
    unsigned overflow = 0;
    try {
        if (!q.is_in_order() ||
            !field::layout(*env, global, runs, n, occ, count, panels, a, sx, ax, r, l))
            return 1;
        auto d = [&](int i) { return static_cast<double *>(a.ptr[i]); };
        auto u = [&](int i) { return static_cast<uint16_t *>(a.ptr[i]); };
        auto shell = reinterpret_cast<staged_ao::Shell *>(d(10));
        if (!staged_ao::prepare(q, *env, bas, global, runs, shell)) return 1;

        // During capture the signed weights occupy the unused high-half tail.
        // Later, upload them to the FP64 matrix temporary and place D, the
        // index map and an overflow flag in its remainder. AH now holds Vref.
        double *coeff = d(20), *out = coeff + l.terms;
        int *idx = nullptr;
        unsigned *flag = nullptr;
        if (capture) {
            coeff = d(12) + size_t(n)*4096 - l.terms;
            out = d(20);
            q.memset(out, 0, l.matrix * sizeof(double));
        } else {
            idx = reinterpret_cast<int *>(out + size_t(n)*occ);
            flag = reinterpret_cast<unsigned *>(idx + n);
            q.memcpy(d(12), r.v, l.matrix * sizeof(double));
            q.memcpy(coeff, r.weights, l.terms * sizeof(double));
            q.memcpy(idx, r.idx, n * sizeof(int));
            q.memset(flag, 0, sizeof(unsigned));
            q.memset(out, 0, size_t(n)*occ * sizeof(double));
        }
        double *rho = d(16) + l.tail;
        double *energy = rho + l.length;
        double *grad = d(19) ? energy + l.length : nullptr;
        if (grad) q.memset(grad, 0, size_t(3)*n * sizeof(double));
        Work w{d(0), d(1), d(2), out, rho, energy, d(6), d(7), d(8), d(9), d(10),
               nullptr, u(12), u(13), u(14), u(15), static_cast<float *>(a.ptr[16])};
        Projection f{d(17), d(18), grad, a.size[8], 0};
        if (integrate<false, true>(q, *env, bas, global, runs, n, occ, count, panels, w,
                                   sx, ax, f, true, coeff, flag)) {
            q.wait_and_throw();
            return 2;
        }
        if (capture) {
            q.memcpy(r.v, out, l.matrix * sizeof(double));
            q.memcpy(r.weights, coeff, l.terms * sizeof(double));
        } else {
            field::complete(q, w, r.overlap, idx, n, occ);
            out = d(12);
            q.memcpy(&overflow, flag, sizeof(unsigned));
            q.wait_and_throw();
            if (overflow) return 1;
        }
        q.memcpy(d(3), out, l.matrix * sizeof(double));
        q.memcpy(d(4), rho, l.length * sizeof(double));
        q.memcpy(d(5), energy, l.length * sizeof(double));
        if (grad) q.memcpy(d(19), grad, size_t(3)*n * sizeof(double));
        q.wait_and_throw();
        return 0;
    } catch (const std::exception &err) {
        fprintf(stderr, "SYCL error in GDFT_rks_field: %s\n", err.what());
    } catch (...) {
        fprintf(stderr, "Unknown SYCL error in GDFT_rks_field\n");
    }
    // Keep the caller's arrays and the stack flag alive through a failed transfer.
    try { q.wait_and_throw(); } catch (...) {}
    return 2;
}
#endif
