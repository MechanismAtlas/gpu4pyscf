// Licensed under the Apache License, Version 2.0.
// Derivative of the two-center auxiliary metric contracted with a
// symmetric Cartesian Gram matrix. One work-item per shell pair.
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "sycl/sycl_device.hpp"

namespace molecular_auxiliary {
using sycl::sqrt;
using sycl::fma;

#include "rys/boys_small.cuh"

template<int A, int B> struct Pair;
#include "auxiliary_terms.cuh"

template<class T>
using Atom = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                              sycl::access::address_space::global_space>;
constexpr int nc(int l) { return (l+1)*(l+2)/2; }
constexpr int maxp = 16, span = 3 + 2*maxp;

struct Table {
    const int *meta;
    const double *env, *dm;
    double *grad;
    int *error;
    int ns, natm, n, stripes;
    bool coulomb;
    double omega, lr, sr;

    // Metadata per shell: atom, primitive count, first column, stride.
    inline bool valid(const int *m, int l) const {
        return unsigned(m[0]) < unsigned(natm) && m[1] > 0 && m[1] <= maxp &&
               unsigned(m[2]) < unsigned(n) && m[3] > 0 && m[3] <= ns &&
               m[2] + (nc(l)-1)*m[3] < n;
    }
    inline void fail() const { Atom<int>(*error).store(1); }
};

template<int A, int B>
inline void integrate(Table t, int i, int j, int stripe) {
    const int *bi = t.meta+i*4, *bj = t.meta+j*4;
    if (!t.valid(bi, A) || !t.valid(bj, B)) {
        t.fail();
        return;
    }
    if (bi[0] == bj[0]) return;  // Forces on the same atom cancel exactly.
    const double *si = t.env+i*span, *sj = t.env+j*span;
    double x = si[0]-sj[0], y = si[1]-sj[1], z = si[2]-sj[2];
    double rr = x*x + y*y + z*z;
    constexpr int order = A+B+1;
    // (-1)^B from the ket derivatives, times 2*pi^(5/2).
    constexpr double factor = (B%2 ? -1. : 1.)*34.98683665524972497;
    // A pure Coulomb fit contributes vv^T in Cartesian order. Form
    // only the entries needed here. Exchange supplies an interleaved Gram.
    int ib = bi[2], jb = bj[2], iq = bi[3], jq = bj[3];
    auto read = [=](int h, int k) {
        int ii = ib+h*iq, jj = jb+k*jq;
        return t.coulomb ? t.dm[ii]*t.dm[jj] : t.dm[size_t(jj)*t.n + ii];
    };
    double sum[3] = {};
#pragma unroll 1
    for (int jp = 0; jp < bj[1]; ++jp) {
        double b = sj[3+jp], cb = sj[3+maxp+jp];
#pragma unroll 1
        for (int ip = 0; ip < bi[1]; ++ip) {
            double a = si[3+ip], ca = si[3+maxp+ip], p = a+b;
            double rho = a*b/p, r = rho*rr;
            if (!(a > 0. && b > 0. && r >= 0. && r < 1.e24)) {
                t.fail();
                return;
            }
            double f[order+1];
            boys_small::evaluate<order>(r, f);
            double scale = factor*ca*cb/(a*b*sqrt(p));
            if (t.coulomb) {
#pragma unroll
                for (int m = 0; m <= order; ++m) {
                    f[m] *= scale;
                    scale *= -2*rho;
                }
            } else {
                // Combine full Coulomb and erf terms before the recurrence.
                double lambda = t.omega/sqrt(t.omega*t.omega + rho);
                double l2 = lambda*lambda, right = (t.lr-t.sr)*lambda;
                double g[order+1];
                boys_small::evaluate<order>(r*l2, g);
#pragma unroll
                for (int m = 0; m <= order; ++m) {
                    f[m] = scale*fma(right, g[m], t.sr*f[m]);
                    right *= l2;
                    scale *= -2*rho;
                }
            }
            Pair<A,B>::eval(x, y, z, .5/a, .5/b, f, read, sum);
        }
    }
    int ai = (stripe*t.natm+bi[0])*3, aj = (stripe*t.natm+bj[0])*3;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        if (!sycl::isfinite(sum[d])) {
            t.fail();
            return;
        }
        Atom<double>(t.grad[ai+d]).fetch_add(sum[d]);
        Atom<double>(t.grad[aj+d]).fetch_add(-sum[d]);
    }
}

template<int A, int B>
void launch(sycl::queue &q, Table t, const int *offset) {
    int ib = offset[A], ni = offset[A+1]-ib, jb = offset[B], nj = offset[B+1]-jb;
    if (!ni || !nj) return;
    int count = ni*nj;
    q.parallel_for(sycl::nd_range<1>(size_t((count+63)/64)*64, 64),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int id = it.get_group_linear_id()*64 + it.get_local_linear_id();
            if (id >= count) return;
            int i = ib+id%ni, j = jb+id/ni;
            if (i <= j) return;
            int stripe = (id ^ (id >> 8)) & (t.stripes-1);
            integrate<A,B>(t, i, j, stripe);
        });
}

inline bool overlap(const void *a, size_t na, const void *b, size_t nb) {
    uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x >= y ? x-y < nb : y-x < na;
}

// Only offset is on the host. Codes 1 and 2 decline before submitting work.
static int apply(
        const int *offset, const int *meta, const double *env, const double *dm,
        double *grad, int *status, int ns, int natm, int n, int stripes,
        double omega, double lr, double sr, int no, int nm, int ne, int nd,
        int ng, int ncodes, int coulomb) {
    if (ns <= 0 || ns > 4096 || n <= 0 || n > 16384 || natm <= 0 || natm > 4096 ||
        stripes <= 0 || stripes > 128 || (stripes & (stripes-1)) ||
        !(omega >= 0. && omega <= 1.e3 && std::fabs(lr) <= 2. && std::fabs(sr) <= 2.) ||
        (coulomb && (coulomb != 1 || omega != 0. || lr != 1. || sr != 1.)) ||
        no != 6 || nm != 4*ns || ne != span*ns || nd != (coulomb ? n : n*n) ||
        ng != stripes*natm*3 || ncodes != 1) return 1;
    const void *ptr[] = {offset, meta, env, dm, grad, status};
    size_t bytes[] = {24, 4ul*nm, 8ul*ne, 8ul*nd, 8ul*ng, 4};
    for (int i = 0; i < 6; ++i) {
        if (!ptr[i] || uintptr_t(ptr[i]) % ((i >= 2 && i <= 4) ? 8 : 4)) return 2;
        for (int j = 0; j < i; ++j)
            if (overlap(ptr[i], bytes[i], ptr[j], bytes[j])) return 2;
    }
    if (offset[0] != 0 || offset[5] != ns) return 2;
    int total = 0;
    for (int a = 0; a < 5; ++a) {
        if (offset[a+1] < offset[a] || offset[a+1] > ns) return 2;
        total += (offset[a+1]-offset[a])*nc(a);
    }
    if (total != n) return 2;
    try {
        auto *q = sycl_get_queue();
        if (!q || !q->is_in_order()) return 3;
        Table t{meta, env, dm, grad, status, ns, natm, n, stripes, bool(coulomb), omega, lr, sr};
        launch<0,0>(*q, t, offset);
        launch<1,0>(*q, t, offset);
        launch<1,1>(*q, t, offset);
        launch<2,0>(*q, t, offset);
        launch<2,1>(*q, t, offset);
        launch<2,2>(*q, t, offset);
        launch<3,0>(*q, t, offset);
        launch<3,1>(*q, t, offset);
        launch<3,2>(*q, t, offset);
        launch<3,3>(*q, t, offset);
        launch<4,0>(*q, t, offset);
        launch<4,1>(*q, t, offset);
        launch<4,2>(*q, t, offset);
        launch<4,3>(*q, t, offset);
        launch<4,4>(*q, t, offset);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "molecular auxiliary gradient: %s\n", e.what());
        return 4;
    }
}

extern "C" int molecular_auxiliary_gradient(
        const int *offset, const int *meta, const double *env, const double *dm,
        double *grad, int *status, int ns, int natm, int n, int stripes,
        double omega, double lr, double sr, int no, int nm, int ne, int nd,
        int ng, int ncodes) {
    return apply(offset, meta, env, dm, grad, status, ns, natm, n, stripes,
                 omega, lr, sr, no, nm, ne, nd, ng, ncodes, 0);
}

extern "C" int molecular_coulomb_gradient(
        const int *offset, const int *meta, const double *env, const double *dm,
        double *grad, int *status, int ns, int natm, int n, int stripes,
        double omega, double lr, double sr, int no, int nm, int ne, int nd,
        int ng, int ncodes) {
    return apply(offset, meta, env, dm, grad, status, ns, natm, n, stripes,
                 omega, lr, sr, no, nm, ne, nd, ng, ncodes, 1);
}
} // namespace molecular_auxiliary
