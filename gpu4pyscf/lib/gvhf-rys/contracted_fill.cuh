// Licensed under the Apache License, Version 2.0.
#pragma once

// Mixed-range exchange only. The bra is transformed to spherical functions,
// the ket stays Cartesian. Within each ket angular class, group all shells
// of a given Cartesian component together. ExchangeMetric folds the inverse
// permutation into the existing gather so no transpose is materialized.
#include <cstdio>
#include <exception>
#include <limits>
#include "rys/boys_small.cuh"

namespace contracted_fill {
struct Data {
    const int *bas;
    const double *env;
    const uint32_t *pairs;
    double *out;
    int nb, nenv, begin, count, kbeg, nk, stride;
    double omega, lr, sr;
};

constexpr int ncart(int l) { return (l+1)*(l+2)/2; }
template<int Key> struct Expansion;
#include "contracted_terms.cuh"

template<int Key> inline void triplet(const Data &a, int index, int kk) {
    constexpr int li = Key/100, lj = (Key/10)%10, lk = Key%10;
    constexpr int rows = (li*2+1)*(lj*2+1), cols = ncart(lk);
    constexpr int order = li+lj+lk;
    unsigned ij = a.pairs[a.begin+index];
    double *dest = a.out + size_t(index*rows)*a.stride + kk;
    // The host has already checked the complete layout. Check again
    // before dereferencing any data-dependent device address.
    if (ij >= unsigned(a.nb)*unsigned(a.nb)) {
        dest[0] = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    const int *i = a.bas + (ij/a.nb)*BAS_SLOTS;
    const int *j = a.bas + (ij%a.nb)*BAS_SLOTS;
    const int *k = a.bas + (a.kbeg+kk)*BAS_SLOTS;
    auto valid = [&](const int *b, int l) {
        return b[ANG_OF] == l && b[NPRIM_OF] > 0 && b[NPRIM_OF] <= 16 && b[NCTR_OF] == 1
            && b[PTR_EXP] >= 0 && b[PTR_EXP] <= a.nenv-b[NPRIM_OF]
            && b[PTR_COEFF] >= 0 && b[PTR_COEFF] <= a.nenv-b[NPRIM_OF]
            && b[PTR_BAS_COORD] >= 0 && b[PTR_BAS_COORD] <= a.nenv-3;
    };
    if (!valid(i, li) || !valid(j, lj) || !valid(k, lk)) {
        dest[0] = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    const double *v = a.env;
    const double *xi = v+i[PTR_BAS_COORD], *xj = v+j[PTR_BAS_COORD], *xk = v+k[PTR_BAS_COORD];
    double d0 = xj[0]-xi[0], d1 = xj[1]-xi[1], d2 = xj[2]-xi[2];
    double d2ij = d0*d0 + d1*d1 + d2*d2;
    bool add = false;
    int nj = j[NPRIM_OF], np = i[NPRIM_OF]*nj;
#pragma unroll 1
    for (int z = 0; z < np; ++z) {
        int ip = z/nj, jp = z%nj;
        double ai = v[i[PTR_EXP]+ip], aj = v[j[PTR_EXP]+jp], p = ai+aj;
        double frac = aj/p;
        double kab = ai*frac*d2ij;
        if (kab > 48.) continue; // Same primitive cutoff as direct_rys.
        double u0 = d0*frac, u1 = d1*frac, u2 = d2*frac;
        double x0 = xi[0]+u0-xk[0], x1 = xi[1]+u1-xk[1], x2 = xi[2]+u2-xk[2];
        double rr = x0*x0+x1*x1+x2*x2;
        double pref = PI_FAC*v[i[PTR_COEFF]+ip]*v[j[PTR_COEFF]+jp]*sycl::exp(-kab);
        // See _generate_contracted.py for the scaled, contracted seed
        // identity. Retain every mixed-range and lower-order trace term.
        double F[lk/2+1][order+1] = {};
#pragma unroll 1
        for (int kp = 0; kp < k[NPRIM_OF]; ++kp) {
            double b = v[k[PTR_EXP]+kp], s = p+b, theta = p*b/s;
            double t = theta*rr;
            if (!(t >= 0. && t < 1.e24 && p > 0. && b > 0.)) {
                dest[0] = std::numeric_limits<double>::quiet_NaN();
                return;
            }
            double low = a.omega/sycl::sqrt(a.omega*a.omega+theta), low2 = low*low;
            double f[order+1], g[order+1];
            boys_small::evaluate<order>(t, f);
            boys_small::evaluate<order>(t*low2, g);
            double right = (a.lr-a.sr)*low;
            double scale = pref*v[k[PTR_COEFF]+kp]/(p*b*sycl::sqrt(s));
#pragma unroll
            for (int l = 0; l < lk; ++l) scale *= .5/b;
#pragma unroll
            for (int m = 0; m <= order; ++m) {
                double term = scale*sycl::fma(right, g[m], a.sr*f[m]);
#pragma unroll
                for (int h = 0; h <= lk/2; ++h) {
                    F[h][m] += term;
                    term *= 2*b;
                }
                right *= low2;
                scale *= b/s;
            }
        }
        auto put = [&](int r, int c, double val) {
            int pos = r*a.stride+c*a.nk;
            dest[pos] = add ? dest[pos]+val : val;
        };
        Expansion<Key>::eval(F, put, d0, d1, d2, u0, u1, u2, x0, x1, x2, 2*p, .5/p);
        add = true;
    }
    if (!add) {
#pragma unroll 1
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) dest[r*a.stride+c*a.nk] = 0.;
    }
}

template<int Key> void enqueue(sycl::queue &q, Data a) {
    constexpr int width = 64;
    int work = a.count*a.nk;
    q.parallel_for(sycl::nd_range<1>(size_t((work+width-1)/width)*width, width),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int t = it.get_group_linear_id()*width+it.get_local_linear_id();
            if (t < work) triplet<Key>(a, t/a.nk, t%a.nk);
        });
}

template<int Bra> void fill(sycl::queue &q, Data a, const int *counts) {
    for (int k = 0; k <= 4; ++k) {
        a.nk = counts[k];
        if (!a.nk) continue;
        switch (k) {
            case 0: enqueue<10*Bra+0>(q, a); break;
            case 1: enqueue<10*Bra+1>(q, a); break;
            case 2: enqueue<10*Bra+2>(q, a); break;
            case 3: enqueue<10*Bra+3>(q, a); break;
            case 4: enqueue<10*Bra+4>(q, a); break;
        }
        a.kbeg += a.nk;
        a.out += a.nk*ncart(k);
    }
}

template<class T> inline bool aligned(const T *p) {
    return p && !(reinterpret_cast<uintptr_t>(p)%alignof(T));
}
} // namespace contracted_fill

// counts is a host array of five shell counts. The input basis, pair list,
// environment and output are device buffers in the current in-order queue.
extern "C" int exchange_fill_contracted(int bra, const int *bas, const double *env,
        const uint32_t *pairs, double *out, const int *counts, int nb, int tot,
        int nenv, int npairs, int begin, int count, int stride, int cap,
        double omega, double lr, double sr) {
    using namespace contracted_fill;
    if (!aligned(bas) || !aligned(env) || !aligned(pairs) || !aligned(out) ||
        !aligned(counts) || nb <= 0 || nb > 32768 || tot <= nb || tot > 65536 ||
        nenv <= 0 || npairs <= 0 || begin < 0 || begin > npairs || count <= 0 ||
        count > npairs-begin || count > 65536 || stride <= 0 || stride > 32768 ||
        cap <= 0 || cap > (1<<30) || bra < 0 || bra > 32 ||
        !(omega > 0. && omega < 1.e8 && sr > 0. && sr <= 1.e8 &&
          lr >= .2*sr && lr <= 7.*sr)) return 1;
    int rows = (2*(bra/10)+1)*(2*(bra%10)+1), ext = 0, nsh = 0;
    for (int k = 0; k <= 4; ++k) {
        if (counts[k] < 0 || counts[k] > 16384) return 1;
        ext += counts[k]*ncart(k);
        nsh += counts[k];
    }
    if (ext != stride || nsh+nb != tot || int64_t(count)*rows*stride > cap) return 1;
    try {
        auto q = sycl_get_queue();
        if (!q || !q->is_in_order()) return 1;
        Data a{bas, env, pairs, out, nb, nenv, begin, count, nb, 0, stride, omega, lr, sr};
        switch (bra) {
            case 0:  fill<0>(*q, a, counts); break;
            case 10: fill<10>(*q, a, counts); break;
            case 11: fill<11>(*q, a, counts); break;
            case 20: fill<20>(*q, a, counts); break;
            case 21: fill<21>(*q, a, counts); break;
            case 22: fill<22>(*q, a, counts); break;
            case 30: fill<30>(*q, a, counts); break;
            case 31: fill<31>(*q, a, counts); break;
            case 32: fill<32>(*q, a, counts); break;
            default: return 1;
        }
        // In-order SYCL queue preserves ordering without stalling the host pipeline.
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Contracted exchange fill failed (%s)\n", e.what());
        return 2;
    }
    return 0;
}
