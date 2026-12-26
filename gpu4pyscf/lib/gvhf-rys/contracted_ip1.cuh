// Licensed under the Apache License, Version 2.0.
#pragma once

// The existing seven-class plan specifies every shell pair, ket range,
// Cartesian pitch and screening threshold. Only the inner contraction is
// different. For eligible classes contract the mixed Boys seeds before
// raising angular momentum, then evaluate both derivatives in FP64.
#include <algorithm>
#include <cstdint>
#include <new>
#include <cstdio>
#include <exception>
#include <vector>
#include "rys/boys_small.cuh"

namespace contracted_ip1 {
using sycl::fma;
using sycl::sqrt;

struct Force {
    double a[3], b[3];
};

template<int Key> struct Primitive;
template<int... Keys> struct Dispatch;
#include "derivative_terms.cuh"

constexpr int ncart(int l) { return (l+1)*(l+2)/2; }

template<class T> using Atom = sycl::atomic_ref<
    T, sycl::memory_order::relaxed, sycl::memory_scope::device,
    sycl::access::address_space::global_space>;

struct Batch {
    const int *bas;
    const double *env;
    const int *ao;
    const uint32_t *ij;
    const int *loc, *ksh, *jobs;
    const double *dm;
    double *out, *aux;
    int *error;
    int nb, ns, nenv, pairs, nk, rows, cols, offset, natm, stripes, threads, segment;
    double omega, lr, sr, tol;

    inline void fail() const { Atom<int>(*error).store(1); }
    inline void add(double *ptr, double v) const { Atom<double>(*ptr).fetch_add(v); }
    inline bool good(const int *a, int l, int atom) const {
        int n = a[NPRIM_OF];
        return a[ATOM_OF] >= atom && a[ATOM_OF] < atom+natm && a[ANG_OF] == l &&
               n > 0 && n <= 16 && a[NCTR_OF] == 1 &&
               a[PTR_EXP] >= 0 && a[PTR_EXP] <= nenv-n &&
               a[PTR_COEFF] >= 0 && a[PTR_COEFF] <= nenv-n &&
               a[PTR_BAS_COORD] >= 0 && a[PTR_BAS_COORD] <= nenv-3;
    }
};

template<int Key> inline void task(const Batch &a, int job, int tid) {
    using Terms = Primitive<Key>;
    constexpr int li = Key/100, lj = Key/10%10, lk = Key%10;
    constexpr int nij = ncart(li)*ncart(lj), nf = nij*ncart(lk);
    constexpr int order = li+lj+lk+1;
    const int *item = a.jobs+4*job;
    int lo = item[0], hi = item[1], batch = item[2]&65535, shift = item[3];
    if (lo < 0 || lo >= hi || hi > a.pairs || (item[2] >> 16) != Key ||
        batch >= a.nk || shift < 0 ||
        (Terms::general ? (hi-lo != 1 || shift != 0) : hi-lo > a.threads/16)) {
        a.fail();
        return;
    }
    int index = Terms::general ? lo : lo+tid/16;
    if (index >= hi) return;
    uint32_t ij = a.ij[index];
    int ish = ij/a.nb, jsh = ij%a.nb;
    if (ij >= uint32_t(a.nb)*a.nb) {
        a.fail();
        return;
    }
    if (ish < jsh) return;
    const int *i = a.bas+BAS_SLOTS*ish, *j = a.bas+BAS_SLOTS*jsh;
    if (!a.good(i,li,0) || !a.good(j,lj,0)) {
        a.fail();
        return;
    }
    int start = a.ksh[batch], end = a.ksh[batch+1], first = a.loc[index];
    if (start < a.nb || end <= start || end > a.ns || shift >= end-start ||
        first < 0 || first > a.rows-nij || int64_t(a.loc[index+1])-first != nij) {
        a.fail();
        return;
    }
    int width = end-start;
    int stop = Terms::general ? width : sycl::min(width,shift+a.segment);
    int64_t col0 = int64_t(a.ao[start])-a.ao[a.nb]-a.offset;
    if (col0 < 0 || col0+int64_t(width)*ncart(lk) > a.cols) {
        a.fail();
        return;
    }
    const double *v = a.env, *xi = v+i[PTR_BAS_COORD], *xj = v+j[PTR_BAS_COORD];
    double d0 = xj[0]-xi[0], d1 = xj[1]-xi[1], d2 = xj[2]-xi[2];
    double d2ij = d0*d0+d1*d1+d2*d2;
    // Jobs from the general schedule span one shell pair and the entire
    // auxiliary range. Direct jobs retain the striped 16-lane reduction.
    int stripe = Terms::general ? 0 : (job*(a.threads/16)+tid/16)&(a.stripes-1);
    int base = 3*a.natm*stripe;
    int np = i[NPRIM_OF]*j[NPRIM_OF], njp = j[NPRIM_OF];
    Force local = {};
    bool touched = false;
    constexpr int step = Terms::general ? 64 : 16;
#pragma unroll 1
    for (int l = shift+tid%step; l < stop; l += step) {
        const double *row = a.dm+size_t(first)*a.cols+size_t(col0)+l;
        int pitch = a.cols;
        auto read = [=](int h) { return row[size_t(h%nij)*pitch+(h/nij)*width]; };
        double peak = 0.;
        if constexpr (!Terms::streamed) {
#pragma unroll
            for (int h = 0; h < nf; ++h) peak = sycl::fmax(peak,sycl::fabs(read(h)));
        } else {
            // Bound the live density register set for large shells.
#pragma unroll 1
            for (int c = 0; c < ncart(lk); ++c) {
                double even = 0., odd = 0.;
                if constexpr (Terms::general) {
#pragma unroll 4
                    for (int h = 0; h < nij; h += 2) {
                        even = sycl::fmax(even,sycl::fabs(read(c*nij+h)));
                        if (h+1 < nij) odd = sycl::fmax(odd,sycl::fabs(read(c*nij+h+1)));
                    }
                } else {
#pragma unroll
                    for (int h = 0; h < nij; h += 2) {
                        even = sycl::fmax(even,sycl::fabs(read(c*nij+h)));
                        if (h+1 < nij) odd = sycl::fmax(odd,sycl::fabs(read(c*nij+h+1)));
                    }
                }
                peak = sycl::fmax(peak,sycl::fmax(even,odd));
            }
        }
        if (peak <= a.tol) continue;
        const int *k = a.bas+(start+l)*BAS_SLOTS;
        if (!a.good(k,lk,a.natm)) {
            a.fail();
            return;
        }
        const double *xk = v+k[PTR_BAS_COORD];
        Force sum = {};
#pragma unroll 1
        for (int z = 0; z < np; ++z) {
            int ip = z/njp, jp = z%njp;
            double ai = v[i[PTR_EXP]+ip], aj = v[j[PTR_EXP]+jp], p = ai+aj;
            double frac = aj/p, kab = ai*frac*d2ij;
            if (kab > 48.) continue;
            double u0 = d0*frac, u1 = d1*frac, u2 = d2*frac;
            double x0 = xi[0]+u0-xk[0], x1 = xi[1]+u1-xk[1], x2 = xi[2]+u2-xk[2];
            double rr = x0*x0+x1*x1+x2*x2;
            double pref = PI_FAC*v[i[PTR_COEFF]+ip]*v[j[PTR_COEFF]+jp] *
                          sycl::exp(-kab)*(ish == jsh ? .5 : 1.);
            double F[lk/2+1][order+1] = {};
#pragma unroll 1
            for (int kp = 0; kp < k[NPRIM_OF]; ++kp) {
                double b = v[k[PTR_EXP]+kp], s = p+b, theta = p*b/s;
                double t = theta*rr;
                if (!(t >= 0. && t < 1.e24 && ai > 0. && aj > 0. && b > 0.)) {
                    a.fail();
                    return;
                }
                double low = a.omega/sqrt(a.omega*a.omega+theta), low2 = low*low;
                double f[order+1], g[order+1];
                boys_small::evaluate<order>(t,f);
                boys_small::evaluate<order>(t*low2,g);
                double right = (a.lr-a.sr)*low;
                double scale = pref*v[k[PTR_COEFF]+kp]/(p*b*sqrt(s));
#pragma unroll
                for (int r = 0; r < lk; ++r) scale *= .5/b;
#pragma unroll
                for (int m = 0; m <= order; ++m) {
                    double term = scale*fma(right,g[m],a.sr*f[m]);
#pragma unroll
                    for (int h = 0; h <= lk/2; ++h) {
                        F[h][m] += term;
                        term *= 2*b;
                    }
                    right *= low2;
                    scale *= b/s;
                }
            }
            Terms::eval(F,read,d0,d1,d2,u0,u1,u2,x0,x1,x2,2*p,.5/p,2*ai,2*aj,sum);
        }
        touched = true;
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            a.add(a.aux+base+3*(k[ATOM_OF]-a.natm)+h,-sum.a[h]-sum.b[h]);
            local.a[h] += sum.a[h];
            local.b[h] += sum.b[h];
        }
    }
    if (touched) {
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            a.add(a.out+base+3*i[ATOM_OF]+h,local.a[h]);
            a.add(a.out+base+3*j[ATOM_OF]+h,local.b[h]);
        }
    }
}


template<int Key> void launch(sycl::queue &q, Batch a, int jobs) {
    constexpr int wg = 64;
    q.parallel_for(sycl::nd_range<1>(size_t(jobs)*a.threads, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int t = it.get_group_linear_id()*wg+it.get_local_linear_id();
            task<Key>(a, t/a.threads, t%a.threads);
        });
}

constexpr int keys = 335, groups = 7, max_runs = 50;
template<int... Keys> struct Dispatch {
    struct Table {
        int kind[keys];
    };
    static constexpr Table table() {
        Table t{};
        ((t.kind[Keys] = Primitive<Keys>::general ? 2 : 1), ...);
        return t;
    }
    static void submit(sycl::queue &q, int key, Batch a, int jobs) {
        ((key == Keys ? launch<Keys>(q, a, jobs) : void()), ...);
    }
};

inline int kind(int key) {
    static constexpr auto t = Schedule::table();
    return key >= 0 && key < keys ? t.kind[key] : 0;
}

// Partition once before uploading the job table. The original seven
// bins remain at the front for the existing scheduled kernel. Each
// supported class follows in a single run with its original tile sizes.
// runs has shape (50, 5), at most one entry per (li, lj, lk).
inline int partition(int *plan, int *jobs, int count, int *runs) {
    int size[groups+keys] = {}, pos[groups+keys] = {}, group[keys] = {};
    int total = 0;
    for (int g = 0; g < groups; ++g) {
        int first = plan[4*g], n = plan[4*g+1];
        if (first != total || n < 0 || n > count-first) return -1;
        total += n;
        for (int i = first; i < total; ++i) {
            int key = jobs[4*i+2] >> 16;
            if (key < 0 || key >= keys) return -1;
            int type = kind(key);
            if (type) {
                if ((type == 2) != (g == groups-1)) return -1;
                if (size[groups+key] && group[key] != g) return -1;
                group[key] = g;
                ++size[groups+key];
            } else {
                ++size[g];
            }
        }
    }
    if (total != count) return -1;
    for (int i = 1; i < groups+keys; ++i)
        pos[i] = pos[i-1]+size[i-1];
    int used = 0;
    for (int key = 0; key < keys; ++key) {
        int n = size[groups+key];
        if (!n) continue;
        if (used >= max_runs) return -1;
        int g = group[key];
        int *r = runs + 5*used++;
        r[0] = key;
        r[1] = pos[groups+key];
        r[2] = n;
        r[3] = g == groups-1 ? 64 : plan[4*g+2];
        r[4] = plan[4*g+3];
    }
    if (!used) return 0;
    // Only host scratch is used. Leave plan and jobs unmodified on
    // allocation failure so the existing scheduler remains usable.
    std::vector<int> host(4*count);
    for (int g = 0; g < groups; ++g) {
        int end = plan[4*g]+plan[4*g+1];
        for (int i = plan[4*g]; i < end; ++i) {
            int key = jobs[4*i+2] >> 16;
            int dst = pos[kind(key) ? groups+key : g]++;
            for (int k = 0; k < 4; ++k)
                host[4*dst+k] = jobs[4*i+k];
        }
        plan[4*g] = pos[g]-size[g];
        plan[4*g+1] = size[g];
    }
    std::copy(host.begin(), host.end(), jobs);
    return used;
}
}  // namespace contracted_ip1

extern "C" int exchange_gradient_partition(int *plan, int nplan, int *jobs, int njobs,
                                           int *runs, int nruns) {
    if (!plan || !jobs || !runs || nplan != 28 || njobs <= 0 || njobs > (4<<21) ||
        njobs%4 || nruns != 5*contracted_ip1::max_runs) return -1;
    try {
        return contracted_ip1::partition(plan, jobs, njobs/4, runs);
    } catch (const std::bad_alloc &) {
        return 0;
    }
}

// runs and capacities are host arrays. The device error flag accumulates
// across all batches and is read before consuming the completed forces.
extern "C" int exchange_gradient_contracted(
        const int *runs, int nruns, const int *bas, const double *env, const int *ao,
        const uint32_t *ij, const int *loc, const int *ksh, const int *jobs, const double *dm,
        double *out, double *aux, int *error, const int64_t *cap, int nb, int ns, int nenv,
        int pairs, int nk, int njobs, int rows, int cols, int offset, int natm, int stripes,
        double omega, double lr, double sr, double tol) {
    using namespace contracted_ip1;
    if (!runs || nruns < 1 || nruns > max_runs || !cap || nb < 1 || nb > 32768 ||
        ns <= nb || ns > 65536 || nenv < 3 || nenv > (1<<28) || pairs < 1 ||
        pairs > (1<<26) || nk < 1 || nk > 65535 || njobs < 1 || njobs > (1<<21) ||
        rows < 1 || rows > (1<<26) || cols < 1 || cols > 16384 || offset < 0 ||
        offset > 16384 || natm < 1 || natm > 256 || stripes < 1 || stripes > 256 ||
        (stripes&(stripes-1)) || !(omega > 0. && omega < 100. && lr > 0. &&
        lr <= 4. && sr > 0. && sr <= 4. && tol > 0. && tol <= .1)) return 1;
    const void *ptr[] = {bas,env,ao,ij,loc,ksh,jobs,dm,out,aux,error};
    int64_t force = int64_t(stripes)*natm*3;
    int64_t need[] = {ns*BAS_SLOTS,nenv,ns+1,pairs,pairs+1,nk+1,4*njobs,
                      int64_t(rows)*cols,force,force,1};
    size_t size[] = {4,8,4,4,4,4,4,8,8,8,4};
    for (int i = 0; i < 11; ++i) {
        if (!ptr[i] || uintptr_t(ptr[i])%size[i] || cap[i] < need[i]) return 2;
        if (i < 8) continue;
        uintptr_t x = uintptr_t(ptr[i]);
        for (int j = 0; j < i; ++j) {
            uintptr_t y = uintptr_t(ptr[j]);
            if (x >= y ? x-y < size[j]*need[j] : y-x < size[i]*need[i]) return 3;
        }
    }
    int previous = -1, first = runs[1];
    for (int i = 0; i < nruns; ++i) {
        const int *r = runs+5*i;
        int type = kind(r[0]);
        if (!type || r[0] <= previous || r[1] != first || first < 0 || first > njobs ||
            r[2] <= 0 || r[2] > njobs-first ||
            (type == 2 ? (r[3] != 64 || r[4] != 0) :
             ((r[3] != 64 && r[3] != 256) || r[4] < 1 || r[4] > 128))) return 4;
        first += r[2];
        previous = r[0];
    }
    if (first != njobs) return 4;
    try {
        auto *q = sycl_get_queue();
        if (!q || !q->is_in_order()) return 5;
        for (int i = 0; i < nruns; ++i) {
            const int *r = runs+5*i;
            Batch a{bas, env, ao, ij, loc, ksh, jobs+4*r[1], dm, out, aux, error,
                    nb, ns, nenv, pairs, nk, rows, cols, offset, natm, stripes,
                    r[3], r[4], omega, lr, sr, tol};
            Schedule::submit(*q, r[0], a, r[2]);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Contracted exchange gradient failed (%s)\n", e.what());
        return 6;
    }
}
