// Licensed under the Apache License, Version 2.0.
#include "sycl/sycl_device.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>

extern "C" void onemkl_hgemm_f32(int, int, long, long, long, float, const void*, long,
                                  const void*, long, float, float*, long);

// Atom-centered probes for the restricted DIIS preconditioner. These
// contractions never enter the electronic energy or its derivatives.
namespace {
constexpr int chunk = 64;
constexpr int group = 256;
constexpr int lanes = 16;
constexpr int max_probes = 256;
}

// Save the auxiliary s functions while the raw three-center integrals
// are resident. Rows stay in the sparse fit's original AO-pair order.
extern "C" int exchange_collect_probes(const double *raw, const int *columns, const double *weights,
                                       float *panel, int pairs, int cart, int probes) {
    if (!raw || !columns || !weights || !panel || pairs <= 0 || cart <= 0 ||
        probes <= 0 || probes > max_probes) return 1;
    try {
        auto q = sycl_get_queue();
        if (!q || !q->is_in_order()) return 2;
        q->parallel_for(sycl::range<1>(size_t(pairs)*probes), [=](sycl::id<1> id) {
            size_t i = id[0]/probes, j = id[0]%probes;
            panel[id[0]] = float(raw[i*cart+columns[j]] * weights[j]);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Collecting exchange probes failed: %s\n", e.what());
        return 3;
    }
}

// Given d = delta(Cocc) Cocc.T and a probe matrix B, contract
// dq = 4 B.T d, then add the fitted response B M^{-1} dq to a copy
// of the Fock matrix. The index array keeps each unordered pair once
// and marks duplicates with -1. Each write therefore has one owner.
extern "C" int exchange_response(const float *panel, const int *index, const double *d,
                                 const double *inverse, double *scratch, const double *fock,
                                 double *out, unsigned *peak, int n, int pairs, int probes,
                                 double weight) {
    if (!panel || !index || !d || !inverse || !scratch || !fock || !out || !peak ||
        out == fock || n <= 0 || n > 4096 || pairs <= 0 || pairs > n*n ||
        probes <= 0 || probes > max_probes) return 1;
    int blocks = (pairs+chunk-1)/chunk;
    double *dq = scratch + size_t(blocks)*probes;
    double *charges = dq+probes;
    try {
        auto q = sycl_get_queue();
        if (!q || !q->is_in_order()) return 2;
        q->parallel_for(sycl::range<1>(size_t(blocks)*probes), [=](sycl::id<1> id) {
            int col = id[0]%probes, start = (id[0]/probes)*chunk;
            double value = 0.;
            for (int p = start; p < sycl::min(pairs, start+chunk); ++p) {
                int addr = index[p];
                if (addr < 0) continue;
                int i = addr/n, j = addr%n;
                double delta = d[addr];
                if (i != j) delta += d[j*n+i];
                value += delta * panel[size_t(p)*probes+col];
            }
            scratch[id[0]] = value;
        });
        q->parallel_for(sycl::nd_range<1>(size_t(probes)*group, group),
            [=](sycl::nd_item<1> it) {
                int id = it.get_local_linear_id(), i = it.get_group_linear_id();
                double sum = 0.;
                for (int j = id; j < blocks; j += group)
                    sum += scratch[size_t(j)*probes+i];
                sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<double>());
                if (!id) dq[i] = 4. * sum;
            });
        q->parallel_for(sycl::range<1>(probes), [=](sycl::id<1> id) {
            double sum = 0.;
            for (int j = 0; j < probes; ++j)
                sum += inverse[id[0]*probes+j] * dq[j];
            charges[id[0]] = sum;
        });

        q->memcpy(out, fock, size_t(n)*n*sizeof(double));
        q->memset(peak, 0, sizeof(unsigned));
        constexpr int rows = 8;
        q->parallel_for(sycl::nd_range<1>(size_t((pairs+rows-1)/rows)*rows*lanes, rows*lanes),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int p = it.get_global_linear_id()/lanes;
                int lane = it.get_local_linear_id()%lanes;
                int addr = p < pairs ? index[p] : -1;
                double y = 0.;
                if (addr >= 0) {
                    for (int k = lane; k < probes; k += lanes)
                        y += panel[size_t(p)*probes+k] * charges[k];
                }
                y = sycl::reduce_over_group(it.get_sub_group(), y, sycl::plus<double>());
                if (!lane && addr >= 0) {
                    int other = (addr%n)*n + addr/n;
                    out[addr] = fock[addr] + weight*y;
                    if (other != addr) out[other] = fock[other] + weight*y;
                }
                // Positive floats have the same ordering as their unsigned
                // representation. A nonfinite value rejects this whole step.
                unsigned bits = sycl::bit_cast<unsigned>(float(sycl::fabs(y)));
                bits = sycl::reduce_over_group(it.get_group(), bits, sycl::maximum<unsigned>());
                if (!it.get_local_linear_id()) {
                    using Atomic = sycl::atomic_ref<unsigned, sycl::memory_order::relaxed,
                        sycl::memory_scope::device, sycl::access::address_space::global_space>;
                    Atomic(*peak).fetch_max(bits);
                }
            });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Evaluating exchange response failed: %s\n", e.what());
        return 3;
    }
}

// Apply a split RI exchange panel to the occupied space. In row-major
// storage, R is (nao, occ * 64), fit[L,j,i] = sum_p R[p,j,L] X[p,i].
// The shorter products bound FP32 accumulation before the FP64 reduction.
extern "C" int onemkl_fitted_exchange(
    const sycl::half* rh, const sycl::half* rl, const float* fit, sycl::half* packed,
    float* high, float* cross, uint32_t* invalid, int nao, int occ, int valid,
    float scale, size_t panel_size, size_t fit_size, size_t packed_size, size_t output_size) {
  if (nao < 1 || nao > 4096 || occ < 32 || occ > 512 || occ % 32 ||
      valid < 1 || valid > 64 || !(scale > 0.f) || !std::isfinite(scale))
    return 1;
  const int k = 64 * occ;
  const size_t nr = size_t(nao) * k, nf = size_t(valid) * occ * occ;
  const size_t ny = size_t(k) * occ, no = size_t(nao) * occ;
  if (panel_size < nr || fit_size < nf || packed_size < 2 * ny || output_size < no)
    return 1;
  const void* args[]{rh, rl, fit, packed, high, cross, invalid};
  const size_t sizes[]{2*nr, 2*nr, 4*nf, 4*ny, 4*no, 4*no, 4};
  for (int i = 0; i < 7; ++i) {
    auto a = reinterpret_cast<uintptr_t>(args[i]);
    if (!a || a % 4 || a > UINTPTR_MAX - sizes[i])
      return 1;
    for (int j = 0; j < i; ++j) {
      auto b = reinterpret_cast<uintptr_t>(args[j]);
      if (a < b + sizes[j] && b < a + sizes[i])
        return 1;
    }
  }

  try {
    auto queue = sycl_get_queue();
    if (!queue || !queue->is_in_order())
      return 1;
    auto& q = *queue;
    auto low = packed + ny;
    q.parallel_for(sycl::nd_range<1>(ny, 256),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
      int dst = item.get_global_linear_id();
      int jL = dst / occ, i = dst % occ;
      int t = jL % 64, j = jL / 64;
      float v = t < valid ? fit[(t * occ + j) * occ + i] * 2048.f : 0.f;
      if (!(sycl::fabs(v) <= 65504.f)) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(*invalid).store(1);
        v = 0.f;
      }
      sycl::half upper(v);
      packed[dst] = upper;
      // Recover the rounded half explicitly. Optimizing a half to float
      // round trip to the identity would incorrectly zero the residual.
      uint32_t bits = sycl::bit_cast<uint16_t>(upper);
      uint32_t m = bits & 32767u;
      float normal = sycl::bit_cast<float>(((bits & 32768u) << 16) | ((m + 0x1c000u) << 13));
      float tiny = float(m) * (bits & 32768u ? -0x1p-24f : 0x1p-24f);
      low[dst] = sycl::half((v - (m >= 1024u ? normal : tiny)) * 1024.f);
    });
    auto gemm = [&](int width, float alpha, const sycl::half* y, const sycl::half* r, float* z) {
      onemkl_hgemm_f32(0, 0, occ, nao, width, alpha, y, occ, r, k, 1.f, z, occ);
    };
    constexpr int pieces = 16;
    for (int j = 0; j < k; j += k / pieces)
      gemm(k / pieces, scale, packed + j * occ, rh + j, high);
    gemm(k, scale / 1024.f, packed, rl, cross);
    gemm(k, scale / 1024.f, low, rh, cross);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "SYCL occupied exchange failed (%s)\n", e.what());
    return 2;
  }
}
