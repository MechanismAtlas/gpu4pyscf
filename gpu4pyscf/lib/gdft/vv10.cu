/*
 * Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "gint/gint.h"
#include "gint/cuda_alloc.cuh"
#include "nr_eval_gto.cuh"
#include "contract_rho.cuh"
#ifdef USE_SYCL
#include "vv10_pairs.cuh"
#include "grid_response.cuh"
#endif

#define NG_PER_BLOCK         128
#define VV10_ROWS_PER_THREAD 4

__global__
static void vv10_fock_eval_UWE_kernel(double* __restrict__ U, double* __restrict__ W, double* __restrict__ E,
                                      const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
                                      const double* __restrict__ omega, const double* __restrict__ kappa,
                                      const int ngrids, const int i_begin, const int i_count)
{
    setup_context();
    const int local_base = blockIdx_x * (NG_PER_BLOCK * VV10_ROWS_PER_THREAD) + threadIdx_x;
    DECLARE_SHARED(double3, shared_omega_kappa_rhow_j, [NG_PER_BLOCK]);
    DECLARE_SHARED(double3, shared_r_j, [NG_PER_BLOCK]);

    const int l0 = local_base;
    const int l1 = local_base + NG_PER_BLOCK;
    const int l2 = local_base + NG_PER_BLOCK * 2;
    const int l3 = local_base + NG_PER_BLOCK * 3;
    const bool a0 = l0 < i_count;
    const bool a1 = l1 < i_count;
    const bool a2 = l2 < i_count;
    const bool a3 = l3 < i_count;
    const int i0 = i_begin + l0;
    const int i1 = i_begin + l1;
    const int i2 = i_begin + l2;
    const int i3 = i_begin + l3;

    // Inactive lanes use safe finite dummy values (omega=1, kappa=1) so the
    // 4-way batched reciprocal denominator never sees NaN or zero.
    double omega0 = 1.0, kappa0 = 1.0, rx0 = 0.0, ry0 = 0.0, rz0 = 0.0;
    double omega1 = 1.0, kappa1 = 1.0, rx1 = 0.0, ry1 = 0.0, rz1 = 0.0;
    double omega2 = 1.0, kappa2 = 1.0, rx2 = 0.0, ry2 = 0.0, rz2 = 0.0;
    double omega3 = 1.0, kappa3 = 1.0, rx3 = 0.0, ry3 = 0.0, rz3 = 0.0;
    if (a0) {
        omega0 = omega[i0]; kappa0 = kappa[i0];
        rx0 = grid_coord[i0 * 3 + 0]; ry0 = grid_coord[i0 * 3 + 1]; rz0 = grid_coord[i0 * 3 + 2];
    }
    if (a1) {
        omega1 = omega[i1]; kappa1 = kappa[i1];
        rx1 = grid_coord[i1 * 3 + 0]; ry1 = grid_coord[i1 * 3 + 1]; rz1 = grid_coord[i1 * 3 + 2];
    }
    if (a2) {
        omega2 = omega[i2]; kappa2 = kappa[i2];
        rx2 = grid_coord[i2 * 3 + 0]; ry2 = grid_coord[i2 * 3 + 1]; rz2 = grid_coord[i2 * 3 + 2];
    }
    if (a3) {
        omega3 = omega[i3]; kappa3 = kappa[i3];
        rx3 = grid_coord[i3 * 3 + 0]; ry3 = grid_coord[i3 * 3 + 1]; rz3 = grid_coord[i3 * 3 + 2];
    }

    double U0 = 0.0, W0 = 0.0, E0 = 0.0;
    double U1 = 0.0, W1 = 0.0, E1 = 0.0;
    double U2 = 0.0, W2 = 0.0, E2 = 0.0;
    double U3 = 0.0, W3 = 0.0, E3 = 0.0;

    for (int j_block_offset = 0; j_block_offset < ngrids; j_block_offset += NG_PER_BLOCK) {
        const int j = j_block_offset + threadIdx_x;
        if (j < ngrids) {
            shared_omega_kappa_rhow_j[threadIdx_x].x = omega[j];
            shared_omega_kappa_rhow_j[threadIdx_x].y = kappa[j];
            shared_omega_kappa_rhow_j[threadIdx_x].z = rho_weight[j];
            shared_r_j[threadIdx_x].x = grid_coord[j * 3 + 0];
            shared_r_j[threadIdx_x].y = grid_coord[j * 3 + 1];
            shared_r_j[threadIdx_x].z = grid_coord[j * 3 + 2];
        }
        __syncthreads();

        const int block_upper_bound = min(NG_PER_BLOCK, ngrids - j_block_offset);
        for (int j_in_block = 0; j_in_block < block_upper_bound; j_in_block++) {
            const double omega_j = shared_omega_kappa_rhow_j[j_in_block].x;
            const double kappa_j = shared_omega_kappa_rhow_j[j_in_block].y;
            const double rho_weight_j = shared_omega_kappa_rhow_j[j_in_block].z;
            const double rjx = shared_r_j[j_in_block].x;
            const double rjy = shared_r_j[j_in_block].y;
            const double rjz = shared_r_j[j_in_block].z;

            const double dx0 = rx0 - rjx, dy0 = ry0 - rjy, dz0 = rz0 - rjz;
            const double dx1 = rx1 - rjx, dy1 = ry1 - rjy, dz1 = rz1 - rjz;
            const double dx2 = rx2 - rjx, dy2 = ry2 - rjy, dz2 = rz2 - rjz;
            const double dx3 = rx3 - rjx, dy3 = ry3 - rjy, dz3 = rz3 - rjz;

            const double r2_0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
            const double r2_1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
            const double r2_2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
            const double r2_3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3;

            const double gij0 = omega0 * r2_0 + kappa0, gji0 = omega_j * r2_0 + kappa_j, gsum0 = gij0 + gji0;
            const double gij1 = omega1 * r2_1 + kappa1, gji1 = omega_j * r2_1 + kappa_j, gsum1 = gij1 + gji1;
            const double gij2 = omega2 * r2_2 + kappa2, gji2 = omega_j * r2_2 + kappa_j, gsum2 = gij2 + gji2;
            const double gij3 = omega3 * r2_3 + kappa3, gji3 = omega_j * r2_3 + kappa_j, gsum3 = gij3 + gji3;

            const double d0 = gij0 * gji0 * gsum0;
            const double d1 = gij1 * gji1 * gsum1;
            const double d2 = gij2 * gji2 * gsum2;
            const double d3 = gij3 * gji3 * gsum3;

            // Montgomery 4-way batched reciprocal: 1 FP64 division instead of 4.
            const double p01 = d0 * d1;
            const double p23 = d2 * d3;
            const double p0123 = p01 * p23;
            double inv0, inv1, inv2, inv3;
            if (p0123 > 1e-250 && p0123 < 1e250) {
                const double inv_all = 1.0 / p0123;
                const double inv01 = inv_all * p23;
                const double inv23 = inv_all * p01;
                inv0 = inv01 * d1;
                inv1 = inv01 * d0;
                inv2 = inv23 * d3;
                inv3 = inv23 * d2;
            } else {
                inv0 = 1.0 / d0;
                inv1 = 1.0 / d1;
                inv2 = 1.0 / d2;
                inv3 = 1.0 / d3;
            }

            const double neg_rw = -rho_weight_j;
            const double E_0 = neg_rw * inv0;
            const double U_0 = E_0 * (gsum0 + gij0) * gji0 * inv0;
            E0 += E_0; U0 += U_0; W0 += U_0 * r2_0;

            const double E_1 = neg_rw * inv1;
            const double U_1 = E_1 * (gsum1 + gij1) * gji1 * inv1;
            E1 += E_1; U1 += U_1; W1 += U_1 * r2_1;

            const double E_2 = neg_rw * inv2;
            const double U_2 = E_2 * (gsum2 + gij2) * gji2 * inv2;
            E2 += E_2; U2 += U_2; W2 += U_2 * r2_2;

            const double E_3 = neg_rw * inv3;
            const double U_3 = E_3 * (gsum3 + gij3) * gji3 * inv3;
            E3 += E_3; U3 += U_3; W3 += U_3 * r2_3;
        }
        __syncthreads();
    }

    if (a0) { U[l0] = -U0 * 1.5; W[l0] = -W0 * 1.5; E[l0] = E0 * 1.5; }
    if (a1) { U[l1] = -U1 * 1.5; W[l1] = -W1 * 1.5; E[l1] = E1 * 1.5; }
    if (a2) { U[l2] = -U2 * 1.5; W[l2] = -W2 * 1.5; E[l2] = E2 * 1.5; }
    if (a3) { U[l3] = -U3 * 1.5; W[l3] = -W3 * 1.5; E[l3] = E3 * 1.5; }
}

__global__
static void vv10_fock_eval_omega_derivative_kernel(double* __restrict__ omega, double* __restrict__ domega_drho, double* __restrict__ domega_dgamma,
                                                   const double* __restrict__ rho, const double* __restrict__ gamma, const double C_factor,
                                                   const int ngrids)
{
    setup_context();
    const int i = global_x;
    if (i >= ngrids)
        return;

    const double rho_i = rho[i];
    const double gamma_i = gamma[i];

    const double rho_1 = 1 / rho_i;
    const double rho_2 = rho_1 * rho_1;
    const double rho_4 = rho_2 * rho_2;
    const double rho_5 = rho_1 * rho_4;
    const double gamma2 = gamma_i * gamma_i;
    constexpr double four_pi_over_three = 4.0 / 3.0 * M_PI;
    const double omega2 = C_factor * gamma2 * rho_4 + four_pi_over_three * rho_i;
    const double omega1 = sqrt(omega2);
    const double omega_1 = 1 / omega1;

    omega[i] = omega1;
    domega_drho[i] = 0.5 * (four_pi_over_three - 4 * C_factor * gamma2 * rho_5) * omega_1;
    domega_dgamma[i] = C_factor * gamma_i * rho_4 * omega_1;
}

__global__
static void vv10_grad_eval_E_grid_response_offdiagonal_kernel(double* __restrict__ Egr,
                                                              const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
                                                              const double* __restrict__ omega, const double* __restrict__ kappa,
                                                              const int* __restrict__ grid_associated_atom, const int* __restrict__ grid_offsets_of_atom,
                                                              const int natoms, const int i_grid_begin, const int ngrids)
{
    setup_context();
    const int B_atom = blockIdx_y;
    if (B_atom >= natoms)
        return;

    DECLARE_SHARED(double3, shared_omega_kappa_rhow_j, [NG_PER_BLOCK]);
    DECLARE_SHARED(double3, shared_r_j, [NG_PER_BLOCK]);
    DECLARE_SHARED(int, block_has_active);

    const int u0 = blockIdx_x * (NG_PER_BLOCK * VV10_ROWS_PER_THREAD) + threadIdx_x;
    const int u1 = u0 + NG_PER_BLOCK;
    const int u2 = u0 + NG_PER_BLOCK * 2;
    const int u3 = u0 + NG_PER_BLOCK * 3;

    const bool in0 = u0 < ngrids;
    const bool in1 = u1 < ngrids;
    const bool in2 = u2 < ngrids;
    const bool in3 = u3 < ngrids;

    const int i0 = u0 + i_grid_begin;
    const int i1 = u1 + i_grid_begin;
    const int i2 = u2 + i_grid_begin;
    const int i3 = u3 + i_grid_begin;

    const int atm0 = in0 ? grid_associated_atom[i0] : -1;
    const int atm1 = in1 ? grid_associated_atom[i1] : -1;
    const int atm2 = in2 ? grid_associated_atom[i2] : -1;
    const int atm3 = in3 ? grid_associated_atom[i3] : -1;

    const bool a0 = in0 && (atm0 >= 0) && (atm0 != B_atom);
    const bool a1 = in1 && (atm1 >= 0) && (atm1 != B_atom);
    const bool a2 = in2 && (atm2 >= 0) && (atm2 != B_atom);
    const bool a3 = in3 && (atm3 >= 0) && (atm3 != B_atom);

    if (threadIdx_x == 0) {
        block_has_active = 0;
    }
    __syncthreads();
    if (a0 || a1 || a2 || a3) {
        block_has_active = 1;
    }
    __syncthreads();

    const size_t base_out = (size_t)B_atom * 3 * ngrids;
    if (!block_has_active) {
        if (in0) { Egr[base_out + u0] = 0.0; Egr[base_out + ngrids + u0] = 0.0; Egr[base_out + 2 * ngrids + u0] = 0.0; }
        if (in1) { Egr[base_out + u1] = 0.0; Egr[base_out + ngrids + u1] = 0.0; Egr[base_out + 2 * ngrids + u1] = 0.0; }
        if (in2) { Egr[base_out + u2] = 0.0; Egr[base_out + ngrids + u2] = 0.0; Egr[base_out + 2 * ngrids + u2] = 0.0; }
        if (in3) { Egr[base_out + u3] = 0.0; Egr[base_out + ngrids + u3] = 0.0; Egr[base_out + 2 * ngrids + u3] = 0.0; }
        return;
    }

    double omega0 = 1.0, kappa0 = 1.0, rx0 = 0.0, ry0 = 0.0, rz0 = 0.0;
    double omega1 = 1.0, kappa1 = 1.0, rx1 = 0.0, ry1 = 0.0, rz1 = 0.0;
    double omega2 = 1.0, kappa2 = 1.0, rx2 = 0.0, ry2 = 0.0, rz2 = 0.0;
    double omega3 = 1.0, kappa3 = 1.0, rx3 = 0.0, ry3 = 0.0, rz3 = 0.0;
    if (a0) { omega0 = omega[i0]; kappa0 = kappa[i0]; rx0 = grid_coord[i0 * 3 + 0]; ry0 = grid_coord[i0 * 3 + 1]; rz0 = grid_coord[i0 * 3 + 2]; }
    if (a1) { omega1 = omega[i1]; kappa1 = kappa[i1]; rx1 = grid_coord[i1 * 3 + 0]; ry1 = grid_coord[i1 * 3 + 1]; rz1 = grid_coord[i1 * 3 + 2]; }
    if (a2) { omega2 = omega[i2]; kappa2 = kappa[i2]; rx2 = grid_coord[i2 * 3 + 0]; ry2 = grid_coord[i2 * 3 + 1]; rz2 = grid_coord[i2 * 3 + 2]; }
    if (a3) { omega3 = omega[i3]; kappa3 = kappa[i3]; rx3 = grid_coord[i3 * 3 + 0]; ry3 = grid_coord[i3 * 3 + 1]; rz3 = grid_coord[i3 * 3 + 2]; }

    double ex0 = 0.0, ey0 = 0.0, ez0 = 0.0;
    double ex1 = 0.0, ey1 = 0.0, ez1 = 0.0;
    double ex2 = 0.0, ey2 = 0.0, ez2 = 0.0;
    double ex3 = 0.0, ey3 = 0.0, ez3 = 0.0;

    const int j_B_atom_start = grid_offsets_of_atom[B_atom];
    const int j_B_atom_end = grid_offsets_of_atom[B_atom + 1];

    for (int j_off = j_B_atom_start; j_off < j_B_atom_end; j_off += NG_PER_BLOCK) {
        const int j = j_off + threadIdx_x;
        if (j < j_B_atom_end) {
            shared_omega_kappa_rhow_j[threadIdx_x].x = omega[j];
            shared_omega_kappa_rhow_j[threadIdx_x].y = kappa[j];
            shared_omega_kappa_rhow_j[threadIdx_x].z = rho_weight[j];
            shared_r_j[threadIdx_x].x = grid_coord[j * 3 + 0];
            shared_r_j[threadIdx_x].y = grid_coord[j * 3 + 1];
            shared_r_j[threadIdx_x].z = grid_coord[j * 3 + 2];
        }
        __syncthreads();

        const int j_bound = min(NG_PER_BLOCK, j_B_atom_end - j_off);
        for (int jb = 0; jb < j_bound; jb++) {
            const double omega_j = shared_omega_kappa_rhow_j[jb].x;
            const double kappa_j = shared_omega_kappa_rhow_j[jb].y;
            const double neg_rw = -shared_omega_kappa_rhow_j[jb].z;
            const double rjx = shared_r_j[jb].x;
            const double rjy = shared_r_j[jb].y;
            const double rjz = shared_r_j[jb].z;

            const double dx0 = rx0 - rjx, dy0 = ry0 - rjy, dz0 = rz0 - rjz;
            const double dx1 = rx1 - rjx, dy1 = ry1 - rjy, dz1 = rz1 - rjz;
            const double dx2 = rx2 - rjx, dy2 = ry2 - rjy, dz2 = rz2 - rjz;
            const double dx3 = rx3 - rjx, dy3 = ry3 - rjy, dz3 = rz3 - rjz;

            const double r2_0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
            const double r2_1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
            const double r2_2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
            const double r2_3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3;

            const double gij0 = omega0 * r2_0 + kappa0, gji0 = omega_j * r2_0 + kappa_j, gsum0 = gij0 + gji0;
            const double gij1 = omega1 * r2_1 + kappa1, gji1 = omega_j * r2_1 + kappa_j, gsum1 = gij1 + gji1;
            const double gij2 = omega2 * r2_2 + kappa2, gji2 = omega_j * r2_2 + kappa_j, gsum2 = gij2 + gji2;
            const double gij3 = omega3 * r2_3 + kappa3, gji3 = omega_j * r2_3 + kappa_j, gsum3 = gij3 + gji3;

            const double d0 = gij0 * gji0 * gsum0;
            const double d1 = gij1 * gji1 * gsum1;
            const double d2 = gij2 * gji2 * gsum2;
            const double d3 = gij3 * gji3 * gsum3;

            const double p01 = d0 * d1;
            const double p23 = d2 * d3;
            const double p0123 = p01 * p23;
            double inv0, inv1, inv2, inv3;
            if (p0123 > 1e-250 && p0123 < 1e250) {
                const double inv_all = 1.0 / p0123;
                const double inv01 = inv_all * p23;
                const double inv23 = inv_all * p01;
                inv0 = inv01 * d1;
                inv1 = inv01 * d0;
                inv2 = inv23 * d3;
                inv3 = inv23 * d2;
            } else {
                inv0 = 1.0 / d0;
                inv1 = 1.0 / d1;
                inv2 = 1.0 / d2;
                inv3 = 1.0 / d3;
            }

            const double e0 = (neg_rw * inv0) * (omega0 * gji0 * gsum0 + omega_j * gij0 * gsum0 + (omega0 + omega_j) * gij0 * gji0) * inv0;
            ex0 += e0 * dx0; ey0 += e0 * dy0; ez0 += e0 * dz0;

            const double e1 = (neg_rw * inv1) * (omega1 * gji1 * gsum1 + omega_j * gij1 * gsum1 + (omega1 + omega_j) * gij1 * gji1) * inv1;
            ex1 += e1 * dx1; ey1 += e1 * dy1; ez1 += e1 * dz1;

            const double e2 = (neg_rw * inv2) * (omega2 * gji2 * gsum2 + omega_j * gij2 * gsum2 + (omega2 + omega_j) * gij2 * gji2) * inv2;
            ex2 += e2 * dx2; ey2 += e2 * dy2; ez2 += e2 * dz2;

            const double e3 = (neg_rw * inv3) * (omega3 * gji3 * gsum3 + omega_j * gij3 * gsum3 + (omega3 + omega_j) * gij3 * gji3) * inv3;
            ex3 += e3 * dx3; ey3 += e3 * dy3; ez3 += e3 * dz3;
        }
        __syncthreads();
    }

    if (in0) {
        const double s = a0 ? 1.5 : 0.0;
        Egr[base_out + u0] = s * ex0; Egr[base_out + ngrids + u0] = s * ey0; Egr[base_out + 2 * ngrids + u0] = s * ez0;
    }
    if (in1) {
        const double s = a1 ? 1.5 : 0.0;
        Egr[base_out + u1] = s * ex1; Egr[base_out + ngrids + u1] = s * ey1; Egr[base_out + 2 * ngrids + u1] = s * ez1;
    }
    if (in2) {
        const double s = a2 ? 1.5 : 0.0;
        Egr[base_out + u2] = s * ex2; Egr[base_out + ngrids + u2] = s * ey2; Egr[base_out + 2 * ngrids + u2] = s * ez2;
    }
    if (in3) {
        const double s = a3 ? 1.5 : 0.0;
        Egr[base_out + u3] = s * ex3; Egr[base_out + ngrids + u3] = s * ey3; Egr[base_out + 2 * ngrids + u3] = s * ez3;
    }
}

__global__
static void vv10_hess_eval_UWABCE_kernel(double* __restrict__ U, double* __restrict__ W, double* __restrict__ A, double* __restrict__ B, double* __restrict__ C, double* __restrict__ E,
                                         const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
                                         const double* __restrict__ omega, const double* __restrict__ kappa,
                                         const int ngrids)
{
    setup_context();
    const int i = global_x;
    if (i >= ngrids)
        return;

    const double omega_i = omega[i];
    const double kappa_i = kappa[i];
    const double3 r_i = { grid_coord[i * 3 + 0], grid_coord[i * 3 + 1], grid_coord[i * 3 + 2] };

    double U_i = 0;
    double W_i = 0;
    double A_i = 0;
    double B_i = 0;
    double C_i = 0;
    double E_i = 0;

    for (int j = 0; j < ngrids; j++) {
        const double omega_j = omega[j];
        const double kappa_j = kappa[j];
        const double3 r_j = { grid_coord[j * 3 + 0], grid_coord[j * 3 + 1], grid_coord[j * 3 + 2] };
        const double rho_weight_j = rho_weight[j];

        const double r_ij2 = (r_i.x - r_j.x) * (r_i.x - r_j.x) + (r_i.y - r_j.y) * (r_i.y - r_j.y) + (r_i.z - r_j.z) * (r_i.z - r_j.z);
        const double g_ij = omega_i * r_ij2 + kappa_i;
        const double g_ji = omega_j * r_ij2 + kappa_j;
        const double g_sum = g_ij + g_ji;
        const double g_ij_ji_sum_1 = 1 / (g_ij * g_ji * g_sum);
        const double Phi_ij = -g_ij_ji_sum_1; // Prefactor of 1.5 is applied later
        const double g_ij_sum_1 = g_ji * g_ij_ji_sum_1;

        const double E_ij = rho_weight_j * Phi_ij;
        const double U_ij = E_ij * (g_ij + g_sum) * g_ij_sum_1;
        const double W_ij = U_ij * r_ij2;
        const double A_ij = E_ij * (g_ij * g_ij + g_ij * g_sum + g_sum * g_sum) * g_ij_sum_1 * g_ij_sum_1;
        const double B_ij = A_ij * r_ij2;
        const double C_ij = B_ij * r_ij2;

        U_i += U_ij;
        W_i += W_ij;
        A_i += A_ij;
        B_i += B_ij;
        C_i += C_ij;
        E_i += E_ij;
    }

    U[i] = -1.5 * U_i;
    W[i] = -1.5 * W_i;
    A[i] = (1.5 * 2) * A_i;
    B[i] = (1.5 * 2) * B_i;
    C[i] = (1.5 * 2) * C_i;
    E[i] = 1.5 * E_i;
}

__global__
static void vv10_hess_eval_omega_derivative_kernel(double* __restrict__ omega, double* __restrict__ domega_drho, double* __restrict__ domega_dgamma,
                                                   double* __restrict__ d2omega_drho2, double* __restrict__ d2omega_dgamma2, double* __restrict__ d2omega_drho_dgamma,
                                                   const double* __restrict__ rho, const double* __restrict__ gamma, const double C_factor,
                                                   const int ngrids)
{
    setup_context();
    const int i = global_x;
    if (i >= ngrids)
        return;

    const double rho_i = rho[i];
    const double gamma_i = gamma[i];

    const double rho_1 = 1 / rho_i;
    const double rho_2 = rho_1 * rho_1;
    const double rho_3 = rho_1 * rho_2;
    const double rho_4 = rho_2 * rho_2;
    const double rho_5 = rho_1 * rho_4;
    const double gamma2 = gamma_i * gamma_i;
    constexpr double four_pi_over_three = 4.0 / 3.0 * M_PI;
    const double omega2 = C_factor * gamma2 * rho_4 + four_pi_over_three * rho_i;
    const double omega1 = sqrt(omega2);
    const double omega_1 = 1 / omega1;

    omega[i] = omega1;
    domega_drho[i] = 0.5 * (four_pi_over_three - 4 * C_factor * gamma2 * rho_5) * omega_1;
    domega_dgamma[i] = C_factor * gamma_i * rho_4 * omega_1;

    const double omega_3 = omega_1 / omega2;
    d2omega_drho2[i] = (-0.25 * four_pi_over_three * four_pi_over_three
                        + 12 * four_pi_over_three * C_factor * gamma2 * rho_5
                        + 6 * C_factor * C_factor * gamma2 * gamma2 * rho_5 * rho_5) * omega_3;
    d2omega_dgamma2[i] = four_pi_over_three * C_factor * rho_3 * omega_3;
    d2omega_drho_dgamma[i] = -C_factor * gamma_i * (4.5 * four_pi_over_three * rho_4
                                                    + 2 * C_factor * gamma2 * rho_4 * rho_5) * omega_3;
}

template <int n_trial_per_thread>
__global__
static void vv10_hess_eval_f_t_offdiagonal_kernel(double* __restrict__ f_rho_t, double* __restrict__ f_gamma_t,
                                                  const double* __restrict__ grid_coord, const double* __restrict__ grid_weight,
                                                  const double* __restrict__ rho, const double* __restrict__ omega, const double* __restrict__ kappa,
                                                  const double* __restrict__ domega_drho, const double* __restrict__ domega_dgamma, const double* __restrict__ dkappa_drho,
                                                  const double* __restrict__ rho_t, const double* __restrict__ gamma_t,
                                                  const int ngrids, const int ntrial)
{
    setup_context();
    const int i = global_x;
    const int i_trial_start = global_y * n_trial_per_thread;
    if (i >= ngrids || i_trial_start >= ntrial)
        return;

    const double omega_i = omega[i];
    const double kappa_i = kappa[i];
    const double3 r_i = { grid_coord[i * 3 + 0], grid_coord[i * 3 + 1], grid_coord[i * 3 + 2] };

    const double rho_i = rho[i];
    const double domega_drho_i = domega_drho[i];
    const double domega_dgamma_i = domega_dgamma[i];
    const double dkappa_drho_i = dkappa_drho[i];

    double f_rho_t_i[n_trial_per_thread] {0};
    double f_gamma_t_i[n_trial_per_thread] {0};
    // #pragma unroll
    // for (int i_trial = 0; i_trial < n_trial_per_thread; i_trial++) {
    //     f_rho_t_i  [i_trial] = 0;
    //     f_gamma_t_i[i_trial] = 0;
    // }

    for (int j = 0; j < ngrids; j++) {
        const double omega_j = omega[j];
        const double kappa_j = kappa[j];
        const double3 r_j = { grid_coord[j * 3 + 0], grid_coord[j * 3 + 1], grid_coord[j * 3 + 2] };
        const double rho_j = rho[j];

        const double domega_drho_j = domega_drho[j];
        const double domega_dgamma_j = domega_dgamma[j];
        const double dkappa_drho_j = dkappa_drho[j];

        const double r_ij2 = (r_i.x - r_j.x) * (r_i.x - r_j.x) + (r_i.y - r_j.y) * (r_i.y - r_j.y) + (r_i.z - r_j.z) * (r_i.z - r_j.z);
        const double g_ij = omega_i * r_ij2 + kappa_i;
        const double g_ji = omega_j * r_ij2 + kappa_j;
        const double g_sum = g_ij + g_ji;
        const double g_ij_ji_sum_1 = 1 / (g_ij * g_ji * g_sum);
        const double Phi_ij = -g_ij_ji_sum_1; // Prefactor of 1.5 is applied later
        const double g_ij_ji_1 = g_sum * g_ij_ji_sum_1;
        const double g_ij_1 = g_ji * g_ij_ji_1;
        const double g_ji_1 = g_ij * g_ij_ji_1;
        const double g_sum_1 = g_ij * g_ji * g_ij_ji_sum_1;

        const double rho_dgdrho_i = rho_i * (r_ij2 * domega_drho_i + dkappa_drho_i);
        const double rho_dgdrho_j = rho_j * (r_ij2 * domega_drho_j + dkappa_drho_j);
        const double d2Phi_dgij_dgji_over_Phi = 2 * (g_sum_1 * g_sum_1 + g_ij_ji_1);

        const double f_rho_rho_ij = Phi_ij * (rho_dgdrho_i * rho_dgdrho_j * d2Phi_dgij_dgji_over_Phi
                                              - rho_dgdrho_i * (g_sum_1 + g_ij_1)
                                              - rho_dgdrho_j * (g_sum_1 + g_ji_1) + 1);
        const double rho_domegadgamma_i_rij2 = rho_i * domega_dgamma_i * r_ij2;
        const double f_gamma_rho_ij = rho_domegadgamma_i_rij2 * Phi_ij * (rho_dgdrho_j * d2Phi_dgij_dgji_over_Phi - (g_sum_1 + g_ij_1));
        const double rho_domegadgamma_j_rij2 = rho_j * domega_dgamma_j * r_ij2;
        const double f_rho_gamma_ij = rho_domegadgamma_j_rij2 * Phi_ij * (rho_dgdrho_i * d2Phi_dgij_dgji_over_Phi - (g_sum_1 + g_ji_1));
        const double f_gamma_gamma_ij = rho_domegadgamma_i_rij2 * rho_domegadgamma_j_rij2 * Phi_ij * d2Phi_dgij_dgji_over_Phi;

        const double weight_j = grid_weight[j];

        #pragma unroll
        for (int i_trial = 0; i_trial < n_trial_per_thread; i_trial++) {
            if (i_trial + i_trial_start >= ntrial) continue;
            const double   rho_t_j =   rho_t[(i_trial + i_trial_start) * ngrids + j];
            const double gamma_t_j = gamma_t[(i_trial + i_trial_start) * ngrids + j];
            f_rho_t_i  [i_trial] += weight_j * (  f_rho_rho_ij * rho_t_j +   f_rho_gamma_ij * gamma_t_j);
            f_gamma_t_i[i_trial] += weight_j * (f_gamma_rho_ij * rho_t_j + f_gamma_gamma_ij * gamma_t_j);
        }
    }

    #pragma unroll
    for (int i_trial = 0; i_trial < n_trial_per_thread; i_trial++) {
        if (i_trial + i_trial_start >= ntrial) continue;
        f_rho_t  [(i_trial + i_trial_start) * ngrids + i] = 1.5 * f_rho_t_i  [i_trial];
        f_gamma_t[(i_trial + i_trial_start) * ngrids + i] = 1.5 * f_gamma_t_i[i_trial];
    }
}

__global__
static void vv10_hess_eval_f_t_diagonal_kernel(double* __restrict__ f_rho_t, double* __restrict__ f_gamma_t,
                                               const double* __restrict__ rho,
                                               const double* __restrict__ U, const double* __restrict__ W, const double* __restrict__ A, const double* __restrict__ B, const double* __restrict__ C,
                                               const double* __restrict__ domega_drho, const double* __restrict__ domega_dgamma, const double* __restrict__ dkappa_drho,
                                               const double* __restrict__ d2omega_drho2, const double* __restrict__ d2omega_dgamma2, const double* __restrict__ d2omega_drho_dgamma, const double* __restrict__ d2kappa_drho2,
                                               const double* __restrict__ rho_t, const double* __restrict__ gamma_t,
                                               const int ngrids, const int ntrial)
{
    setup_context();
    const int i = global_x;
    if (i >= ngrids)
        return;

    const double rho_i = rho[i];
    const double domega_drho_i = domega_drho[i];
    const double domega_dgamma_i = domega_dgamma[i];
    const double dkappa_drho_i = dkappa_drho[i];

    const double U_i = U[i];
    const double W_i = W[i];
    const double A_i = A[i];
    const double B_i = B[i];
    const double C_i = C[i];
    const double d2omega_drho2_i = d2omega_drho2[i];
    const double d2omega_dgamma2_i = d2omega_dgamma2[i];
    const double d2omega_drho_dgamma_i = d2omega_drho_dgamma[i];
    const double d2kappa_drho2_i = d2kappa_drho2[i];

    const double f_rho_rho_ii = 2 * domega_drho_i * W_i + 2 * dkappa_drho_i * U_i
                                + rho_i * (d2omega_drho2_i * W_i + d2kappa_drho2_i * U_i + dkappa_drho_i * dkappa_drho_i * A_i
                                           + domega_drho_i * domega_drho_i * C_i + 2 * domega_drho_i * dkappa_drho_i * B_i);
    const double f_gamma_rho_ii = domega_dgamma_i * W_i + rho_i * (d2omega_drho_dgamma_i * W_i
                                                                   + domega_dgamma_i * (dkappa_drho_i * B_i + domega_drho_i * C_i));
    const double f_rho_gamma_ii = f_gamma_rho_ii;
    const double f_gamma_gamma_ii = rho_i * (d2omega_dgamma2_i * W_i + domega_dgamma_i * domega_dgamma_i * C_i);

    for (int i_trial = 0; i_trial < ntrial; i_trial++) {
        const double rho_t_i   =   rho_t[i_trial * ngrids + i];
        const double gamma_t_i = gamma_t[i_trial * ngrids + i];

        f_rho_t  [i_trial * ngrids + i] += (  f_rho_rho_ii * rho_t_i +   f_rho_gamma_ii * gamma_t_i);
        f_gamma_t[i_trial * ngrids + i] += (f_gamma_rho_ii * rho_t_i + f_gamma_gamma_ii * gamma_t_i);
    }
}

__global__
static void vv10_hess_eval_EUW_grid_response_offdiagonal_kernel(double* __restrict__ Egr, double* __restrict__ Ugr, double* __restrict__ Wgr,
                                                                const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
                                                                const double* __restrict__ omega, const double* __restrict__ kappa,
                                                                const int* __restrict__ grid_associated_atom, const int* __restrict__ grid_offsets_of_atom,
                                                                const int ngrids, const int natoms)
{
    setup_context();
    const int i = global_x;
    const int B_atom = blockIdx_y;
    if (i >= ngrids || B_atom >= natoms)
        return;
    const int i_associated_atom = grid_associated_atom[i];
    if (i_associated_atom < 0 || i_associated_atom == B_atom) {
        Egr[B_atom * 3 * ngrids + 0 * ngrids + i] = 0;
        Egr[B_atom * 3 * ngrids + 1 * ngrids + i] = 0;
        Egr[B_atom * 3 * ngrids + 2 * ngrids + i] = 0;
        Ugr[B_atom * 3 * ngrids + 0 * ngrids + i] = 0;
        Ugr[B_atom * 3 * ngrids + 1 * ngrids + i] = 0;
        Ugr[B_atom * 3 * ngrids + 2 * ngrids + i] = 0;
        Wgr[B_atom * 3 * ngrids + 0 * ngrids + i] = 0;
        Wgr[B_atom * 3 * ngrids + 1 * ngrids + i] = 0;
        Wgr[B_atom * 3 * ngrids + 2 * ngrids + i] = 0;
        return;
    }

    const double omega_i = omega[i];
    const double kappa_i = kappa[i];
    const double3 r_i = { grid_coord[i * 3 + 0], grid_coord[i * 3 + 1], grid_coord[i * 3 + 2] };

    double3 Egr_i = { 0, 0, 0 };
    double3 Ugr_i = { 0, 0, 0 };
    double3 Wgr_i = { 0, 0, 0 };

    const int j_B_atom_start = grid_offsets_of_atom[B_atom];
    const int j_B_atom_end = grid_offsets_of_atom[B_atom + 1];

    for (int j = j_B_atom_start; j < j_B_atom_end; j++) {
        const double omega_j = omega[j];
        const double kappa_j = kappa[j];
        const double3 r_j = { grid_coord[j * 3 + 0], grid_coord[j * 3 + 1], grid_coord[j * 3 + 2] };
        const double rho_weight_j = rho_weight[j];

        const double3 r_ji = { r_j.x - r_i.x, r_j.y - r_i.y, r_j.z - r_i.z };
        const double r_ij2 = r_ji.x * r_ji.x + r_ji.y * r_ji.y + r_ji.z * r_ji.z;
        const double g_ij = omega_i * r_ij2 + kappa_i;
        const double g_ji = omega_j * r_ij2 + kappa_j;
        const double g_sum = g_ij + g_ji;
        const double g_ij_ji_sum_1 = 1 / (g_ij * g_ji * g_sum);
        const double Phi_ij = -g_ij_ji_sum_1; // Prefactor of 1.5 is applied later
        const double g_ij_ji_1 = g_sum * g_ij_ji_sum_1;
        const double g_ij_1 = g_ji * g_ij_ji_1;
        const double g_ji_1 = g_ij * g_ij_ji_1;
        const double g_sum_1 = g_ij * g_ji * g_ij_ji_sum_1;

        const double E_ij = rho_weight_j * Phi_ij;
        const double dPhi_drj_over_Phi = omega_i * g_ij_1 + omega_j * g_ji_1 + (omega_i + omega_j) * g_sum_1;
        const double d2Phi_dgij_drj_over_Phi = omega_i * g_ij_1 * g_ij_1 + (omega_i + omega_j) * g_sum_1 * g_sum_1;
        const double dPhi_dgij_over_Phi = g_sum_1 + g_ij_1;

        const double Egr_ij = E_ij * dPhi_drj_over_Phi;
        const double Ugr_ij = E_ij * (dPhi_drj_over_Phi * dPhi_dgij_over_Phi + d2Phi_dgij_drj_over_Phi);
        const double Wgr_ij = E_ij * (r_ij2 * (dPhi_drj_over_Phi * dPhi_dgij_over_Phi + d2Phi_dgij_drj_over_Phi) - dPhi_dgij_over_Phi);

        Egr_i.x += Egr_ij * r_ji.x;
        Egr_i.y += Egr_ij * r_ji.y;
        Egr_i.z += Egr_ij * r_ji.z;
        Ugr_i.x += Ugr_ij * r_ji.x;
        Ugr_i.y += Ugr_ij * r_ji.y;
        Ugr_i.z += Ugr_ij * r_ji.z;
        Wgr_i.x += Wgr_ij * r_ji.x;
        Wgr_i.y += Wgr_ij * r_ji.y;
        Wgr_i.z += Wgr_ij * r_ji.z;
    }

    // Factor of \pm 2 from Egr,Ugr,Wgr definition, 1.5 from phi definiton
    Egr[B_atom * 3 * ngrids + 0 * ngrids + i] = -(2 * 1.5) * Egr_i.x;
    Egr[B_atom * 3 * ngrids + 1 * ngrids + i] = -(2 * 1.5) * Egr_i.y;
    Egr[B_atom * 3 * ngrids + 2 * ngrids + i] = -(2 * 1.5) * Egr_i.z;
    Ugr[B_atom * 3 * ngrids + 0 * ngrids + i] =  (2 * 1.5) * Ugr_i.x;
    Ugr[B_atom * 3 * ngrids + 1 * ngrids + i] =  (2 * 1.5) * Ugr_i.y;
    Ugr[B_atom * 3 * ngrids + 2 * ngrids + i] =  (2 * 1.5) * Ugr_i.z;
    Wgr[B_atom * 3 * ngrids + 0 * ngrids + i] =  (2 * 1.5) * Wgr_i.x;
    Wgr[B_atom * 3 * ngrids + 1 * ngrids + i] =  (2 * 1.5) * Wgr_i.y;
    Wgr[B_atom * 3 * ngrids + 2 * ngrids + i] =  (2 * 1.5) * Wgr_i.z;
}

template <int n_derivative_per_thread>
__global__
static void vv10_hess_eval_EUW_with_weight1_kernel(double* __restrict__ Ew, double* __restrict__ Uw, double* __restrict__ Ww,
                                                   const double* __restrict__ grid_coord, const double* __restrict__ grid_weight1,
                                                   const double* __restrict__ rho, const double* __restrict__ omega, const double* __restrict__ kappa,
                                                   const int ngrids, const int nderivative)
{
    setup_context();
    const int i = global_x;
    const int i_derivative_start = global_y * n_derivative_per_thread;
    if (i >= ngrids || i_derivative_start >= nderivative)
        return;

    const double omega_i = omega[i];
    const double kappa_i = kappa[i];
    const double3 r_i = { grid_coord[i * 3 + 0], grid_coord[i * 3 + 1], grid_coord[i * 3 + 2] };

    double Ew_i[n_derivative_per_thread] {0};
    double Uw_i[n_derivative_per_thread] {0};
    double Ww_i[n_derivative_per_thread] {0};

    for (int j = 0; j < ngrids; j++) {
        const double omega_j = omega[j];
        const double kappa_j = kappa[j];
        const double3 r_j = { grid_coord[j * 3 + 0], grid_coord[j * 3 + 1], grid_coord[j * 3 + 2] };
        const double rho_j = rho[j];

        const double r_ij2 = (r_i.x - r_j.x) * (r_i.x - r_j.x) + (r_i.y - r_j.y) * (r_i.y - r_j.y) + (r_i.z - r_j.z) * (r_i.z - r_j.z);
        const double g_ij = omega_i * r_ij2 + kappa_i;
        const double g_ji = omega_j * r_ij2 + kappa_j;
        const double g_sum = g_ij + g_ji;
        const double g_ij_ji_sum_1 = 1 / (g_ij * g_ji * g_sum);
        const double Phi_ij = -g_ij_ji_sum_1; // Prefactor of 1.5 is applied later

        const double E_ij = rho_j * Phi_ij;
        const double U_ij = E_ij * (g_sum + g_ij) * g_ji * g_ij_ji_sum_1;
        const double W_ij = U_ij * r_ij2;

        #pragma unroll
        for (int i_derivative = 0; i_derivative < n_derivative_per_thread; i_derivative++) {
            if (i_derivative + i_derivative_start >= nderivative) continue;
            const double weight_j = grid_weight1[(i_derivative + i_derivative_start) * ngrids + j];
            Ew_i[i_derivative] += weight_j * E_ij;
            Uw_i[i_derivative] += weight_j * U_ij;
            Ww_i[i_derivative] += weight_j * W_ij;
        }
    }

    #pragma unroll
    for (int i_derivative = 0; i_derivative < n_derivative_per_thread; i_derivative++) {
        if (i_derivative + i_derivative_start >= nderivative) continue;
        Ew[(i_derivative + i_derivative_start) * ngrids + i] =  1.5 * Ew_i[i_derivative];
        Uw[(i_derivative + i_derivative_start) * ngrids + i] = -1.5 * Uw_i[i_derivative];
        Ww[(i_derivative + i_derivative_start) * ngrids + i] = -1.5 * Ww_i[i_derivative];
    }
}

__global__
static void vv10_hess_eval_D_B_in_double_grid_response_offdiagonal_kernel(double* __restrict__ D_B,
                                                                          const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
                                                                          const double* __restrict__ omega, const double* __restrict__ kappa,
                                                                          const int* __restrict__ grid_associated_atom, const int* __restrict__ grid_offsets_of_atom,
                                                                          const int ngrids, const int natoms)
{
    setup_context();
    const int i = global_x;
    const int B_atom = blockIdx_y;
    if (i >= ngrids || B_atom >= natoms)
        return;
    const int i_associated_atom = grid_associated_atom[i];
    if (i_associated_atom < 0 || i_associated_atom == B_atom) {
        D_B[B_atom * 9 * ngrids + 0 * ngrids + i] = 0;
        D_B[B_atom * 9 * ngrids + 1 * ngrids + i] = 0;
        D_B[B_atom * 9 * ngrids + 2 * ngrids + i] = 0;
        D_B[B_atom * 9 * ngrids + 3 * ngrids + i] = 0;
        D_B[B_atom * 9 * ngrids + 4 * ngrids + i] = 0;
        D_B[B_atom * 9 * ngrids + 5 * ngrids + i] = 0;
        D_B[B_atom * 9 * ngrids + 6 * ngrids + i] = 0;
        D_B[B_atom * 9 * ngrids + 7 * ngrids + i] = 0;
        D_B[B_atom * 9 * ngrids + 8 * ngrids + i] = 0;
        return;
    }

    const double omega_i = omega[i];
    const double kappa_i = kappa[i];
    const double3 r_i = { grid_coord[i * 3 + 0], grid_coord[i * 3 + 1], grid_coord[i * 3 + 2] };

    double D_B_i[9] { 0,0,0, 0,0,0, 0,0,0, };

    const int j_B_atom_start = grid_offsets_of_atom[B_atom];
    const int j_B_atom_end = grid_offsets_of_atom[B_atom + 1];

    for (int j = j_B_atom_start; j < j_B_atom_end; j++) {
        const double omega_j = omega[j];
        const double kappa_j = kappa[j];
        const double3 r_j = { grid_coord[j * 3 + 0], grid_coord[j * 3 + 1], grid_coord[j * 3 + 2] };
        const double rho_weight_j = rho_weight[j];


        const double3 r_ji = { r_j.x - r_i.x, r_j.y - r_i.y, r_j.z - r_i.z };
        const double r_ij2 = r_ji.x * r_ji.x + r_ji.y * r_ji.y + r_ji.z * r_ji.z;
        const double g_ij = omega_i * r_ij2 + kappa_i;
        const double g_ji = omega_j * r_ij2 + kappa_j;
        const double g_sum = g_ij + g_ji;
        const double g_ij_ji_sum_1 = 1 / (g_ij * g_ji * g_sum);
        const double Phi_ij = -g_ij_ji_sum_1; // Prefactor of 1.5 is applied later

        const double g_ij_ji_1 = g_sum * g_ij_ji_sum_1;
        const double g_ij_1 = g_ji * g_ij_ji_1;
        const double g_ji_1 = g_ij * g_ij_ji_1;
        const double g_sum_1 = g_ij * g_ji * g_ij_ji_sum_1;

        const double omega_i_over_g_ij = omega_i * g_ij_1;
        const double omega_j_over_g_ji = omega_j * g_ji_1;
        const double omega_sum_over_g_sum = (omega_i + omega_j) * g_sum_1;
        const double omega_over_g_three_term_sum = omega_i_over_g_ij + omega_j_over_g_ji + omega_sum_over_g_sum;

        const double E_ij = rho_weight_j * Phi_ij;
        const double outer_product_prefactor = 2 * E_ij * (
            omega_over_g_three_term_sum * omega_over_g_three_term_sum
            + omega_i_over_g_ij * omega_i_over_g_ij
            + omega_j_over_g_ji * omega_j_over_g_ji
            + omega_sum_over_g_sum * omega_sum_over_g_sum
        );
        const double identity_prefactor = -E_ij * omega_over_g_three_term_sum;

        D_B_i[0] += outer_product_prefactor * r_ji.x * r_ji.x + identity_prefactor;
        D_B_i[1] += outer_product_prefactor * r_ji.x * r_ji.y;
        D_B_i[2] += outer_product_prefactor * r_ji.x * r_ji.z;
        D_B_i[3] += outer_product_prefactor * r_ji.y * r_ji.x;
        D_B_i[4] += outer_product_prefactor * r_ji.y * r_ji.y + identity_prefactor;
        D_B_i[5] += outer_product_prefactor * r_ji.y * r_ji.z;
        D_B_i[6] += outer_product_prefactor * r_ji.z * r_ji.x;
        D_B_i[7] += outer_product_prefactor * r_ji.z * r_ji.y;
        D_B_i[8] += outer_product_prefactor * r_ji.z * r_ji.z + identity_prefactor;
    }

    // Factor of 2 from D_B definition, 1.5 from phi definiton
    D_B[B_atom * 9 * ngrids + 0 * ngrids + i] = -(2 * 1.5) * D_B_i[0];
    D_B[B_atom * 9 * ngrids + 1 * ngrids + i] = -(2 * 1.5) * D_B_i[1];
    D_B[B_atom * 9 * ngrids + 2 * ngrids + i] = -(2 * 1.5) * D_B_i[2];
    D_B[B_atom * 9 * ngrids + 3 * ngrids + i] = -(2 * 1.5) * D_B_i[3];
    D_B[B_atom * 9 * ngrids + 4 * ngrids + i] = -(2 * 1.5) * D_B_i[4];
    D_B[B_atom * 9 * ngrids + 5 * ngrids + i] = -(2 * 1.5) * D_B_i[5];
    D_B[B_atom * 9 * ngrids + 6 * ngrids + i] = -(2 * 1.5) * D_B_i[6];
    D_B[B_atom * 9 * ngrids + 7 * ngrids + i] = -(2 * 1.5) * D_B_i[7];
    D_B[B_atom * 9 * ngrids + 8 * ngrids + i] = -(2 * 1.5) * D_B_i[8];
}

extern "C" {
__host__
int VXC_vv10nlc_fock_eval_UWE_range(double* U, double* W, double* E,
                                    const double* grid_coord, const double* rho_weight,
                                    const double* omega, const double* kappa,
                                    const int ngrids, const int i_begin, const int i_count,
                                    const cudaStream_t stream)
{
    if (i_count <= 0) {
        return 0;
    }
    auto threads = make_block(NG_PER_BLOCK);
    constexpr int rows_per_block = NG_PER_BLOCK * VV10_ROWS_PER_THREAD;
    auto blocks = make_grid((i_count + rows_per_block - 1) / rows_per_block);
    LAUNCH_KERNEL(vv10_fock_eval_UWE_kernel, blocks, threads, 0, stream,
                  U, W, E, grid_coord, rho_weight, omega, kappa, ngrids, i_begin, i_count);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 fock eval_UWE_range: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

__host__
int VXC_vv10nlc_fock_eval_UWE(double* U, double* W, double* E,
                              const double* grid_coord, const double* rho_weight,
                              const double* omega, const double* kappa,
                              const int ngrids, const cudaStream_t stream)
{
    return VXC_vv10nlc_fock_eval_UWE_range(
        U, W, E, grid_coord, rho_weight, omega, kappa, ngrids, 0, ngrids, stream);
}

__host__
int VXC_vv10nlc_fock_eval_omega_derivative(double* omega, double* domega_drho, double* domega_dgamma,
                                           const double* rho, const double* gamma, const double C_factor,
                                           const int ngrids, const cudaStream_t stream)
{
    auto threads = make_block(NG_PER_BLOCK);
    auto blocks = make_grid((ngrids+NG_PER_BLOCK-1)/NG_PER_BLOCK);
    LAUNCH_KERNEL(vv10_fock_eval_omega_derivative_kernel, blocks, threads, 0, stream,
                  omega, domega_drho, domega_dgamma, rho, gamma, C_factor, ngrids);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 fock eval_omega_derivative: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

__host__
int VXC_vv10nlc_grad_eval_E_grid_response_offdiagonal(double* Egr,
                                                      const double* grid_coord, const double* rho_weight,
                                                      const double* omega, const double* kappa,
                                                      const int* grid_associated_atom, const int* grid_offsets_of_atom,
                                                      const int natm, const int i_grid_begin, const int ngrids, const cudaStream_t stream)
{
    auto threads = make_block(NG_PER_BLOCK, 1);
    constexpr int rows_per_block = NG_PER_BLOCK * VV10_ROWS_PER_THREAD;
    auto blocks = make_grid((ngrids + rows_per_block - 1) / rows_per_block, natm);
    LAUNCH_KERNEL(vv10_grad_eval_E_grid_response_offdiagonal_kernel, blocks, threads, 0, stream,
                  Egr, grid_coord, rho_weight, omega, kappa, grid_associated_atom, grid_offsets_of_atom, natm, i_grid_begin, ngrids);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 grad eval_E_grid_response: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

__host__
int VXC_vv10nlc_hess_eval_UWABCE(double* U, double* W, double* A, double* B, double* C, double* E,
                                 const double* grid_coord, const double* rho_weight,
                                 const double* omega, const double* kappa,
                                 const int ngrids, const cudaStream_t stream)
{
    auto threads = make_block(NG_PER_BLOCK);
    auto blocks = make_grid((ngrids+NG_PER_BLOCK-1)/NG_PER_BLOCK);
    LAUNCH_KERNEL(vv10_hess_eval_UWABCE_kernel, blocks, threads, 0, stream,
                  U, W, A, B, C, E, grid_coord, rho_weight, omega, kappa, ngrids);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 hess eval_UWABCE: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

__host__
int VXC_vv10nlc_hess_eval_omega_derivative(double* omega, double* domega_drho, double* domega_dgamma,
                                           double* d2omega_drho2, double* d2omega_dgamma2, double* d2omega_drho_dgamma,
                                           const double* rho, const double* gamma, const double C_factor,
                                           const int ngrids, const cudaStream_t stream)
{
    auto threads = make_block(NG_PER_BLOCK);
    auto blocks = make_grid((ngrids+NG_PER_BLOCK-1)/NG_PER_BLOCK);
    LAUNCH_KERNEL(vv10_hess_eval_omega_derivative_kernel, blocks, threads, 0, stream,
                  omega, domega_drho, domega_dgamma,
                  d2omega_drho2, d2omega_dgamma2, d2omega_drho_dgamma,
                  rho, gamma, C_factor, ngrids);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 hess eval_omega_derivative: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

__host__
int VXC_vv10nlc_hess_eval_f_t(double* f_rho_t, double* f_gamma_t,
                              const double* grid_coord, const double* grid_weight,
                              const double* rho, const double* omega, const double* kappa,
                              const double* U, const double* W, const double* A, const double* B, const double* C,
                              const double* domega_drho, const double* domega_dgamma, const double* dkappa_drho,
                              const double* d2omega_drho2, const double* d2omega_dgamma2, const double* d2omega_drho_dgamma, const double* d2kappa_drho2,
                              const double* rho_t, const double* gamma_t,
                              const int ngrids, const int ntrial, const cudaStream_t stream)
{
    {
        constexpr int n_trial_per_thread = 6; // Notice: ntrial is likely a multiple of 3
        auto threads = make_block(NG_PER_BLOCK, 1);
        auto blocks = make_grid((ngrids + NG_PER_BLOCK - 1) / NG_PER_BLOCK,
                                (ntrial + n_trial_per_thread - 1) / n_trial_per_thread);
        LAUNCH_KERNEL(vv10_hess_eval_f_t_offdiagonal_kernel<n_trial_per_thread>, blocks, threads, 0, stream,
                      f_rho_t, f_gamma_t,
                      grid_coord, grid_weight, rho, omega, kappa,
                      domega_drho, domega_dgamma, dkappa_drho,
                      rho_t, gamma_t, ngrids, ntrial);
    }
    {
        auto threads = make_block(NG_PER_BLOCK);
        auto blocks = make_grid((ngrids + NG_PER_BLOCK - 1) / NG_PER_BLOCK);
        LAUNCH_KERNEL(vv10_hess_eval_f_t_diagonal_kernel, blocks, threads, 0, stream,
                      f_rho_t, f_gamma_t,
                      rho,
                      U, W, A, B, C,
                      domega_drho, domega_dgamma, dkappa_drho,
                      d2omega_drho2, d2omega_dgamma2, d2omega_drho_dgamma, d2kappa_drho2,
                      rho_t, gamma_t, ngrids, ntrial);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 hess eval_f_t: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

__host__
int VXC_vv10nlc_hess_eval_EUW_grid_response_offdiagonal(double* Egr, double* Ugr, double* Wgr,
                                                        const double* grid_coord, const double* rho_weight,
                                                        const double* omega, const double* kappa,
                                                        const int* grid_associated_atom, const int* grid_offsets_of_atom,
                                                        const int ngrids, const int natm, const cudaStream_t stream)
{
    constexpr int n_grids_per_block = 128;
    auto threads = make_block(n_grids_per_block, 1);
    auto blocks = make_grid((ngrids + n_grids_per_block - 1) / n_grids_per_block, natm);
    LAUNCH_KERNEL(vv10_hess_eval_EUW_grid_response_offdiagonal_kernel, blocks, threads, 0, stream,
                  Egr, Ugr, Wgr, grid_coord, rho_weight, omega, kappa, grid_associated_atom, grid_offsets_of_atom, ngrids, natm);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 hess eval_EUW_grid_response: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

__host__
int VXC_vv10nlc_hess_eval_EUW_with_weight1(double* Ew, double* Uw, double* Ww,
                                           const double* grid_coord, const double* grid_weight1,
                                           const double* rho, const double* omega, const double* kappa,
                                           const int ngrids, const int nderivative, const cudaStream_t stream)
{
    constexpr int n_derivative_per_thread = 6; // Notice: ntrial is always a multiple of 3
    auto threads = make_block(NG_PER_BLOCK, 1);
    auto blocks = make_grid((ngrids + NG_PER_BLOCK - 1) / NG_PER_BLOCK,
                            (nderivative + n_derivative_per_thread - 1) / n_derivative_per_thread);
    LAUNCH_KERNEL(vv10_hess_eval_EUW_with_weight1_kernel<n_derivative_per_thread>, blocks, threads, 0, stream,
                  Ew, Uw, Ww,
                  grid_coord, grid_weight1, rho, omega, kappa,
                  ngrids, nderivative);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 hess eval_EUW_with_weight1: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

__host__
int VXC_vv10nlc_hess_eval_D_B_in_double_grid_response_offdiagonal(double* D_B,
                                                      const double* grid_coord, const double* rho_weight,
                                                      const double* omega, const double* kappa,
                                                      const int* grid_associated_atom, const int* grid_offsets_of_atom,
                                                      const int ngrids, const int natm, const cudaStream_t stream)
{
    constexpr int n_grids_per_block = 128;
    auto threads = make_block(n_grids_per_block, 1);
    auto blocks = make_grid((ngrids + n_grids_per_block - 1) / n_grids_per_block, natm);
    LAUNCH_KERNEL(vv10_hess_eval_D_B_in_double_grid_response_offdiagonal_kernel, blocks, threads, 0, stream,
                  D_B, grid_coord, rho_weight, omega, kappa, grid_associated_atom, grid_offsets_of_atom, ngrids, natm);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of vv10 hess eval_E_grgr_AB: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}
