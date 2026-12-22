/*
 * Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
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

#include <math.h>
#include <stdint.h>
#include "gpu_compat.h"

namespace {

enum CondenseOp {
    CONDENSE_SUM    = 0,
    CONDENSE_MAX    = 1,
    CONDENSE_MIN    = 2,
    CONDENSE_ABSSUM = 3,
    CONDENSE_ABSMAX = 4,
    CONDENSE_NORM   = 5,
};

template <int OP>
__global__
static void _condense_kernel(double * __restrict__ out,
                             const double * __restrict__ a,
                             const int * __restrict__ loc_x,
                             const int * __restrict__ loc_y,
                             int nloc_x, int nloc_y, int counts)
{
    setup_context();
    int j = global_x;
    int i = global_y;
    if (i >= nloc_x || j >= nloc_y) {
        return;
    }
    const size_t ni = static_cast<size_t>(loc_x[nloc_x]);
    const size_t nj = static_cast<size_t>(loc_y[nloc_y]);
    const size_t stride_n = ni * nj;
    const int i0 = loc_x[i];
    const int i1 = loc_x[i + 1];
    const int j0 = loc_y[j];
    const int j1 = loc_y[j + 1];

    double val = 0.0;
    if constexpr (OP == CONDENSE_MAX || OP == CONDENSE_MIN) {
        if (i0 < i1 && j0 < j1 && counts > 0) {
            val = a[static_cast<size_t>(i0) * nj + j0];
        }
    }

    const double *an = a;
    for (int n = 0; n < counts; ++n) {
        for (int ip = i0; ip < i1; ++ip) {
            const double *row = an + static_cast<size_t>(ip) * nj;
            for (int jp = j0; jp < j1; ++jp) {
                const double x = row[jp];
                if constexpr (OP == CONDENSE_SUM) {
                    val += x;
                } else if constexpr (OP == CONDENSE_MAX) {
                    if (x > val) val = x;
                } else if constexpr (OP == CONDENSE_MIN) {
                    if (x < val) val = x;
                } else if constexpr (OP == CONDENSE_ABSSUM) {
                    val += fabs(x);
                } else if constexpr (OP == CONDENSE_ABSMAX) {
                    const double ax = fabs(x);
                    if (ax > val) val = ax;
                } else if constexpr (OP == CONDENSE_NORM) {
                    val += x * x;
                }
            }
        }
        an += stride_n;
    }

    if constexpr (OP == CONDENSE_NORM) {
        val = sqrt(val);
    }
    out[static_cast<size_t>(i) * static_cast<size_t>(nloc_y) + j] = val;
}

} // namespace

extern "C" {
int condense_matrix(int op_id, double *out, const double *a,
                    const int *loc_x, const int *loc_y,
                    int nloc_x, int nloc_y, int counts,
                    cudaStream_t stream)
{
    if (nloc_x <= 0 || nloc_y <= 0) {
        return 0;
    }
    auto threads = make_block(16, 16);
    auto blocks = make_grid((nloc_y + 15) / 16, (nloc_x + 15) / 16);
    switch (op_id) {
        case CONDENSE_SUM:
            LAUNCH_KERNEL(_condense_kernel<CONDENSE_SUM>, blocks, threads, 0, stream,
                          out, a, loc_x, loc_y, nloc_x, nloc_y, counts);
            break;
        case CONDENSE_MAX:
            LAUNCH_KERNEL(_condense_kernel<CONDENSE_MAX>, blocks, threads, 0, stream,
                          out, a, loc_x, loc_y, nloc_x, nloc_y, counts);
            break;
        case CONDENSE_MIN:
            LAUNCH_KERNEL(_condense_kernel<CONDENSE_MIN>, blocks, threads, 0, stream,
                          out, a, loc_x, loc_y, nloc_x, nloc_y, counts);
            break;
        case CONDENSE_ABSSUM:
            LAUNCH_KERNEL(_condense_kernel<CONDENSE_ABSSUM>, blocks, threads, 0, stream,
                          out, a, loc_x, loc_y, nloc_x, nloc_y, counts);
            break;
        case CONDENSE_ABSMAX:
            LAUNCH_KERNEL(_condense_kernel<CONDENSE_ABSMAX>, blocks, threads, 0, stream,
                          out, a, loc_x, loc_y, nloc_x, nloc_y, counts);
            break;
        case CONDENSE_NORM:
            LAUNCH_KERNEL(_condense_kernel<CONDENSE_NORM>, blocks, threads, 0, stream,
                          out, a, loc_x, loc_y, nloc_x, nloc_y, counts);
            break;
        default:
            return 2;
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : 1;
}
}
