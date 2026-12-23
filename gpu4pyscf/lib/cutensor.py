# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import numpy as np
import cupy
from gpu4pyscf import BACKEND
from gpu4pyscf.__config__ import props as gpu_specs
from gpu4pyscf.lib import logger

try:
    import cupy_backends.cuda.libs.cutensor  # NOQA
    from cupyx import cutensor
    from cupy_backends.cuda.libs import cutensor as cutensor_backend
    ALGO_DEFAULT = cutensor_backend.ALGO_DEFAULT
    OP_IDENTITY = cutensor_backend.OP_IDENTITY
    JIT_MODE_NONE = cutensor_backend.JIT_MODE_NONE
    WORKSPACE_RECOMMENDED = cutensor_backend.WORKSPACE_MIN
    #WORKSPACE_RECOMMENDED = cutensor_backend.WORKSPACE_RECOMMENDED
    _tensor_descriptors = {}
except (ImportError, AttributeError):
    cutensor = None
    ALGO_DEFAULT = None
    OP_IDENTITY = None
    JIT_MODE_NONE = None
    WORKSPACE_RECOMMENDED = None

def _auto_create_mode(array, mode):
    if not isinstance(mode, cutensor.Mode):
        mode = cutensor.create_mode(*mode)
    if array.ndim != mode.ndim:
        raise ValueError(
            'ndim mismatch: {} != {}'.format(array.ndim, mode.ndim))
    return mode

def _create_tensor_descriptor(a):
    if any(x == 0 for x in a.strides):
        strides = list(a.strides)
        if strides[0] == 0:
            strides[0] = a.nbytes
        for i, x in enumerate(strides[1:]):
            if x == 0:
                strides[i+1] = strides[i]
        a = cupy.ndarray(a.shape, a.dtype, a.data, strides)
    return cutensor.create_tensor_descriptor(a)

@functools.lru_cache(maxsize=512)
def _parse_gemm_pattern(pattern):
    subs = pattern.replace(' ', '')
    if subs.count(',') != 1 or '->' not in subs or '.' in subs:
        return None
    str_a, rest = subs.split(',')
    str_b, str_c = rest.split('->')
    if (len(set(str_a)) != len(str_a) or
            len(set(str_b)) != len(str_b) or
            len(set(str_c)) != len(str_c)):
        return None
    set_a, set_b, set_c = set(str_a), set(str_b), set(str_c)
    if set_a & set_b & set_c:
        return None
    if (set_a - set_b) - set_c or (set_b - set_a) - set_c:
        return None
    if set_c - (set_a | set_b):
        return None
    k_in_a = [x for x in str_a if x in set_b]
    k_in_b = [x for x in str_b if x in set_a]
    if not k_in_a or k_in_a != k_in_b:
        return None
    k_str = ''.join(k_in_a)
    m_str = ''.join(x for x in str_a if x not in set_b)
    n_str = ''.join(x for x in str_b if x not in set_a)
    if str_a == m_str + k_str:
        a_trans = False
    elif str_a == k_str + m_str:
        a_trans = True
    else:
        return None
    if str_b == k_str + n_str:
        b_trans = False
    elif str_b == n_str + k_str:
        b_trans = True
    else:
        return None
    if str_c == m_str + n_str:
        swap = False
    elif str_c == n_str + m_str:
        swap = True
    else:
        return None
    m_idx_a = tuple(str_a.index(x) for x in m_str)
    k_idx_a = tuple(str_a.index(x) for x in k_str)
    k_idx_b = tuple(str_b.index(x) for x in k_str)
    n_idx_b = tuple(str_b.index(x) for x in n_str)
    return (swap, a_trans, b_trans, m_idx_a, k_idx_a, k_idx_b, n_idx_b)


def _canonicalize_contiguous(arr, subs):
    '''If `arr` is C-contiguous or a pure axis-permutation of a C-contiguous buffer,
    return (canonical_shape, canonical_subs) matching its physical memory order;
    otherwise return None.'''
    if arr.flags.c_contiguous:
        return arr.shape, subs
    shape = arr.shape
    strides = arr.strides
    itemsize = arr.dtype.itemsize
    ndim = len(shape)
    if ndim != len(subs):
        return None
    # Sort non-unit axes by descending stride; unit axes keep relative order
    non_unit = [i for i in range(ndim) if shape[i] > 1]
    non_unit.sort(key=lambda i: strides[i], reverse=True)
    expected = itemsize
    for ax in reversed(non_unit):
        if strides[ax] != expected:
            return None
        expected *= shape[ax]
    unit = [i for i in range(ndim) if shape[i] == 1]
    perm = unit + non_unit
    return tuple(shape[i] for i in perm), ''.join(subs[i] for i in perm)


# Optional FP32 GEMM compute mode on SYCL (0 = standard FP32, 1 = TF32 XMX, 2 = BF16 XMX).
_SYCL_SGEMM_MODE = 0

def set_sycl_sgemm_mode(mode: int):
    global _SYCL_SGEMM_MODE
    _SYCL_SGEMM_MODE = int(mode)

def _try_onemkl_dgemm(pattern, a, b, alpha, beta, out):
    if (a.dtype != b.dtype or a.dtype not in (np.float64, np.float32) or
            a.size == 0 or b.size == 0 or
            not isinstance(a, cupy.ndarray) or not isinstance(b, cupy.ndarray)):
        return None
    dtype = a.dtype
    subs = pattern.replace(' ', '')
    if subs.count(',') != 1 or '->' not in subs or '.' in subs:
        return None
    str_a, rest = subs.split(',')
    str_b, str_c = rest.split('->')
    ca = _canonicalize_contiguous(a, str_a)
    cb = _canonicalize_contiguous(b, str_b)
    if ca is None or cb is None:
        return None
    a_shape, str_a = ca
    b_shape, str_b = cb
    if len(str_a) != len(a_shape) or len(str_b) != len(b_shape):
        return None
    # Build dimension map and verify shared indices match
    dim_map = {}
    for ch, d in zip(str_a, a_shape):
        if ch in dim_map and dim_map[ch] != d:
            return None
        dim_map[ch] = d
    for ch, d in zip(str_b, b_shape):
        if ch in dim_map and dim_map[ch] != d:
            return None
        dim_map[ch] = d
    if any(ch not in dim_map for ch in str_c):
        return None
    out_shape = tuple(dim_map[ch] for ch in str_c)
    if out is None:
        out = cupy.empty(out_shape, dtype=dtype, order='C')
        beta = 0.0
    else:
        if (not isinstance(out, cupy.ndarray) or out.dtype != dtype or
                out.shape != out_shape or not out.flags.c_contiguous):
            return None
        if out.data.ptr == a.data.ptr or out.data.ptr == b.data.ptr:
            return None
    # Strip size-1 axes (identical memory layout; unlocks GEMM for n_dm=1 batches)
    s_a = ''.join(ch for ch in str_a if dim_map[ch] > 1)
    s_b = ''.join(ch for ch in str_b if dim_map[ch] > 1)
    s_c = ''.join(ch for ch in str_c if dim_map[ch] > 1)
    parsed = _parse_gemm_pattern(f'{s_a},{s_b}->{s_c}')
    if parsed is None:
        return None
    swap, a_trans, b_trans, m_idx_a, k_idx_a, k_idx_b, n_idx_b = parsed
    sa_eff = tuple(dim_map[ch] for ch in s_a)
    sb_eff = tuple(dim_map[ch] for ch in s_b)
    K = 1
    for ia in k_idx_a:
        K *= sa_eff[ia]
    M = 1
    for ia in m_idx_a:
        M *= sa_eff[ia]
    N = 1
    for ib in n_idx_b:
        N *= sb_eff[ib]
    if swap:
        a, b = b, a
        a_trans, b_trans = (not b_trans), (not a_trans)
        M, N = N, M
    if M == 1:
        a_trans = False
    if N == 1:
        b_trans = False
    lda = M if a_trans else K
    ldb = K if b_trans else N
    if dtype == np.float64:
        cupy.cuda.cublas._onemkl().onemkl_dgemm(
            int(b_trans), int(a_trans), int(N), int(M), int(K),
            float(alpha), int(b.data.ptr), int(ldb),
            int(a.data.ptr), int(lda),
            float(beta), int(out.data.ptr), int(N),
        )
    else:
        cupy.cuda.cublas._onemkl().onemkl_sgemm(
            int(b_trans), int(a_trans), int(N), int(M), int(K),
            float(alpha), int(b.data.ptr), int(ldb),
            int(a.data.ptr), int(lda),
            float(beta), int(out.data.ptr), int(N), int(_SYCL_SGEMM_MODE),
        )
    return out


def _contract_einsum(pattern, a, b, alpha, beta, out=None, einsum=cupy.einsum):
    if BACKEND == 'sycl' and einsum is cupy.einsum:
        res = _try_onemkl_dgemm(pattern, a, b, alpha, beta, out)
        if res is not None:
            return res
    if out is None:
        out = cupy.asarray(einsum(pattern, a, b), order='C')
        if alpha != 1.0:
            out *= alpha
    elif beta == 0.:
        out[...] = einsum(pattern, a, b)
        if alpha != 1.0:
            out *= alpha
    else:
        tmp = einsum(pattern, a, b)
        if alpha != 1.0:
            tmp *= alpha
        if beta != 1.0:
            out *= beta
        out += tmp
    return out

def contraction(
    pattern, a, b, alpha, beta,
    out=None,
    op_a=OP_IDENTITY,
    op_b=OP_IDENTITY,
    op_c=OP_IDENTITY,
    algo=ALGO_DEFAULT,
    jit_mode=JIT_MODE_NONE,
    compute_desc=0,
    ws_pref=WORKSPACE_RECOMMENDED
):
    if a.size == 0 or b.size == 0:
        # cutensor does not support the 0-sized operands
        return _contract_einsum(pattern, a, b, alpha, beta, out)

    pattern = pattern.replace(" ", "")
    str_a, rest = pattern.split(',')
    str_b, str_c = rest.split('->')
    key = str_a + str_b
    val = list(a.shape) + list(b.shape)
    shape = {k:v for k, v in zip(key, val)}

    mode_a = list(str_a)
    mode_b = list(str_b)
    mode_c = list(str_c)
    if len(mode_c) != len(set(mode_c)):
        raise ValueError('Output subscripts string includes the same subscript multiple times.')

    dtype = np.result_type(a.dtype, b.dtype)
    a = cupy.asarray(a, dtype=dtype)
    b = cupy.asarray(b, dtype=dtype)
    if out is None:
        out = cupy.empty([shape[k] for k in str_c], order='C', dtype=dtype)
    c = out

    if a.size == 0 or b.size == 0 or c.size == 0:
        raise ValueError(f"cutensor contraction doesn't support zero-sized array (a.shape = {a.shape}, b.shape = {b.shape}, expected c.shape = {c.shape})")

    desc_a = _create_tensor_descriptor(a)
    desc_b = _create_tensor_descriptor(b)
    desc_c = _create_tensor_descriptor(c)

    mode_a = _auto_create_mode(a, mode_a)
    mode_b = _auto_create_mode(b, mode_b)
    mode_c = _auto_create_mode(c, mode_c)
    operator = cutensor.create_contraction(
        desc_a, mode_a, op_a, desc_b, mode_b, op_b, desc_c, mode_c, op_c,
        compute_desc)
    plan_pref = cutensor.create_plan_preference(algo=algo, jit_mode=jit_mode)
    ws_size = cutensor_backend.estimateWorkspaceSize(
        cutensor._get_handle().ptr, operator.ptr, plan_pref.ptr, ws_pref)
    plan = cutensor.create_plan(operator, plan_pref, ws_limit=ws_size)
    ws = cupy.empty(ws_size, dtype=np.int8)
    out = c

    alpha = np.asarray(alpha, dtype=dtype)
    beta = np.asarray(beta, dtype=dtype)

    handler = cutensor._get_handle()
    cutensor_backend.contract(handler.ptr, plan.ptr,
                             alpha.ctypes.data, a.data.ptr, b.data.ptr,
                             beta.ctypes.data, c.data.ptr, out.data.ptr,
                             ws.data.ptr, ws_size)
    return out

import os
contract_engine = None
if cutensor is None:
    contract_engine = 'cupy'  # default contraction engine
contract_engine = os.environ.get('CONTRACT_ENGINE', contract_engine)

# override the 'contract' function if einsum is customized or cutensor is not found
if contract_engine is not None:
    einsum = None
    if contract_engine == 'opt_einsum':
        import opt_einsum
        einsum = opt_einsum.contract
    elif contract_engine == 'cuquantum':
        from cuquantum import contract as einsum # type: ignore
    elif contract_engine == 'cupy':
        einsum = cupy.einsum
    else:
        raise RuntimeError('unknown tensor contraction engine.')

    import warnings
    warnings.warn(f'using {contract_engine} as the tensor contraction engine.')
    def contract(pattern, a, b, alpha=1.0, beta=0.0, out=None):
        try:
            return _contract_einsum(pattern, a, b, alpha, beta, out, einsum)
        except cupy.cuda.memory.OutOfMemoryError:
            print('Out of memory error caused by cupy.einsum. '
                  'It is recommended to install cutensor to resolve this.')
            raise
else:
    def contract(pattern, a, b, alpha=1.0, beta=0.0, out=None):
        '''
        a wrapper for general tensor contraction
        pattern has to be a standard einsum notation
        '''
        return contraction(pattern, a, b, alpha, beta, out=out)

if (BACKEND == 'hip' and contract_engine == 'cupy' and
        gpu_specs['gcnArchName'].startswith(b'gfx12')):
    # rocBLAS complex GEMM on gfx12 leaves the columns from 2**21 on unwritten
    # (ROCm/rocm-libraries#14983). cupy.einsum passes the output extents that
    # only b carries as GEMM n, so the output is sliced along them. Delete this
    # block once the supported ROCm releases carry the fix.
    COMPLEX_GEMM_MAX_N = 2**21
    _contract = contract
    def contract(pattern, a, b, alpha=1.0, beta=0.0, out=None):
        subs = pattern.replace(' ', '')
        if ('->' not in subs or '.' in subs or
                'c' not in (a.dtype.kind, b.dtype.kind)):
            return _contract(pattern, a, b, alpha, beta, out)
        str_a, rest = subs.split(',')
        str_b, str_c = rest.split('->')
        shape = dict(zip(str_a, a.shape))
        shape.update(zip(str_b, b.shape))
        n_idx = [x for x in str_c if x in str_b and x not in str_a]
        n = 1
        for x in n_idx:
            n *= shape[x]
        n_idx = [x for x in n_idx if str_b.count(x) == 1]
        if n <= COMPLEX_GEMM_MAX_N or not n_idx:
            return _contract(pattern, a, b, alpha, beta, out)
        x = max(n_idx, key=shape.get)
        step = max(1, COMPLEX_GEMM_MAX_N // (n // shape[x]))
        if out is None:
            out = cupy.empty([shape[y] for y in str_c],
                             dtype=np.result_type(a.dtype, b.dtype))
            beta = 0.
        ib = (slice(None),) * str_b.index(x)
        ic = (slice(None),) * str_c.index(x)
        for p0 in range(0, shape[x], step):
            sl = slice(p0, p0 + step)
            contract(pattern, a, b[ib+(sl,)], alpha, beta, out[ic+(sl,)])
        return out
