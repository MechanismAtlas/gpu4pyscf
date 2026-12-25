# Licensed under the Apache License, Version 2.0.
"""Checked FP64 metric solves for fixed-geometry SYCL density fitting.

The device solver reads the lower triangle and constructs L in a separate
buffer. Verify every element of L L.T before exposing L to SCF. A numerical
failure retries the original matrix on the host. Only a failed host POTRF
requests the caller's ordinary linearly dependent metric treatment.
"""
import ctypes

import cupy as cp
import numpy as np
from scipy import linalg


class NotPositiveDefinite(RuntimeError):
    """Host POTRF detected a nonpositive pivot."""


def _pointer(x):
    return ctypes.c_void_p(x.data.ptr)


def _matrix(a):
    if a.ndim != 2 or not a.shape[0] or a.shape[0] != a.shape[1] or a.dtype != np.float64:
        raise ValueError('Expected a nonempty square real FP64 matrix')
    return cp.ascontiguousarray(a)


def _native(n):
    if n <= 16384 and getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        lib = cp.cuda.cublas._onemkl()
        if hasattr(lib, 'pvc_metric_factor') and hasattr(lib, 'verify_metric_factor'):
            return lib


def _check(lib, a, lower, work):
    n = len(a)
    rows = min(n, 512)
    tolerance = 1.e-12 * max(1., n/4096.)
    status = ctypes.c_double(np.inf)
    if (lower.shape != a.shape or lower.dtype != a.dtype
            or not lower.flags.c_contiguous or not a.flags.c_contiguous
            or work.size < n*rows+1 or not work.flags.c_contiguous
            or work.dtype != np.float64):
        raise ValueError('Invalid Cholesky storage')
    code = lib.verify_metric_factor(_pointer(a), _pointer(lower), _pointer(work),
                                    n, rows, ctypes.c_double(tolerance),
                                    ctypes.byref(status))
    if code:
        raise ArithmeticError(f'Cannot verify the metric factor (status {code})')
    return status.value == 0.


def _host_factor(a):
    try:
        lower = linalg.cholesky(cp.asnumpy(a), lower=True, check_finite=True)
    except np.linalg.LinAlgError as exc:
        raise NotPositiveDefinite('Nonpositive pivot in metric') from exc
    return cp.asarray(np.ascontiguousarray(lower))


def _host_check(a, lower):
    # Portable path when the PVC kernels are not part of the build.
    a = cp.asnumpy(a)
    lower = cp.asnumpy(lower)
    n = len(a)
    diagonal = np.diag(a)
    if (not np.isfinite(lower).all() or not (np.diag(lower) > 0).all()
            or not (diagonal > 0).all() or np.triu(lower, 1).any()):
        return False
    tolerance = 1.e-12 * max(1., n/4096.)
    for i in range(0, n, 512):
        j = min(i + 512, n)
        delta = lower[i:j, :j] @ lower[:j, :j].T - a[i:j, :j]
        scale = np.maximum(1., np.maximum(diagonal[i:j, None], diagonal[None, :j]))
        if not (np.abs(np.tril(delta, i)) <= tolerance * scale).all():
            return False
    return True


def cholesky(a):
    a = _matrix(a)
    n = len(a)
    lib = _native(n)
    if lib is None:
        lower = _host_factor(a)
        if _host_check(a, lower):
            return lower
        raise ArithmeticError('Host metric factor failed reconstruction')

    from gpu4pyscf.lib.cupy_helper import get_avail_mem
    lower = cp.empty_like(a)
    # Reuse the optional aligned panel buffer for the bounded verification
    # scratch. Under memory pressure work directly in the output instead.
    padded = n * ((n+63)//64*64)
    align = n % 64 and 8*padded <= get_avail_mem(exclude_memory_pool=True)//16
    work = cp.empty(max(n*min(n, 512)+1, padded if align else 0), dtype=np.float64)
    code = lib.pvc_metric_factor(_pointer(a), _pointer(lower),
                                 _pointer(work) if align else None, n)
    if code:
        raise ArithmeticError(f'Cannot submit metric factorization (status {code})')
    if _check(lib, a, lower, work):
        return lower
    del lower
    lower = _host_factor(a)
    if _check(lib, a, lower, work):
        return lower
    raise ArithmeticError('Device and host metric factors failed reconstruction')


def eigh(a):
    """Verify the full spectrum before applying the existing rank threshold."""
    h = np.tril(cp.asnumpy(_matrix(a)))
    h += np.tril(h, -1).T
    w, v = linalg.eigh(h, lower=True, driver='evd', check_finite=True)
    if not (np.isfinite(w).all() and np.all(w[1:] >= w[:-1])):
        raise ArithmeticError('Invalid metric eigenvalues')
    # Include the smallest directions in the check, even those to be
    # discarded. Bound temporary storage on a large, nearly singular fit.
    scale = max(1., np.linalg.norm(w))
    for i in range(0, len(w), 512):
        j = min(i+512, len(w))
        block = v[:, i:j]
        gram = v.T @ block
        gram[np.arange(i, j), np.arange(j-i)] -= 1.
        residual = h @ block - block*w[i:j]
        if not (np.linalg.norm(gram) < 1.e-8 and np.linalg.norm(residual) < 1.e-10*scale):
            raise ArithmeticError('Unverified metric eigenvectors')
    return cp.asarray(w), cp.asarray(v)
