# Licensed under the Apache License, Version 2.0.
"""Contracted three-center integrals for single-tile density fitting.

Keep each fill paired with its column transform. The component-major
Cartesian ordering stays private to these two operations.
"""
from copy import copy
import ctypes

import cupy as cp
import numpy as np

from gpu4pyscf.df import int3c2e_bdiv as bdiv


def _layout(bas, env, nb, idx, starts, splits, offsets, cart):
    """Check the existing shell schedule, including any unsupported batches."""
    if (bas.ndim != 2 or bas.shape[1] != 8 or bas.dtype != np.int32
            or env.ndim != 1 or env.dtype != np.float64 or not 0 < env.size < 2**31
            or not 0 < nb <= 32768 or not nb < len(bas) <= 65536
            or not 0 < cart <= 32768 or idx.dtype != np.uint32
            or not 0 < idx.size < 2**31 or offsets.size < 2
            or any(x.ndim != 1 or x.dtype.kind not in 'iu'
                   for x in (idx, starts, splits, offsets))):
        return None
    # Check all input offsets before generating addresses in device code.
    prim = bas[:, 2]
    if (np.any((prim < 1) | (prim > 16)) or np.any(bas[:, 3] != 1)
            or np.any((bas[:, 1] < 0) | (bas[:, 1] > 7))
            or np.any(bas[:, 5:8] < 0) or np.any(bas[:, 7] > len(env)-3)
            or np.any(bas[:, 5:7] > (len(env)-prim)[:, None])):
        return None
    coord = env[bas[:, 7, None]+np.arange(3)]
    shell, col = np.nonzero(np.arange(16) < prim[:, None])
    exponent = env[bas[shell, 5]+col]
    coeff = env[bas[shell, 6]+col]
    if (not np.all(np.abs(coord) < 1.e5) or not np.all(np.abs(coeff) < 1.e20)
            or not np.all((exponent > 1.e-8) & (exponent < 1.e9))):
        return None

    # Shell k is stored by angular class, then by Cartesian component,
    # then by shell. Build the old-column to new-column map on the host.
    ls = bas[nb:, 1]
    if np.any((ls < 0) | (ls > 4)) or np.any(ls[1:] < ls[:-1]):
        return None
    counts = np.bincount(ls, minlength=5).astype(np.int32)
    widths = (1, 3, 6, 10, 15)
    if counts.max() > 16384 or counts @ widths != cart:
        return None
    inverse = np.empty(cart, dtype=np.int32)
    first = 0
    for n, width in zip(counts, widths):
        end = first+int(n)*width
        inverse[first:end] = np.arange(first, end).reshape(width, n).T.ravel()
        first = end

    if (len(starts) < 2 or len(splits) != len(offsets)
            or starts[0] != 0 or starts[-1] != idx.size
            or splits[0] != 0 or splits[-1] != len(starts)-1 or offsets[0] != 0
            or any(np.any(a[1:] <= a[:-1]) for a in (starts, splits, offsets))
            or np.any(idx >= nb*nb)):
        return None
    limits = starts[splits]
    li, lj = bas[idx//nb, 1], bas[idx%nb, 1]
    locations = np.r_[0, np.cumsum((2*li+1)*(2*lj+1))]
    if not np.array_equal(locations[limits], offsets):
        return None
    keys = 10*li+lj
    batches = []
    for a, b in zip(limits[:-1], limits[1:]):
        begin, count = int(a), int(b)-int(a)
        rows = int(locations[b]-locations[a])
        key = int(keys[a])
        if (key in (0, 10, 11, 20, 21, 22, 30, 31, 32)
                and np.all(keys[a:b] == key) and count <= 65536 and rows*cart <= 2**30):
            batches.append((key, begin, count, rows))
        else:
            batches.append(None)
    if not any(batches):
        return None
    return batches, counts, inverse


def _pointer(a):
    return ctypes.c_void_p(a.data.ptr)


def build(metric, opt, context, offsets, standard, omega, lr, sr):
    """Use the normal evaluator when the optional small index map cannot fit."""
    if omega != -.3 or lr != 1. or sr is None or abs(sr-.15) > 1.e-12:
        return None
    return _build(metric, opt, context, offsets, standard, abs(omega), lr, sr)


def _build(metric, opt, context, offsets, standard, omega, lr, sr):
    fill = getattr(bdiv.libvhf_rys, 'exchange_fill_contracted', None)
    if (fill is None or not metric.active or context is None
            or metric.index.nbytes > metric.map_room):
        return None
    idx, starts, splits, cart, _, aux_splits, sorting = context
    if cart or len(aux_splits) != 2 or not isinstance(sorting, slice):
        return None
    envs = opt.int3c2e_envs
    bas, env = envs._env_ref_holder[1:3]
    nb = int(envs.nbas)
    if (bas.size % 8 or idx.size == 0 or bas.dtype != np.int32
            or env.dtype != np.float64 or idx.dtype != np.uint32
            or any(not a.flags.c_contiguous or a.data.ptr % a.dtype.itemsize
                   for a in (bas, env, idx))):
        return None
    try:
        plan = _layout(bas.get().reshape(-1, 8), env.get(), nb, idx.get(), starts.get(),
                       np.asarray(splits), np.asarray(offsets), metric.cart)
        if plan is None:
            return None
        batches, counts, inverse = plan
        if metric.response is not None:
            # The response samples only s-type columns. Require its exact
            # original addresses rather than changing the probe interface.
            cols = metric.response.columns.get()
            if (np.any((cols < 0) | (cols >= metric.cart))
                    or not np.array_equal(inverse[cols], cols)):
                return None
        index = metric.index.get()
        if (np.any(index < -1) or np.any(index >= metric.cart)
                or index.dtype != np.int32):
            return None
        mapped = copy(metric)
        mapped.index = cp.asarray(np.where(index < 0, np.int32(-1), inverse[index]))
    except MemoryError:
        return None
    except cp.cuda.memory.OutOfMemoryError:
        return None

    # Both views share the same gradient map, probe, bounds and workspace.
    # Only the Cartesian source indices differ. The host count array lives
    # in this closure and is consumed synchronously by the launch routine.
    args = (_pointer(bas), _pointer(env), _pointer(idx))
    factors = tuple(ctypes.c_double(x) for x in (omega, lr, sr))

    def evaluate(batch, work):
        entry = batches[batch]
        if entry is not None:
            key, begin, count, rows = entry
            block = bdiv.ndarray((rows, metric.cart), buffer=work)
            counts_ptr = ctypes.c_void_p(counts.ctypes.data)
            rc = fill(key, *args, _pointer(block), counts_ptr, nb, bas.size//8,
                      env.size, idx.size, begin, count, metric.cart, block.size, *factors)
            if rc == 0:
                return block, mapped.project
            if rc != 1:
                raise RuntimeError(f'PVC contracted three-center fill failed ({rc})')
        return standard(batch, out=work), metric.project

    return evaluate


class _ColumnProjection:
    """Use a private source index with the ordinary spherical transform."""

    active = True
    response = None

    def __init__(self, cart, columns, project, room):
        self.cart = cart
        self.kernel, self.index, self.coeff = columns
        self.project_columns = project
        self.map_room = room

    def project(self, raw, dest):
        return self.project_columns(raw, dest, (self.kernel, self.index, self.coeff))


def build_coulomb(opt, context, offsets, standard, columns, project, room):
    """Return the full Coulomb operator in the original spherical basis."""
    view = _ColumnProjection(opt.auxmol.nao, columns, project, room)
    # The range-separated correction is multiplied by lr - sr, so
    # equal unit coefficients give 1/r for any splitting parameter.
    return _build(view, opt, context, offsets, standard, .3, 1., 1.)


def build_compact(opt, context, offsets, standard, omega, lr, sr,
                  columns, project, room):
    """Apply the original compact FP64 metric after a matched fill and gather.

    The gather producing spherical columns is already present. Only its
    source indices differ between the two Cartesian orderings. Keep both
    views for batches that need the general three-center evaluator.
    """
    if columns is None or columns[1].nbytes > room:
        return None
    view = _ColumnProjection(opt.auxmol.nao, columns, project, room)
    return build(view, opt, context, offsets, standard, omega, lr, sr)
