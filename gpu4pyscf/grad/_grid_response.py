# Licensed under the Apache License, Version 2.0.
"""Single-tile analytical grid response for molecular RKS and UKS gradients."""

import ctypes

import cupy as cp
import numpy as np

from gpu4pyscf.dft import gen_grid, radi
from gpu4pyscf.dft.numint import libgdft
from gpu4pyscf.lib.cupy_helper import get_avail_mem


def _ptr(a):
    return ctypes.c_void_p(a.data.ptr)


def _stream():
    return ctypes.c_void_p(cp.cuda.get_current_stream().ptr)


def supported(mol, grids):
    """Require the same atomic partition as the corresponding quadrature."""
    return (0 < mol.natm <= 512 and hasattr(libgdft, 'GDFT_becke_response')
            and getattr(cp, '__gpu4pyscf_cupy_facade__', False)
            and getattr(grids, 'weights', None) is not None
            and len(grids.weights) > 0
            and grids.radii_adjust == radi.treutler_atomic_radii_adjust
            and gen_grid.get_C_interface_scheme_id(grids.becke_scheme) == 100
            and getattr(grids, 'atm_idx', None) is not None
            and grids.atm_idx.dtype == np.int32 and grids.atm_idx.flags.c_contiguous
            and grids.weights.dtype == np.float64 and grids.weights.flags.c_contiguous)


class GridResponse:
    """Accumulate explicit shifts of grid points and their partition weights."""

    def __init__(self, mol, grids):
        self.mol = mol
        self.grids = grids
        self.shift = cp.zeros((len(grids.weights), 3))
        self.weight = cp.zeros(len(grids.weights))
        self.work = None

    def reduce(self, ao, projected, extra, result, first):
        _, n, g = ao.shape
        k = 3 * (n * ((g + 15) // 16) + g * ((n + 31) // 32))
        if self.work is None or self.work.size < k:
            self.work = cp.empty(k)
        if first < 0 or first + g > len(self.shift):
            raise ValueError('Grid block exceeds the response arrays')
        return libgdft.GDFT_xc_grid_response(
            _ptr(ao), _ptr(projected), extra, _ptr(result), _ptr(self.shift[first:]),
            _ptr(self.work), ctypes.c_int(n), ctypes.c_int(g), _stream())

    def vv10(self, u, w, e, coords, rw, omega, kappa, rho, mask, beta):
        n = len(e)
        if not n:
            return 0
        libgdft.VXC_vv10_move_workspace.restype = ctypes.c_size_t
        size = libgdft.VXC_vv10_move_workspace(ctypes.c_int(n))
        avail = get_avail_mem(exclude_memory_pool=True)
        budget = min(2 << 30, avail // 16)
        stripe = min(96, (n + 63) // 64, int(budget) // size)
        if stripe <= 0 and avail > 2 * size + 24 * n:
            stripe = 1
        if stripe <= 0:
            raise MemoryError('Insufficient VV10 grid response workspace')
        xyz = cp.empty((n, 3))
        buf = cp.empty(size * stripe, dtype=np.uint8)
        err = libgdft.VXC_vv10_move(
            *map(_ptr, (u, w, e, xyz, coords, rw, omega, kappa)), ctypes.c_int(n),
            _ptr(buf), ctypes.c_int(stripe), _stream())
        if err:
            raise RuntimeError('SYCL VV10 grid response failed')
        # The pair energy counts each unordered pair once. The derivative
        # of either quadrature weight receives the full pair potential.
        self.shift[mask] = xyz
        self.weight[mask] = rho * (beta + e)
        return 0

    def gradient(self):
        """Contract the partition response and assign shifts to their owners."""
        self.work = None
        n = self.mol.natm
        grids = self.grids
        x = self.mol.atom_coords()
        atoms = cp.ascontiguousarray(cp.asarray(x))
        rad = radi.get_treutler_fac(self.mol, grids.atomic_radii)
        distance = np.linalg.norm(x[:, None] - x, axis=-1)
        np.fill_diagonal(distance, np.inf)
        pair = cp.ascontiguousarray(cp.stack((cp.asarray(1. / distance), rad.T), axis=2))
        coords = cp.ascontiguousarray(grids.coords)
        weights = grids.weights
        owner = grids.atm_idx
        if any(a.dtype != np.float64 for a in (atoms, pair, coords)):
            raise ValueError('Expected FP64 coordinates and radii')
        budget = min(192 << 20, get_avail_mem(exclude_memory_pool=True) // 16)
        block = min(len(weights), max(512, min(65536, int(budget) // (24*n) // 512 * 512)))
        buf = cp.empty((block, n, 3))
        grad = cp.zeros((n, 3))
        for i in range(0, len(weights), block):
            j = min(i + block, len(weights))
            err = libgdft.GDFT_becke_response(
                *map(_ptr, (buf, coords[i:], self.weight[i:], weights[i:], owner[i:], atoms, pair)),
                ctypes.c_int(j - i), ctypes.c_int(n), _stream())
            if err:
                raise RuntimeError('SYCL Becke response failed')
            grad += cp.sum(buf[:j-i], axis=0)
        owner = cp.asnumpy(owner)
        active = (owner >= 0) & (owner < n)
        atom = [np.bincount(owner[active], v[active], minlength=n)
                for v in cp.asnumpy(self.shift).T]
        return cp.asnumpy(grad) + np.array(atom).T
