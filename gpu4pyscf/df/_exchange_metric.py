# Licensed under the Apache License, Version 2.0.
"""Full-rank change of coordinates for a large, quantized PVC exchange fit.

Order atom-local radial combinations by their field far from the atom.
Cholesky then eliminates the most local directions first. Most blocks of
the resulting inverse have a small column sum, even when the Coulomb
metric itself is dense. The PVC kernel bounds *products* of blocks before
skipping them. All linear algebra before the usual int16 pack is FP64.
"""
import ctypes

import cupy as cp
import numpy as np
from pyscf import gto
from scipy import linalg, sparse

from gpu4pyscf.lib.dpnp_helper import libdpnp_helper


class _Unsupported(ValueError):
    """Use the ordinary metric decomposition for this fit."""


def _spatial_order(coords):
    """Bisect the atoms along the longest principal axis."""
    def split(atoms):
        if len(atoms) < 2:
            return list(atoms)
        x = coords[atoms]
        x -= x.mean(axis=0)
        direction = np.linalg.eigh(x.T @ x)[1][:, -1]
        atoms = atoms[np.argsort(x @ direction)]
        mid = len(atoms) // 2
        return split(atoms[:mid]) + split(atoms[mid:])

    return np.argsort(split(np.arange(len(coords))))


def _radial_basis(symbol):
    """Resolve far-field moments within each angular momentum shell.

    Probe the same mixed Coulomb kernel as the fit, using unit Gaussian
    charges on the z axis at 30..42 bohr. These probes only order and
    rotate the radial channels. Even zero singular values are retained.
    """
    one = gto.M(atom=[(symbol, (0., 0., 0.))], basis='def2-universal-jkfit',
                spin=gto.charge(symbol) % 2, verbose=0)
    radii = np.linspace(30., 42., 49)
    exponents = np.geomspace(.028, 120., 24)
    coords = np.zeros((len(radii) * len(exponents), 3))
    coords[:, 2] = np.tile(radii, len(exponents))
    probes = gto.fakemol_for_charges(coords, expnt=np.repeat(exponents, len(radii)))
    field = gto.intor_cross('int2c2e', one, probes)
    metric = one.intor('int2c2e', hermi=1)
    with one.with_range_coulomb(.3), probes.with_range_coulomb(.3):
        field = .15 * field + .85 * gto.intor_cross('int2c2e', one, probes)
        metric = .15 * metric + .85 * one.intor('int2c2e', hermi=1)

    transform = np.zeros_like(metric)
    score = np.zeros(one.nao)
    offset = one.ao_loc_nr()
    shells = one._bas[:, gto.ANG_OF]
    for ell in np.unique(shells):
        same = np.where(shells == ell)[0]
        width = int(2*ell+1)
        if np.any(np.diff(offset)[same] != width):
            raise _Unsupported('Expected singly contracted spherical functions')
        start = offset[same]
        # Select the non-vanishing harmonic on the axis. The same radial
        # transformation is applied to all 2*ell+1 components.
        along_z = np.argmax(np.linalg.norm(field[start[0]:start[0]+width], axis=1))
        sample = start + along_z
        local = metric[np.ix_(sample, sample)]
        inverse = linalg.inv(linalg.cholesky(local))
        u, s, _ = linalg.svd(inverse.T @ field[sample], full_matrices=False)
        columns = inverse @ u[:, ::-1]
        gram = columns.T @ local @ columns
        if not np.max(abs(gram - np.eye(len(same)))) < 1.e-7:
            raise _Unsupported('Ill-conditioned atom-local metric')
        for component in range(width):
            idx = start + component
            transform[np.ix_(idx, idx)] = columns
            score[idx] = s[::-1]
    return transform, score, shells


def _rotation(aux):
    """Group local directions by strength, then by spatial proximity."""
    basis = {}
    matrices = []
    slices = aux.aoslice_by_atom()
    score = np.empty(aux.nao)
    for atom, (a, b, i, j) in enumerate(slices):
        symbol = aux.atom_symbol(atom)
        if not 0 < gto.charge(symbol) <= 18:
            raise _Unsupported('Unsupported atomic basis')
        if symbol not in basis:
            block, values, shells = _radial_basis(symbol)
            basis[symbol] = sparse.csc_matrix(block), values, shells
        block, values, shells = basis[symbol]
        if j-i != block.shape[0] or not np.array_equal(aux._bas[a:b, gto.ANG_OF], shells):
            raise _Unsupported('Auxiliary basis layout mismatch')
        matrices.append(block)
        score[i:j] = values
    spatial = np.repeat(_spatial_order(aux.atom_coords()), slices[:, 3]-slices[:, 2])
    rank = np.argsort(np.argsort(score, kind='stable'))
    order = np.lexsort((spatial, rank // 512))
    result = sparse.block_diag(matrices, format='csc')[:, order]
    result.eliminate_zeros()
    return result


def _columns(matrix):
    """Encode each column as pairs of source indices and coefficients."""
    a = matrix.tocsc()
    a.eliminate_zeros()
    a.sort_indices()
    sizes = np.diff(a.indptr)
    if sizes.min() < 1 or sizes.max() > 128:
        raise _Unsupported('Unsupported column width')
    index = np.full((int(sizes.max()), a.shape[1]), -1, dtype=np.int32)
    coeff = np.zeros(index.shape)
    col = np.repeat(np.arange(a.shape[1]), sizes)
    row = np.arange(a.nnz) - a.indptr[col]
    index[row, col] = a.indices
    coeff[row, col] = a.data
    return index, coeff


def _right_product(x, matrix):
    from gpu4pyscf.df.df import _apply_auxiliary_columns
    index, values = _columns(matrix)
    columns = libdpnp_helper.sycl_aux_columns, cp.asarray(index), cp.asarray(values)
    x = cp.ascontiguousarray(x)
    dest = cp.empty((len(x), matrix.shape[1]), dtype=np.float64)
    return _apply_auxiliary_columns(columns, x, dest)


def _pointer(a):
    return ctypes.c_void_p(a.data.ptr)


def _library():
    return cp.cuda.cublas._onemkl()


class ExchangeMetric:
    """Workspace owned by one build. Only the dense gradient map outlives it."""
    active = False
    limit = 16384

    def prepare(self, aux, omega, lr, sr, available, pairs, batch, groups):
        from gpu4pyscf.df._sparse_exchange import _supported
        n = aux.mol.nao
        if (not 4096 <= n <= 7168 or aux.mol.cart or omega != -.3 or lr != 1.
                or sr is None or abs(sr-.15) > 1.e-12 or not _supported()
                or not np.array_equal(aux.recontract_bas[:, :2], aux.mol._bas[:, :2])):
            return None
        # Budget the resident int16 fit and scales, raw and transformed
        # batches, FP64 packed operands, and a reserve for the eigensolve.
        resident = n * (2*pairs + 4*groups*((pairs+63)//64))
        scratch = 8 * (batch*(aux.nao+n) + 2*self.limit*(n+96) + n*(n+aux.nao))
        if resident + scratch + 8.e9 > available:
            return None
        lib = _library()
        if not (hasattr(lib, 'exchange_pack_inverse') and hasattr(lib, 'exchange_project')):
            return None
        try:
            coef = self._prepare(lib, aux, omega, lr, sr)
        except (MemoryError, _Unsupported, np.linalg.LinAlgError):
            pass
        except cp.cuda.memory.OutOfMemoryError:
            # On SYCL this alias is itself a tuple of exception classes.
            pass
        else:
            self.active = True
            return coef
        # Nothing has been packed into the persistent fit. Fall back
        # with the original metric and with no altered predictor state.
        self.__dict__.clear()
        return None

    def _prepare(self, lib, aux, omega, lr, sr):
        from gpu4pyscf.df.df import (_auxiliary_columns, cholesky, int3c2e_bdiv,
                                     solve_triangular)
        source = _auxiliary_columns(aux)
        if source is None:
            raise _Unsupported('Cannot factor the Cartesian projection')
        _, idx, values = source
        idx = idx.get()
        valid = idx >= 0
        col = np.nonzero(valid)[1]
        self.n = n = aux.mol.nao
        self.cart = aux.nao
        cart = sparse.csc_matrix((values.get()[valid], (idx[valid], col)),
                                 shape=(self.cart, n))
        rotation = _rotation(aux.mol)
        metric = int3c2e_bdiv.int2c2e(aux, omega=omega, lr_factor=lr, sr_factor=sr)
        h = _right_product(_right_product(metric, rotation).T, rotation)
        del metric
        try:
            lower = cholesky((h+h.T)*.5)
        except RuntimeError as exc:
            raise _Unsupported('Cholesky factorization failed') from exc
        del h
        u = cp.ascontiguousarray(
            solve_triangular(lower, cp.eye(n), lower=True, overwrite_b=True).T)
        del lower
        # U=L^-T, LL^T=T^T J T. Thus (T U)(T U)^T = J^-1.
        # Retain C T U in the original Cartesian ordering for the gradient.
        full = _right_product(u.T, rotation.T)
        coef = aux.apply_C_dot(cp.ascontiguousarray(full.T), axis=0)
        del full

        # Balance the operands before bounding products. Powers of two
        # move the scale from U to C T without changing the dot products.
        norms = cp.sqrt(cp.sum(u*u, axis=1)).get()
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise _Unsupported('Invalid inverse metric')
        weights = np.exp2(np.rint(np.log2(norms)))
        scaled = cp.ascontiguousarray(u / cp.asarray(weights)[:, None])
        self.pitch = pitch = (n+31)//32*32 + 64
        nb = (n+31)//32
        # An output tile is 32 pairs by 32 columns. There are four
        # independently bounded 8-component input slices per tile.
        nk = 4*nb
        self.inverse = cp.empty((pitch, pitch), dtype=np.float64)
        self.bounds = cp.empty((nb, nk), dtype=np.float64)
        rc = lib.exchange_pack_inverse(_pointer(scaled), _pointer(self.inverse),
                                       _pointer(self.bounds), n, pitch)
        if rc:
            raise _Unsupported('Cannot pack the metric on this queue')
        index, weight = _columns(cart @ (rotation @ sparse.diags(weights)))
        order = np.lexsort((index[0], (index >= 0).sum(axis=0)))
        self.perm = cp.asarray(order.astype(np.int32))
        self.index = cp.asarray(np.ascontiguousarray(index[:, order]))
        self.weight = cp.asarray(np.ascontiguousarray(weight[:, order]))
        self.panel = cp.empty((self.limit, pitch), dtype=np.float64)
        self.peak = cp.empty((self.limit//8, pitch), dtype=np.float64)
        self.flags = cp.empty((self.limit//32, pitch//8), dtype=np.float64)
        self.mask = cp.empty((self.limit//32, nb, (nk+31)//32), dtype=np.uint32)
        if self.panel.data.ptr % 64:
            raise _Unsupported('Unaligned input panel')
        self.kernel = lib.exchange_project
        return coef

    def project(self, raw, out):
        """Fuse Cartesian gather, change of coordinates and triangular multiply."""
        if (raw.ndim != 2 or out.ndim != 2 or raw.shape[1] != self.cart
                or out.shape[1] != self.n or len(out) < len(raw)
                or not raw.flags.c_contiguous or not out.flags.c_contiguous
                or raw.dtype != np.float64 or out.dtype != np.float64):
            raise ValueError('Unexpected three-center exchange panel layout')
        args = tuple(map(_pointer, (self.index, self.weight, self.perm, self.inverse,
                                    self.bounds, self.panel, self.peak, self.flags, self.mask)))
        for pos in range(0, len(raw), self.limit):
            block = raw[pos:pos+self.limit]
            rc = self.kernel(_pointer(block), *args, _pointer(out[pos:]), len(self.index),
                             self.cart, len(block), self.n, self.pitch)
            if rc:
                raise RuntimeError(f'PVC three-center exchange projection failed ({rc})')
        return out[:len(raw)]
