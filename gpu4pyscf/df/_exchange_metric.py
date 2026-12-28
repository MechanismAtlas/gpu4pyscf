# Licensed under the Apache License, Version 2.0.
"""Full-rank change of coordinates for a large, quantized PVC exchange fit.

Order atom-local radial combinations by their field far from the atom.
Cholesky then eliminates the most local directions first. Most blocks of
the resulting inverse have a small column sum, even when the Coulomb
metric itself is dense. The PVC kernel bounds *products* of blocks before
skipping them. All linear algebra before the usual int16 pack is FP64.
"""
import ctypes
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import cupy as cp
import numpy as np
from pyscf import gto, lib as pyscf_lib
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


def _radial_blocks(symbols):
    """Evaluate host integrals away from the SYCL submission thread.

    Only element names cross into the worker. It creates its own PySCF
    objects, never touches a device queue and exits before we return.
    Respect the caller's OpenMP team size, including thread-local changes.
    """
    def build():
        blocks = {}
        for symbol in symbols:
            block, values, shells = _radial_basis(symbol)
            blocks[symbol] = sparse.csc_matrix(block), values, shells
        return blocks

    if threading.current_thread() is not threading.main_thread() or sys.is_finalizing():
        return build()
    threads = pyscf_lib.num_threads()
    if threads <= 1:
        return build()

    def isolated():
        return build() if pyscf_lib.num_threads() == threads else None

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            job = pool.submit(isolated)
        except (RuntimeError, OSError):
            # Thread creation unavailable. Never retry a numerical failure.
            result = None
        else:
            result = job.result()
    return build() if result is None else result


def _rotation(aux):
    """Group local directions by strength, then by spatial proximity."""
    matrices = []
    slices = aux.aoslice_by_atom()
    symbols = tuple(aux.atom_symbol(i) for i in range(len(slices)))
    unique = tuple(dict.fromkeys(symbols))
    if any(not 0 < gto.charge(s) <= 18 for s in unique):
        raise _Unsupported('Unsupported atomic basis')
    basis = _radial_blocks(unique)
    score = np.empty(aux.nao)
    for atom, (a, b, i, j) in enumerate(slices):
        block, values, shells = basis[symbols[atom]]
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


def _support_groups(index):
    """Group equal Cartesian source lists, in triangular factor order."""
    n = index.shape[1]
    order = np.lexsort((np.arange(n),) + tuple(index[::-1]))
    a = index[:, order]
    edges = np.r_[0, 1 + np.flatnonzero(np.any(a[:, 1:] != a[:, :-1], axis=0)), n]
    sizes = np.diff(edges)
    groups = []
    pairs = []
    for d in np.unique(sizes):
        if not 2 <= d <= 16:
            continue
        starts = edges[:-1][sizes == d]
        cols = order[starts[:, None] + np.arange(d)]
        i, j = np.tril_indices(d)
        # Reverse both axes to obtain an upper factor from a lower Cholesky.
        rev = cols[:, ::-1]
        pairs.append(np.stack((rev[:, i], rev[:, j]), axis=-1).reshape(-1, 2))
        groups.append((cols, i, j))
    if not groups:
        return None, None
    return groups, np.ascontiguousarray(np.vstack(pairs), dtype=np.int32)


def _coordinate_maps(groups, products, weight):
    """Use blocks B such that B B.T equals the corresponding block of U U.T.

    (C B)(B^-1 U) = C U. B and B^-1 U remain upper triangular. Each
    column of C B uses only the original Cartesian sources.
    Only the intermediate coordinates change. No singular values are cut.
    """
    n = weight.shape[1]
    width = max(c.shape[1] for c, _, _ in groups)
    idx = np.full((width, n), -1, dtype=np.int32)
    idx[0] = np.arange(n)
    wt = np.zeros((width, n))
    wt[0] = 1.
    new = weight.copy()
    off = 0
    for cols, i, j in groups:
        count, d = cols.shape
        end = off + count * len(i)
        gram = np.empty((count, d, d))
        gram[:, i, j] = gram[:, j, i] = products[off:end].reshape(count, -1)
        off = end
        if not np.isfinite(gram).all():
            raise _Unsupported('Invalid coordinate Gram matrix')
        lower = np.linalg.cholesky(gram)
        residual = lower @ lower.transpose(0, 2, 1) - gram
        if not np.max(abs(residual)) <= 5.e-13:
            raise _Unsupported('Inaccurate coordinate factorization')
        upper = lower[:, ::-1, ::-1]
        diag = upper.diagonal(axis1=1, axis2=2)
        if not np.min(diag) >= 1.e-8:
            raise _Unsupported('Small coordinate pivot')
        # Invert the unit upper triangular part, balancing by powers of two.
        b = upper / diag[:, None, :]
        w = np.broadcast_to(np.eye(d), b.shape).copy()
        for r in range(d-2, -1, -1):
            w[:, r:r+1, r+1:] = -(b[:, r:r+1, r+1:] @ w[:, r+1:, r+1:])
        scale = np.exp2(np.rint(np.log2(diag)))
        b *= scale[:, None, :]
        w /= scale[:, :, None]
        cond = np.max(abs(b).sum(axis=2), axis=1) * np.max(abs(w).sum(axis=2), axis=1)
        if not (np.max(cond) <= 1.e6 and np.max(abs(b @ w - np.eye(d))) <= 5.e-12):
            raise _Unsupported('Ill-conditioned coordinate change')
        original = weight[:, cols].transpose(1, 0, 2)
        transformed = original @ b
        err = np.max(abs(transformed @ w - original), axis=(1, 2))
        if not np.all(err <= 5.e-12 * np.max(abs(original), axis=(1, 2))):
            raise _Unsupported('Inaccurate Cartesian coordinate change')
        new[:, cols] = transformed.transpose(1, 0, 2)
        for r in range(d):
            idx[:d-r, cols[:, r]] = cols[:, r:].T
            wt[:d-r, cols[:, r]] = w[:, r, r:].T
    return new, idx, wt


def _exchange_coordinates(lib, u, scratch, bounds, index, weight):
    """Reduce conservative inner-product bounds using same-support blocks."""
    n = u.shape[0]
    if (not 0 < n <= 7168 or u.shape != (n, n) or scratch.shape != u.shape or
            any(a.dtype != np.float64 or not a.flags.c_contiguous for a in (u, scratch, bounds)) or
            index.ndim != 2 or index.shape != weight.shape or index.shape[1] != n or
            index.dtype != np.int32 or weight.dtype != np.float64):
        raise ValueError('Invalid exchange coordinate layout')
    if not (hasattr(lib, 'exchange_coordinate_gram') and hasattr(lib, 'exchange_coordinate_mix')):
        return u, weight
    try:
        groups, pairs = _support_groups(index)
        if not groups or len(pairs) > bounds.size:
            return u, weight
        ids = cp.asarray(pairs)
        products = bounds.reshape(-1)[:len(pairs)]
        rc = lib.exchange_coordinate_gram(
            _pointer(u), _pointer(ids), _pointer(products), n, len(pairs),
            u.size, ids.size, products.size)
        if rc == 3:
            raise RuntimeError('Exchange coordinate Gram matrix failed')
        if rc:
            return u, weight
        new, idx, wt = _coordinate_maps(groups, products.get(), weight)
        idx, wt = cp.asarray(idx), cp.asarray(wt)
        rc = lib.exchange_coordinate_mix(
            _pointer(u), _pointer(idx), _pointer(wt), _pointer(scratch), n, len(idx),
            u.size, idx.size, wt.size, scratch.size)
        if rc == 3:
            raise RuntimeError('Exchange coordinate product failed')
        if not rc:
            return scratch, new
    except (MemoryError, _Unsupported, np.linalg.LinAlgError):
        pass
    except cp.cuda.memory.OutOfMemoryError:
        pass
    # The upper factor and Cartesian coefficients are still untouched.
    return u, weight


class ExchangeGradientMap:
    """Store U and sparse rows of C T instead of materializing C T U.

    Only the one-device, retained mixed exchange fit uses this form. Its
    inverse is the original unscaled L^-T from the checked factorization.
    The subsequent balancing and screening of SCF panels must never write
    into this array.
    """

    def __init__(self, factor, rows):
        self.factor = factor
        self.rows = rows
        self.shape = rows.shape
        # Preserve the dense admission test, even though U is smaller.
        self.nbytes = 8 * rows.shape[0] * rows.shape[1]

    @classmethod
    def plan(cls, lib, factor, cart, rotation):
        if not all(hasattr(lib, name) for name in (
                'exchange_derivative_map_upper', 'exchange_derivative_map_rows',
                'exchange_derivative_map_pairs')):
            return None
        m, n = cart.shape
        if (not 0 < n <= 7168 or not n <= m <= 12288 or rotation.shape != (n, n)
                or factor.shape != (n, n) or factor.dtype != np.float64
                or not factor.flags.c_contiguous):
            return None
        rows = (cart @ rotation).tocsr()
        rows.eliminate_zeros()
        rows.sort_indices()
        if (not rows.nnz or np.diff(rows.indptr).max() > 128
                or not np.isfinite(rows.data).all()
                or 12*rows.nnz + 4*(m+1) > 8*n*(m-n)):
            return None
        # Check the entire factor once. A bad triangular solve cannot be
        # shared with the gradient, even if the Cholesky check passed.
        flags = cp.empty(n, dtype=np.float64)
        rc = lib.exchange_derivative_map_upper(
            _pointer(factor), _pointer(flags), n, factor.size, n)
        if rc:
            raise RuntimeError(f'Exchange factor verification failed ({rc})')
        if flags.get().any():
            raise _Unsupported('Invalid upper exchange factor')
        return cls(factor, rows)

    def _expand(self, x, order):
        m, n = self.shape
        if (x.ndim != 2 or x.shape[0] != n or not 0 < x.shape[1] <= 65536
                or x.dtype != np.float64 or not x.flags.c_contiguous):
            raise ValueError('Invalid exchange gradient projection')
        if order is not None:
            if (order.shape != (m,) or order.dtype != np.int32
                    or not np.array_equal(np.sort(order), np.arange(m))):
                raise ValueError('Invalid gradient row order')
            rows = self.rows[order]
        else:
            rows = self.rows
        p = cp.asarray(np.ascontiguousarray(rows.indptr, dtype=np.int32))
        idx = cp.asarray(np.ascontiguousarray(rows.indices, dtype=np.int32))
        w = cp.asarray(np.ascontiguousarray(rows.data, dtype=np.float64))
        k = x.shape[1]
        out = cp.empty((m, k), dtype=np.float64)
        operands = (p, idx, w, x, out)
        rc = _library().exchange_derivative_map_rows(
            *map(_pointer, operands), n, m, k, rows.nnz, *(a.size for a in operands))
        if rc:
            raise RuntimeError(f'Exchange gradient projection failed ({rc})')
        return out

    def dense(self, order=None):
        """Materialize the unscreened map for a general gradient."""
        return self._expand(self.factor, order)

    @staticmethod
    def _pairs(full, packed, pack):
        m, o, _ = full.shape
        rc = _library().exchange_derivative_map_pairs(
            _pointer(full), _pointer(packed), m, o, full.size, packed.size, int(pack))
        if rc:
            raise RuntimeError(f'Symmetric pair conversion failed ({rc})')

    def _triangle_storage(self, occ):
        """Return the second offset and live byte budget, or None if unsuitable."""
        m, n = self.shape
        if not (0 < n <= 7168 and n <= m <= 12288 and 200 <= occ <= 361):
            return None
        k = occ * (occ + 1) // 2
        offset = (n*k + 63) // 64 * 64
        if k > 65536 or offset + n*k > m*occ**2 or m*occ**2 >= 2**31:
            return None
        # One full result, packed Cartesian rows, and the auxiliary Gram.
        # Leave 64 MiB for sparse row tables and a further 8 GiB free.
        return offset, 8*m*(occ*occ + k + m) + (64 << 20) + (8 << 30)

    def symmetric(self, fit, order):
        """Apply U first, then C T. Return full pairs and the weighted triangle."""
        m, n = self.shape
        if (not isinstance(fit, cp.ndarray) or fit.ndim != 3 or fit.shape[0] != n
                or fit.shape[1] != fit.shape[2] or not 0 < fit.shape[1] <= 361
                or not fit.flags.c_contiguous or fit.dtype != np.float64):
            return None
        occ = fit.shape[1]
        k = occ * (occ+1) // 2
        layout = self._triangle_storage(occ)
        full = None
        if layout is None:
            pairs = cp.empty((n, k), dtype=np.float64)
            z = cp.empty_like(pairs)
        else:
            # Two disjoint triangles in the as yet unwritten result. The
            # in-order queue finishes reading z into a separate packed
            # array before _pairs expands that array back over both views.
            offset, _ = layout
            full = cp.empty((m, occ, occ), dtype=np.float64)
            slab = full.reshape(-1)
            pairs = slab[:n*k].reshape(n, k)
            z = slab[offset:offset+n*k].reshape(n, k)
            if (pairs.data.ptr != full.data.ptr or
                    z.data.ptr != full.data.ptr + 8*offset):
                raise RuntimeError('Invalid exchange triangle storage')
        self._pairs(fit, pairs, True)
        # Column-major DGEMM sees (U @ pairs).T. In a strip starting
        # at i, the first i columns of every participating row are zero.
        mkl = cp.cuda.cublas._onemkl()
        block = 512
        for i in range(0, n, block):
            mkl.onemkl_dgemm(
                0, 0, k, min(block, n-i), n-i, 1.,
                int(pairs.data.ptr) + 8*i*k, k, int(self.factor.data.ptr) + 8*i*(n+1), n,
                0., int(z.data.ptr) + 8*i*k, k)
        del pairs
        packed = self._expand(z, order)
        del z
        if full is None:
            full = cp.empty((m, occ, occ), dtype=np.float64)
        self._pairs(full, packed, False)
        return full, packed


def _field_probes(mol, projected, room):
    """Sample up to 48 existing s rows of the transformed Coulomb metric."""
    n = mol.nao
    # The sample is temporary. Allow both index vectors, a readback, the
    # sample itself and the maximum optional Cartesian fill map concurrently.
    if (room < 4*n*(128+3) + 48*(8*n+4) or projected.shape != (n, n)
            or projected.dtype != np.float64 or mol.cart):
        return None
    try:
        starts = mol.ao_loc_nr()
        log_target = np.log(.8)
        probes = []
        for a, b, _, _ in mol.aoslice_by_atom():
            ids = [i for i in range(a, b) if mol.bas_angular(i) == 0]
            if ids:
                # A diffuse probe sensitive to spatial extent. The probes
                # affect only the order of the common contraction axis.
                def distance(i):
                    return abs(np.log(mol.bas_exp(i)).mean() - log_target)
                probes.append(starts[min(ids, key=distance)])
        count = min(48, len(probes))
        if count == 0:
            return None
        rows = np.asarray(probes, dtype=np.int32)[np.arange(count)*len(probes)//count]
        if rows.min() < 0 or rows.max() >= n:
            return None
        return projected[cp.asarray(rows)].get()
    except (MemoryError, FloatingPointError):
        return None
    except cp.cuda.memory.OutOfMemoryError:
        return None


def _field_order(probes, weights):
    """Group similar field magnitudes in eights within each 32-term prefix."""
    n = len(weights)
    if (not 0 < n <= 7168 or probes.ndim != 2 or probes.shape[1] != n
            or not 0 < probes.shape[0] <= 48
            or not np.isfinite(probes).all() or not np.isfinite(weights).all()
            or not np.all(weights > 0)):
        return None
    f = len(probes)
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        x = np.log2(np.maximum(np.abs(probes.T * weights[:, None]), 2.**-50))
        x = np.pad(np.ascontiguousarray(x), ((0, (-n) % 32), (0, 0)))
        order = np.arange(len(x), dtype=np.int32)
        # Balanced binary partitions. Three power iterations estimate the
        # largest-variance direction without an eigensolver or random seed.
        for size in (32, 16):
            a = x.reshape(-1, size, f)
            perm = order.reshape(-1, size)
            a -= a.mean(axis=1, keepdims=True)
            pivot = np.einsum('rmf,rmf->rf', a, a).argmax(axis=1)
            t = a[np.arange(len(a)), :, pivot].copy()
            for _ in range(3):
                p = np.einsum('rmf,rm->rf', a, t)
                t = np.einsum('rmf,rf->rm', a, p)
                t /= np.sqrt(np.einsum('rm,rm->r', t, t)).clip(min=1.e-12)[:, None]
            idx = np.argsort(t, axis=1, kind='stable')
            row = np.arange(len(a))[:, None]
            perm[:] = perm[row, idx]
            if size == 32:
                a[:] = a[row, idx, :]
    return order[order < n]


def _pack_by_field(lib, probes, weights, order, u, packed, bounds):
    """Permute both operands before either Cartesian fill layout is created."""
    if probes is None:
        return None
    try:
        n = len(weights)
        nb = (n+31)//32
        pitch = 32*nb + 64
        if (u.shape != (n, n) or packed.shape != (pitch, pitch)
                or bounds.shape != (9, nb, 4*nb)
                or any(a.dtype != np.float64 for a in (u, packed, bounds))):
            return None
        q = _field_order(probes, weights)
        ids = np.arange(n, dtype=np.int32)
        if (q is None or q.dtype != np.int32 or not np.array_equal(q//32, ids//32)
                or not np.array_equal(np.sort(q), ids) or np.array_equal(q, ids)
                or not np.array_equal(np.sort(order), ids)):
            return None
        # Gather still reads the same sorted Cartesian columns. It writes
        # original column k at inv[k], opposite the row permutation of U.
        inv = np.empty_like(q)
        inv[q] = ids
        destination = inv[order]
        if not np.array_equal(q[destination], order):
            return None
        source = cp.asarray(q)
        perm = cp.asarray(destination)
        check = cp.full(n, -1, dtype=np.int32)
    except (MemoryError, FloatingPointError):
        return None
    except cp.cuda.memory.OutOfMemoryError:
        return None

    args = (u, source, packed, bounds, check)
    if not all(a.flags.c_contiguous for a in args) or perm.dtype != np.int32:
        return None
    rc = lib.exchange_pack_by_field(*map(_pointer, args), n, packed.shape[1],
                                    *(a.size for a in args))
    if rc == 1:
        return None
    if rc:
        raise RuntimeError(f'Packing reordered exchange metric failed ({rc})')
    if (not np.array_equal(check.get(), q)
            or not np.array_equal(perm.get(), destination)):
        return None
    return perm


class ExchangeMetric:
    """Workspace owned by one build. The gradient map may outlive it."""
    factor_gradient = False
    active = False
    term_bounds = False
    limit = 16384
    request_response = False
    probe_pairs = 0
    map_room = 0
    response = None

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
        # Include all bound and maxima planes, the 8-row peak buffer
        # and output masks. Fall back to aggregate screening first.
        nb = (n+31)//32
        pitch = 32*nb + 64
        nk = 4*nb
        left = (self.limit//32)*(pitch//8)
        right = nb*nk
        scratch += 8*(left + right + (self.limit//8)*pitch)
        scratch += 4*(self.limit//32)*nb*((nk+31)//32)
        if resident + scratch + 8.e9 > available:
            return None
        lib = _library()
        if not (hasattr(lib, 'exchange_pack_inverse') and hasattr(lib, 'exchange_project')):
            return None
        terms = 8*(7*left + 8*right)
        self.term_bounds = (hasattr(lib, 'exchange_pack_terms')
                            and hasattr(lib, 'exchange_project_terms')
                            and resident + scratch + terms + 8.e9 <= available)
        if self.term_bounds:
            scratch += terms
        try:
            self.probe_pairs = 0
            if self.request_response and 0 < aux.mol.natm <= 256:
                # Store the FP32 test charges and still leave room for
                # their double-precision orbital and reduction buffers.
                extra = 4*pairs*(aux.mol.natm+1) + 2.e9
                if resident + scratch + extra + 8.e9 < available:
                    self.probe_pairs = pairs
            # An optional component-major fill needs one more sparse
            # source-index map. Debit its exact bytes only if it fits.
            self.map_room = available - resident - scratch - 8.e9
            if self.probe_pairs:
                self.map_room -= extra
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
        from gpu4pyscf.df.df import _auxiliary_columns, int3c2e_bdiv, solve_triangular
        from gpu4pyscf.df._metric_factor import cholesky, NotPositiveDefinite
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
        if self.probe_pairs:
            self.response = ExchangeResponse.plan(
                lib, aux.mol, metric, cart, self.probe_pairs)
        first = _right_product(metric, rotation)
        probes = None
        if self.term_bounds and hasattr(lib, 'exchange_pack_by_field'):
            probes = _field_probes(aux.mol, first, self.map_room)
        del metric
        h = _right_product(first.T, rotation)
        del first
        try:
            lower = cholesky((h+h.T)*.5)
        except NotPositiveDefinite as exc:
            raise _Unsupported('Cholesky factorization failed') from exc
        del h
        u = cp.ascontiguousarray(
            solve_triangular(lower, cp.eye(n), lower=True, overwrite_b=True).T)
        del lower
        # U=L^-T, LL^T=T^T J T. Thus (T U)(T U)^T = J^-1.
        # Retain the original Cartesian ordering for the gradient. A
        # factored map needs only U on the device and sparse C T on the host.
        coef = ExchangeGradientMap.plan(lib, u, cart, rotation) if self.factor_gradient else None
        if coef is None:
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
        if self.term_bounds:
            pack = lib.exchange_pack_terms
            self.kernel = lib.exchange_project_terms
            planes, peaks = 9, 8
        else:
            pack = lib.exchange_pack_inverse
            self.kernel = getattr(lib, 'exchange_project_bounded', lib.exchange_project)
            planes = peaks = 1
        self.bounds = cp.empty((planes, nb, nk), dtype=np.float64)
        index, weight = _columns(cart @ (rotation @ sparse.diags(weights)))
        if self.term_bounds:
            # Never overwrite a retained inverse. Its extra work array
            # fits in the space of the previous dense Cartesian map.
            work = cp.empty_like(u) if isinstance(coef, ExchangeGradientMap) else u
            scaled, weight = _exchange_coordinates(lib, scaled, work, self.bounds, index, weight)
            del work
        order = np.lexsort((index[0], (index >= 0).sum(axis=0)))
        perm = _pack_by_field(lib, probes, weights, order, scaled, self.inverse, self.bounds)
        if perm is None:
            rc = pack(_pointer(scaled), _pointer(self.inverse), _pointer(self.bounds), n, pitch)
            if rc:
                raise _Unsupported('Cannot pack the metric on this queue')
            perm = cp.asarray(order.astype(np.int32))
        self.perm = perm
        self.index = cp.asarray(np.ascontiguousarray(index[:, order]))
        self.weight = cp.asarray(np.ascontiguousarray(weight[:, order]))
        self.panel = cp.empty((self.limit, pitch), dtype=np.float64)
        self.peak = cp.empty((self.limit//8, pitch), dtype=np.float64)
        self.flags = cp.empty((peaks, self.limit//32, pitch//8), dtype=np.float64)
        self.mask = cp.empty((self.limit//32, nb, (nk+31)//32), dtype=np.uint32)
        if self.panel.data.ptr % 64:
            raise _Unsupported('Unaligned input panel')
        return coef

    def pack(self, out, scales, boundary, values, first):
        """Pack four-pair scales and carry the partial block on the same queue."""
        if not self.active:
            return False
        fn = getattr(_library(), 'exchange_pack_panel', None)
        if fn is None:
            return False
        args = (out, scales, boundary, values)
        for a, dtype in zip(args, (np.int16, np.float32, np.float64, np.float64)):
            if (a.ndim != 2 or a.dtype != dtype or not a.flags.c_contiguous
                    or not hasattr(a.data, 'ptr')):
                return False
        n, pairs = out.shape
        rows = len(values)
        groups = 16*((pairs+63)//64)
        if (n != self.n or n > 7168 or not 0 < pairs <= 1 << 30
                or scales.shape != (n, groups) or boundary.shape != (64, n)
                or values.shape[1] != n or not 0 < rows <= 1 << 20
                or not 0 <= first <= pairs-rows):
            return False
        rc = fn(*map(_pointer, args), n, pairs, groups, first, rows,
                *(ctypes.c_int64(a.size) for a in args))
        if rc == 1:
            return False
        if rc:
            raise RuntimeError(f'PVC exchange pack failed ({rc})')
        return True

    def project(self, raw, out):
        """Fuse Cartesian gather, change of coordinates and triangular multiply."""
        if (raw.ndim != 2 or out.ndim != 2 or raw.shape[1] != self.cart
                or out.shape[1] != self.n or len(out) < len(raw)
                or not raw.flags.c_contiguous or not out.flags.c_contiguous
                or raw.dtype != np.float64 or out.dtype != np.float64):
            raise ValueError('Unexpected three-center exchange panel layout')
        if self.response is not None:
            self.response.gather(raw)
        args = tuple(map(_pointer, (self.index, self.weight, self.perm, self.inverse,
                                    self.bounds, self.panel, self.peak, self.flags, self.mask)))
        for pos in range(0, len(raw), self.limit):
            block = raw[pos:pos+self.limit]
            rc = self.kernel(_pointer(block), *args, _pointer(out[pos:]), len(self.index),
                             self.cart, len(block), self.n, self.pitch)
            if rc:
                raise RuntimeError(f'PVC three-center exchange projection failed ({rc})')
        return out[:len(raw)]


class _PairResponse:
    """Project a trial density change and scatter the charge correction."""

    def bind(self, index, n):
        """Build a private map with a single writer per unordered pair."""
        from gpu4pyscf.df._sparse_exchange import _first_indices

        pairs, probes = self.panel.shape
        if (self.count != pairs or index.shape != (pairs,) or not 0 < n <= 4096
                or not 0 < pairs <= n*n or index.dtype != np.int32):
            return False
        # Some shell blocks contain both orientations, including copies
        # that straddle a batch boundary. Suppress them in a private copy.
        addr = cp.asnumpy(index).copy()
        if addr.min() < 0 or addr.max() >= n*n:
            return False
        self.n = n
        self.address = cp.asarray(_first_indices(addr, n))
        self.scratch = cp.empty(((pairs+63)//64+2, probes), dtype=np.float64)
        self.peak = cp.empty(1, dtype=np.float32)
        return True

    def apply(self, fock, orbitals):
        if orbitals is None or fock.shape != (self.n, self.n) or fock.dtype != np.float64:
            return fock
        o, v, gap = orbitals
        if (o.dtype != np.float64 or v.dtype != np.float64 or gap.dtype != np.float64
                or o.shape[0] != self.n or v.shape[0] != self.n
                or gap.shape != (o.shape[1], v.shape[1])):
            return fock
        delta, damping = self._rotation(fock, o, v, gap)
        change = cp.ascontiguousarray(delta @ o.T)
        base = cp.ascontiguousarray(fock)
        out = cp.empty(fock.shape, dtype=np.float64)
        args = (self.panel, self.address, change, self.inverse, self.scratch, base, out, self.peak)
        rc = self.kernel(*map(_pointer, args), self.n, *self.panel.shape, ctypes.c_double(damping))
        if rc:
            raise RuntimeError(f'Applying exchange response failed ({rc})')
        # Reject nonfinite or exceptionally large orbital steps.
        return out if float(self.peak.get()[0]) < .5 else fock


class AtomicResponse(_PairResponse):
    """Damped inverse Coulomb metric of the compact RKS charge probes."""

    @classmethod
    def plan(cls, metric, packed, index, n):
        from gpu4pyscf.df._sparse_exchange import _supported

        if (not _supported() or not 0 < n <= 1600 or packed.ndim != 2 or
                packed.dtype != np.float32 or index.dtype != np.int32 or
                not 0 < packed.shape[0] <= 256 or metric.shape != (len(packed), len(packed)) or
                index.shape != (packed.shape[1],) or not 0 < index.size <= n*n):
            return None
        kernel = getattr(_library(), 'exchange_response', None)
        if kernel is None:
            return None
        # Scale the bare metric inverse to damp charge transfer. This avoids
        # expanding each probe into an AO matrix to form a full Hessian.
        inverse = .38 * np.linalg.inv(metric)
        if not np.isfinite(inverse).all() or np.max(np.abs(inverse)) > 1.e4:
            return None
        plan = cls()
        plan.kernel = kernel
        plan.panel = cp.ascontiguousarray(packed.T)
        plan.count = index.size
        plan.inverse = cp.asarray(np.ascontiguousarray(inverse, dtype=np.float64))
        return plan if plan.bind(index, n) else None

    @staticmethod
    def _rotation(fock, o, v, gap):
        # Contract the smaller occupied dimension first.
        return -v @ (((o.T @ fock) @ v) / gap).T, .91


class ExchangeResponse(_PairResponse):
    """Coarse electrostatic response for the restricted DIIS update.

    Use one auxiliary s function per atom as a test charge. For a
    linearized occupied orbital change dC, fit 2*(dC C.T + C dC.T)
    to the existing *mixed-range* interaction in this small basis.
    Only an SCF search direction uses the resulting potential. The
    Fock residuals, energies and gradients still use the physical fit.
    """

    @classmethod
    def plan(cls, lib, mol, metric, cart, pairs):
        if not (hasattr(lib, 'exchange_collect_probes') and hasattr(lib, 'exchange_response')):
            return None
        # Prefer a moderately diffuse probe. Use the geometric mean
        # exponent to rank contracted shells without changing the basis.
        offset = mol.ao_loc_nr()
        chosen = {}
        for j in range(mol.nbas):
            if mol.bas_angular(j):
                continue
            a = mol.bas_atom(j)
            target = 0.48 if mol.atom_charge(a) == 1 else 0.8
            distance = abs(np.mean(np.log(mol.bas_exp(j))) - np.log(target))
            if a not in chosen or chosen[a][0] > distance:
                chosen[a] = distance, int(offset[j])
        if len(chosen) != mol.natm:
            return None
        columns = np.asarray([chosen[i][1] for i in range(mol.natm)], dtype=np.int32)
        probes = cart[:, columns].tocsc()
        probes.eliminate_zeros()
        if not np.all(np.diff(probes.indptr) == 1):
            return None
        ix = cp.asarray(columns)
        small = metric[ix][:, ix].get()
        try:
            inverse = np.linalg.inv(small)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(inverse)):
            return None
        return cls(lib, cart.shape[0], pairs, probes.indices, probes.data, inverse)

    def __init__(self, lib, cart, pairs, columns, weights, inverse):
        m = len(columns)
        if (columns.shape != (m,) or weights.shape != (m,) or inverse.shape != (m, m)
                or not 0 < m <= 256 or pairs <= 0 or columns.dtype.kind not in 'iu'
                or np.any(columns < 0) or np.any(columns >= cart)):
            raise ValueError('Invalid exchange response dimensions')
        self.collect = lib.exchange_collect_probes
        self.kernel = lib.exchange_response
        self.cart = cart
        self.columns = cp.asarray(np.ascontiguousarray(columns, dtype=np.int32))
        self.weights = cp.asarray(np.ascontiguousarray(weights, dtype=np.float64))
        self.inverse = cp.asarray(np.ascontiguousarray(inverse, dtype=np.float64))
        self.panel = cp.empty((pairs, len(columns)), dtype=np.float32)
        self.count = 0
        self.address = None

    def gather(self, raw):
        end = self.count + len(raw)
        if (end > len(self.panel) or raw.shape != (len(raw), self.cart)
                or raw.dtype != np.float64 or not raw.flags.c_contiguous):
            raise ValueError('Unexpected number of exchange pairs')
        dest = self.panel[self.count:end]
        args = tuple(map(_pointer, (raw, self.columns, self.weights, dest)))
        rc = self.collect(*args, len(raw), self.cart, len(self.columns))
        if rc:
            raise RuntimeError(f'Collecting exchange probes failed ({rc})')
        self.count = end

    @staticmethod
    def _rotation(fock, o, v, gap):
        return -v @ ((v.T @ (fock @ o)) / gap.T), .8
