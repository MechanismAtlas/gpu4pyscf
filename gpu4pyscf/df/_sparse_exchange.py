# Licensed under the Apache License, Version 2.0.
"""PVC exchange contractions over the existing screened AO pairs.

The auxiliary block is contiguous, so a subgroup can use matrix units on a
single irregular AO row. Plans have the same lifetime as a single DF build.
"""

import ctypes

import cupy as cp
import numpy as np

from gpu4pyscf.lib.dpnp_helper import libdpnp_helper, split_to_bf16_pair


def _ptr(a):
    return ctypes.c_void_p(a.data.ptr)


def _stream():
    return ctypes.c_void_p(cp.cuda.get_current_stream().ptr)


def _align(n, width):
    return (n + width - 1) // width * width


def _supported():
    check = getattr(libdpnp_helper, 'sycl_pvc_exchange_supported', None)
    return check is not None and check(_stream()) == 1


def _row_weights(scales):
    """Sum squared block maxima, excluding the empty-block sentinel."""
    rank = getattr(libdpnp_helper, 'spk_row_weights', None)
    if (rank is not None and scales.dtype == np.float32 and scales.flags.c_contiguous
            and scales.size and _supported()):
        weight = cp.empty(len(scales), dtype=np.float64)
        if rank(_ptr(scales), _ptr(weight), *map(int, scales.shape), _stream()):
            raise RuntimeError('SYCL exchange row reduction failed')
        return weight
    weight = cp.empty(len(scales), dtype=np.float32)
    chunk = max(1, (1 << 25) // scales.shape[1])
    for i in range(0, len(scales), chunk):
        s = scales[i:i+chunk]
        weight[i:i+len(s)] = cp.sum(cp.where(s == 1., 0., s*s), axis=1)
    return weight


def _rank_rows(scales):
    """Rank complete auxiliary functions by the squared quantization scales."""
    return np.argsort(-_row_weights(scales).get(), kind='stable')


def _leading_only_start(ranked, block):
    """Bound the low-weight suffix of a coarse exchange preconditioner."""
    # A proxy for the size of the integrals, not an error bound on K.
    # Keep both residuals for at least 60% of rows and 98% of the
    # weight. Round the first eligible row up to an auxiliary boundary.
    suffix = np.cumsum(ranked[::-1], dtype=np.float64)
    if not (len(suffix) and np.isfinite(suffix[-1]) and suffix[-1] > 0):
        return len(ranked)
    n = len(ranked)
    low = np.searchsorted(suffix, .02 * suffix[-1], side='right')
    first = n - min(int(low), (2 * n) // 5)
    return min(n, ((first + block - 1) // block) * block)


def project_occupied(panel, coeff, out, work):
    """Form C.T @ (B C) without transposing the full AO tensor.

    The sparse projection and C are already contiguous FP32. Treat the
    occupied and auxiliary axes of B C as a single inner stride. Only
    the smaller occupied square has to be reordered. The last panel
    may include padding beyond the auxiliary basis.
    """
    nao, nocc, block = panel.shape
    width = nocc * block
    if work is None:
        work = cp.empty((nocc, width), dtype=np.float32)
    # Row-major C.T @ panel is column-major panel.T @ C. Keep FP32
    # accumulation independent of the mode used for SCF predictors.
    cp.cuda.cublas._onemkl().onemkl_sgemm(
        0, 1, width, nocc, nao, 1., int(panel.data.ptr), width,
        int(coeff.data.ptr), nocc, 0., int(work.data.ptr), width, 0)
    out[:] = work.reshape(nocc, nocc, block).transpose(2, 1, 0)[:len(out)]
    return work


class SplitOccupiedFit:
    """Compute the symmetric occupied fit in the already split RKS build.

    C and R=B C each have two scaled components. The ordinary projection
    initializes the first panel and the FP32 work array. After that the
    Gram update reads only the split R. The start of its idle FP32 buffer
    can therefore hold both transposed halves of C for the entire build.
    """

    @classmethod
    def plan(cls, coeff, panel, scratch, work, out, alpha):
        launch = getattr(libdpnp_helper, 'spk_occupied_fit', None)
        if launch is None or work is None or not _supported():
            return None
        n, occ = coeff[0].shape
        if (not 3072 <= n <= 6144 or not 32 <= occ <= 768 or occ % 32 or
                not 0. < alpha <= np.finfo(np.float32).max or len(out) < 1):
            return None
        layout = [(c, np.uint16, (n, occ)) for c in coeff]
        layout.extend((r, np.uint16, (n, occ, 64)) for r in panel)
        # A centered build uses the old projection buffer for both
        # halves of R. In this case only the packed C needs its own space.
        packed = (_align(n, 16), occ)
        shape = packed if scratch.shape == packed else (n, occ, 64)
        layout.extend(((scratch, np.float32, shape),
                       (work, np.float32, (occ, occ * 64)),
                       (out, np.float32, (len(out), occ, occ))))
        ranges = []
        for a, dtype, shape in layout:
            if (a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous or
                    a.data.ptr % 64):
                return None
            ranges.append((a.data.ptr, a.data.ptr + a.nbytes))
        ranges.sort()
        if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
            return None
        obj = cls()
        obj.launch = launch
        obj.operands = (*coeff, *panel, scratch, work)
        obj.inputs = tuple(_ptr(a) for a in obj.operands)
        obj.capacity = tuple(map(ctypes.c_size_t, (coeff[0].size, panel[0].size,
                                                 2 * scratch.size, work.size)))
        obj.n, obj.occ = n, occ
        obj.first = True
        obj.alpha = ctypes.c_float(alpha)
        obj.out = out
        return obj

    def apply(self, high, low, start, stop):
        # The caller owns the same split operands and scratch until the
        # last auxiliary panel. Queue order makes previous reads complete
        # before either of the two panel components is overwritten.
        if not (0 <= start < stop <= len(self.out) and stop - start <= 64):
            raise ValueError('Invalid occupied fit range')
        if high.data.ptr != self.inputs[2].value or low.data.ptr != self.inputs[3].value:
            raise RuntimeError('Split exchange workspace changed during contraction')
        dest = self.out[start:stop]
        if self.launch(*self.inputs, _ptr(dest), self.n, self.occ, stop - start,
                       self.alpha, int(self.first), *self.capacity,
                       ctypes.c_size_t(dest.size), _stream()):
            raise RuntimeError('SYCL occupied fit contraction failed')
        self.first = False


class FittedExchange:
    """Apply K to the occupied orbitals instead of forming its entire Gram.

    The projection used by the analytic gradient is Y[L] = C.T B[L] C.
    Accumulate K C = sum_L (B[L] C) Y[L] in auxiliary blocks. Keep the
    virtual block of the same-geometry reference, with the usual symmetric
    completion. The current energy and force use the current occupied fit.
    """

    @staticmethod
    def available():
        return (_supported() and
                hasattr(cp.cuda.cublas._onemkl(), 'onemkl_fitted_exchange'))

    @classmethod
    def plan(cls, reference, coeff, total, occ, offsets):
        # Having the panel operation and a usable input layout are
        # prerequisites for allocating an additional occupied fit.
        if reference is None or not cls.available() or coeff.ndim < 2:
            return None
        n = coeff.shape[-2]
        if (not 3072 <= n <= 4096 or not 200 <= occ <= 352 or occ % 32
                or coeff.size != n*occ or coeff.dtype != np.float64
                or coeff.shape[-1] != occ or not 0 < total <= 7168
                or not offsets or offsets[0] != 0
                or sorted(offsets) != list(range(0, total, 64))):
            return None
        for a in (reference.reference, reference.overlap):
            if a is None or a.shape != (n, n) or a.dtype != np.float64:
                return None
        obj = cls()
        obj.submit = cp.cuda.cublas._onemkl().onemkl_fitted_exchange
        obj.reference, obj.n, obj.occ = reference, n, occ
        obj.offsets, obj.index = tuple(offsets), 0
        try:
            obj.fit = cp.empty((total, occ, occ), dtype=np.float32)
            obj.x = cp.ascontiguousarray(coeff.reshape(n, occ))
            obj.packed = cp.empty((2, occ * 64, occ), dtype=np.uint16)
            obj.terms = cp.zeros((2, 8, n, occ), dtype=np.float32)
            obj.invalid = cp.zeros(1, dtype=np.uint32)
        except cp.cuda.memory.OutOfMemoryError:
            return None
        return obj

    def add(self, rh, rl, start, stop, scale):
        n, occ, i = self.n, self.occ, self.index
        if (i >= len(self.offsets) or start != self.offsets[i]
                or stop != min(len(self.fit), start+64)
                or not 0 < scale < np.inf):
            raise ValueError('Invalid occupied exchange panel')
        for a in (rh, rl):
            if a.shape != (n, occ, 64) or a.dtype != np.uint16 or not a.flags.c_contiguous:
                raise ValueError('Invalid split exchange operands')
        # As for the Gram, the leading auxiliary block has a separate sum.
        part = 0 if i == 0 else 1 + (i-1) % 7
        fit = self.fit[start:stop]
        high, cross = self.terms[0, part], self.terms[1, part]
        args = (rh, rl, fit, self.packed, high, cross, self.invalid)
        sizes = (rh.size, fit.size, self.packed.size, high.size)
        rc = self.submit(*map(_ptr, args), n, occ, stop-start,
                         ctypes.c_float(1. / (scale * 2048.)), *map(ctypes.c_size_t, sizes))
        if rc:
            raise RuntimeError(f'Occupied exchange update failed ({rc})')
        self.index += 1

    def symmetric(self):
        if self.index != len(self.offsets):
            raise RuntimeError('Incomplete occupied exchange contraction')
        z = (cp.sum(self.terms[0], axis=0, dtype=np.float64) +
             cp.sum(self.terms[1], axis=0, dtype=np.float64))
        if self.invalid.get()[0] or not bool(cp.all(cp.isfinite(z))):
            return None
        h = self.reference.half_matrix(self.x, z)
        full = h + h.T
        if not bool(cp.all(cp.isfinite(full))):
            return None
        return full.reshape(1, 1, self.n, self.n)


class CenteredGram:
    """Keep one rounded projection H and its leading Gram matrix during SCF.

    R = B C U, with a single orthogonal U shared by all auxiliary rows.
    Rotating the occupied index preserves R R.T. After alignment the small
    difference R-H can use its own FP16 scale. The cross product with the
    midpoint (R+H)/2 updates the full Gram matrix without a second GEMM.
    """

    gram = scale = None
    fused = False

    @classmethod
    def start(cls, df, exchange, coeff, available):
        source = df._cderi[0]
        block = exchange.block
        count = (len(source) + block - 1) // block
        size = 2 * count * coeff.size * block
        n, occ = coeff.shape
        fused = (3072 <= n <= 6144 and 32 <= occ <= 768 and occ % 32 == 0
                 and exchange.can_split and not exchange.direct
                 and hasattr(libdpnp_helper, 'spk_centered_split')
                 and hasattr(libdpnp_helper, 'spk_occupied_fit'))
        # For the fused path the reference coexists with only the FP32
        # fit. The larger gradient workspace is allocated after SCF drops
        # the reference. Keep a separate floor for the eigensolver.
        reserve = (max(8.5e9, 4 * len(source) * occ**2 + 6.5e9) if fused else
                   max(12.e9, 16 * len(source) * occ**2 + 6.e9))
        if (block != 64 or size > 15.e9 or available < size + reserve
                or coeff.dtype != np.float64 or source.dtype != np.int16
                or not hasattr(libdpnp_helper, 'spk_centered_gemm')):
            return None
        obj = cls()
        obj.exchange = exchange
        obj.source = source
        obj.fused = fused
        try:
            obj.coeff = coeff.copy()
            obj.reference = cp.empty((count, *coeff.shape, block), dtype=np.uint16)
        except cp.cuda.memory.OutOfMemoryError:
            # A competing worker can claim the space after the initial
            # estimate. No projection has been submitted for this cache.
            return None
        return obj

    def align(self, df, coeff, overlap):
        """Minimize the distance in the overlap metric, including sign changes."""
        if (self.source is not df._cderi[0] or self.exchange.source is not df._cderi_idx[0]
                or coeff.shape != self.coeff.shape or coeff.dtype != np.float64):
            return None, None
        cross = coeff.T @ (overlap @ self.coeff)
        try:
            left, singular, right = np.linalg.svd(cross.get())
        except np.linalg.LinAlgError:
            return None, None
        if not np.all(np.isfinite(singular)):
            return None, None
        rotation = cp.asarray(np.ascontiguousarray(left @ right))
        aligned = cp.ascontiguousarray(coeff @ rotation)
        # Avoid amplifying a large change of the occupied subspace.
        magnitude = float(cp.max(cp.abs(aligned - self.coeff)))
        if not np.isfinite(magnitude) or magnitude >= .25:
            return None, None
        return aligned.astype(np.float32), rotation

    def plan_fit(self, split, scale, buf, out):
        """Retain U.T C.T B C U without a full projection in FP32."""
        from gpu4pyscf.lib.cupy_helper import ndarray
        n, occ = self.coeff.shape
        size = n * occ * 64
        if (not self.fused or buf.dtype != np.float32 or not buf.flags.c_contiguous
                or buf.size < size or self.exchange.block != 64):
            return None
        try:
            pair = ndarray((2, n, occ, 64), dtype=np.uint16, buffer=buf)
            packed = cp.empty((_align(n, 16), occ), dtype=np.float32)
            work = cp.empty((occ, occ * 64), dtype=np.float32)
        except cp.cuda.memory.OutOfMemoryError:
            return None
        return SplitOccupiedFit.plan(split, (pair[0], pair[1]), packed, work,
                                     out, 1. / (self.scale * scale))

    def project(self, ib, mean, delta, alpha, out=None, *, pair=None):
        x = self.exchange
        if pair is not None and (not self.fused or out is not None):
            raise ValueError('Conflicting centered exchange outputs')
        if self.fused and out is None:
            ref = self.reference[ib]
            if not (mean.size == delta.size == ref.size and
                    x.ah.size == x.al.size and x.bh.size == x.bl.size and
                    (pair is None or pair[0].size == pair[1].size == ref.size)):
                raise ValueError('Invalid centered exchange panel')
            sizes = (x.ah.size, x.bh.size, x.meta.size, ref.size,
                     0 if pair is None else pair[0].size)
            err = libdpnp_helper.spk_centered_split(
                _ptr(x.ah), _ptr(x.al), _ptr(x.bh), _ptr(x.bl), _ptr(x.meta),
                _ptr(ref), _ptr(mean), _ptr(delta),
                _ptr(pair[0]) if pair is not None else None,
                _ptr(pair[1]) if pair is not None else None,
                x.nao, x.nocc, x.block, ctypes.c_float(alpha), ctypes.c_float(self.scale),
                len(x.gather), x.rows_b, *map(ctypes.c_size_t, sizes), _stream())
            if err:
                raise RuntimeError('SYCL split centered exchange contraction failed')
            return
        err = libdpnp_helper.spk_centered_gemm(
            _ptr(x.ah), _ptr(x.al), _ptr(x.bh), _ptr(x.bl), _ptr(x.meta),
            _ptr(self.reference[ib]), _ptr(out) if out is not None else None,
            _ptr(mean), _ptr(delta), x.nao, x.nocc, x.block,
            ctypes.c_float(alpha), ctypes.c_float(self.scale), _stream())
        if err:
            raise RuntimeError('SYCL centered exchange contraction failed')

    @staticmethod
    def restore(fit, rotation):
        # The left coefficient in (C U).T B C was rotated for the Gram
        # update. The right coefficient stayed in the original basis.
        rotation = rotation.astype(np.float32)
        for i in range(0, len(fit), 128):
            block = fit[i:i+128]
            block[:] = cp.matmul(rotation, block)



class ExchangePrediction:
    """Update the dominant auxiliary rows between complete exchange builds.

    K is a sum of independent Gram matrices over auxiliary rows. Rank them
    by the squared block maxima already available in the quantization
    scales. The last complete coarse exchange uses the same integrals
    as the first fine-grid build. When available, save its two tails and
    update the dominant 15% of rows, expanding to 25% on step three
    or step two with a fitted response. The shorter transition uses
    12% and 22% for one step each. Always revert to complete builds
    in the original order for convergence and gradients.
    """

    def __init__(self, state, *, coarse=False):
        self.state = state
        self.first = 0 if coarse else 1
        # Stronger preconditioning reaches the larger explicit update sooner.
        fitted = state.get('fit_response') is not None or state.get('short_transition')
        self.expand = 2 if coarse and fitted else 3
        self.source = self.rows = None
        self.tails = {}
        self.rotated = False
        self.updated = None

    def select(self, df, block, nao, available):
        step = self.state['fine_steps']
        q = df._cderi[0]
        if self.first < step <= 3 and q is self.source and self.tails:
            return self.rows[:self.cuts[int(step >= self.expand)]]
        if (step != self.first or self.source is not None or len(q) < 4 * block
                or available < 64 * nao**2 + 1.e9
                or not hasattr(libdpnp_helper, 'spk_decode_selected')):
            return None
        self.rotated = getattr(df, '_rotated_metric', False)
        weights = _row_weights(df._cderi_scales[0]).get()
        indices = np.argsort(-weights, kind='stable')
        self.source = q
        self.leading_only = len(q)
        if self.rotated and step == 0 and nao >= 3072:
            self.leading_only = _leading_only_start(weights[indices], block)
        fractions = (.12, .22) if self.state.get('short_transition') else (.15, .25)
        self.cuts = tuple(block * max(1, round(f * len(q) / block)) for f in fractions)
        self.cut = self.cuts[0]
        self.prefixes = {}
        self.rows = cp.asarray(indices, dtype=np.int32)
        return self.rows

    def capture(self, vk, cross, lower):
        """Snapshot the leading rows from the running split-product sum."""
        term = cross.astype(np.float64)
        prefix = vk.astype(np.float64) + (term + term.transpose(0, 1, 3, 2))
        if lower:
            from gpu4pyscf.lib.cupy_helper import hermi_triu
            hermi_triu(prefix[0, 0], hermi=1, inplace=True)
        self.prefixes[self.cut] = prefix
        # The two fractions may round to the same complete block.
        self.cut = self.cuts[1] if self.cut < self.cuts[1] else -1

    def complete(self, vk):
        step = self.state['fine_steps']
        if step == self.first:
            self.tails = {n: vk - v for n, v in self.prefixes.items()}
            self.prefixes.clear()
        else:
            vk += self.tails[self.cuts[int(step >= self.expand)]]
            self.updated = step
            self.state['predicted_step'] = step


def _index_library():
    from gpu4pyscf.lib.onemkl_lapack import libonemkl
    return libonemkl


def _host_indices(addr, nao, limit, wide=False):
    return (0 < nao <= limit and addr.ndim == 1 and 0 < len(addr) <= nao*nao
            and (wide or addr.dtype in (np.int32, np.uint32))
            and addr.flags.c_contiguous and addr.flags.aligned
            and getattr(cp, '__gpu4pyscf_cupy_facade__', False))


def _host_ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


def _first_indices(addr, nao):
    """Suppress later copies of an unordered pair in a private host array."""
    if addr.flags.writeable and _host_indices(addr, nao, 8192):
        first = getattr(_index_library(), 'exchange_first', None)
        if first is not None and first(_host_ptr(addr), len(addr), nao):
            return addr
    i, j = np.divmod(addr, nao)
    key = np.minimum(i, j) * nao + np.maximum(i, j)
    _, first = np.unique(key, return_index=True)
    keep = np.zeros(len(addr), dtype=bool)
    keep[first] = True
    addr[~keep] = -1
    return addr


def _exchange_rows(addr, nao):
    """Group AO rows with identical sparsity, keeping j in ascending order."""
    if _host_indices(addr, nao, 6144):
        plan = getattr(_index_library(), 'exchange_rows', None)
        if plan is not None:
            # Each stored pair occurs in at most two rows. Each unique
            # row needs at most 15 further entries for panel padding.
            gather = np.empty(2*len(addr) + 15*nao, dtype=np.int32)
            loc = np.empty((len(addr), 2), dtype=np.int32)
            meta = np.empty((nao, 4), dtype=np.int32)
            counts = np.empty(2, dtype=np.int32)
            if plan(_host_ptr(addr), len(addr), nao, _host_ptr(gather),
                    _host_ptr(loc), _host_ptr(meta), _host_ptr(counts)):
                return gather[:counts[0]], loc, meta, int(counts[1])
    return _exchange_rows_numpy(addr, nao)


def _exchange_rows_numpy(addr, nao):
    i, j = np.divmod(addr, nao)
    ids = np.arange(len(addr), dtype=np.int32)
    source = np.full((nao, nao), -1, dtype=np.int32)
    source[i, j] = ids
    # A shell pair may contain both orientations. Match the first writer
    # selected by DF.loop, preserving the scale for that packed entry.
    rev = source[j, i]
    first = (rev < 0) | (ids <= rev)
    mask = (source >= 0) | (source.T >= 0)
    _, rows, pattern = np.unique(np.packbits(mask, axis=1), axis=0,
                                 return_index=True, return_inverse=True)
    pattern = pattern.ravel()
    active = mask[rows]
    counts = _align(active.sum(axis=1, dtype=np.int32), 16)
    sizes = counts[pattern]
    offsets = np.cumsum(counts, dtype=np.int32) - counts
    starts = np.cumsum(sizes, dtype=np.int32) - sizes
    pos = active.cumsum(axis=1, dtype=np.int32) - 1
    row, col = active.nonzero()
    gather = np.full(int(counts.sum()), -1, dtype=np.int32)
    gather[offsets[row] + pos[row, col]] = col
    # Map each stored integral to at most two slots in the packed B operand.
    loc = np.full((len(addr), 2), -1, dtype=np.int32)
    loc[first, 0] = (starts[i] + pos[pattern[i], j])[first]
    other = first & (i != j)
    loc[other, 1] = (starts[j] + pos[pattern[j], i])[other]
    meta = np.column_stack((np.arange(nao, dtype=np.int32), offsets[pattern],
                            starts, sizes))
    return gather, loc, meta, int(sizes.sum())


class GramWorkspace:
    """Reuse the idle FP32 and split buffers for whole 64-auxiliary panels.

    Each split row starts 32 half values after the natural row stride.
    This changes the XMX memory accesses while preserving the scale probe,
    reduction lengths, auxiliary order, dense reference and force panels.
    """

    @staticmethod
    def eligible(exchange):
        return (exchange is not None and not exchange.direct and exchange.can_split
                and exchange.block == 64 and 3072 <= exchange.nao <= 6144
                and 32 <= exchange.nocc <= 768 and exchange.nocc % 32 == 0
                and hasattr(libdpnp_helper, 'spk_gram_split'))

    @classmethod
    def allocate(cls, exchange, count):
        if cls.eligible(exchange):
            # The backing has exactly the size of the two previous allocations.
            # A failure to reserve one large block need not rule out two smaller ones.
            try:
                return cp.empty((2, count), dtype=np.uint16)
            except cp.cuda.memory.OutOfMemoryError:
                pass
        return (cp.empty(count, dtype=np.uint16), cp.empty(count, dtype=np.uint16))

    @classmethod
    def plan(cls, exchange, projection, pair):
        if isinstance(pair, tuple) or not cls.eligible(exchange):
            return None
        x = exchange
        n, o = x.nao, x.nocc
        size = n * o * 64
        if (projection.dtype != np.float32 or not projection.flags.c_contiguous or
                projection.size < size or pair.dtype != np.uint16 or
                not pair.flags.c_contiguous or pair.ndim != 2 or
                pair.shape[0] != 2 or pair.shape[1] < size):
            return None
        rows_a, rows_b = len(x.gather), x.rows_b
        # Only the direct path can swap the integral panels in blocks().
        arrays = (x.ah, x.al, x.bh, x.bl, x.meta)
        for a, count in zip(arrays[:4], (rows_a*o, rows_a*o, rows_b*64, rows_b*64)):
            if a.size != count or a.dtype != np.uint16 or not a.flags.c_contiguous:
                return None
        if x.meta.shape != (n, 4) or x.meta.dtype != np.int32 or not x.meta.flags.c_contiguous:
            return None
        obj = cls()
        obj.launch = libdpnp_helper.spk_gram_split
        obj.buffers = (projection, pair, *arrays)
        obj.inputs = tuple(map(_ptr, arrays))
        obj.high, obj.low = int(projection.data.ptr), int(pair.data.ptr)
        obj.shape = (n, o, 64)
        obj.stride = o * 64 + 32
        obj.sizes = (rows_a, rows_b, ctypes.c_size_t(x.ah.size),
                     ctypes.c_size_t(x.bh.size), ctypes.c_size_t(x.meta.size))
        obj.dense = ctypes.c_size_t(size)
        obj.left = ctypes.c_size_t(2 * projection.size)
        obj.right = ctypes.c_size_t(pair.size)
        return obj

    def project(self, alpha, scale, *, leading=False, reference=None, saved=None):
        if reference is not None and saved is not None:
            return False
        panel = saved if reference is None else reference
        if panel is not None and (leading or panel.shape != self.shape or
                                  panel.dtype != np.uint16 or not panel.flags.c_contiguous):
            return False
        status = self.launch(
            *self.inputs, _ptr(reference) if reference is not None else None,
            _ptr(saved) if saved is not None else None, ctypes.c_void_p(self.high),
            None if leading else ctypes.c_void_p(self.low), *self.shape,
            ctypes.c_float(alpha), ctypes.c_float(scale), *self.sizes,
            self.dense if panel is not None else ctypes.c_size_t(0), self.left,
            ctypes.c_size_t(0) if leading else self.right, _stream())
        if status == 1:
            return False
        if status:
            raise RuntimeError('SYCL exchange Gram projection failed')
        return True



class Exchange:
    """Compute R[i,o,L] = sum_j B[L,i,j] C[j,o] in scaled split FP16."""

    block = 64
    direct = False
    _adjacent = False

    @classmethod
    def plan(cls, df, nao, nocc, available):
        nao, nocc = int(nao), int(nocc)
        source = df._cderi_idx[0]
        direct = df._cderi[0].dtype == np.float32
        cached = getattr(df, '_sparse_exchange', None)
        if (cached is not None and cached.source is source and cached.direct == direct
                and (nao, nocc) == (cached.nao, cached.nocc)):
            return cached
        if nao > 6144 or not _supported():
            return None
        if direct:
            if (len(source) * 2 > nao**2 or available < 2.e9
                    or not hasattr(libdpnp_helper, 'spk_pack_f32')):
                return None
            pitch = shift = None
        else:
            if (df._cderi[0].dtype != np.int16 or len(source) * 4 > nao**2
                    or not hasattr(libdpnp_helper, 'spk_decode_group')
                    or not df._cderi_scales):
                return None
            blocks = (len(source) + 63) // 64
            pitch = df._cderi_scales[0].shape[1]
            shift = {blocks: 6, 4 * blocks: 4, 16 * blocks: 2}.get(pitch)
            if shift is None:
                return None
        gather, loc, meta, size = _exchange_rows(cp.asnumpy(source), nao)
        padded = _align(nocc, 16)
        # C pairs, B pairs, the projected R and its two split components.
        need = (4 * (len(gather) * padded + size * cls.block)
                + 8 * nao * nocc * cls.block + gather.nbytes + loc.nbytes + meta.nbytes)
        if (need > available * .45 or len(gather) * padded >= 2**31
                or size * cls.block >= 2**31 or not size):
            return None
        obj = cls()
        obj.nao, obj.nocc, obj.source = nao, nocc, source
        obj.direct = direct
        obj.pitch, obj.shift = pitch, shift
        obj.can_split = hasattr(libdpnp_helper, 'spk_split_gemm')
        obj.gather = cp.asarray(gather)
        # Both panel formats use the same low 24-bit destination and
        # partner-lane encoding. Only tag a plan its decoder can consume.
        adjacent = ('spk_pack_adjacent' if direct else 'spk_decode_adjacent')
        eligible = 768 <= nao <= 1600 if direct else 2048 <= nao
        if eligible and cls.block == 64 and hasattr(libdpnp_helper, adjacent):
            merge = getattr(_index_library(), 'spk_adjacent_stores', None)
            if merge is not None:
                count = merge(_host_ptr(loc), len(loc), size)
                if count < 0:
                    raise ValueError('Invalid sparse AO pair map')
                obj._adjacent = count > 1
        obj.loc = cp.asarray(loc)
        obj.meta = cp.asarray(meta, order='C')
        obj.rows_b = size
        obj.ah = cp.zeros((padded, len(gather)), dtype=np.uint16)
        obj.al = cp.zeros_like(obj.ah)
        obj.bh = cp.zeros((size, cls.block), dtype=np.uint16)
        obj.bl = cp.zeros_like(obj.bh)
        df._sparse_exchange = obj
        return obj

    def block_order(self, naux):
        # Preserve the first block for choosing the split-product scale.
        # Start subsequent sums with the tail of the triangular transform.
        offsets = range(0, naux, self.block)
        if self.direct:
            return list(offsets)
        return [*offsets[:1], *offsets[:0:-1]]

    def _panel_cache(self, q, scale):
        # The FP32 fit is immutable during one fixed-geometry SCF. Only
        # decoded integrals are reusable. Gather fresh orbitals at every step.
        if getattr(self, '_fit', None) is not q or self._scale != scale:
            from gpu4pyscf.lib.cupy_helper import get_avail_mem
            self._panels = {}
            self._fit, self._scale = q, scale
            free = get_avail_mem(exclude_memory_pool=True)
            # Several workers can share a tile for smaller orbitals.
            # Use the smaller budget even if this worker starts first.
            cap = 1.95e9 if self.nao < 1024 or free < 34.e9 else 9.6e9
            self._panel_bytes = self.bh.nbytes + self.bl.nbytes
            self._capacity = min(int(cap // self._panel_bytes),
                                 (len(q) + self.block - 1) // self.block)
        return self._panels

    def _can_store(self, count):
        if count >= self._capacity:
            return False
        # Other workers may start growing their caches on this tile too.
        # Recheck HBM every two blocks and leave room for the final solve.
        if count % 2 == 0:
            from gpu4pyscf.lib.cupy_helper import get_avail_mem
            need = min(2, self._capacity - count) * self._panel_bytes
            if get_avail_mem(exclude_memory_pool=True) < 27.5e9 + need:
                self._capacity = count
                return False
        return True

    def blocks(self, df, coeff, scale, rows=None, *, offsets=None, leading_from=None):
        hi, lo = coeff
        err = libdpnp_helper.spk_arows(
            _ptr(hi), _ptr(lo), _ptr(self.gather), _ptr(self.ah), _ptr(self.al),
            len(self.gather), self.nocc, _stream())
        if err:
            raise RuntimeError('SYCL exchange coefficient gather failed')
        q = df._cderi[0]
        scales = None if self.direct else df._cderi_scales[0]
        # Only exchange-only builds may request a subset. Decode the chosen
        # rows directly rather than gathering a second large integral tensor.
        source = q if rows is None else rows
        if offsets is None:
            offsets = range(0, len(source), self.block)
        panels = None
        if (self.direct and rows is None and getattr(df, '_cache_exchange_panels', False)
                and isinstance(q, cp.ndarray) and self.nocc * 2 == df.mol.nelectron):
            # Skip the temporary, often higher-rank, atomic guess.
            panels = self._panel_cache(q, scale)
        scratch = self.bh, self.bl
        quads = None
        if (self._adjacent and not self.direct and self.block == 64 and
                q.shape[1] % 4 == 0 and q.dtype == np.int16 and q.flags.c_contiguous and
                scales.dtype == np.float32 and scales.shape == (len(q), self.pitch) and
                scales.flags.c_contiguous and (rows is None or
                (rows.dtype == np.int32 and rows.ndim == 1 and rows.flags.c_contiguous))):
            quads = getattr(libdpnp_helper, 'spk_decode_quads', None)
        for ib, p in enumerate(offsets):
            sub = source[p:p+self.block]
            cacheable = panels is not None and p % self.block == 0
            if cacheable and p in panels:
                self.bh, self.bl = panels[p]
                try:
                    yield panels[p], sub
                finally:
                    self.bh, self.bl = scratch
                continue
            keep = cacheable and self._can_store(len(panels))
            bh, bl = scratch
            if keep:
                # The unpacker writes the active AO pairs only. Fall back
                # to the existing buffers if either reservation fails.
                try:
                    bh, bl = cp.zeros_like(self.bh), cp.zeros_like(self.bl)
                except cp.cuda.memory.OutOfMemoryError:
                    self._capacity = len(panels)
                    keep = False
            args = (_ptr(self.loc), _ptr(bh), _ptr(bl), q.shape[1],
                    self.block, len(sub))
            factor = ctypes.c_float(scale)
            if self.direct and self._adjacent:
                err = libdpnp_helper.spk_pack_adjacent(
                    _ptr(sub if rows is None else q), *args, factor,
                    None if rows is None else _ptr(sub), len(bh), _stream())
            elif self.direct:
                err = libdpnp_helper.spk_pack_f32(
                    _ptr(sub if rows is None else q), *args, factor,
                    None if rows is None else _ptr(sub), _stream())
            elif self._adjacent:
                tensor = sub if rows is None else q
                params = (_ptr(tensor), _ptr(scales[p:] if rows is None else scales),
                          *args, self.pitch, self.shift, factor,
                          None if rows is None else _ptr(sub), len(bh))
                err = 1
                if quads is not None:
                    # Only skip a residual that this panel's consumer already ignores.
                    leading = leading_from is not None and ib * self.block >= leading_from
                    err = quads(*params, len(tensor), int(leading), _stream())
                if err == 1:
                    err = libdpnp_helper.spk_decode_adjacent(*params, _stream())
            elif rows is None:
                err = libdpnp_helper.spk_decode_group(
                    _ptr(sub), _ptr(scales[p:]), *args, self.pitch, self.shift, factor, _stream())
            else:
                err = libdpnp_helper.spk_decode_selected(
                    _ptr(q), _ptr(scales), *args, self.pitch, self.shift, factor, _ptr(sub), _stream())
            if err:
                raise RuntimeError('SYCL exchange unpack failed')
            if keep:
                panels[p] = bh, bl
                self.bh, self.bl = bh, bl
            try:
                yield (bh, bl), sub
            finally:
                self.bh, self.bl = scratch

    def coarse_rows(self, df):
        """Leading rows for the first explicit coarse-grid exchange guess only."""
        if self.direct or not hasattr(libdpnp_helper, 'spk_decode_selected'):
            return None
        naux = len(df._cderi[0])
        if naux <= 8 * self.block:
            return None
        ratio = 0.6 if getattr(df, '_rotated_metric', False) else .5
        count = self.block * round(ratio * naux / self.block)
        order = _rank_rows(df._cderi_scales[0])
        return cp.asarray(order[:count], dtype=np.int32)

    @staticmethod
    def supports_coarse():
        return hasattr(libdpnp_helper, 'spk_coarse_gemm')

    def contract(self, out, alpha, *, coarse=False):
        if coarse:
            err = libdpnp_helper.spk_coarse_gemm(
                _ptr(self.ah), _ptr(self.bh), _ptr(self.meta), _ptr(out),
                self.nao, self.nocc, self.block, ctypes.c_float(alpha), _stream())
        else:
            err = libdpnp_helper.spk_gemm(
                _ptr(self.ah), _ptr(self.al), _ptr(self.bh), _ptr(self.bl),
                _ptr(self.meta), _ptr(out), self.nao, len(self.gather),
                self.nocc, self.block, ctypes.c_float(alpha), _stream())
        if err:
            raise RuntimeError('SYCL sparse exchange contraction failed')

    def contract_split(self, high, low, alpha, scale, *, out=None):
        """Write the Gram operands directly. Keep the FP32 result on request."""
        err = libdpnp_helper.spk_split_gemm(
            _ptr(self.ah), _ptr(self.al), _ptr(self.bh), _ptr(self.bl), _ptr(self.meta),
            _ptr(out) if out is not None else None,
            _ptr(high), _ptr(low) if low is not None else None,
            self.nao, self.nocc, self.block, ctypes.c_float(alpha),
            ctypes.c_float(scale), _stream())
        if err:
            raise RuntimeError('SYCL split exchange contraction failed')

    def add_gram(self, gemm, src, dest, stride, step, alpha):
        """Accumulate the lower triangle of the high product in row-major order."""
        n = self.nao
        # oneMKL sees the row-major destination as column-major. Each
        # column panel starts on its diagonal, so only the square on
        # that diagonal covers any upper triangle. Three rectangles save
        # work on large matrices. Round the leading widths up for XMX.
        if n >= 3072:
            width = ((n + 767) // 768) * 256
            cuts = (0, width, 2 * width, n)
        else:
            cut = n - ((n + 128) // 256) * 128
            cuts = (0, cut, n)
        for lo, hi in zip(cuts, cuts[1:]):
            x = src + 2 * lo * stride  # FP16 input
            y = dest + 4 * lo * (n + 1)  # FP32 diagonal offset
            if gemm(1, 0, hi-lo, n-lo, step, alpha, x, stride, x, stride, 1., y, n):
                raise RuntimeError('SYCL exchange Gram update failed')


def _gradient_rows(addr, nao):
    """Index the output by (j, i // 32). Negative slots are skipped."""
    # Rys gradient indices can be 64-bit even on a small system.
    wide = addr.dtype == np.int64
    if _host_indices(addr, nao, 8192, wide):
        name = 'exchange_gradient_rows64' if wide else 'exchange_gradient_rows'
        plan = getattr(_index_library(), name, None)
        if plan is not None:
            count = min(len(addr), nao * ((nao + 31) // 32))
            jobs = np.empty((count, 2), dtype=np.int32)
            slots = np.empty((count, 32), dtype=np.int32)
            used = plan(_host_ptr(addr), len(addr), nao, _host_ptr(jobs), _host_ptr(slots))
            if used > 0:
                return jobs[:used], slots[:used]
    return _gradient_rows_numpy(addr, nao)


def _gradient_rows_numpy(addr, nao):
    i, j = np.divmod(addr, nao)
    blocks = (nao + 31) // 32
    keys = j * blocks + i // 32
    present = np.zeros(nao * blocks, dtype=bool)
    present[keys] = True
    jobs = np.flatnonzero(present).astype(np.int32)
    inv = np.empty(len(present), dtype=np.int32)
    inv[jobs] = np.arange(len(jobs), dtype=np.int32)
    slots = np.full((len(jobs), 32), -1, dtype=np.int32)
    slots[inv[keys], i % 32] = np.arange(len(addr), dtype=np.int32)
    if np.count_nonzero(slots >= 0) != len(addr):
        return None
    return np.column_stack((jobs % blocks * 32, jobs // blocks)), slots


class PackedDoubleGradient:
    """Form the selected Rys pairs from a whole auxiliary panel in FP64."""

    @classmethod
    def plan(cls, addr, coeff, batch_size, block_size):
        n, occ = map(int, coeff.shape)
        batch = int(batch_size)
        if (not 0 < occ < n <= 2048 or occ > 192 or not 0 < batch <= 384
                or coeff.dtype != np.float64 or not 0 < len(addr) <= n*n
                or not _supported()):
            return None
        kernel = getattr(_index_library(), 'exchange_gradient_fp64', None)
        if kernel is None:
            return None
        # Include a contiguous copy of the coefficients and 34 int32
        # entries per job. Even this upper bound must fit inside just
        # the old dense AO tensor. Two other work arrays disappear.
        capacity = _align(n, 32)*occ + (n + occ)*occ*_align(batch, 32)
        jobs = min(len(addr), n*((n+31)//32))
        if capacity + n*occ + 17*jobs > int(block_size)*n*n:
            return None
        host = cp.asnumpy(addr)
        if not _host_indices(host, n, 2048, host.dtype == np.int64):
            return None
        if host.min() < 0 or host.max() >= n*n:
            return None
        mapping = _gradient_rows(host, n)
        if mapping is None:
            return None
        obj = cls()
        obj.batch = batch
        obj.count = len(addr)
        obj.kernel = kernel
        try:
            obj.work = cp.empty(capacity, dtype=np.float64)
            if obj.work.data.ptr % 64:
                return None
            obj.coeff = cp.ascontiguousarray(coeff)
            obj.pairs, obj.slots = (cp.asarray(x, order='C') for x in mapping)
        except cp.cuda.memory.OutOfMemoryError:
            return None
        return obj

    def project(self, density, alpha, out):
        n, occ = self.coeff.shape
        k = len(density)
        if (not 0 < k <= self.batch or density.shape != (k, occ, occ)
                or out.shape != (self.count, k) or out.dtype != np.float64
                or density.dtype != np.float64 or not out.flags.c_contiguous
                or not density.flags.c_contiguous):
            raise ValueError('Invalid FP64 exchange gradient panel')
        err = self.kernel(_ptr(self.coeff), _ptr(density), _ptr(self.pairs), _ptr(self.slots),
                          _ptr(self.work), _ptr(out), int(n), int(occ), k, len(self.pairs),
                          int(self.work.size), ctypes.c_double(alpha))
        if err:
            raise RuntimeError(f'SYCL FP64 exchange gradient failed ({err})')


class ExchangeGradient:
    """Contract the second occupied factor directly into packed Rys order."""

    _force = None

    @classmethod
    def plan(cls, addr, coeff, *, direct=False):
        nao, nocc = map(int, coeff.shape)
        if (nao > 8192 or not len(addr) or len(addr) * 3 > nao**2
                or not _supported()):
            return None
        mapping = _gradient_rows(cp.asnumpy(addr), nao)
        if mapping is None:
            return None
        if direct and nao >= 2048:
            projected = cls._projected(mapping, len(addr), coeff)
            if projected is not None:
                return projected
        obj = cls()
        obj.nao, obj.nocc = nao, nocc
        obj.padded = _align(nocc, 16)
        obj.ij, obj.slots = (cp.asarray(x, order='C') for x in mapping)
        a = cp.zeros((_align(nao, 32), obj.padded), dtype=np.float32)
        a[:nao, :nocc] = coeff
        obj.ah = cp.empty(a.shape, dtype=np.uint16)
        obj.al = cp.empty_like(obj.ah)
        split_to_bf16_pair(a, obj.ah, obj.al)
        obj.bh = cp.empty((nao, obj.padded, 64), dtype=np.uint16)
        obj.bl = cp.empty_like(obj.bh)
        return obj

    @classmethod
    def _projected(cls, mapping, pairs, coeff):
        """Fuse the two split projections on PVC with a shared packed layout."""
        n, occ = map(int, coeff.shape)
        plan = getattr(libdpnp_helper, 'pvc_force_plan', None)
        pack = getattr(libdpnp_helper, 'pvc_force_coeff', None)
        project = getattr(libdpnp_helper, 'pvc_force_project', None)
        if (plan is None or pack is None or project is None
                or not 1 <= occ <= 1024 or not 1 <= n <= 8192
                or not hasattr(libdpnp_helper, 'sycl_spgrad_project')):
            return None
        jobs, slots = mapping
        m = len(jobs)
        if (jobs.shape != (m, 2) or slots.shape != (m, 32)
                or any(a.dtype != np.int32 or not a.flags.c_contiguous for a in mapping)):
            return None
        starts = np.empty((m, 5), dtype=np.int32)
        loc = np.empty_like(slots)
        host = (jobs, slots, starts, loc)
        count = plan(*map(_host_ptr, host), n, pairs, m, *(int(a.size) for a in host))
        # Four 8-row starts, one j, 32 scatter slots and four per-thread
        # error flags must fit in the old two-index, 32-slot reservation.
        if not 0 < count <= m or 41*count > 34*m:
            return None
        obj = cls()
        obj.nao, obj.nocc, obj.count = n, occ, pairs
        obj.padded = p = _align(occ, 16)
        a = cp.zeros((_align(n, 32), p), dtype=np.float32)
        a[:n, :occ] = coeff
        obj.ah = cp.empty(a.shape, dtype=np.uint16)
        obj.al = cp.empty_like(obj.ah)
        rc = pack(_ptr(a), _ptr(obj.ah), _ptr(obj.al), int(a.shape[0]), p,
                  int(a.size), int(obj.ah.size), int(obj.al.size), _stream())
        if rc == 1:
            return None
        if rc:
            raise RuntimeError(f'SYCL exchange force coefficient packing failed ({rc})')
        del a
        obj.bh = cp.empty((n, p, 64), dtype=np.uint16)
        obj.bl = cp.empty_like(obj.bh)
        obj._d_hi = cp.empty((64, p, p), dtype=np.uint16)
        obj._d_lo = cp.empty_like(obj._d_hi)
        obj.ij = cp.asarray(starts[:count])
        obj.slots = cp.asarray(loc[:count])
        if (any(x.data.ptr % 64 for x in (obj.bh, obj.bl, obj._d_hi, obj._d_lo))
                or obj.slots.data.ptr % 32):
            return None
        obj._force_error = cp.zeros(4*count, dtype=np.uint32)
        obj._force = project
        return obj

    def _project_force(self, density, alpha, out):
        k = len(density)
        if (not 0 < k <= 64 or density.shape != (k, self.nocc, self.nocc)
                or density.dtype != np.float32 or not density.flags.c_contiguous
                or out.shape != (self.count, k) or out.dtype != np.float64
                or out.strides[1] != 8 or out.strides[0] % 8
                or not k <= out.strides[0]//8 <= 32768):
            raise ValueError('Invalid exchange force panel')
        stride = int(out.strides[0]//8)
        arrays = (self.ah, self.al, density, self._d_hi, self._d_lo, self.bh, self.bl,
                  self.ij, self.slots, self._force_error)
        span = ctypes.c_int64((self.count-1)*stride + k)
        rc = self._force(*map(_ptr, arrays), _ptr(out), self.nao, self.nocc, self.padded,
                         k, self.count, len(self.ij), stride, ctypes.c_float(alpha),
                         *(int(a.size) for a in arrays), span, _stream())
        if rc:
            raise RuntimeError(f'SYCL exchange force projection failed ({rc})')

    def check_projection(self):
        # Check all panels after the last in-order launch. Use one readback.
        if self._force is not None and np.any(self._force_error.get()):
            raise RuntimeError('Invalid sparse exchange force index')

    def prepare_projection(self):
        """Reserve the transposed split density instead of a dense AO product."""
        if self._force is not None:
            return True
        self._project = getattr(libdpnp_helper, 'sycl_spgrad_project', None)
        if self._project is None or self.nocc > 1024:
            return False
        self._d_hi = cp.empty((64, self.padded, self.padded), dtype=np.uint16)
        self._d_lo = cp.empty_like(self._d_hi)
        return True

    def project(self, density, alpha, out):
        if self._force is not None:
            return self._project_force(density, alpha, out)
        # Factor the density into the same three split BF16 products.
        # The first projection writes both halves of the packed second
        # operand directly, including zeros on every ragged edge.
        dk = len(density)
        assert density.shape == (dk, self.nocc, self.nocc) and 0 < dk <= 64
        assert density.flags.c_contiguous and density.dtype == np.float32
        err = self._project(
            _ptr(self.ah), _ptr(self.al), _ptr(density), _ptr(self._d_hi), _ptr(self._d_lo),
            _ptr(self.bh), _ptr(self.bl), self.nao, self.nocc, self.padded, dk, _stream())
        if err:
            raise RuntimeError('SYCL exchange gradient projection failed')
        self._contract(dk, alpha, out)

    def contract(self, tmp, alpha, out):
        if self._force is not None:
            raise ValueError('A direct projection requires an occupied density')
        # Transpose and split the first contraction, zeroing both ragged
        # dimensions. The final output is a *view* of a wider Rys batch.
        dk = int(tmp.shape[0])
        assert 0 < dk <= 64 and out.shape[1] == dk and out.strides[1] == 8
        err = libdpnp_helper.sycl_spgrad_transform(
            _ptr(tmp), _ptr(self.bh), _ptr(self.bl), self.nao, self.nocc,
            self.padded, dk, 64, _stream())
        if err:
            raise RuntimeError('SYCL exchange gradient transform failed')
        self._contract(dk, alpha, out)

    def _contract(self, dk, alpha, out):
        assert out.shape[1] == dk and out.strides[1] == 8 and out.dtype == np.float64
        err = libdpnp_helper.sycl_spgrad(
            _ptr(self.ah), _ptr(self.al), _ptr(self.bh), _ptr(self.bl), _ptr(out),
            _ptr(self.ij), _ptr(self.slots), len(self.ij), self.padded, dk,
            64, out.strides[0] // 8, ctypes.c_float(alpha), _stream())
        if err:
            raise RuntimeError('SYCL sparse exchange gradient contraction failed')


class ProjectionReference:
    """Reuse one FP64 occupied projection within a restricted SCF solve.

    For each auxiliary function B, save Y0 = B C0. Align the new occupied
    columns with an orthogonal matrix U. Then Y = B C U = Y0 + B (C U - C0).
    Only the second term uses the scaled split product. The action Y (Y.T C)
    is invariant to U. Undo U.T on Y.T C before using it for a gradient.
    Each update starts at Y0 so rounding errors do not accumulate over steps.
    """

    def __init__(self, df, coeff, exchange):
        self.source = df._cderi[0]
        self.exchange = exchange
        self.coeff = cp.ascontiguousarray(coeff).copy()
        self.count = 0
        n = len(self.source)
        block = exchange.block
        # Separate the auxiliary panels so a fragmented tile does not
        # need a contiguous multi-gigabyte allocation. The last panel
        # stores only its active columns, with the same stride as capture.
        self.data = [cp.empty(min(block, n - i) * coeff.size, dtype=np.float64)
                     for i in range(0, n, block)]

    @classmethod
    def plan(cls, df, coeff, available):
        nao, nocc = coeff.shape
        source = df._cderi[0]
        block = Exchange.block
        size = 8 * ((len(source) + block - 1) // block) * block * coeff.size
        # Keep additional headroom on shared tiles before reserving a
        # multi-gigabyte table. Other workers also build their gradients.
        reserve = 3 * size + (6.e9 if size <= 2.e9 else 25.e9)
        if (not isinstance(source, cp.ndarray) or source.dtype != np.float32
                or not source.flags.c_contiguous or coeff.dtype != np.float64
                or size > 6.4e9 or not hasattr(libdpnp_helper, 'spk_add_projection')):
            return None
        if reserve >= available and size > 2.e9:
            # The full K contraction has ended. Its optional decoded
            # panels and the reference below compete for HBM. Retain the
            # raw integral tensor and prefer the occupied projection.
            cache = getattr(df, '_sparse_exchange', None)
            if (getattr(cache, '_fit', None) is source and
                    (cache.nao, cache.nocc) == (nao, nocc) and cache._panels):
                from gpu4pyscf.lib.cupy_helper import get_avail_mem
                cache._panels.clear()
                cache._capacity = 0
                available = get_avail_mem(exclude_memory_pool=True)
        if reserve >= available:
            return None
        try:
            exchange = Exchange.plan(df, nao, nocc, available - size)
            if exchange is None or not exchange.direct:
                return None
            # Other processes on this tile may have reserved their panels
            # while the exchange indices were built. This cache is optional.
            free = cp.cuda.runtime.memGetInfo()[0]
            if reserve >= free:
                return None
            return cls(df, coeff, exchange)
        except cp.cuda.memory.OutOfMemoryError:
            # No panel has been consumed yet. Use the full FP64 contraction.
            return None

    def capture(self, index, panel):
        # The last panel uses its true width as the leading dimension.
        self.data[index][:] = panel.reshape(-1)
        self.count += panel.shape[1]

    def update(self, df, coeff):
        if (self.source is not df._cderi[0] or self.exchange.source is not df._cderi_idx[0]
                or self.count != len(self.source) or coeff.shape != self.coeff.shape
                or coeff.dtype != np.float64):
            return None
        from gpu4pyscf.lib.dpnp_helper import (
            cderi_fp16_scale, fp16_pow2_scale, split_to_fp16_pair)

        # Orthogonal Procrustes alignment in the AO coefficient norm.
        overlap = cp.ascontiguousarray(coeff).T @ self.coeff
        try:
            left, _, right = np.linalg.svd(overlap.get())
        except np.linalg.LinAlgError:
            return None
        rotation = cp.asarray(left @ right)
        delta = cp.ascontiguousarray(coeff @ rotation - self.coeff, dtype=np.float32)
        magnitude = float(cp.max(cp.abs(delta)))
        # An occupation change or unusually large displacement is better
        # handled by the existing dense FP64 contraction.
        if not np.isfinite(magnitude) or magnitude > .5:
            return None
        scale = fp16_pow2_scale(magnitude)
        high = cp.empty(delta.shape, dtype=np.uint16)
        low = cp.empty_like(high)
        split_to_fp16_pair(delta, high, low, pre_scale=scale)
        return _ProjectionUpdate(self, rotation, (high, low), scale, cderi_fp16_scale(df, 0))


class _ProjectionUpdate:
    def __init__(self, reference, rotation, split, coeff_scale, fit_scale):
        self.reference = reference
        self.rotation = rotation
        self.split = split
        self.fit_scale = fit_scale
        self.alpha = 1. / (coeff_scale * fit_scale)
        self.temp = cp.empty((*reference.coeff.shape, reference.exchange.block),
                             dtype=np.float32)

    def blocks(self, df):
        return self.reference.exchange.blocks(df, self.split, self.fit_scale)

    def project(self, index, out):
        x = self.reference.exchange
        nao, naux, nocc = out.shape
        if (x.direct and 768 <= nao <= 1600 and naux == x.block == 64
                and nocc % 4 == 0 and (nao, nocc) == (x.nao, x.nocc)
                and out.dtype == np.float64 and out.flags.c_contiguous
                and hasattr(libdpnp_helper, 'spk_update_projection')):
            anchor = self.reference.data[index]
            size = ctypes.c_size_t
            rc = libdpnp_helper.spk_update_projection(
                _ptr(x.ah), _ptr(x.al), _ptr(x.bh), _ptr(x.bl), _ptr(x.meta),
                _ptr(anchor), _ptr(out), nao, nocc, naux, len(x.gather), len(x.bh),
                ctypes.c_float(self.alpha), size(x.ah.size), size(x.bh.size),
                size(x.meta.size), size(anchor.size), size(out.size), _stream())
            if rc == 0:
                return
            if rc != 1:
                raise RuntimeError('SYCL occupied projection update failed')
        x.contract(self.temp, self.alpha)
        err = libdpnp_helper.spk_add_projection(
            _ptr(self.reference.data[index]), _ptr(self.temp), _ptr(out), nao, nocc, naux, _stream())
        if err:
            raise RuntimeError('SYCL occupied projection update failed')
