# Licensed under the Apache License, Version 2.0.
"""Independent FP64 references for the specialized SYCL contractions."""

from types import SimpleNamespace
import unittest

import cupy as cp
import numpy as np
from pyscf.dft import numint as cpu_numint

from gpu4pyscf.dft import numint


@unittest.skipUnless(getattr(cp, '__gpu4pyscf_cupy_facade__', False), 'SYCL only')
class DeviceKernels(unittest.TestCase):
    def test_tight_coulomb_restart(self):
        from gpu4pyscf.dft.omol25 import _tighten_coulomb
        for state in ({}, {'_response_j': False}):
            df = SimpleNamespace(int3c2e_cutoff=1.e-8, _inc_j_cache=object(), **state)
            _tighten_coulomb(df)
            self.assertTrue(df._response_j)
            self.assertIsNone(df._inc_j_cache)
            accurate = df._inc_j_cache = object()
            _tighten_coulomb(df)
            self.assertIs(df._inc_j_cache, accurate)
            self.assertEqual(df.int3c2e_cutoff, 1.e-8)

    def test_checked_metric(self):
        from unittest.mock import patch
        from gpu4pyscf.df import _metric_factor as solver

        rng = np.random.default_rng(237)
        lib = solver._native(17)
        for n in (1, 15, 16, 17, 64, 128, 257, 513):
            with self.subTest(n=n):
                b = rng.normal(size=(n, min(n, 24)))
                raw = b @ b.T + np.eye(n)
                a = cp.asarray(raw, order='F')
                factor = solver.cholesky(a)
                lower = factor.get()
                np.testing.assert_allclose(lower @ lower.T, raw, rtol=1.e-12, atol=1.e-12)
                np.testing.assert_array_equal(a.get(), raw)
                np.testing.assert_array_equal(np.triu(lower, 1), 0.)
                self.assertTrue((lower.diagonal() > 0.).all())
                if lib is None:
                    continue
                a = cp.ascontiguousarray(a)
                work = cp.empty(n*min(n, 512)+1, dtype=np.float64)
                self.assertTrue(solver._check(lib, a, factor, work))
                for i, j in ((n-1, 0), (0, n-1), (n-1, n-1)):
                    for value in (lower[i, j] + 1.e-6, np.inf, np.nan):
                        bad = lower.copy()
                        bad[i, j] = value
                        self.assertFalse(solver._check(lib, a, cp.asarray(bad), work))
                # A sign change on a whole column preserves L L.T.
                bad = lower.copy()
                bad[:, 0] *= -1.
                self.assertFalse(solver._check(lib, a, cp.asarray(bad), work))

        if lib is not None:
            # A false success from the device must never enter a solve.
            with patch.object(solver, '_check', side_effect=(False, True)) as checks, \
                    patch.object(solver, '_host_factor', wraps=solver._host_factor) as host:
                lower = solver.cholesky(a).get()
                host.assert_called_once()
                self.assertEqual(checks.call_count, 2)
                np.testing.assert_allclose(lower @ lower.T, raw, atol=1.e-12)
            with patch.object(solver, '_check', return_value=False), \
                    self.assertRaises(ArithmeticError):
                solver.cholesky(a)

    def test_metric_rank(self):
        from unittest.mock import patch
        from gpu4pyscf.df import _metric_factor as solver

        for eigenvalues in ([0., 1., 3.], [-1., 1., 3.]):
            a = cp.asarray(np.diag(eigenvalues))
            with self.assertRaises(solver.NotPositiveDefinite):
                solver.cholesky(a)
            w, v = solver.eigh(a)
            np.testing.assert_allclose(w.get(), eigenvalues, atol=1.e-14)
            np.testing.assert_allclose((v @ (v*w).T).get(), a.get(), atol=1.e-14)
        with patch.object(solver.linalg, 'eigh', return_value=(np.arange(3.), np.eye(3))), \
                self.assertRaises(ArithmeticError):
            solver.eigh(a)
        for bad in (cp.eye(5, dtype=np.float32), cp.empty((9, 7))):
            with self.assertRaises(ValueError):
                solver.cholesky(bad)

    def test_fused_eigenpair_check(self):
        from unittest.mock import patch
        from gpu4pyscf.dft import _omol25_scf as solver
        from gpu4pyscf.lib.onemkl_lapack import libonemkl
        kernel = getattr(libonemkl, 'onemkl_eigenpair_norms', None)
        if kernel is None:
            self.skipTest('Native eigenpair check not available')
        fast = solver._eigenpair_check

        def padded(x, trans):
            src = x.T if trans else x
            dst = cp.asarray(np.pad(src, ((0, 0), (0, 7))))[:, :n]
            return dst.T if trans else dst

        for n in (17, 129):
            w = np.linspace(.5, 1., n)
            w[0] = 1.e-7
            values = cp.asarray(w)
            a = np.diag(w)
            for bank in range(4):
                v = padded(np.eye(n), bank & 1)
                mat = padded(a, bank & 2)
                self.assertTrue(fast(kernel, mat, values, v, True))
                # Coupled reordering has no residual, but changes occupation.
                rev = cp.asarray(w[::-1].copy())
                rv = padded(np.eye(n)[:, ::-1], bank & 1)
                self.assertFalse(fast(kernel, mat, rev, rv, False))
                wrong = a.copy()
                wrong[0, 0] += 2.e-11
                rel = padded(wrong, bank & 2)
                self.assertFalse(fast(kernel, rel, values, v, True))
                self.assertTrue(fast(kernel, rel, values, v, False))
                wrong[0, 0] = a[0, 0] + .95e-11
                near = padded(wrong, bank & 2)
                self.assertFalse(fast(kernel, near, values, v, True))
                self.assertTrue(solver._valid_eigenpairs(near, values, v, overlap=True))
                for bad in (0., np.inf, np.nan):
                    broken = np.eye(n)
                    broken[-1, -1] = bad
                    self.assertFalse(fast(kernel, mat, values, padded(broken, bank & 1), True))
                self.assertFalse(fast(kernel, mat, values, cp.eye(2*n)[::2, ::2], True))
                self.assertFalse(fast(kernel, mat, values, v[:-1], True))
        # If the fused path cannot allocate its optional workspace, the
        # original checks must still run on both good and bad data.
        allocated = []
        original = cp.empty

        def fail_buffer(size, *args, **kwargs):
            if type(size) is int and size == 4*n and kwargs.get('dtype') == np.float64:
                allocated.append(size)
                raise MemoryError
            return original(size, *args, **kwargs)

        with patch.object(cp, 'empty', fail_buffer):
            self.assertTrue(solver._valid_eigenpairs(mat, values, v, overlap=True))
            self.assertFalse(solver._valid_eigenpairs(rel, values, v, overlap=True))
        self.assertEqual(allocated, [4*n, 4*n])

    def test_eigenpair_integrity(self):
        from gpu4pyscf.dft._omol25_scf import _valid_eigenpairs

        w = cp.asarray(np.array([1.2e-6, 1., 100.]))
        v = cp.eye(3)
        a = cp.diag(w)
        self.assertTrue(_valid_eigenpairs(a, w, v, overlap=True))
        # A joint permutation has zero residual, but changes the filling.
        self.assertFalse(_valid_eigenpairs(a, w[::-1].copy(), v[:, ::-1].copy()))
        # A small global residual can still damage the orthogonalizer.
        w_bad = w.copy()
        w_bad[0] += 1.2e-8
        self.assertFalse(_valid_eigenpairs(a, w_bad, v, overlap=True))

    def test_evaluation_releases_scf_reference(self):
        import gc
        import weakref
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft.omol25 import evaluate_omol25
        from gpu4pyscf.scf import hf

        mol = gto.M(atom='O 0 0 0; H 0.768 0.594 0; H -0.768 0.594 0',
                    basis='def2-tzvpd', verbose=0)
        kernel = hf._kernel
        calls = []

        def track(mf, *args, **kwargs):
            calls.append(weakref.ref(mf))
            result = kernel(mf, *args, **kwargs)
            calls.extend(weakref.ref(df) for df in mf.with_df._rsh_df.values())
            return result

        # Collection of the local DIIS type must not be necessary for
        # releasing SCF buffers before an independent evaluation.
        enabled = gc.isenabled()
        gc.disable()
        try:
            with patch.object(hf, '_kernel', track):
                result = evaluate_omol25(mol, return_dm=True)
            self.assertTrue(result['converged'])
            self.assertEqual(result['dm'].shape, (mol.nao, mol.nao))
            self.assertGreater(len(calls), 1)
            self.assertTrue(all(ref() is None for ref in calls))
        finally:
            if enabled:
                gc.enable()

    def test_balanced_grid_order(self):
        from gpu4pyscf.dft import gen_grid

        if not hasattr(gen_grid.libgdft, 'GDFT_grid_order_bytes'):
            self.skipTest('PVC grid kernel unavailable')
        order = gen_grid._balanced_order
        rng = np.random.default_rng(729)
        for n in (1, 255, 256, 4096, 6145, 18432, 107329):
            data = rng.normal(size=(n, 3))
            data[:n//2] = 0.
            x = cp.asarray(data)
            idx = order(x, 2048).get()
            np.testing.assert_array_equal(np.sort(idx), np.arange(n))
            np.testing.assert_array_equal(idx, order(cp.asarray(x, order='F'), 2048).get())
            np.testing.assert_array_equal(x.get(), data)
        # With a single tied key every point keeps its original rank.
        identical = cp.ones((13*2048+1, 3))
        np.testing.assert_array_equal(order(identical, 2048).get(), np.arange(len(identical)))
        self.assertIsNone(order(identical, 4095))
        self.assertIsNone(order(identical[:, :2], 4096))

    def test_nlc_grid_blocks(self):
        from unittest.mock import patch
        from gpu4pyscf.dft import gen_grid
        from gpu4pyscf.lib import cupy_helper

        if not hasattr(gen_grid.libgdft, 'GDFT_grid_center_keys'):
            self.skipTest('PVC center kernel unavailable')
        rng = np.random.default_rng(752)
        raw = rng.normal(size=(17413, 3))
        mol = SimpleNamespace(natm=3, atom_coords=lambda: raw[:3])
        grid = SimpleNamespace(coords=cp.asarray(raw), _centered_block=4096,
                               _spatial_block=16384, _rks_block_size=16384)
        ordinary = gen_grid._balanced_order(grid.coords, 16384).get()
        centered = gen_grid._centered_order(mol, grid.coords, 4096).get()
        order = gen_grid._spatial_order

        def check(want, block):
            idx = order(grid, mol)
            self.assertEqual(grid._rks_block_size, block)
            self.assertEqual(grid._spatial_block, 16384)
            np.testing.assert_array_equal(idx.get(), want)
            np.testing.assert_array_equal(grid.coords.get(), raw)

        check(centered, 4096)
        with patch.object(cupy_helper, 'get_avail_mem', return_value=0):
            check(ordinary, 16384)
        check(centered, 4096)
        allocate = cp.empty

        def decline_keys(shape, *args, **kwargs):
            if isinstance(shape, tuple) and shape == (3, len(raw)):
                raise MemoryError
            return allocate(shape, *args, **kwargs)

        with patch.object(cp, 'empty', decline_keys):
            check(ordinary, 16384)
        with patch.object(gen_grid, '_balanced_order', return_value=None):
            self.assertIsNone(order(grid, mol))
            self.assertEqual(grid._rks_block_size, 16384)
        with patch.object(gen_grid.libgdft, 'GDFT_grid_center_keys', return_value=1):
            with self.assertRaisesRegex(RuntimeError, 'spatial keys'):
                order(grid, mol)
        del grid._centered_block
        check(ordinary, 16384)

    def test_centered_grid_order(self):
        import ctypes as ct
        from unittest.mock import patch
        from gpu4pyscf.dft import gen_grid
        from gpu4pyscf.lib import cupy_helper

        if not hasattr(gen_grid.libgdft, 'GDFT_grid_center_keys'):
            self.skipTest('PVC center kernel unavailable')
        rng = np.random.default_rng(803)
        n, m = 4099, 9
        centers = rng.normal(size=(m, 3)) * 4.
        mol = SimpleNamespace(natm=m, atom_coords=lambda: centers)
        data = rng.normal(size=(n, 3)) * 9.
        data[:800] = data[0]
        data[-1] = 1.e7
        delta = centers[None, :, :] - data[:, None, :]
        w = (1. + np.sum(delta * delta, axis=2) / 800.) ** -8
        norm = w.sum(axis=1)
        scale = np.where(norm > 2.**-120, (32./33.) / norm, 0.)
        want = data + scale[:, None] * np.einsum('ij,ijk->ik', w, delta)
        order = gen_grid._centered_order
        kernel = gen_grid.libgdft.GDFT_grid_center_keys
        c = cp.asarray(centers)
        out = cp.empty((3, n), dtype=np.float64)
        ptr = ct.c_void_p
        q = ptr(cp.cuda.get_current_stream().ptr)
        expected = None
        for layout in ('C', 'F'):
            x = cp.asarray(data, order=layout)

            def compute(span=x.size, atoms=c.size, size=out.size, dst=out.data.ptr):
                return kernel(n, ptr(x.data.ptr), x.strides[0] // 8, x.strides[1] // 8,
                              ct.c_size_t(span), m, ptr(c.data.ptr), ct.c_size_t(atoms),
                              ptr(dst), ct.c_size_t(size), q)

            self.assertNotEqual(compute(span=x.size-1), 0)
            self.assertNotEqual(compute(atoms=c.size-1), 0)
            self.assertNotEqual(compute(size=out.size-1), 0)
            self.assertNotEqual(compute(dst=x.data.ptr+8), 0)
            self.assertEqual(compute(), 0)
            np.testing.assert_allclose(out.get().T, want, rtol=3e-14, atol=5e-14)
            ref = gen_grid._balanced_order(out.T, 2048).get()
            with patch.object(cupy_helper, 'get_avail_mem', return_value=1 << 35):
                perm = order(mol, x, 2048).get()
            np.testing.assert_array_equal(perm, ref)
            np.testing.assert_array_equal(np.sort(perm), np.arange(n))
            np.testing.assert_array_equal(perm[perm < 800], np.arange(800))
            np.testing.assert_array_equal(x.get(), data)
            if expected is not None:
                np.testing.assert_array_equal(perm, expected)
            expected = perm
        np.testing.assert_array_equal(c.get(), centers)
        self.assertIsNone(order(mol, x, 2049))
        self.assertIsNone(order(mol, x[::2], 2048))
        self.assertIsNone(order(mol, x, 8192))
        self.assertIsNone(order(mol, x[:, :2], 2048))
        with patch.object(cupy_helper, 'get_avail_mem', return_value=0):
            self.assertIsNone(order(mol, x, 2048))
        with patch.object(gen_grid, 'libgdft', SimpleNamespace()):
            self.assertIsNone(order(mol, x, 2048))

    def test_sycl_occupied_factors(self):
        from gpu4pyscf.lib.dpnp_helper import _occupied_factors

        rng = np.random.default_rng(723)
        for weights in (np.r_[np.full(36, 2.), np.zeros(392)],
                        np.array([1., 0., .25, 0., 1.5]), np.zeros(6),
                        np.array([[1., 0., .5, 0.], [0., 0., 1., 1.]]),
                        np.array([[[1., 0., 0.]], [[0., .75, 0.]]])):
            rows = 428 if weights.size == 428 else 13
            data = rng.normal(size=weights.shape[:-1] + (rows, 2*weights.shape[-1]))
            coeff = cp.asarray(data)[..., ::2]
            occ = cp.asarray(weights)
            active = (weights > 0).reshape(-1, weights.shape[-1]).any(axis=0)
            want = data[..., ::2][..., active] * np.sqrt(weights[..., None, active])
            got = _occupied_factors(coeff, occ)
            self.assertEqual(got.shape, want.shape)
            if got.size:
                self.assertTrue(got.flags.c_contiguous)
                np.testing.assert_allclose(got.get(), want, rtol=2e-15, atol=0)
            np.testing.assert_array_equal(coeff.get(), data[..., ::2])
            np.testing.assert_array_equal(occ.get(), weights)
        with self.assertRaises(ValueError):
            _occupied_factors(cp.ones((2, 3)), cp.ones(2))

    def test_exchange_tail_requires_partial_build(self):
        from gpu4pyscf.dft._omol25_scf import CoarseExchange

        rows = SimpleNamespace(first=0, rotated=True, updated=None)
        state = dict(cyc=7, fine=False, exchange=rows)

        def full(mol, dm, *, partial=False):
            if partial:
                rows.updated = state['fine_steps']
            return dm * 2.

        eye = cp.eye(5)
        mf = SimpleNamespace(get_k=full, get_ovlp=lambda: eye)
        predictor = CoarseExchange(mf, state)
        predictor.root = predictor.weight = eye
        predictor(None, eye)
        state.update(fine=True, fine_steps=1)
        dm = .9 * eye
        partial = predictor(None, dm, partial=True)
        self.assertLess(float(partial[0, 0]), 1.8)
        # A second build on this step that uses every row needs no correction.
        np.testing.assert_array_equal(predictor(None, dm).get(), (2*dm).get())
        state['fine_steps'] = 4
        np.testing.assert_array_equal(predictor(None, dm).get(), (2*dm).get())
        self.assertIsNone(predictor.tail_density)
        self.assertIsNone(predictor.root)

    def test_charge_preconditioner(self):
        """Check the small response solve, sign, and AO pair expansion."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft._omol25_scf import ChargeResponse

        mol = gto.M(atom='O 0 0 0; H 0 1 0; H 1 0 0', basis='sto-3g', verbose=0)
        aux = mol.copy()
        aux.cart = True
        rng = np.random.default_rng(473)
        n, k, m = mol.nao, mol.nelec[0], mol.natm
        i, j = np.tril_indices(n)
        # Nontrivial order and a dropped pair exercise the cleared entries.
        order = rng.permutation(len(i))[1:]
        i, j = i[order], j[order]
        addr = cp.asarray(i*n + j, dtype=np.int32)
        a = rng.normal(size=(aux.nao, 8)) * .03
        b = rng.normal(size=(8, len(i))).astype(np.float32) * .02
        sort = rng.permutation(aux.nao)
        fit = SimpleNamespace(_cderi=[cp.asarray(b)], _cderi_idx=[addr],
                              _aux_sorting=sort, _aux_coef_host=a[np.argsort(sort)],
                              intopt=SimpleNamespace(auxmol=aux))
        df = SimpleNamespace(_rsh_df={'rsh': fit})
        c = np.linalg.qr(rng.normal(size=(n, n)))[0]
        source = SimpleNamespace(_closed_shell=k, mo_coeff=cp.asarray(c))
        eps = np.linspace(-1., 1., n)
        orbitals = ChargeResponse._orbitals(source, cp.asarray(eps))
        self.assertIsNone(ChargeResponse._orbitals(None, cp.asarray(eps)))
        self.assertIsNone(ChargeResponse._orbitals(source, None))
        with patch.object(cp.cuda.runtime, 'memGetInfo', return_value=(1024, 1024)):
            self.assertIsNone(ChargeResponse.plan(mol, df, orbitals))
        with patch.object(cp.cuda.runtime, 'memGetInfo', return_value=(50.e9, 64.e9)):
            plan = ChargeResponse.plan(mol, df, orbitals)
        self.assertIsNotNone(plan)

        probes = gto.fakemol_for_charges(mol.atom_coords(), expnt=[1.6, 1., 1.])
        cross = gto.intor_cross('int2c2e_cart', probes, aux)
        q = np.zeros((m, n, n))
        q[:, i, j] = q[:, j, i] = cross @ a @ b
        np.testing.assert_allclose(plan.q.get(), q.reshape(m, -1), atol=2.e-8)
        o, v = c[:, :k], c[:, k:]
        qov = o.T @ q @ v
        gap = eps[None, k:] - eps[:k, None] + .1
        chi = 4. * np.einsum('aij,bij,ij->ab', qov, qov, 1./gap)
        h = rng.normal(size=(n, n))
        f = (h + h.T) * .05
        dq = -4. * np.einsum('aij,ij->a', qov, (o.T @ f @ v)/gap)
        u = np.linalg.solve(probes.intor_symmetric('int2c2e') + chi, dq)
        expected = f + .91 * np.einsum('a,aij->ij', u, q)
        gpu_f = cp.asarray(f)
        out = plan.apply(gpu_f, orbitals)
        np.testing.assert_allclose(out.get(), expected, rtol=1.e-6, atol=2.e-9)
        np.testing.assert_array_equal(gpu_f.get(), f)
        plan.inverse.fill(np.nan)
        self.assertIs(plan.apply(gpu_f, orbitals), gpu_f)

    def test_device_pulay(self):
        from gpu4pyscf.dft._omol25_scf import _DevicePulay
        from gpu4pyscf.lib.cupy_helper import tag_array

        rng = np.random.default_rng(949)
        n, m, k, space = 73, 68, 11, 3
        s = rng.normal(size=(n, n)) * .0003
        s = s + s.T + np.eye(n)
        q = rng.normal(size=(n, m)) / np.sqrt(n)
        overlap, x = cp.asarray(s), cp.asarray(q)
        diis = SimpleNamespace(Corth=x, incore=None, space=space, damp=0,
                               min_space=1, rollback=0)
        errors, focks = [], []
        for step in range(7):
            coeff = rng.normal(size=(n, m)) / np.sqrt(n)
            f = rng.normal(size=(n, n)) / np.sqrt(n)
            f += f.T
            d = 2 * coeff[:, :k] @ coeff[:, :k].T
            product = q.T @ s @ d @ f @ q
            errors.append((product - product.T).ravel())
            focks.append(f)
            width = min(space, len(errors))
            gram = np.ones((width+1, width+1))
            gram[0, 0] = 0.
            e = np.asarray(errors[-width:])
            gram[1:, 1:] = e @ e.T
            weights = np.linalg.solve(gram, np.eye(width+1)[0])[1:]
            expected = sum(v*w for v, w in zip(focks[-width:], weights))
            dm = tag_array(cp.asarray(d), occ_coeff=cp.asarray(coeff)[:, :k], _closed_shell=k)
            fock = cp.asarray(f)
            if step == 0:
                plan = _DevicePulay.create(diis, overlap, dm, fock, dm)
                self.assertIsNotNone(plan)
            mixed = plan.update(overlap, dm, fock, x, dm)
            np.testing.assert_allclose(mixed.get(), expected, atol=2e-12, rtol=2e-12)
        self.assertIsNone(plan.update(overlap, dm.copy(), fock, x, dm))
        self.assertIsNone(plan.update(overlap, dm, fock, x.copy(), dm))
        # A duplicate residual gives a singular system. Use the newest Fock.
        copy = plan.update(overlap, dm, fock, x, dm)
        np.testing.assert_array_equal(copy.get(), f)
        self.assertEqual(plan.state.get()[-1], 1.)

    def test_hermite_pairs(self):
        from gpu4pyscf.df.j_engine_3c2e import Int3c2eOpt
        from gpu4pyscf.scf.j_engine import _ordered_host_bounds

        rng = np.random.default_rng(950)
        ids = np.arange(1829, dtype=np.uint32)
        q = rng.integers(-20, 7, size=len(ids)).astype(np.float32)
        q[:4] = -0., 0., np.inf, -np.inf
        index = np.argsort(q, kind='stable')[::-1]
        ordered, bounds = _ordered_host_bounds(ids, q)
        np.testing.assert_array_equal(ordered, ids[index])
        np.testing.assert_array_equal(bounds.view(np.uint32), q[index].view(np.uint32))

        ranges = np.array([[0, 569, 0], [569, 583, 2], [583, len(ids), 5]], dtype=np.int32)
        ll = np.repeat(ranges[:, 2], ranges[:, 1] - ranges[:, 0])
        xyz = (ll+1)*(ll+2)*(ll+3)//6
        opt = SimpleNamespace(shl_pair_idx=ordered, _md_ranges=ranges, _pair_chunk=128,
                              _ll_all=ll, _xyz_size_all=xyz, _pair_class_spans=ranges[:, :2])
        keep = rng.random(len(ids)) < .66
        keep[569:583] = False
        active, offsets, loc, weight = Int3c2eOpt._filter_active_pairs(opt, keep)
        np.testing.assert_array_equal(active, ordered[keep])
        expected = [0]
        for i, j, _ in ranges:
            count = int(keep[i:j].sum())
            if count:
                start = expected[-1]
                expected.extend(range(start+128, start+count, 128))
                expected.append(start+count)
        np.testing.assert_array_equal(offsets, expected)
        np.testing.assert_array_equal(loc, np.r_[0, np.cumsum(xyz[keep])])
        block = np.diff(loc[expected]) * (1 + ll[keep][offsets[:-1]])
        np.testing.assert_array_equal(weight, np.cumsum(block))

    def test_nuclear_charge_plan(self):
        """Reuse only the plan for this molecule and include both force terms."""
        from pyscf import gto
        from gpu4pyscf.scf import hf
        from gpu4pyscf.qmmm.itrf import _PointChargeIntegrals

        mol = gto.M(atom='O 0 0 0; H 0 1 0; H 0 0 1', basis='def2-tzvpd', verbose=0)
        other = mol.set_geom_('O 0 0 0; H 0 .92 0; H 0 0 1', inplace=False)
        rng = np.random.default_rng(372)
        dm = rng.normal(scale=.02, size=(mol.nao, mol.nao))
        dm = cp.asarray(dm + dm.T)
        dme = cp.zeros_like(dm)
        mf = hf.RHF(mol)
        ref = mf.get_hcore().get()
        grad = mf.nuc_grad_method()
        force = grad._hcore_energy(dm, dme)
        mf._nuclear_plan = _PointChargeIntegrals(mol, mol)
        np.testing.assert_allclose(mf.get_hcore().get(), ref, rtol=1.e-12, atol=1.e-11)
        np.testing.assert_allclose(grad._hcore_energy(dm, dme), force,
                                   rtol=1.e-10, atol=2.e-9)
        np.testing.assert_allclose(mf.get_hcore(other).get(), hf.get_hcore(other).get(),
                                   rtol=1.e-12, atol=1.e-11)

    def test_density_occupied_columns(self):
        from gpu4pyscf.scf.hf import make_rdm1

        rng = np.random.default_rng(788)
        for n, occupations in ((428, [2.]*36 + [0.]*392),
                               (7, [0., 1., 0., 1.5, 0., 2., 1.]),
                               (7, [2., .5, 0., 0., 0., 0., 0.]),
                               (7, [0.]*7), (7, [2.]*7)):
            w = np.asarray(occupations)
            for complex_coeff in (False, True):
                x = rng.normal(size=(2*n, n))
                if complex_coeff:
                    x = x + 1j * rng.normal(size=x.shape)
                trial = make_rdm1(cp.asarray(x)[::2], cp.asarray(w))
                c = x[::2]
                expected = (c * w) @ c.conj().T
                np.testing.assert_allclose(trial.get(), expected, atol=2e-11, rtol=1e-12)
                np.testing.assert_array_equal(trial.occ_coeff.get(), c[:, w > 0])
                np.testing.assert_array_equal(trial.mo_occ.get(), w)
        with self.assertRaises(ValueError):
            make_rdm1(cp.eye(5), cp.ones(4))

    def test_long_spin_grid_sums(self):
        for dtype in (np.float32, np.float64):
            for length in (1025, 1 << 22, (1 << 22) + 1):
                values = cp.ones((2, 1, length), dtype=dtype)
                values[1].fill(2.)
                values[:, :, -1] = -32.
                expected = np.array([length-33, 2*length-34], dtype=dtype)
                for shape in ((2, length), (2, 1, length)):
                    sums = numint._sum_grid_rows(values.reshape(shape))
                    self.assertEqual(sums.shape, shape[:-1])
                    self.assertEqual(sums.dtype, dtype)
                    np.testing.assert_array_equal(cp.asnumpy(sums).ravel(), expected)

    def test_open_shell_rotations(self):
        from scipy.linalg import expm
        from gpu4pyscf.dft._omol25_uks import _rotate, _gradient

        rng = np.random.default_rng(871)
        n = 13
        a = np.eye(n) + .1 * rng.normal(size=(n, n))
        s = a.T @ a
        frames = [np.linalg.solve(a, np.linalg.qr(x)[0]) for x in rng.normal(size=(2, n, n))]
        f = rng.normal(size=(2, n, n))
        f += f.transpose(0, 2, 1).copy()
        for nelec in ((2, 0), (4, 1), (n, 7)):
            directions = [.1 * rng.normal(size=(n-k, k)) for k in nelec]
            for c, x, k in zip(frames, directions, nelec):
                skew = np.zeros((n, n))
                skew[k:, :k], skew[:k, k:] = x, -x.T
                y = _rotate(c, x, .8)
                np.testing.assert_allclose(y, c @ expm(.8 * skew), atol=2.e-14)
                np.testing.assert_allclose(y.T @ s @ y, np.eye(n), atol=3.e-14)

            def energy(h):
                result = 0.
                for c, x, k, v in zip(frames, directions, nelec, f):
                    occupied = _rotate(c, x, h)[:, :k]
                    result += np.trace(occupied.T @ v @ occupied)
                return result

            step = 1.e-5
            derivative = (energy(step) - energy(-step)) / (2 * step)
            gradient = _gradient(frames, nelec, f)
            prediction = gradient @ np.concatenate([x.ravel() for x in directions])
            self.assertAlmostEqual(derivative, prediction, delta=1.e-8)

    def test_open_shell_minimum_and_budget(self):
        from gpu4pyscf.dft._omol25_uks import _minimize

        rng = np.random.default_rng(893)
        n, nelec = 16, (6, 3)
        frames = [np.linalg.qr(x)[0] for x in rng.normal(size=(2, n, n))]
        focks = [np.diag(np.arange(n) + shift) for shift in (.1, .3)]
        calls = []

        def evaluate(bases):
            dm = [c[:, :k] @ c[:, :k].T for c, k in zip(bases, nelec)]
            value = sum(np.sum(d * f) for d, f in zip(dm, focks))
            calls.append(value)
            return value, focks, dm

        seed, count = _minimize(frames, nelec, evaluate, 90)
        self.assertEqual(count, len(calls))
        self.assertLessEqual(count, 90)
        for d, k in zip(seed, nelec):
            np.testing.assert_allclose(d, np.diag(np.arange(n) < k), atol=2.e-6)

        def reject(bases):
            value, fock, dm = evaluate(bases)
            return (value if len(calls) == 1 else np.inf), fock, dm

        calls.clear()
        seed, count = _minimize(frames, nelec, reject, 4)
        self.assertEqual((count, len(calls)), (4, 4))
        for c, k, d in zip(frames, nelec, seed):
            np.testing.assert_allclose(c[:, :k] @ c[:, :k].T, d, atol=1.e-14)
        with self.assertRaises(ValueError):
            _minimize(frames, nelec, evaluate, 0)
        with self.assertRaises(RuntimeError):
            _minimize(frames, nelec, reject, 3)


    def test_coulomb_refinement(self):
        from unittest.mock import patch
        from gpu4pyscf.df import df_jk

        rng = np.random.default_rng(745)
        df = SimpleNamespace()
        for n in (36, 127):
            q = np.linalg.qr(rng.normal(size=(n, n)))[0]
            metric = (q * np.geomspace(.0001, 1., n)) @ q.T
            l = np.linalg.cholesky(metric)
            lower = cp.asarray(l)
            for _ in range(2):
                rhs = rng.normal(size=n)
                with patch.object(df_jk, 'get_avail_mem', return_value=8 * 2**30):
                    result = df_jk._solve_coulomb_fit(df, lower, cp.asarray(rhs))
                self.assertIsNotNone(result)
                fit, norm = result
                reference = np.linalg.solve(l, rhs)
                self.assertAlmostEqual(float(norm), np.linalg.norm(reference), places=9)
                np.testing.assert_allclose(metric @ fit.get(), rhs, atol=6.e-11, rtol=0.)
                self.assertIs(df._j_trisolve[0], lower)

        with patch.object(df_jk, 'get_avail_mem', return_value=0):
            self.assertIsNone(df_jk._solve_coulomb_fit(df, lower.copy(), cp.asarray(rhs)))

    def test_exchange_tail_order(self):
        from gpu4pyscf.df._sparse_exchange import Exchange

        plan = Exchange()
        for n in (0, 1, 64, 65, 129, 211, 512, 6883):
            offsets = plan.block_order(n)
            self.assertEqual(sorted(offsets), list(range(0, n, plan.block)))
            if n:
                self.assertEqual(offsets[0], 0)
            self.assertEqual(offsets[1:], sorted(offsets[1:], reverse=True))


    def test_spin_gradient_workspace(self):
        from gpu4pyscf.df.grad.uhf import _gradient_blocks
        from gpu4pyscf.lib.cupy_helper import contract
        for nao, nocc, pairs in ((1453, 153, 814402), (333, 321, 75231)):
            batch, block = _gradient_blocks(52 * 2**30, 4321, pairs, nao, nocc, True)
            self.assertLessEqual(8 * batch * pairs, 2**30)
            self.assertLessEqual(8 * block * nao * max(nao, 2*nocc), 2**29)
            self.assertTrue(1 <= block <= batch)
        rng = np.random.default_rng(314)
        c = rng.normal(size=(2, 31, 9))
        packed = cp.ascontiguousarray(cp.asarray(c).transpose(1, 0, 2))
        for dk, beta in ((1, 0.), (7, .25), (32, 1.)):
            t = rng.normal(size=(2, 9, 31, dk))
            expected = -.75 * np.einsum('niqr,npi->pqr', t, c) + beta
            out = cp.ones(expected.shape, dtype=np.float64)
            contract('pni,niqr->pqr', packed, cp.asarray(t), -.75, beta, out=out)
            np.testing.assert_allclose(out.get(), expected, atol=3.e-13, rtol=0.)

    def test_atomic_projection(self):
        from pyscf import gto
        from gpu4pyscf.dft._omol25_scf import atomic_guess
        from gpu4pyscf.scf import hf

        # Reuse atomic data at new coordinates, change the normalized
        # radial basis without changing its size, then revisit the basis.
        for scale, distance in ((1., .75), (1., .84), (1.1, .80), (1., .76)):
            basis = {'H': [[0, [scale, 1.]], [0, [.2, 1.]]]}
            mol = gto.M(atom=[('H', (0, 0, 0)), ('H', (0, 0, distance))],
                        basis=basis, verbose=0)
            expected = hf.init_guess_by_minao(mol)
            actual = atomic_guess(mol)
            for a, b in ((actual, expected), (actual.mo_coeff, expected.mo_coeff),
                         (actual.mo_occ, expected.mo_occ)):
                np.testing.assert_array_equal(a.get(), b.get())
                a.fill(0.)

    def test_double_storage_single_unpack(self):
        from gpu4pyscf.lib.dpnp_helper import fill_symmetric

        rng = np.random.default_rng(317)
        n = 23
        i, j = np.tril_indices(n)
        addresses = cp.asarray(i * n + j, dtype=np.int32)
        for order in ('C', 'F'):
            for dt in (np.float64, np.float32):
                x = rng.normal(size=(len(i), 21)).astype(dt)
                a = cp.asarray(x, order=order)
                # Leave a sentinel in the tail of each AO row.
                out = cp.full((n, n, 16), -7., dtype=np.float32)
                fill_symmetric(a, addresses, n, 5, 18, out=out)
                got = out.get()
                np.testing.assert_array_equal(got[i, j, :13], x[:, 5:18].astype(np.float32))
                np.testing.assert_array_equal(got[j, i, :13], got[i, j, :13])
                np.testing.assert_array_equal(got[:, :, 13:], -7.)

    def test_atomic_grids(self):
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid

        mol = gto.M(atom='H .1 0 -.76; O .4 .01 0; H .1 0 .76', verbose=0)
        rng = np.random.default_rng(841)
        grids = {key: (cp.asarray(rng.normal(size=(n, 3))),
                       cp.asarray(rng.uniform(size=n)))
                 for key, n in [('O', 519), ('H', 127)]}
        nuclei = cp.asarray(mol.atom_coords(), order='F')
        n = 519 + 2 * 127
        coords = cp.empty((n, 3), order='F')
        weights = cp.empty(n)
        owners = cp.empty(n, dtype=np.int32)
        self.assertTrue(gen_grid._place_atomic_grids(
            mol, grids, nuclei, coords, weights, owners))
        np.testing.assert_array_equal(owners.get(), np.repeat([0, 1, 2], [127, 519, 127]))
        expected = []
        for i in range(mol.natm):
            r, w = grids[mol.atom_symbol(i)]
            expected.append(r.get() + mol.atom_coord(i))
        np.testing.assert_array_equal(coords.get(), np.vstack(expected))
        ref = gen_grid.get_partition(mol, grids)
        x, w, idx, raw = gen_grid._partition(
            mol, grids, None, None, gen_grid.original_becke, True, metadata=True)
        np.testing.assert_array_equal(idx.get(), owners.get())
        np.testing.assert_array_equal(raw.get(), weights.get())
        np.testing.assert_array_equal(x.get(), ref[0].get())
        np.testing.assert_allclose(w.get(), ref[1].get(), rtol=1.e-13, atol=1.e-15)
        grids['O'] = grids['O'][0][:, ::-1], grids['O'][1]
        self.assertFalse(gen_grid._place_atomic_grids(
            mol, grids, nuclei, coords, weights, owners))

    def test_host_occupied_subspace(self):
        from gpu4pyscf.dft._omol25_scf import _host_occupied_eig

        n, m = 176, 23
        ref = cp.eye(n)
        if not hasattr(cp.cuda.cublas._onemkl(), 'onemkl_occupied_host'):
            self.assertIsNone(_host_occupied_eig(ref, ref, m))
            return
        rng = np.random.default_rng(937)
        diag = np.r_[np.linspace(-4., -.4, m), np.linspace(.2, 3., n-m)]
        a = rng.normal(scale=1.e-3, size=(n, n))
        f = np.diag(diag) + a + a.T
        w, c = _host_occupied_eig(cp.asarray(f), ref, m)
        w, c = w.get(), c.get()
        np.testing.assert_allclose(c.T @ c, np.eye(n), atol=1.e-12)
        np.testing.assert_allclose(np.diag(c.T @ f @ c), w, atol=2.e-11)
        np.testing.assert_allclose(f @ c[:, :m], c[:, :m] * w[:m], atol=2.e-10)
        np.testing.assert_allclose(w[:m], np.linalg.eigvalsh(f)[:m], atol=1.e-11)

        # An invariant top block with a positive diagonal gap can still
        # miss an occupied state in a coupled virtual block.
        f = np.diag(diag)
        f[m, m+1] = f[m+1, m] = 2.
        self.assertIsNone(_host_occupied_eig(cp.asarray(f), ref, m))
        self.assertIsNone(_host_occupied_eig(ref, ref, m))
        self.assertIsNone(_host_occupied_eig(ref, ref, n))

    def test_virtual_block_bound(self):
        from gpu4pyscf.dft._omol25_scf import _positive_shift
        from gpu4pyscf.lib.onemkl_lapack import libonemkl

        n = 291
        a = np.diag(np.linspace(.1, 1.3, n))
        a[0, 1] = a[1, 0] = .01
        available = hasattr(libonemkl, 'onemkl_positive_shift')
        self.assertEqual(_positive_shift(cp.asarray(a), .01), available)
        self.assertFalse(_positive_shift(cp.asarray(a), .1))
        self.assertFalse(_positive_shift(cp.asarray(a).T, .01))
        # This block has a positive diagonal but a negative eigenvalue.
        a[0, 1] = a[1, 0] = .2
        self.assertFalse(_positive_shift(cp.asarray(a), .01))
        a[0, 1] = a[1, 0] = np.nan
        self.assertFalse(_positive_shift(cp.asarray(a), .01))

    def test_virtual_block_powers(self):
        """Several independent pairs can defeat the first norm bound."""
        from gpu4pyscf.dft._omol25_scf import _positive_shift
        from gpu4pyscf.lib.onemkl_lapack import libonemkl

        if not hasattr(libonemkl, 'onemkl_positive_shift'):
            self.skipTest('Requires the native virtual block test')
        n, shift = 256, -.15
        d = np.geomspace(1.e-3, 1.e2, n)
        i = np.arange(0, n, 2)
        for b, passes in ((.33, 2), (.6, 3)):
            # C is a sum of 2 by 2 blocks with eigenvalues +b and -b.
            a = np.diag(d + shift)
            a[i, i+1] = a[i+1, i] = b * np.sqrt(d[i] * d[i+1])
            self.assertGreater(n * b ** (2**passes), .98)
            self.assertLess(n * b ** (2**(passes+1)), .98)
            np.linalg.cholesky(a - shift * np.eye(n))
            x = cp.asarray(a)
            self.assertTrue(_positive_shift(x, shift))
            np.testing.assert_array_equal(x.get(), a)
        # A single negative direction among positive ones must still fail.
        a[i, i+1] = a[i+1, i] = .15 * np.sqrt(d[i] * d[i+1])
        a[0, 1] = a[1, 0] = 1.001 * np.sqrt(d[0] * d[1])
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.cholesky(a - shift * np.eye(n))
        self.assertFalse(_positive_shift(cp.asarray(a), shift))
        a[0, 1] = a[1, 0] = 0.
        a[0, 0] = shift
        self.assertFalse(_positive_shift(cp.asarray(a), shift))

    def test_fitted_exchange_fallback(self):
        """A missing optional ABI or invalid panel order must not allocate a fit."""
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from gpu4pyscf.df import _sparse_exchange as sparse
        plan = sparse.FittedExchange.plan
        n, occ = 3072, 224
        x = NS(ndim=2, shape=(n, occ), size=n*occ, dtype=np.float64)
        a = NS(shape=(n, n), dtype=np.float64)
        ref = NS(reference=a, overlap=a)
        lib = NS()
        calls = []

        def allocate(*args, **kwargs):
            calls.append((args, kwargs))
            raise MemoryError()

        # Only replace this module's private view of the backend.
        backend = NS(empty=allocate, cuda=NS(cublas=NS(_onemkl=lambda: lib),
                                            memory=NS(OutOfMemoryError=MemoryError)))
        with patch.object(sparse, 'cp', backend), patch.object(sparse, '_supported', return_value=True):
            self.assertIsNone(plan(ref, x, 65, occ, [0, 64]))
            lib.onemkl_fitted_exchange = object()
            for order in ([], [0], [64, 0], [0, 0], [0, 1], [0, 64, 128]):
                self.assertIsNone(plan(ref, x, 65, occ, order))
            self.assertIsNone(plan(ref, x, 65, occ+1, [0, 64]))
            self.assertEqual(calls, [])
            self.assertIsNone(plan(ref, x, 65, occ, [0, 64]))
            self.assertEqual(len(calls), 1)

        fitted = sparse.FittedExchange()
        fitted.index, fitted.offsets, fitted.n = 1, (0,), 2
        fitted.x = None
        fitted.terms = cp.zeros((2, 8, 2, 1), dtype=np.float32)
        fitted.invalid = cp.zeros(1, dtype=np.uint32)
        fitted.reference = NS(half_matrix=lambda x, z: cp.asarray(np.full((2, 2), np.nan)))
        self.assertIsNone(fitted.symmetric())


    def test_field_potential(self):
        """Check signed weights, a partial panel, an occupied rotation and fallback."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid

        if numint.num_devices != 1 or not hasattr(numint.libgdft, 'GDFT_rks_field'):
            self.skipTest('requires the single-tile PVC field entry point')
        # Keep only a few centers active while testing the large-matrix ABI.
        atoms = [('He', (i * 9., 0., 0.)) for i in range(192)]
        basis = [[0, [1.38, .71], [.4, -.3]], [1, [.76, .43]],
                 [2, [.86, .73]], [3, [1.012, 1.3], [.49, .2]]]
        mol = gto.M(atom=atoms, basis={'He': basis}, verbose=0, unit='Bohr')
        rng = np.random.default_rng(507)
        block, occ = 4096, 224
        count = block + 512
        xyz = rng.normal(size=(count, 3))
        xyz[block:, 0] += 9.
        grid = gen_grid.Grids(mol)
        grid._rks_block_size = block
        grid.coords = cp.asarray(xyz, order='F')
        grid.weights = cp.asarray(rng.uniform(-.1, .7, count) / count)
        ni = numint.NumInt()
        ni.build(mol, grid.coords)
        opt = ni.gdftopt
        n = opt._sorted_mol.nao
        width = max(len(p[1]) for p in grid.get_non0ao_idx(opt))
        q, _ = np.linalg.qr(rng.normal(size=(n, occ + 1)))
        x = np.ascontiguousarray(np.sqrt(2.) * q[:, :occ])
        ref = numint._FieldPotential(grid, cp.asarray(np.eye(n)))
        halves = tuple(cp.empty(4*n*block, dtype=np.uint16) for i in range(4))
        matrix = (*halves, cp.empty(n*n, dtype=np.float32))
        coeff, orbital, xc = cp.empty_like(cp.asarray(x)), cp.empty(n*block), cp.empty(5*block)
        tmp = cp.empty(n*n)

        def run(field):
            v, d, e = cp.zeros((n, n)), cp.empty(count), cp.empty(count)
            grad = cp.empty(4*occ*block), cp.empty(4*width*block), cp.zeros((n, 3))
            self.assertTrue(numint._mgga_panels(
                opt, grid, block, cp.asarray(x), v, d, e, coeff, orbital, xc, None,
                matrix, grad, field=field, field_tmp=tmp))
            h = v.get()
            return h + h.T, d.get(), e.get(), grad[2].get()

        seed = run(ref)
        self.assertIsNotNone(ref.reference)
        np.testing.assert_array_equal(seed[0], ref.reference[3])
        x[:, 0] = np.sqrt(2.) * q[:, -1]
        control = run(None)
        accepted = []
        original = ref.submit
        def checked(*args):
            accepted.append(original(*args))
            return accepted[-1]
        with patch.object(ref, 'submit', side_effect=checked):
            trial = run(ref)
        self.assertEqual(accepted, [True])
        self.assertGreater(np.linalg.norm(trial[1] - seed[1]), 0.)
        for got, expected in zip(trial[1:], control[1:]):
            np.testing.assert_allclose(got, expected, rtol=1.e-10, atol=1.e-12)
        diff = (trial[0] - control[0]) @ x
        self.assertLess(np.linalg.norm(diff), .001 * np.linalg.norm(control[0] @ x))
        # An out-of-range difference must leave every output untouched
        # for the full fallback, including the gradient accumulator.
        ref.reference[4][0] = 1.e30
        with patch.object(ref, 'submit', side_effect=checked):
            fallback = run(ref)
        self.assertEqual(accepted, [True, False])
        for got, expected in zip(fallback, control):
            np.testing.assert_allclose(got, expected, rtol=1.e-10, atol=1.e-12)

    def test_field_potential_guard(self):
        """A rejected seed must not put an older approximation in service."""
        from unittest.mock import patch

        # Shape-only inputs. The kernel is never called on these addresses.
        n, occ, size = 3072, 224, 4352
        def array(shape, address):
            return SimpleNamespace(shape=shape, size=int(np.prod(shape)), dtype=np.float64,
                                   data=SimpleNamespace(ptr=address), strides=(),
                                   flags=SimpleNamespace(c_contiguous=True))
        grid = object()
        opt = SimpleNamespace(_ao_idx=np.arange(n, dtype=np.int32))
        ref = numint._FieldPotential(grid, array((n, n), 400))
        desc = np.array([(64,)], dtype=[('width', 'i')])
        buffers = [array((1,), 8*i+8) for i in range(17)]
        buffers[2] = array((n, occ), 200)
        buffers[4] = array((size,), 300)
        for i in range(12, 16):
            buffers[i].dtype = np.uint16
        buffers[16].dtype = np.float32
        tmp = array((n*n,), 500)
        def submit(*args):
            self.fail('invalid buffers reached the native operation')
        def attempt(g, work):
            return ref.submit(submit, (SimpleNamespace(value=1),), opt, g, desc, buffers,
                              None, work, 3, 1)
        self.assertFalse(attempt(object(), tmp))
        self.assertFalse(attempt(grid, None))
        self.assertFalse(attempt(grid, array((n*n-1,), 500)))
        with patch.object(np, 'empty', side_effect=MemoryError) as allocate:
            self.assertFalse(attempt(grid, tmp))
            allocate.assert_called_once()
        self.assertIsNone(ref.reference)


    def test_fitted_exchange(self):
        """Check occupied actions, signed residuals, the last block and ABI bounds."""
        from gpu4pyscf.df._sparse_exchange import _supported
        if not _supported():
            self.skipTest('PVC only')
        from ctypes import c_float, c_size_t, c_void_p
        run = cp.cuda.cublas._onemkl().onemkl_fitted_exchange
        rng = np.random.default_rng(38715)
        for n, occ, valid in ((17, 32, 1), (48, 64, 63), (11, 32, 64)):
            k = 64*occ
            a = rng.normal(size=(n, k)).astype(np.float32)
            b = rng.normal(size=(valid, occ, occ)).astype(np.float32)
            b[0, 0, 0] = 0.
            rh = a.astype(np.float16)
            rl = ((a - rh.astype(np.float32))*1024).astype(np.float16)
            y = np.zeros((occ, 64, occ), dtype=np.float32)
            y[:, :valid] = b.transpose(1, 0, 2)
            y = y.reshape(k, occ)*2048
            yh = y.astype(np.float16)
            yl = ((y - yh.astype(np.float32))*1024).astype(np.float16)
            packed = cp.empty((2, k, occ), dtype=np.uint16)
            high = cp.zeros((n, occ), dtype=np.float32)
            cross = cp.zeros_like(high)
            flag = cp.zeros(1, dtype=np.uint32)
            fit = cp.asarray(b)
            arrays = [cp.asarray(rh.view(np.uint16)), cp.asarray(rl.view(np.uint16)),
                      fit, packed, high, cross, flag]
            args = [c_void_p(v.data.ptr) for v in arrays]
            params = [n, occ, valid, c_float(1./2048.)]
            lengths = [arrays[i].size for i in (0, 2, 3, 4)]
            for i in range(len(lengths)):
                short = lengths.copy()
                short[i] -= 1
                self.assertEqual(run(*args, *params, *map(c_size_t, short)), 1)
            sizes = list(map(c_size_t, lengths))
            self.assertEqual(run(args[1], *args[1:], *params, *sizes), 1)
            self.assertEqual(run(*args, *params, *sizes), 0)
            self.assertEqual(flag.get()[0], 0)
            actual = packed.get()
            np.testing.assert_array_equal(actual[0], yh.view(np.uint16))
            np.testing.assert_array_equal(actual[1], yl.view(np.uint16))
            v = high.get().astype(np.float64) + cross.get()
            ref = rh.astype(np.float64) @ (yh.astype(np.float64) + yl.astype(np.float64)/1024)
            ref += (rl.astype(np.float64)/1024) @ yh.astype(np.float64)
            np.testing.assert_allclose(v, ref/2048, atol=2.e-4, rtol=1.e-5)
            # A finite FP32 operand may still overflow the scaled half.
            b[0, 0, 0] = -32.
            bad = cp.asarray(b)
            args[2] = c_void_p(bad.data.ptr)
            self.assertEqual(run(*args, *params, *sizes), 0)
            self.assertEqual(flag.get()[0], 1)

    def test_occupied_ritz(self):
        from gpu4pyscf.dft._omol25_scf import _host_ritz
        from gpu4pyscf.lib.onemkl_lapack import libonemkl

        n, m = 113, 31
        rng = np.random.default_rng(1938)
        u = rng.normal(scale=.025, size=(n-m, m))
        h = rng.normal(size=(n, n))
        f = .5*(h+h.T)
        g = np.vstack((np.eye(m), u))
        fg = f @ g
        args = [cp.asarray(x) for x in (u, fg[:m], fg[m:])]
        if not hasattr(libonemkl, 'onemkl_occupied_ritz'):
            self.assertIsNone(_host_ritz(*args))
            return
        w, q, a, b = (x.get() for x in _host_ritz(*args))
        occ = g @ q
        vir = np.eye(n)[:, m:] - np.vstack((a, u @ b)) @ u.T
        c = np.hstack((occ, vir))
        np.testing.assert_allclose(c.T @ c, np.eye(n), atol=2e-12)
        np.testing.assert_allclose(occ.T @ f @ occ, np.diag(w), atol=2e-11)
        self.assertTrue(np.all(np.diff(w) >= 0.))
        self.assertIsNone(_host_ritz(args[0], args[1].T, args[2]))
        self.assertIsNone(_host_ritz(args[0], args[1], args[2][:-1]))

    def test_double_exchange_gradient(self):
        from gpu4pyscf.df._sparse_exchange import PackedDoubleGradient, _supported

        if not _supported():
            self.skipTest('The packed gradient requires PVC matrix support')
        rng = np.random.default_rng(386)
        for n, occ, k in ((33, 7, 1), (95, 18, 17), (193, 65, 61), (257, 28, 384)):
            count = min(512, n*n//3)
            addr = rng.choice(n*n, count, replace=False).astype(np.int64)
            i, j = np.divmod(addr, n)
            c = rng.normal(scale=.08, size=(n, occ))
            a = cp.asarray(addr)
            coeff = cp.asarray(c, order='F')
            panel = PackedDoubleGradient.plan(a, coeff, k, 64)
            self.assertIsNotNone(panel)
            self.assertLess(panel.work.size, 64*n*n)
            # The asymmetric operand detects an accidental transpose.
            d = rng.normal(size=(k, occ, occ))
            density = cp.asarray(d)
            buf = cp.full(2 + count*k, 17., dtype=np.float64)
            out = buf[1:-1].reshape(count, k)
            with self.assertRaises(ValueError):
                panel.project(density, .5, out[:-1])
            panel.project(density, -.31, out)
            got = buf.get()
            self.assertEqual(got[0], 17.)
            self.assertEqual(got[-1], 17.)
            expected = np.einsum('pi,xip->px', c[i], d @ c[j].T)
            np.testing.assert_allclose(got[1:-1].reshape(count, k), -.31*expected,
                                       atol=2.e-13, rtol=2.e-12)
        self.assertIsNone(PackedDoubleGradient.plan(a, coeff, k, 1))
        self.assertIsNone(PackedDoubleGradient.plan(a, coeff, k+1, 64))
        for bad in ([0, 0], [0, -1], [0, n*n]):
            self.assertIsNone(PackedDoubleGradient.plan(cp.asarray(bad), coeff, k, 64))

    def test_exchange_force_projection(self):
        """Compare the compact direct path to the original K=16 products."""
        from gpu4pyscf.df import _sparse_exchange as sp

        if not sp._supported() or not hasattr(sp.libdpnp_helper, 'pvc_force_project'):
            self.skipTest('PVC exchange force projection unavailable')
        rng = np.random.default_rng(1497)
        n, o = 2051, 35
        # Every group contains an odd row start. Include the last padded
        # row and irregular scatter slots, reusing the same two buffers.
        i = np.arange(1, n, 32, dtype=np.int64)
        i[-1] = n-1
        address = np.concatenate([i*n+j for j in (0, 7, n-1)])
        rng.shuffle(address)
        addr = cp.asarray(address)
        coeff = cp.asarray(rng.normal(0., .06, (n, o)).astype(np.float32))
        ref = sp.ExchangeGradient.plan(addr, coeff)
        obj = sp.ExchangeGradient.plan(addr, coeff, direct=True)
        self.assertTrue(ref.prepare_projection() and obj.prepare_projection())
        self.assertIsNone(ref._force)
        self.assertIsNotNone(obj._force)
        self.assertLessEqual(obj.ij.nbytes + obj.slots.nbytes + obj._force_error.nbytes,
                             ref.ij.nbytes + ref.slots.nbytes)
        self.assertTrue(np.all(obj.ij.get()[:, :4] % 2 == 0))
        for k in (64, 1, 35):
            d = cp.asarray(rng.normal(scale=.04, size=(k, o, o)).astype(np.float32))
            left = cp.full((len(address), k+9), 7., dtype=np.float64)
            right = cp.full(left.shape, 7., dtype=np.float64)
            ref.project(d, -.5, left[:, 3:k+3])
            obj.project(d, -.5, right[:, 3:k+3])
            obj.check_projection()
            x, y = left.get(), right.get()
            np.testing.assert_array_equal(x.view(np.uint64), y.view(np.uint64))
            np.testing.assert_array_equal(y[:, :3], 7.)
            np.testing.assert_array_equal(y[:, k+3:], 7.)
            self.assertTrue(np.isfinite(y).all())
        with self.assertRaises(ValueError):
            obj.project(d, -.5, right[:, :k-1])
        with self.assertRaises(ValueError):
            obj.project(d[:, :, :-1], -.5, right[:, :k])
        # Fail closed on a damaged slot. A later valid panel cannot
        # reset the failure of the first one.
        slots = obj.slots.get()
        obj.slots[0, 0] = len(address)
        obj.project(d, -.5, right[:, :k])
        obj.slots[0, 0] = int(slots[0, 0])
        obj.project(d, -.5, right[:, :k])
        with self.assertRaises(RuntimeError):
            obj.check_projection()
        # Dense address blocks cannot pay for extra metadata.
        full = cp.asarray(np.arange(128, dtype=np.int64)*n)
        self.assertIsNone(sp.ExchangeGradient.plan(full, coeff, direct=True)._force)
        self.assertIsNone(sp.ExchangeGradient.plan(cp.asarray([0, 1]), coeff[:73], direct=True)._force)

    def test_packed_exchange_gradient(self):
        from gpu4pyscf.df._sparse_exchange import ExchangeGradient, _supported

        if not _supported():
            self.skipTest('The packed gradient requires PVC matrix support')
        rng = np.random.default_rng(5716)
        for n, o in ((67, 17), (96, 48), (131, 79)):
            address = rng.choice(n*n, n*n//5, replace=False).astype(np.int64)
            i, j = np.divmod(address, n)
            c = rng.normal(scale=.06, size=(n, o)).astype(np.float32)
            obj = ExchangeGradient.plan(cp.asarray(address), cp.asarray(c))
            self.assertIsNotNone(obj)
            self.assertTrue(obj.prepare_projection())
            for dk in (64, 1, 35):
                # Deliberately nonsymmetric so a swapped orbital index
                # is detectable. Reuse the buffers across partial blocks.
                d = rng.normal(scale=.04, size=(dk, o, o)).astype(np.float32)
                full = cp.full((len(i), dk+9), 7., dtype=np.float64)
                obj.project(cp.asarray(d), -.5, full[:, 3:3+dk])
                actual = full.get()
                np.testing.assert_array_equal(actual[:, :3], 7.)
                np.testing.assert_array_equal(actual[:, 3+dk:], 7.)
                ref = -.5 * (c.astype(np.float64) @ d.astype(np.float64) @ c.T)
                pred = actual[:, 3:3+dk].T
                self.assertLess(np.linalg.norm(pred - ref[:, i, j]) / np.linalg.norm(ref[:, i, j]),
                                3.e-5)
                for halves in (obj.bh, obj.bl):
                    packed = halves.get().reshape(n, obj.padded//2, 64, 2)
                    packed = packed.transpose(0, 1, 3, 2).reshape(n, obj.padded, 64)
                    np.testing.assert_array_equal(packed[:, o:], 0)
                    np.testing.assert_array_equal(packed[:, :, dk:], 0)


    def test_sparse_pair_maps(self):
        from gpu4pyscf.df import _sparse_exchange as sp
        from gpu4pyscf.lib.onemkl_lapack import libonemkl

        for fn in ('exchange_first', 'exchange_rows', 'exchange_gradient_rows',
                   'exchange_gradient_rows64'):
            self.assertTrue(hasattr(libonemkl, fn))
        # Cross both word and job boundaries and repeat an entire row
        # pattern, keeping the input orientations in random order.
        rng = np.random.default_rng(5161)
        for n in (1, 31, 32, 33, 63, 64, 65, 129, 514):
            mask = rng.random((n, n)) < .13
            if n > 2:
                mask[0] = mask[-1]
                mask[:, 0] = mask[:, -1]
                mask[0, -1] = mask[-1, 0] = True
            mask[0, 0] = True
            a = rng.permutation(np.flatnonzero(mask)).astype(np.int32)
            before = a.copy()
            got = sp._exchange_rows(a, n)
            ref = sp._exchange_rows_numpy(a, n)
            for actual, expect in zip(got, ref):
                np.testing.assert_array_equal(actual, expect)
            for dtype in (np.int32, np.int64):
                jobs, slots = sp._gradient_rows(a.astype(dtype), n)
                for actual, expect in zip((jobs, slots), sp._gradient_rows_numpy(a, n)):
                    np.testing.assert_array_equal(actual, expect)
                    self.assertEqual(actual.dtype, np.int32)
            np.testing.assert_array_equal(a, before)
            i, j = np.divmod(a, n)
            unique = np.minimum(i, j)*n + np.maximum(i, j)
            _, first = np.unique(unique, return_index=True)
            expected = np.full_like(a, -1)
            expected[first] = a[first]
            np.testing.assert_array_equal(sp._first_indices(a.copy(), n), expected)
        # Duplicate directed input is unsupported in the gradient.
        duplicate = np.array([2, 2, 5], dtype=np.int64)
        self.assertIsNone(sp._gradient_rows(duplicate, 5))

    def test_native_occupied_frame(self):
        from gpu4pyscf.dft._omol25_scf import _native_occupied
        from gpu4pyscf.lib.onemkl_lapack import libonemkl

        if not hasattr(libonemkl, 'onemkl_occupied_ritz'):
            self.skipTest('The occupied solver requires the oneMKL TBB backend')
        self.assertTrue(hasattr(libonemkl, 'onemkl_occupied_frame'))
        # Use a rectangular, nonidentity reference with a nontrivial
        # overlap metric. The retained-space Fock matrix is known.
        m, n, o = 523, 517, 43
        rng = np.random.default_rng(537)
        q, _ = np.linalg.qr(rng.normal(size=(m, n)))
        scale = np.linspace(.8, 1.2, m)
        ref = q / scale[:, None]
        r = cp.asarray(np.ascontiguousarray(ref))
        d = np.r_[np.linspace(-3., -.4, o), np.linspace(.15, 2., n - o)]
        a = rng.normal(scale=.0005, size=(n, n))
        f = np.diag(d) + a + a.T
        h = cp.asarray(((q @ f @ q.T) * scale) * scale[:, None])
        self.assertIsNone(_native_occupied(h, r, o, 1.e-10, 1))
        self.assertIs(_native_occupied(h, r, 0, 1.e-10, 48), NotImplemented)
        w, u = np.linalg.eigh(f)
        target = ref @ u[:, :o]
        for matrix in (h, h.T):
            e, v = _native_occupied(matrix, r, o, 1.e-10, 48)
            e, v = e.get(), v.get()
            z = q.T @ (v * scale[:, None])
            np.testing.assert_allclose(e[:o], w[:o], atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(z.T @ z, np.eye(n), atol=1.e-10)
            np.testing.assert_allclose(f @ z[:, :o], z[:, :o] * e[:o], atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(v[:, :o] @ v[:, :o].T, target @ target.T, atol=2.e-10)
            np.testing.assert_allclose(np.diag(z.T @ f @ z), e, atol=1.e-10, rtol=0.)
        # A perfectly stationary graph can span the wrong states.
        # Keep the diagonal gap open and move a virtual eigenvalue
        # below the HOMO with an off-diagonal coupling.
        f = np.diag(d)
        f[o, o+1] = f[o+1, o] = 1.
        h = cp.asarray(((q @ f @ q.T) * scale) * scale[:, None])
        self.assertIsNone(_native_occupied(h, r, o, 1.e-10, 48))


    def test_graph_residual(self):
        from gpu4pyscf.dft._omol25_scf import _occupied_eig
        from gpu4pyscf.lib.onemkl_lapack import libonemkl

        self.assertTrue(hasattr(libonemkl, 'onemkl_occupied_graph'))
        rng = np.random.default_rng(279)
        # A partial reduction block and a nonzero off-diagonal block.
        n, o = 127, 19
        perturb = rng.normal(scale=.002, size=(n, n))
        h = np.diag(np.r_[np.linspace(-3., -.4, o), np.linspace(.1, 2., n - o)])
        h += perturb + perturb.T
        f, c = cp.asarray(h), cp.eye(n)
        self.assertIsNone(_occupied_eig(f, c, o, maxiter=1))
        e, v = _occupied_eig(f, c, o)
        e, v = e.get(), v.get()
        np.testing.assert_allclose(e[:o], np.linalg.eigvalsh(h)[:o], atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(v.T @ v, np.eye(n), atol=1.e-10)
        np.testing.assert_allclose(h @ v[:, :o], v[:, :o] * e[:o], atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(np.diag(v.T @ h @ v), e, atol=1.e-10, rtol=0.)

    def test_projected_pulay(self):
        from gpu4pyscf.dft._omol25_scf import projected_pulay
        rng = np.random.default_rng(91)
        c, _ = np.linalg.qr(rng.normal(size=(31, 23)))
        energy = np.linspace(-3., 2., c.shape[1])
        f = cp.asarray((c * energy) @ c.T)
        occ = cp.asarray(np.r_[np.full(9, 2.), np.zeros(14)])
        ref = 2. * (c[:, :9] * energy[:9]) @ c[:, :9].T
        for rotate in (False, True):
            if rotate:
                c[:, :9] = c[:, :9] @ np.linalg.qr(rng.normal(size=(9, 9)))[0]
            x = cp.asarray(c)
            build = projected_pulay(f, x, occ)
            out = build(cp.asarray(energy), x, occ)
            np.testing.assert_allclose(out.get(), ref, atol=2.e-13, rtol=0.)
        self.assertIsNone(projected_pulay(f, x, cp.asarray(np.r_[0., 2., 2.])))

    def test_projector_residual(self):
        from gpu4pyscf.dft._omol25_scf import _closed_shell_error
        from gpu4pyscf.lib.cupy_helper import asarray, tag_array

        rng = np.random.default_rng(53001)
        for n, m, k in [(21, 21, 6), (63, 54, 12)]:
            c = cp.asarray(rng.normal(size=(n, m)))
            s = cp.asarray(rng.normal(size=(n, n)))
            s = s + s.T
            f = cp.asarray(rng.normal(size=(n, n)))
            x = c[:, :k]
            ref = tag_array((x * 2.) @ x.T, occ_coeff=x, _closed_shell=k)
            d = asarray(ref)
            u = c.T @ (s @ d @ f) @ c
            got = _closed_shell_error(s, d, f, c, ref)
            np.testing.assert_allclose(got.get(), (u - u.T).ravel().get(),
                                       rtol=3.e-12, atol=3.e-10)
            for other in (d.T, d.copy(), d.astype(np.float32)):
                self.assertIsNone(_closed_shell_error(s, other, f, c, ref))
            self.assertIsNone(_closed_shell_error(s, d, f, None, ref))
            self.assertIsNone(_closed_shell_error(s, d, f, c, None))

    def test_closed_shell(self):
        from gpu4pyscf.dft._omol25_scf import ClosedShell
        from gpu4pyscf.df.df_jk import factorize_dm
        from pyscf.data.nist import HARTREE2EV

        mf = SimpleNamespace(mol=SimpleNamespace(nelectron=6), scf_summary={},
                             get_occ=lambda *a: None, make_rdm1=lambda *a: None,
                             get_grad=lambda *a: None)
        shell = ClosedShell(mf)
        rng = np.random.default_rng(444)
        c = np.linalg.qr(rng.normal(size=(10, 8)))[0]
        f = rng.normal(size=(10, 10))
        f = f + f.T
        coeff = cp.asarray(c)
        fo = cp.asarray(f)
        # Unsorted complement and a rank-reduced overlap.
        e = cp.asarray(np.array([-5., -2., -3., 2., 4., 1., 3., 5.]))
        occ = shell.get_occ(e, coeff)
        np.testing.assert_array_equal(cp.asnumpy(occ), [2, 2, 2, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(mf.scf_summary['gap'], 3 * HARTREE2EV)
        dm = shell.make_rdm1(coeff, occ)
        self.assertEqual(dm._closed_shell, 3)
        factor, right = factorize_dm(dm)
        self.assertIsNone(right)
        ref = 2 * c[:, :3] @ c[:, :3].T
        np.testing.assert_allclose(cp.asnumpy(dm), ref, atol=1.e-14)
        np.testing.assert_allclose(cp.asnumpy(factor @ factor.T), ref, atol=1.e-14)
        g = shell.get_grad(coeff, occ, fo)
        np.testing.assert_allclose(cp.asnumpy(g), (2*c[:, 3:].T @ f @ c[:, :3]).ravel(),
                                   atol=1.e-13)
        self.assertIsNone(shell.make_rdm1(coeff, occ.copy()))
        self.assertIsNone(shell.get_grad(coeff, occ.copy(), fo))
        for level in (-2., -3., np.nan):
            e[5] = level
            self.assertIsNone(shell.get_occ(e, coeff))
            self.assertIsNone(shell.make_rdm1(coeff, occ))

    def test_occupied_rotation(self):
        from gpu4pyscf.dft._omol25_scf import _OrbitalStep

        rng = np.random.default_rng(391)
        s = rng.normal(size=(11, 11))
        s = s.T @ s + np.eye(11)
        x = np.linalg.inv(np.linalg.cholesky(s).T)
        # Include a rank-reduced overlap space and unequal spin populations.
        c = np.stack([x @ np.linalg.qr(rng.normal(size=(11, 9)))[0] for _ in range(2)])
        nelec = (5, 3)
        step = _OrbitalStep(c, np.sort(rng.normal(size=(2, 9)), axis=1), nelec)
        v = rng.normal(size=step.size) * .3
        dm = step.project(v)
        np.testing.assert_allclose(dm @ s @ dm, dm, rtol=0, atol=1.e-13)
        np.testing.assert_allclose(np.einsum('sij,ij->s', dm, s), nelec, atol=1.e-13)
        f = rng.normal(size=dm.shape)
        f += f.transpose(0, 2, 1)
        g = step.gradient(f)
        for i in range(5):
            h = rng.normal(size=step.size)
            delta = step.project(v + 1.e-6 * h) - step.project(v - 1.e-6 * h)
            self.assertAlmostEqual(g @ h, np.sum(f * delta) / 2.e-6, delta=3.e-9)

    def test_grid_correction(self):
        from gpu4pyscf.dft._omol25_scf import GridCorrection

        # Quadratic functionals make the affine correction and its
        # derivative independently checkable away from the first density.
        coarse, fine = object(), object()
        initial = cp.eye(2, dtype=np.float64)
        changed = initial * 1.25
        for early in (False, True):
            occupied = SimpleNamespace(reference=None)
            state = dict(occupied_vxc=occupied, last_gradient=.1, fine_steps=1,
                         predicted_step=0)
            calls = []

            def integrate(mol, grid, xc, dm):
                calls.append(grid)
                if len(calls) <= 2:
                    occupied.reference = grid
                factor = 3. if grid is fine else 1.
                return factor, .5 * factor * float(cp.sum(dm*dm)), dm * factor

            predict = GridCorrection(integrate, coarse, fine, state, last=3)
            n, e, v = predict(None, fine, None, initial)
            self.assertEqual((n, e, calls), (3., 3., [fine, coarse]))
            self.assertIs(occupied.reference, coarse)
            np.testing.assert_array_equal(v.get(), 3.*np.eye(2))
            state['fine_steps'] = 2
            n, e, v = predict(None, fine, None, changed)
            self.assertEqual((n, e), (3., 1.25**2 + 2. + 1.))
            np.testing.assert_array_equal(v.get(), 3.25*np.eye(2))
            self.assertEqual(state['predicted_step'], 2)
            self.assertIs(calls[-1], coarse)

            state['fine_steps'] = 3 if early else 4
            if early:
                state['last_gradient'] = .003
            n, e, v = predict(None, fine, None, changed)
            self.assertEqual((n, e), (3., 3.*1.25**2))
            np.testing.assert_array_equal(v.get(), 3.75*np.eye(2))
            self.assertEqual(state['predicted_step'], 2)
            self.assertIs(occupied.reference, fine)
            self.assertIs(calls[-1], fine)
            self.assertIsNone(predict.delta)
            self.assertIsNone(predict.fine_reference)

    def test_spherical_derivatives(self):
        from pyscf import gto

        rng = np.random.default_rng(937)
        # Include exact centers and a partial work-group in the final block.
        mol = gto.M(atom='C 0 0 0; O 0 0 1.16', basis='def2-tzvpd', verbose=0)
        self.assertEqual(mol._bas[:, gto.ANG_OF].max(), 3)
        xyz = np.vstack([mol.atom_coords(), rng.normal(size=(517, 3))])
        for cart in (False, True):
            mol.cart = cart
            for deriv in (1, 2):
                with self.subTest(cart=cart, deriv=deriv):
                    ref = cpu_numint.eval_ao(mol, xyz, deriv=deriv)
                    out = numint.eval_ao(mol, cp.asarray(xyz), deriv=deriv)
                    np.testing.assert_allclose(out.get(), ref, rtol=2.e-12, atol=5.e-12)

    def test_private_grid_batches(self):
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid

        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2-tzvpd', verbose=0)
        original = numint.MIN_BLK_SIZE
        xyz = np.random.default_rng(717).normal(size=(24593, 3))
        ni = numint.NumInt()
        for size in (24576, original):
            grid = gen_grid.Grids(mol)
            if size != original:
                grid._rks_block_size = size
            grid.coords = cp.asarray(xyz)
            grid.weights = cp.arange(len(xyz), dtype=np.float64)
            start = 0
            for ao, idx, w, coords in numint._block_loop(ni, mol, grid, deriv=1):
                end = min(start + size, len(xyz))
                self.assertEqual(ao.shape, (4, len(idx), end - start))
                np.testing.assert_array_equal(coords.get(), xyz[start:end])
                np.testing.assert_array_equal(w.get(), np.arange(start, end))
                start = end
            self.assertEqual(start, len(xyz))
        self.assertEqual(numint.MIN_BLK_SIZE, original)

    def test_rks_panels(self):
        """Include a partial panel, both coordinate strides and signed weights."""
        self._check_rks_panels(7, False)

    def test_rks_panel_gradient(self):
        """Use a partial orbital tile, packed action and the full matrix."""
        self._check_rks_panels(19, True)

    def test_rks_short_projection(self):
        """One or two orbital tiles, including padded rows and grid tails."""
        for occ, gradient in ((34, False), (36, True), (69, True), (72, False)):
            with self.subTest(occ=occ, gradient=gradient):
                self._check_rks_panels(occ, gradient)

    def test_rks_density_tree(self):
        """Cross both lane-count thresholds with signed weights and a grid tail."""
        cases = ((80, False, 0), (81, True, 0), (160, True, 20),
                 (161, False, 20), (287, True, 30))
        for occ, gradient, clusters in cases:
            with self.subTest(occ=occ, gradient=gradient, clusters=clusters):
                self._check_rks_panels(occ, gradient, clusters=clusters)

    def test_rks_interleaved_panels(self):
        """Interleaved AO values, dense products and directional Hessians."""
        for clusters in (20, 30):
            with self.subTest(clusters=clusters):
                self._check_rks_panels(101, True, clusters=clusters)

    def test_rks_stacked_panels(self):
        """Check signed, screened large-basis panels and the scalar tail."""
        self._check_rks_panels(19, True, clusters=30)

    def test_rks_directional_gradient(self):
        """Single-point tail, both layouts, tight AO workspace and the old ABI."""
        from unittest.mock import patch
        from ctypes import c_size_t, c_void_p, string_at, create_string_buffer, cast
        kernel = numint.libgdft.GDFT_rks_directional
        sizes = []

        def checked(*args):
            count, desc, capacity = args[7], args[8], args[-1].value
            self.assertEqual(count, 2)
            # The first panel is larger. Reverse the two complete descriptors
            # to exercise a shortage at the very last panel as well. Neither
            # failed submission may change the accumulated potential or force.
            size = 8 + 4 * np.dtype(np.uintp).itemsize
            raw = string_at(desc, 2 * size)
            reverse = create_string_buffer(raw[size:] + raw[:size])
            for ptr in (desc, cast(reverse, c_void_p)):
                self.assertNotEqual(kernel(*args[:8], ptr, *args[9:-1],
                                           c_size_t(capacity - 1)), 0)
            sizes.append(capacity)
            return kernel(*args)

        with patch.object(numint.libgdft, 'GDFT_rks_shells', None, create=True):
            with patch.object(numint.libgdft, 'GDFT_rks_directional', checked):
                self._check_rks_panels(13, True, tail=1)
        self.assertEqual(len(sizes), 4)
        with patch.object(numint.libgdft, 'GDFT_rks_directional', None):
            self._check_rks_panels(13, True, tail=17)

    def test_rks_atomic(self):
        """Signed coarse potential, exact sparsity, dense fallback and short final panels."""
        from unittest.mock import patch
        import ctypes as ct
        kernel = getattr(numint.libgdft, 'GDFT_rks_atomic', None)
        if kernel is None:
            self.skipTest('PVC atomic guess')
        accepted = []

        def checked(*args):
            self.assertEqual(args[7], 2)
            self.assertEqual(args[-1].value, 12)
            slot = 8 + 4 * np.dtype(np.uintp).itemsize
            raw = ct.string_at(args[8], 2 * slot)
            reversed_desc = ct.create_string_buffer(raw[slot:] + raw[:slot])
            # No rejected call may change the output or submit the small
            # first panel when a later panel would exceed the workspace.
            sizes = np.frombuffer(ct.string_at(args[-2], 12 * np.dtype(np.uintp).itemsize),
                                  dtype=np.uintp).copy()
            pointers = np.frombuffer(ct.string_at(args[9], 12 * np.dtype(np.uintp).itemsize),
                                     dtype=np.uintp).copy()
            ptr = ct.c_void_p
            trial = list(args)
            trial[8] = ct.cast(reversed_desc, ptr)
            trial[9] = ptr(pointers.ctypes.data)
            trial[-2] = ptr(sizes.ctypes.data)
            for i in range(12):
                size, address = sizes[i], pointers[i]
                sizes[i] = 0
                self.assertEqual(kernel(*trial), 1)
                sizes[i] = size
                pointers[i] = pointers[(i + 1) % 12]
                self.assertEqual(kernel(*trial), 1)
                pointers[i] = address
            for i in (6, 11):
                sizes[i] -= 1
                self.assertEqual(kernel(*trial), 1)
                sizes[i] += 1
            accepted.append(1)
            return kernel(*args)

        with patch.object(numint.libgdft, 'GDFT_rks_atomic', checked):
            self._check_rks_panels(39, False, tail=1, atomic=True)
            self._check_rks_panels(39, False, tail=259, atomic=True)
        self.assertEqual(len(accepted), 4)

    def test_occupied_subpanels(self):
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid

        # Only a subset of the sorted s through f shells contributes. The
        # last parent has one or three children. Include negative and zero weights.
        centers = [(9. * i, 1.3 * (i % 2), 0.) for i in range(48)]
        basis = [[0, [1.38, .71], [.4, -.3]], [1, [.76, .43]],
                 [2, [.86, .73]], [3, [1.012, 1.3], [.49, .2]]]
        mol = gto.M(atom=[('He', z) for z in centers], basis={'He': basis}, unit='Bohr', verbose=0)
        block = 16384
        for occ, tail, layout in ((17, 256, 'F'), (81, 768, 'C')):
            rng = np.random.default_rng(23097 + occ)
            size = block + tail
            xyz = np.array(centers)[rng.integers(0, 3, size)] + rng.normal(size=(size, 3))
            xyz[-100:] = 0.
            weights = .001 * rng.normal(size=size)
            weights[-101:] = 0.
            grid = gen_grid.Grids(mol)
            grid._rks_block_size = grid._centered_block = block
            grid.level = 3
            grid.coords = cp.asarray(xyz, order=layout)
            plan = grid._rks_subpanels = numint._Subpanels()
            index = gen_grid._spatial_order(grid, mol)
            self.assertTrue(plan.centered)
            index = cp.asnumpy(index)
            grid.coords = cp.asarray(xyz[index], order=layout)
            grid.weights = cp.asarray(weights[index])
            ni = numint.NumInt()
            ni.build(mol, grid.coords)
            opt = ni.gdftopt
            n = opt._sorted_mol.nao
            width = max(len(r[1]) for r in grid.get_non0ao_idx(opt))
            coeff = cp.asarray(rng.normal(size=(n, occ)) * .05)
            orbital = cp.empty(n * block)
            action = cp.empty((4, (occ + 15) // 16 * 16, block))
            dx = cp.empty((4, width, block))

            def evaluate(c, derivative):
                potential = cp.zeros_like(c)
                density, energy = cp.empty(size), cp.empty(size)
                force = (action, dx, cp.zeros((n, 3))) if derivative else None
                self.assertTrue(numint._mgga_panels(
                    opt, grid, block, c, potential, density, energy, cp.empty_like(c),
                    orbital, cp.empty(5 * block), action, (None,) * 5, force))
                values = [potential, density, energy] + ([force[2]] if derivative else [])
                return [a.get() for a in values]

            try:
                token = None
                for j in range(2):
                    c = coeff if j == 0 else coeff * .94
                    grid._rks_subpanels = None
                    reference = evaluate(c, j == 1)
                    grid._rks_subpanels = plan
                    got = evaluate(c, j == 1)
                    self.assertTrue(plan._token.value)
                    if token is not None:
                        self.assertEqual(token, plan._token.value)
                    token = plan._token.value
                    for result, expected in zip(got, reference):
                        self.assertTrue(np.isfinite(result).all())
                        np.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-9)

                # Host allocation failures must retire the plan and use the
                # ordinary route for this and subsequent calls on this grid.
                with patch.object(plan, '_bind', side_effect=MemoryError):
                    fallback = evaluate(c, True)
                    self.assertFalse(plan._token.value)
                    self.assertIsNone(plan._run)
                for result, expected in zip(fallback, reference):
                    np.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-9)
            finally:
                plan.close()
                self.assertFalse(plan._token.value)

    def test_subpanel_fallback(self):
        from unittest.mock import patch
        from gpu4pyscf.dft import gen_grid
        for name in ('GDFT_rks_subpanels', 'GDFT_release_subpanels'):
            with patch.object(numint.libgdft, name, None):
                plan = numint._Subpanels()
                plan.centered = True
                self.assertFalse(plan.submit(None, None, None, None, None))
                plan.close()
        plan = numint._Subpanels()
        grid = SimpleNamespace(_rks_subpanels=plan, _centered_block=16384, coords=None)
        with patch.object(gen_grid, '_centered_order', return_value=None):
            self.assertIsNone(gen_grid._spatial_order(grid, None))
        self.assertFalse(plan.centered)
        self.assertFalse(plan.submit(None, None, None, None, None))
        plan.close()

    def _check_atomic_buffers(self, opt, grid, block, device, matrix, rho, energy):
        from unittest.mock import patch
        n, occ = device.shape
        width = (max(len(row[1]) for row in grid.get_non0ao_idx(opt)) + 31) // 32 * 32
        out = cp.zeros_like(cp.asarray(matrix))
        den, exc = cp.empty(len(rho)), cp.empty(len(rho))
        coeff = cp.empty_like(device)
        work = cp.empty(max(4 * occ, n) * block)
        xc = cp.empty((10, block))
        partials = cp.empty(width * width)

        def run(c=coeff, w=work, x=xc, a=partials):
            return numint._mgga_panels(opt, grid, block, device, out, den, exc,
                                       c, w, x, None, None, atomic_work=a)

        with patch.object(numint.libgdft, 'GDFT_rks_atomic', None):
            self.assertFalse(run())
        for kw in (dict(c=coeff.reshape(-1)[:-1]), dict(w=work[:4 * occ * block - 1]),
                   dict(x=xc.reshape(-1)[:-1]), dict(a=partials[:-1]),
                   dict(a=cp.empty((2, len(partials))).T), dict(a=partials.view(np.float32))):
            self.assertFalse(run(**kw))
        # Inject the real AO allocation after validating the panel extents.
        # On SYCL the OOM alias is already a tuple including MemoryError.
        required = max(4 * min(block, len(rho) - j * block) * len(row[1])
                       for j, row in enumerate(grid.get_non0ao_idx(opt)))
        with patch.object(numint.libgdft, 'GDFT_rks_atomic') as submit:
            with patch.object(cp, 'empty', side_effect=MemoryError('atomic AO')) as allocate:
                self.assertFalse(run())
                allocate.assert_called_once_with(required, dtype=np.float64)
            with patch.object(cp, 'empty', side_effect=RuntimeError('atomic error')) as allocate:
                with self.assertRaisesRegex(RuntimeError, 'atomic error'):
                    run()
                allocate.assert_called_once_with(required, dtype=np.float64)
            submit.assert_not_called()
        self.assertTrue(run())
        v = out.get()
        np.testing.assert_allclose(v + v.T, matrix, atol=2.e-12, rtol=2.e-10)
        np.testing.assert_allclose(den.get(), rho, atol=2.e-13, rtol=2.e-11)
        np.testing.assert_allclose(exc.get(), energy, atol=2.e-13, rtol=2.e-11)


    def test_rks_shell_table(self):
        """Fresh sorted table, tight capacities, old library and small scratch."""
        from unittest.mock import patch
        from ctypes import c_size_t, c_void_p, string_at, create_string_buffer, cast
        kernel = getattr(numint.libgdft, 'GDFT_rks_shells', None)
        if kernel is None:
            self.skipTest('PVC shell table')
        calls = []

        def checked(*args):
            n = args[-1].value
            self.assertEqual(args[7], 2)
            self.assertGreater(n, 1)
            self.assertEqual(n % 7, 0)
            for size in (0, n - 1):
                self.assertNotEqual(kernel(*args[:-1], c_size_t(size)), 0)
            # Put the wider panel last. A short AO workspace must not submit
            # even the smaller first panel. The subsequent dense comparison
            # detects partial writes to the accumulated potential or force.
            slot = 8 + 4 * np.dtype(np.uintp).itemsize
            raw = string_at(args[8], 2 * slot)
            desc = create_string_buffer(raw[slot:] + raw[:slot])
            self.assertNotEqual(kernel(*args[:8], cast(desc, c_void_p), *args[9:-2],
                                       c_size_t(args[-2].value - 1), args[-1]), 0)
            calls.append(n)
            return kernel(*args)

        with patch.object(numint.libgdft, 'GDFT_rks_shells', checked):
            for gradient in (False, True):
                self._check_rks_panels(11, gradient, tail=1)
            self.assertEqual(len(calls), 8)
            # Seven words per shell exceed the five 512-point density rows.
            self._check_rks_panels(19, True, clusters=30)
            self.assertEqual(len(calls), 8)
        with patch.object(numint.libgdft, 'GDFT_rks_shells', None):
            self._check_rks_panels(11, False, tail=513)

    def test_rks_shell_gradient_tail(self):
        """Compare a full group and a one-lane tail with dense AO Hessians."""
        from unittest.mock import patch
        staged = getattr(numint.libgdft, 'GDFT_rks_shells', None)
        if staged is None:
            self.skipTest('PVC shell table')
        # The second panel crosses a 128-point group boundary. Exercise
        # both packings, both coordinate orders and the previous ABI.
        with patch.object(numint.libgdft, 'GDFT_rks_shells', wraps=staged) as calls:
            self._check_rks_panels(11, True, tail=129)
            self.assertEqual(calls.call_count, 4)
        with patch.object(numint.libgdft, 'GDFT_rks_shells', None):
            self._check_rks_panels(11, True, tail=129)

    def _check_rks_panels(self, occ, gradient, clusters=0, tail=125, atomic=False):
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid
        if numint.num_devices != 1:
            self.skipTest('single tile')
        if clusters:
            # Two distant clusters support disjoint sets of active rows.
            # The first panel can use wide products. The 125-point tail
            # needs the ordinary products. Compare both with dense FP64.
            water = [('O', (0., 0., 0.)), ('H', (1., 0., 0.)), ('H', (0., 1., 0.))]
            atoms = [(z, (40. * i + x, y, t)) for i in range(clusters) for z, (x, y, t) in water]
        elif occ > 32:
            atoms = 'O 0 0 0; H 1 0 0; H 0 1 0; O 3 0 0; H 4 0 0; H 3 1 0'
        else:
            atoms = 'O 0 0 0; H 1 0 0; H 0 1 0'
        mol = gto.M(atom=atoms, basis='def2-tzvpd', verbose=0)
        ni = numint.NumInt()
        rng = np.random.default_rng(945)
        block = 512 if clusters else 4096
        if not clusters and 32 < occ <= 36:
            block = 20480 if gradient else 8192
        count = block + tail
        xyz = rng.normal(size=(count, 3))
        if clusters:
            xyz[block:] += mol.atom_coord(mol.natm - 3)
        weights = rng.uniform(-.1, .7, count) / count
        ni.build(mol, cp.asarray(xyz))
        opt = ni.gdftopt
        n = opt._sorted_mol.nao
        if clusters:
            if clusters == 30:
                self.assertTrue(1600 < n <= 4096)
            else:
                self.assertTrue(1024 <= n <= 1600)
        coeff = rng.normal(size=(n, occ)) / np.sqrt(n)
        if atomic:
            # Two empty columns, three sparse columns, then dense fallback.
            coeff[:, :2] = 0.
            coeff[3:, 2] = 0.
            coeff[48:, 3] = 0.
            coeff[49:, 4] = 0.
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        device = cp.asarray(coeff)
        for order in ('C', 'F'):
            grid = gen_grid.Grids(mol)
            grid._rks_block_size = block
            grid.coords = cp.asarray(xyz, order=order)
            grid.weights = cp.asarray(weights)
            rho = np.zeros(count)
            energy = np.zeros(count)
            matrix = np.zeros((n, n))
            grad = np.zeros((n, 3))
            pos = 0
            order_ao = 2 if gradient else 1
            for vals, idx, wt, _ in ni.block_loop(opt._sorted_mol, grid, n, order_ao):
                values = vals.get()
                ao = values[:4]
                index = idx.get()
                stop = pos + len(wt)
                projected = coeff[index].T @ ao
                v = projected[0]
                expected = np.empty((5, stop - pos))
                expected[0] = (v * v).sum(axis=0)
                expected[1:4] = 2 * (v * projected[1:]).sum(axis=1)
                expected[4] = .5 * (projected[1:]**2).sum(axis=(0, 1))
                wv = cp.empty_like(cp.asarray(expected))
                exc = cp.empty_like(wt)
                den = cp.empty_like(wt)
                numint._eval_wb97mv(libdpnp_helper.sycl_wb97mv, cp.asarray(expected),
                                      exc, wv, wt, den)
                rho[pos:stop] = den.get()
                energy[pos:stop] = exc.get()
                w = wv.get()
                if gradient:
                    # Compare with a direct dense contraction in the
                    # original, component-major AO layout.
                    weighted = np.empty_like(projected)
                    weighted[0] = 2 * w[0] * v + np.einsum('kog,kg->og', projected[1:], w[1:4])
                    weighted[1:] = v[None] * w[1:4, None] + projected[1:] * w[4]
                    back = coeff[index] @ weighted
                    components = ([1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9])
                    for axis, ids in enumerate(components):
                        grad[index, axis] += np.einsum('kng,kng->n', values[ids], back)
                half = ao[0] @ np.einsum('kig,kg->ig', ao, w[:4]).T
                for d in ao[1:]:
                    half += .5 * ((d * w[4]) @ d.T)
                matrix[np.ix_(index, index)] += half + half.T
                pos = stop
            self.assertEqual(pos, count)
            if atomic:
                self._check_atomic_buffers(opt, grid, block, device, matrix, rho, energy)
                continue
            for occupied in (True, False):
                out = cp.zeros((n, occ if occupied else n))
                den, exc = cp.empty(count), cp.empty(count)
                orbitals = cp.empty((4, occ, block))
                width = (occ + 15) // 16 * 16 if gradient else occ
                action = cp.empty((4, width, block)) if occupied else None
                if occupied:
                    work = (None,) * 5
                else:
                    hi = cp.empty(4 * n * block, dtype=np.uint16)
                    work = (hi, cp.empty_like(hi), cp.empty_like(hi), cp.empty_like(hi),
                            cp.empty((n, n), dtype=np.float32))
                force = None
                if gradient:
                    first = action if occupied else cp.empty_like(orbitals)
                    # A screened projection needs only the largest active
                    # AO width. Test that exact capacity and a one-word shortage.
                    active = max(len(row[1]) for row in grid.get_non0ao_idx(opt))
                    if clusters:
                        self.assertLess(active, n)
                    second = cp.empty((4, active, block))
                    result = cp.zeros((n, 3))
                    force = (first, second, result)
                    short = second.reshape(-1)[:-1]
                    for invalid in ((first, short, result), (first, second, first),
                                    (first, second.reshape(4, -1).T, result),
                                    (first, second, result.T)):
                        self.assertFalse(numint._mgga_panels(
                            opt, grid, block, device, out, den, exc, cp.empty_like(device),
                            orbitals, cp.empty(5 * block), action, work, invalid))
                self.assertTrue(numint._mgga_panels(
                    opt, grid, block, device, out, den, exc, cp.empty_like(device),
                    orbitals, cp.empty(5 * block), action, work, force))
                if gradient:
                    np.testing.assert_allclose(result.get(), grad, atol=2.e-12, rtol=2.e-10)
                np.testing.assert_allclose(den.get(), rho, atol=2.e-13, rtol=2.e-11)
                np.testing.assert_allclose(exc.get(), energy, atol=2.e-13, rtol=2.e-11)
                if occupied:
                    np.testing.assert_allclose(out.get(), matrix @ coeff, rtol=2.e-10, atol=2.e-12)
                else:
                    a = out.get()
                    scale = np.max(np.abs(matrix))
                    self.assertLess(np.max(np.abs(a + a.T - matrix)), 8.e-5 * scale)
            # Reject layouts incompatible with the native orbital gathers.
            strided = cp.empty((n, 2 * occ))[:, ::2]
            self.assertFalse(strided.flags.c_contiguous)
            self.assertFalse(numint._mgga_panels(
                opt, grid, block, strided, out, den, exc, cp.empty_like(device),
                orbitals, cp.empty(5 * block), action, work))

    def test_frozen_nlc_motion(self):
        from gpu4pyscf.dft.omol25 import _NLCReference

        s = cp.diag(cp.asarray([1., .01, 4., .25]))
        c = cp.asarray([[1., 0.], [0., 10.], [0., 0.], [0., 0.]])
        ref = _NLCReference()
        for tagged in (True, False):
            src = SimpleNamespace(occ_coeff=c, _closed_shell=2) if tagged else None
            ref.remember(7, src, 2. * c @ c.T)
            self.assertFalse(ref.checked)
            for angle in (0., .08, .1, 1.):
                # Change the subspace, permute columns and reverse one sign.
                test = cp.asarray([[0., -np.cos(angle)], [10., 0.],
                                   [0., .5 * np.sin(angle)], [0., 0.]])
                expected = 8. * np.sin(angle)**2 >= .25**2
                dm = 2. * test @ test.T
                source = SimpleNamespace(occ_coeff=test, _closed_shell=2)
                self.assertEqual(ref.moved(source, dm, s), expected)
                self.assertEqual(ref.moved(None, dm, s), expected)
                self.assertTrue(ref.checked)
            self.assertTrue(ref.moved(None, dm * np.nan, s))

    def test_rebuilt_nlc_motion(self):
        from gpu4pyscf.dft.omol25 import _NLCReference

        s = cp.diag(cp.asarray([.25, 4.]))
        c = cp.asarray([[2.], [0.]])
        dm = 2. * c @ c.T
        for tagged in (True, False):
            original = SimpleNamespace(occ_coeff=c, _closed_shell=1) if tagged else None
            ref = _NLCReference()
            for cycle in (1, 8, 15):
                ref.remember(cycle, original, dm)
                self.assertEqual(ref.rebuilt, cycle > 1)
                self.assertFalse(ref.checked)
                for angle in (0., .009, .012, .07, .12):
                    q = cp.asarray([[-2. * np.cos(angle)], [.5 * np.sin(angle)]])
                    source = SimpleNamespace(occ_coeff=q, _closed_shell=1)
                    density = 2. * q @ q.T
                    change = 8. * np.sin(angle)**2
                    for final in (False, True):
                        limit = .03 if cycle > 1 and final else .25
                        for obj in (None, source):
                            self.assertEqual(ref.moved(obj, density, s, final=final),
                                             change >= limit**2)
                self.assertTrue(ref.moved(None, density * np.nan, s, final=True))

    def test_nlc_assembly(self):
        """All AO pairs and all derivative axes, with and without orbital storage."""
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid

        if numint.num_devices != 1:
            self.skipTest('single tile')
        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        ni = numint.NumInt()
        rng = np.random.default_rng(8102)
        step = 4096
        size = step + 131  # partial work-group and subgroup
        xyz = rng.normal(size=(size, 3))
        weights = rng.uniform(-.5, 1., size) / size
        potential = rng.normal(size=(4, size))
        ni.build(mol, cp.asarray(xyz))
        ni._device_wb97mv = True
        smol = ni.gdftopt._sorted_mol
        n = smol.nao
        coeff = rng.normal(size=(n, 7)) / np.sqrt(n)
        c = cp.asarray(coeff)
        v = cp.asarray(potential)
        ao = cpu_numint.eval_ao(smol, xyz, deriv=2).transpose(0, 2, 1)
        for order in ('C', 'F'):
            grid = gen_grid.Grids(mol)
            grid._rks_block_size = step
            grid.coords = cp.asarray(xyz, order=order)
            grid.weights = cp.asarray(weights)
            matrix = np.zeros((n, n))
            grad = np.zeros((n, 3))
            samples = []
            for ib, (_, idx, *_) in enumerate(grid.get_non0ao_idx(ni.gdftopt)):
                ix = idx.get()
                sl = slice(ib * step, (ib + 1) * step)
                vals = ao[:, ix, sl]
                phi = coeff[ix].T @ vals[:4]
                samples.append(phi.ravel())
                w = potential[:, sl] * weights[sl]
                w[0] *= .5
                aow = (vals[:4] * w[:, None]).sum(axis=0)
                matrix[np.ix_(ix, ix)] += vals[0] @ aow.T
                # Independent density-matrix contraction of both derivatives.
                dm = coeff[ix] @ coeff[ix].T
                q = dm @ vals[0]
                wa = dm @ aow + w[0] * q
                for i, (x, y, z) in enumerate(((4, 5, 6), (5, 7, 8), (6, 8, 9))):
                    h = vals[x] * w[1] + vals[y] * w[2] + vals[z] * w[3]
                    grad[ix, i] += (vals[i+1] * wa + h * q).sum(axis=1)
            got = numint._nlc_assembly(ni, grid, v)
            self.assertIsNotNone(got)
            np.testing.assert_allclose(got.get(), matrix, rtol=2.e-11, atol=1.e-13)
            saved = cp.asarray(np.concatenate(samples))
            for values in (None, saved):
                got = numint._nlc_assembly(ni, grid, v, c, values)
                self.assertIsNotNone(got)
                np.testing.assert_allclose(got.get(), grad, rtol=2.e-11, atol=1.e-13)
            self.assertIsNone(numint._nlc_assembly(ni, grid, v, c, saved[:-1]))
            ni._return_nlc_matrix = True
            self.assertIsNone(numint._nlc_assembly(ni, grid, v, c, saved))
            ni._return_nlc_matrix = False
        ni._device_wb97mv = False
        self.assertIsNone(numint._nlc_assembly(ni, grid, v))

    def test_nlc_compact(self):
        """Check the two-plane GGA identity using signed weights and a partial panel."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid

        if numint.num_devices != 1:
            self.skipTest('single tile')
        policy = numint._NLCCompact.budget
        for step in (8192, 16384):
            args = (3384, 288, 1852, 540928, step)
            budget = policy(*args, 23_000_000_000)
            self.assertGreater(budget, 0)
            self.assertLess(budget + 16 * 288 * 540928, 3_900_000_000)
            self.assertEqual(policy(*args, 22_000_000_000), 0)
            self.assertEqual(policy(1284, 108, 800, 256000, step, 28_000_000_000), 0)
            self.assertEqual(policy(4096, 900, 4096, 720000, step, 64_000_000_000), 0)
        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        ni = numint.NumInt()
        rng = np.random.default_rng(8117)
        step = 4096
        size = step + 129
        xyz = rng.normal(size=(size, 3))
        weights = rng.uniform(-.5, 1., size) / size
        weights[::7] = 0.
        ni.build(mol, cp.asarray(xyz))
        ni._device_wb97mv = True
        smol = ni.gdftopt._sorted_mol
        c = cp.asarray(rng.normal(size=(smol.nao, 6)) / np.sqrt(smol.nao))
        occ = cp.asarray([1., 0., 2., .5, 0., .25])
        sigma = rng.uniform(-.7, .9, size)
        sigma[::11] = 0.
        for order in ('C', 'F'):
            grid = gen_grid.Grids(mol)
            grid._rks_block_size = step
            grid.coords = cp.asarray(xyz, order=order)
            grid.weights = cp.asarray(weights)
            args = (ni, smol, grid, c, occ, 2000)
            with patch.object(numint, 'get_avail_mem', return_value=40.e9):
                ref, coeff, saved = numint._nlc_projection(*args, keep=True)
                _, _, compact = numint._nlc_projection(*args, keep=True, compact=True)
            self.assertEqual(saved.shape, (4 * 4 * size,))
            self.assertIsInstance(compact, numint._NLCCompact)
            self.assertEqual(compact.values.nbytes, saved.nbytes // 2)
            # Another worker can claim the space between the estimate and
            # either optional allocation. The one-block path must still work.
            empty = cp.empty
            for use_compact in (False, True):
                rejected = []
                def limited(shape, *args, **kwargs):
                    if isinstance(shape, int) and shape == (8 if use_compact else 16) * size:
                        rejected.append(shape)
                        raise MemoryError('occupied samples')
                    return empty(shape, *args, **kwargs)
                with patch.object(numint, 'get_avail_mem', return_value=40.e9), \
                        patch.object(cp, 'empty', limited):
                    uncached, fc, store = numint._nlc_projection(*args, keep=True,
                                                                  compact=use_compact)
                self.assertEqual(len(rejected), 1)
                self.assertIsNone(store)
                np.testing.assert_allclose(fc.get(), coeff.get(), rtol=2.e-14)
                np.testing.assert_allclose(uncached.get(), ref.get(), rtol=1.e-12, atol=1.e-12)
            with patch.object(numint, 'get_avail_mem', return_value=2.e9):
                self.assertIsNone(numint._nlc_projection(*args, keep=True, compact=True)[2])
                with patch.object(numint._NLCCompact, 'budget', return_value=2**20):
                    rho, factor, cache = numint._nlc_projection(*args, keep=True, compact=True)
                    ni._return_nlc_matrix = True
                    self.assertIsNone(numint._nlc_projection(*args, keep=True, compact=True)[2])
                    ni._return_nlc_matrix = False
            self.assertIsInstance(cache, numint._NLCCompact)
            self.assertEqual(cache.values.shape, (2 * 4 * size,))
            np.testing.assert_allclose(factor.get(), coeff.get(), rtol=2.e-14)
            np.testing.assert_allclose(rho.get(), ref.get(), rtol=1.e-12, atol=1.e-12)
            vv = ref.get()
            vv[0] = rng.normal(size=size)
            vv[1:] *= 2 * sigma
            vv = cp.asarray(vv)
            expected = numint._nlc_assembly(ni, grid, vv, coeff, saved)
            rebuilt = numint._nlc_assembly(ni, grid, vv, fc)
            np.testing.assert_allclose(rebuilt.get(), expected.get(), rtol=2.e-11, atol=1.e-13)
            got = numint._nlc_assembly(ni, grid, vv, factor, compact=cache, vsigma=cp.asarray(sigma))
            np.testing.assert_allclose(got.get(), expected.get(), rtol=2.e-11, atol=1.e-13)
            self.assertIsNone(numint._nlc_assembly(ni, grid, vv, coeff, compact=cache))
            self.assertIsNone(numint._nlc_assembly(ni, grid, vv, coeff, compact=cache,
                                                    vsigma=cp.asarray(sigma[:-1])))
            self.assertIsNone(numint._nlc_assembly(ni, grid, vv, coeff, saved, compact=cache,
                                                    vsigma=cp.asarray(sigma)))

            # For the first fixed-geometry field the caller also needs
            # the unsorted symmetric potential at this very same density.
            matrix = numint._nlc_assembly(ni, grid, vv)
            numint.transpose_sum(matrix)
            matrix = ni.gdftopt.unsort_orbitals(matrix, axis=[0, 1])
            ni._return_nlc_matrix = True
            with patch.object(numint._NLCCompact, 'can_retain', return_value=True), \
                    patch.object(numint, 'get_avail_mem', return_value=40.e9):
                density, c0, two = numint._nlc_projection(*args, keep=True, compact=True)
            self.assertIsInstance(two, numint._NLCCompact)
            np.testing.assert_allclose(density.get(), ref.get(), rtol=1.e-12, atol=1.e-12)
            got = numint._nlc_assembly(ni, grid, vv, c0, compact=two, vsigma=cp.asarray(sigma))
            np.testing.assert_allclose(got.get(), expected.get(), rtol=2.e-11, atol=1.e-13)
            np.testing.assert_allclose(ni._native_nlc_matrix.get(), matrix.get(), rtol=2.e-11, atol=1.e-13)
            ni._native_nlc_matrix = None
            ni._return_nlc_matrix = False

    def test_retained_fit_order(self):
        from unittest.mock import patch
        from gpu4pyscf.df.grad import rks

        mol = SimpleNamespace(nao=3200, spin=0, omega=0.)
        dm = SimpleNamespace(shape=(3200, 3200), dtype=np.float64)
        grid = SimpleNamespace(level=1, _centered_block=4096)
        xc = SimpleNamespace(_device_wb97mv=True, _return_nlc_matrix=True,
                             rsh_and_hybrid_coeff=lambda *a, **k: (.3, 1., .15),
                             libxc=SimpleNamespace(is_hybrid_xc=lambda code: True))
        key = 'omega_-0.300000_lr_factor_1.000000_sr_factor_0.150000'
        fit = SimpleNamespace(_rotated_metric=True, _retain_cderi=True, _cderi=object(),
                              _aux_coef_device=object(), _occupied_fit=object(),
                              _sparse_exchange=object())
        df = SimpleNamespace(mol=mol, _fixed_geometry=True, _rsh_df={key: fit})
        mf = SimpleNamespace(xc='wb97m-v', _numint=xc, with_df=df, nlcgrids=grid,
                             grids=SimpleNamespace(coords=object()), do_nlc=lambda: True,
                             range_separated_mode='mix_inside_kernel')
        g = SimpleNamespace(base=mf, grid_response=False, auxbasis_response=True,
                            grids=None, nlcgrids=None)
        calls = []

        def jk(obj, state, *, j_factor, k_factor, hermi, verbose, **kwargs):
            self.assertIs(obj, g)
            self.assertIs(state, dm)
            self.assertEqual((hermi, j_factor), (1, 1 - k_factor))
            if j_factor:
                self.assertEqual(kwargs, {})
                calls.append('J')
                return np.array([[1., 2.**58, 42.]])
            self.assertEqual(kwargs, dict(omega=.3, lr_factor=1., sr_factor=.15))
            calls.append('K')
            fit._occupied_fit = fit._sparse_exchange = None
            return np.array([[2., -2.**58, 0.]])

        def nlc(obj, molecule, state):
            self.assertIs(state, dm)
            self.assertIs(molecule, mol)
            self.assertIs(obj, g)
            calls.append('N')
            return np.array([[-2.**57, 1., 4.]]), None

        def check():
            return rks._exchange_before_nlc(g, mol, dm, .3, 1., .15)

        g.jk_energy_per_atom = jk.__get__(g)
        log = SimpleNamespace(init_timer=lambda: (), timer=lambda *a: ())
        semilocal = lambda *a, **k: (None, np.array([[2.**57, 1., -8.]]))
        with patch.object(rks.df_rhf_grad.Gradients, 'jk_energy_per_atom', jk), \
                patch.object(rks.rks_grad, 'num_devices', 1), \
                patch.object(rks.logger, 'new_logger', return_value=log), \
                patch.object(rks.rks_grad, 'get_exc', semilocal), \
                patch.object(rks.rks_grad, '_get_denlc', nlc):
            self.assertTrue(check())
            for obj, name, value in (
                    (g, 'grid_response', True), (g, 'auxbasis_response', False),
                    (g, 'nlcgrids', object()), (grid, 'level', 2), (grid, '_centered_block', 8192),
                    (g, 'jk_energy_per_atom', lambda: None), (df, '_fixed_geometry', False),
                    (mf, 'range_separated_mode', 'mix_outside_kernel'), (mol, 'nao', 2000),
                    (rks.rks_grad, 'num_devices', 2), (xc, '_device_wb97mv', False),
                    (df, '_rsh_df', {}), (dm, 'dtype', np.float32), (dm, 'shape', (2, 3200, 3200)),
                    (fit, '_occupied_fit', None), (fit, '_aux_coef_device', None),
                    (fit, '_sparse_exchange', None), (fit, '_rotated_metric', False),
                    (fit, '_cderi', None), (fit, '_retain_cderi', None)):
                with self.subTest(name=name), patch.object(obj, name, value):
                    self.assertFalse(check())
            with patch.object(dm, 'symmetrize', 1, create=True):
                self.assertFalse(check())
            # These cancel only in the original XC + NLC + J + K order.
            for first, retain, order in ((True, True, 'JKN'), (False, True, 'JKN'),
                                         (False, False, 'JKN'), (None, True, 'NJK')):
                fit._occupied_fit = fit._sparse_exchange = object()
                fit._retain_cderi = retain
                xc._return_nlc_matrix = first
                calls.clear()
                out = rks.energy_ee(g, mol, dm)
                self.assertEqual(''.join(calls), order)
                np.testing.assert_array_equal(out, [[3., 0., 34.]])

    def test_nlc_retained_limits(self):
        from types import SimpleNamespace
        grid = SimpleNamespace(_centered_block=4096, level=1)
        allow = numint._NLCCompact.can_retain
        n, o, size = 3384, 288, 540928
        need = 21_500_000_000 + 32 * o * size
        self.assertTrue(allow(grid, n, o, size, 4096, need+1))
        self.assertFalse(allow(grid, n, o, size, 4096, need))
        self.assertFalse(allow(grid, n, o, size, 16384, 60.e9))
        self.assertFalse(allow(grid, n, o, size+4096, 4096, 60.e9))
        self.assertFalse(allow(grid, n, 108, size, 4096, 60.e9))
        self.assertFalse(allow(grid, 1600, o, size, 4096, 60.e9))
        self.assertFalse(allow(grid, 10000, o, size, 4096, need+1))
        grid.level = 3
        self.assertFalse(allow(grid, n, o, size, 4096, 60.e9))
        grid.level = 1
        grid._centered_block = None
        self.assertFalse(allow(grid, n, o, size, 4096, 60.e9))

    def test_nlc_retained_failure(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        ni = SimpleNamespace(_return_nlc_matrix=True)
        cache = object.__new__(numint._NLCCompact)
        args = (ni, object(), object(), object())
        for failure in ([None], [object(), None], [MemoryError()], [object(), MemoryError()]):
            ni._native_nlc_matrix = object()
            with patch.object(numint, '_nlc_panel_pass', side_effect=failure) as run:
                self.assertIsNone(numint._nlc_assembly(*args, compact=cache))
                self.assertEqual(run.call_count, len(failure))
            self.assertIsNone(ni._native_nlc_matrix)
        with patch.object(numint, '_nlc_panel_pass', side_effect=[object(), RuntimeError('kernel')]):
            with self.assertRaisesRegex(RuntimeError, 'kernel'):
                numint._nlc_assembly(*args, compact=cache)
        self.assertIsNone(ni._native_nlc_matrix)

    def test_vv10_fixed_fields(self):
        """Stable filter boundaries, signed sources, strided inputs and pointwise responses."""
        from unittest.mock import patch
        if not hasattr(numint.libgdft, 'VXC_vv10_index') or numint.num_devices != 1:
            self.skipTest('single tile VV10 grid')
        n = 65536 + 385
        rng = np.random.default_rng(518)
        cut = numint.NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD
        rho = rng.normal(0., .04, (4, n))
        rho[0] = rng.uniform(.005, .18, n)
        rho[:, :8] = 0.
        rho[0, 8:11] = (cut, np.nextafter(cut, 0.), np.nextafter(cut, 1.))
        rho[1:, 8:11] *= cut
        xyz = rng.normal(size=(n, 3))
        weights = rng.normal(0., .12, n)
        weights[[126, 127, 128, 129, 16383, 16384, n-1]] = (
            0., -1.e-14, 1.e-14, np.nextafter(-1.e-14, -1.), -.01, .01, 0.)
        live = (rho[0] >= cut) & (np.abs(weights) > 1.e-14)
        r = rho[0, live]
        sigma = (rho[1:, live]**2).sum(axis=0)
        pref, coeff, beta = 6.25, .007, .004
        a = 4 * np.pi / 3
        t = coeff * sigma**2 / r**4
        omega = np.sqrt(a*r + t)
        kappa = pref * r**(1./6)
        u, v, e = rng.uniform(-.5, .5, (3, len(r)))
        expected = np.zeros((3, n))
        expected[0, live] = beta + .5*e
        expected[1, live] = beta + e + kappa*u/6 + .5*(a*r - 4*t)*v/omega
        expected[2, live] = coeff * sigma * v / (r**3 * omega)

        def verify(first, second, third, pos, source, freq, k, limit):
            np.testing.assert_array_equal(pos.get(), xyz[live])
            np.testing.assert_array_equal(source.get(), r*weights[live])
            np.testing.assert_allclose(freq.get(), omega, rtol=2.e-13, atol=0.)
            np.testing.assert_allclose(k.get(), kappa, rtol=2.e-13, atol=0.)
            self.assertEqual(limit, 48 << 20)
            first[:] = cp.asarray(u)
            second[:] = cp.asarray(v)
            third[:] = cp.asarray(e)
            return True

        for order in ('C', 'F'):
            rr = cp.asarray(rho, order=order)
            x = cp.asarray(xyz, order=order)
            w = cp.asarray(np.repeat(weights, 2))[::2]
            args = rr, x, w, pref, coeff, beta, 48 << 20
            with patch.object(numint, 'get_avail_mem', return_value=4 << 30):
                with patch.object(numint, '_vv10_pairs', side_effect=verify) as pairs:
                    energy, potential = numint._vv10_fixed(*args)
                    pairs.assert_called_once()
                np.testing.assert_allclose(energy.get(), expected[0], rtol=2.e-13, atol=1.e-13)
                np.testing.assert_allclose(potential.get(), expected[1:], rtol=2.e-13, atol=1.e-13)
                with patch.object(numint.libgdft, 'VXC_vv10_index', None):
                    self.assertIsNone(numint._vv10_fixed(*args))
                with patch.object(cp, 'empty', side_effect=MemoryError):
                    self.assertIsNone(numint._vv10_fixed(*args))
                with patch.object(cp, 'empty', side_effect=RuntimeError('device')):
                    with self.assertRaisesRegex(RuntimeError, 'device'):
                        numint._vv10_fixed(*args)
                with patch.object(numint, '_vv10_pairs', return_value=False):
                    self.assertIsNone(numint._vv10_fixed(*args))
                self.assertIsNone(numint._vv10_fixed(rr[:, :10], *args[1:]))
                self.assertIsNone(numint._vv10_fixed(rr, x.astype(np.float32), *args[2:]))
                self.assertIsNone(numint._vv10_fixed(*args[:-1], 0))
            with patch.object(numint, 'get_avail_mem', return_value=1 << 30):
                self.assertIsNone(numint._vv10_fixed(*args))

    def test_vv10_fixed_scalar(self):
        """Check both derivatives and the signed energy integral against ordered pairs."""
        import ctypes as ct
        kernel = getattr(numint.libgdft, 'VXC_vv10_scalar', None)
        if kernel is None or numint.num_devices != 1:
            self.skipTest('single tile VV10 response')
        ptr = ct.c_void_p
        size = ct.c_size_t
        stream = ptr(cp.cuda.get_current_stream().ptr)
        beta = .003
        rng = np.random.default_rng(3819)
        for m in (1, 17, 63, 65, 1025):
            n = m + 2
            ix = np.full(n + (n + 127) // 128 + 1, -1, np.int32)
            ix[1:n-1] = np.arange(m)
            index = cp.asarray(ix)
            buf = np.zeros((12, m))
            xyz = buf[:3].reshape(m, 3)
            xyz[:] = rng.normal(0., .8, (m, 3))
            q, omega, k, r, dk, dn, ds = buf[3:10]
            q[:] = rng.uniform(-.1, .1, m)
            omega[:] = rng.uniform(.01, 2., m)
            k[:] = rng.uniform(.4, 3., m)
            r[:] = rng.uniform(.001, 1., m)
            dn[:] = rng.normal(size=m)
            ds[:] = rng.normal(size=m)
            if m == 65:
                # Pairs with the same sources and nearly cancelling quadrature.
                buf[:3].reshape(m, 3)[1::2] = xyz[2::2]
                buf[4:7, 1::2] = buf[4:7, 2::2]
                q[1::2] = -(1. + 1.e-12) * q[2::2]
            dk[:] = k / (6. * r)
            data = cp.asarray(buf)
            stripe = 16
            row = m + 64*((m + 1023) // 1024)
            work = cp.empty(2 * stripe * row)
            out = cp.asarray(np.full((3, n), np.nan))

            def run(slots=index.size, count=data.size, capacity=work.nbytes, extent=out.size):
                return kernel(n, m, ptr(index.data.ptr), size(slots), ptr(data.data.ptr),
                              size(count), ct.c_double(beta), ptr(work.data.ptr), size(capacity),
                              stripe, ptr(out.data.ptr), size(extent), stream)

            for key, limit in (('slots', index.size), ('count', data.size),
                               ('capacity', work.nbytes), ('extent', out.size)):
                self.assertEqual(run(**{key: limit-1}), 1)
            first = float(dk[0])
            data[7, 0] = 0.
            self.assertEqual(run(), 1)
            self.assertTrue(np.isnan(out.get()).all())
            data[7, 0] = first
            self.assertEqual(run(), 0)
            raw = out.get()
            self.assertTrue(np.isfinite(raw).all())
            np.testing.assert_array_equal(raw[:, [0, -1]], np.zeros((3, 2)))
            value, grad, sigma = raw[:, 1:-1]
            expected = np.empty(m)
            for start in range(0, m, 32):
                a = slice(start, start+32)
                d = ((xyz[a, None] - xyz[None])**2).sum(axis=2)
                g = d*omega[a, None] + k[a, None]
                h = d*omega + k
                t = (1.5*q) / (g*h*(g+h))
                z = t*(1./g + 1./(g+h))
                e = -t.sum(axis=1)
                u, w = z.sum(axis=1), (z*d).sum(axis=1)
                expected[a] = beta + .5*e
                v = beta + e + r[a]*(dk[a]*u + dn[a]*w)
                np.testing.assert_allclose(grad[a], v, rtol=2.e-12, atol=2.e-13)
                np.testing.assert_allclose(sigma[a], r[a]*ds[a]*w, rtol=2.e-12, atol=2.e-13)
            np.testing.assert_allclose(q @ value, q @ expected, rtol=2.e-12, atol=2.e-13)

    def test_vv10_optional_workspace(self):
        """Only an allocation refusal may divert a pair launch to the ordered sum."""
        from unittest.mock import Mock, patch
        stub = Mock()
        stub.VXC_vv10_pair_workspace.return_value = 1024
        args = (None, None, None, range(65536), None, None, None, 1 << 20)
        with patch.object(numint, 'libgdft', stub):
            with patch.object(cp, 'empty', side_effect=MemoryError) as empty:
                self.assertFalse(numint._vv10_pairs(*args))
                empty.assert_called_once_with(128 * 1024, dtype=np.uint8)
            with patch.object(cp, 'empty', side_effect=RuntimeError('device')):
                with self.assertRaisesRegex(RuntimeError, 'device'):
                    numint._vv10_pairs(*args)
            stub.VXC_vv10_pairs.assert_not_called()

    def test_nlc_fused_panels(self):
        """Match occupied samples and GGA weights at offsets and ragged edges."""
        import ctypes
        ptr = ctypes.c_void_p
        stream = ptr(cp.cuda.get_current_stream().ptr)
        density = numint.libgdft.GDFTnlc_density
        apply = numint.libgdft.GDFTnlc_weights
        rng = np.random.default_rng(30811)
        for n, g in ((1, 1), (5, 17), (16, 63), (33, 64), (108, 129), (288, 255)):
            ld, start = g + 15, 7
            sl = slice(start, start + g)
            phi = rng.standard_normal((4, n, g)) / np.sqrt(n)
            ref = (phi * phi[0]).sum(axis=1)
            ref[1:] *= 2.
            dot = (phi[1:] * ref[1:, None, :]).sum(axis=0)
            weights = rng.uniform(-1., 1., g)
            sigma = rng.normal(size=g)
            weights[::7] = 0.
            sigma[::11] = 0.
            v = rng.normal(size=(4, ld))
            v[1:, sl] = 2. * sigma * ref[1:]
            w = v[:, sl] * weights
            w[0] *= .5
            expected = (phi * w[:, None, :]).sum(axis=0)
            wt, sig, potential = map(cp.asarray, (weights, sigma, v))
            for keep in (0, 1):
                px = cp.asarray(phi[:2].copy())
                yz = cp.asarray(phi[2:].copy())
                rho = cp.asarray(np.full((4, ld), -117.))
                self.assertEqual(density(keep, ptr(int(rho.data.ptr) + 8*start), ld,
                                         ptr(px.data.ptr), ptr(yz.data.ptr), n, g, stream), 0)
                actual = rho.get()
                np.testing.assert_allclose(actual[:, sl], ref, rtol=2.e-13, atol=2.e-14)
                self.assertTrue((actual[:, :start] == -117.).all())
                self.assertTrue((actual[:, start+g:] == -117.).all())
                np.testing.assert_array_equal(px[0].get(), phi[0])
                np.testing.assert_array_equal(yz.get(), phi[2:])
                np.testing.assert_allclose(px[1].get(), dot if keep else phi[1],
                                           rtol=2.e-13, atol=2.e-14)
                work = cp.asarray(np.full(n*g+1, -117.))
                wv = cp.asarray(np.full(4*g+1, -117.))
                self.assertEqual(apply(ptr(wv.data.ptr), ptr(work.data.ptr) if keep else None,
                                       ptr(px.data.ptr) if keep else None,
                                       ptr(int(potential.data.ptr) + 8*start),
                                       ptr(sig.data.ptr) if keep else None, ptr(wt.data.ptr),
                                       n if keep else 0, g, ld, stream), 0)
                scaled = work.get()
                out = wv.get()
                self.assertEqual(out[-1], -117.)
                self.assertEqual(scaled[-1], -117.)
                np.testing.assert_allclose(out[:-1].reshape(4, g), w, rtol=2.e-14, atol=1.e-14)
                if keep:
                    np.testing.assert_allclose(scaled[:-1].reshape(n, g), expected,
                                               rtol=2.e-13, atol=2.e-14)
                else:
                    self.assertTrue((scaled == -117.).all())
        self.assertNotEqual(density(1, None, 1, None, None, 1, 1, stream), 0)
        self.assertNotEqual(apply(None, None, None, None, None, None, 1, 1, 1, stream), 0)

    def test_nlc_orbital_samples(self):
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid
        if numint.num_devices != 1:
            self.skipTest('single tile')
        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2-tzvpd', verbose=0)
        ni = numint.NumInt()
        grid = gen_grid.Grids(mol)
        grid._rks_block_size = 4096
        rng = np.random.default_rng(519)
        ng = 8192 + 257
        grid.coords = cp.asarray(rng.normal(size=(ng, 3)))
        grid.weights = cp.ones(ng)
        ni.build(mol, grid.coords)
        ni._device_wb97mv = True
        smol = ni.gdftopt._sorted_mol
        c = cp.asarray(rng.normal(size=(smol.nao, 6)))
        occ = cp.asarray([2., 0., .5, 0., 1., .25])
        co = c.get()[:, [0, 2, 4, 5]] * np.sqrt([2., .5, 1., .25])
        pieces, samples = [], []
        for ao, idx, wt, _ in ni.block_loop(smol, grid, smol.nao, 1):
            pieces.append(numint.eval_rho2(smol, ao, c[idx], occ, xctype='GGA').get())
            samples.append((co[idx.get()].T @ ao.get()).ravel())
        expected = np.hstack(pieces)
        for keep, avail in ((False, 40.e9), (True, 40.e9), (True, 2.e9)):
            with patch.object(numint, 'get_avail_mem', return_value=avail):
                values, coeff, flat = numint._nlc_projection(
                    ni, smol, grid, c, occ, 2000, keep=keep)
            np.testing.assert_allclose(coeff.get(), co, rtol=2.e-14)
            np.testing.assert_allclose(values.get(), expected, atol=1.e-12, rtol=1.e-12)
            if keep and avail == 40.e9:
                np.testing.assert_allclose(flat.get(), np.concatenate(samples),
                                           atol=2.e-13, rtol=2.e-13)
            else:
                self.assertIsNone(flat)
        ni._device_wb97mv = False
        self.assertIsNone(numint._nlc_projection(ni, smol, grid, c, occ, 2000))

    def test_grid_permutations(self):
        from pyscf import gto
        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        opt = numint._GDFTOpt.from_mol(mol)
        order = opt._ao_idx
        n = len(order)
        rng = np.random.default_rng(954)
        for shape, axes in (((n, 43), (0,)), ((n, n), (0, 1)), ((2, n, n), (1, 2))):
            a = rng.normal(size=shape)
            ref = a
            for dim in axes:
                ref = np.take(ref, order, axis=dim)
            b = opt.sort_orbitals(cp.asarray(a), axis=axes)
            np.testing.assert_array_equal(b.get(), ref)
            np.testing.assert_array_equal(opt.unsort_orbitals(b, axis=axes).get(), a)
            out = cp.empty_like(b)
            ret = opt.unsort_orbitals(b, axis=axes, out=out)
            self.assertIs(ret, out)
            np.testing.assert_array_equal(out.get(), a)
        # A strided input exercises the general path.
        a = cp.asarray(rng.normal(size=(n, 28)))[:, ::2]
        np.testing.assert_array_equal(opt.sort_orbitals(a, axis=[0]).get(), a.get()[order])

    def test_grid_mask(self):
        from gpu4pyscf.dft.gen_grid import _expand_grid_mask

        mask = np.array([[False, False, False], [True, False, True],
                         [False, True, False], [True, True, True]])
        loc = np.array([0, 1, 4, 9], dtype=np.int32)
        (idx, splits), (shells, sections), ctr, (offsets, starts) = _expand_grid_mask(
            mask, loc, np.array([0, 2, 3]))
        np.testing.assert_array_equal(ctr, [[0, 0, 0], [0, 1, 2], [0, 1, 1], [0, 2, 3]])
        for selected, ao, sh, off in zip(mask, np.split(idx, splits),
                                         np.split(shells, sections), np.split(offsets, starts)):
            np.testing.assert_array_equal(ao, np.flatnonzero(np.repeat(selected, np.diff(loc))))
            np.testing.assert_array_equal(sh, np.flatnonzero(selected))
            np.testing.assert_array_equal(off, np.r_[0, np.diff(loc)[selected].cumsum()])

    def test_pair_order_under_memory_pressure(self):
        from unittest.mock import patch
        from pyscf import gto
        from pyscf.df.addons import make_auxmol
        from gpu4pyscf.df import int3c2e_bdiv as bdiv

        atoms = [('H', (0., 0., 1.4*i)) for i in range(12)]
        mol = gto.M(atom=atoms, basis='def2-tzvpd', verbose=0)
        aux = make_auxmol(mol, 'def2-universal-jkfit')

        def build(budget, limit):
            # Drive the memory heuristic independently of tile occupancy.
            avail = 40 * aux.nao_cart() * budget**2
            with patch.object(bdiv, 'get_avail_mem', return_value=avail):
                opt = bdiv.Int3c2eOpt(mol, aux).build(max_group_size=limit)
            addr, diag = opt.pair_and_diag_indices()
            return addr.get(), diag.get()

        large = build(1024, 32)
        for budget, limit in [(40, 32), (32, None), (32, 64)]:
            for a, b in zip(large, build(budget, limit)):
                np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(large[0], build(1024, None)[0]))

    def test_shell_pairs(self):
        """Check the order and offsets even when whole blocks are empty."""
        from pyscf import gto
        from gpu4pyscf.gto.mole import SortedMole

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        mol = SortedMole.from_mol(mol, decontract=True)
        edges = np.r_[0, np.cumsum(mol.l_ctr_counts)]
        mask = np.random.default_rng(361).random((mol.nbas, mol.nbas)) < .41
        mask[:edges[1]] = False
        ids = np.arange(mask.size, dtype=np.int32).reshape(mask.shape)
        for hermi in (0, 1, 2):
            pairs = mol.generate_shl_pairs(hermi, cp.asarray(mask))
            groups = range(len(edges) - 1)
            self.assertEqual(set(pairs), {(i, j) for i in groups for j in groups
                                          if hermi != 1 or i >= j})
            for (i, j), actual in pairs.items():
                section = np.s_[edges[i]:edges[i+1], edges[j]:edges[j+1]]
                selected = mask[section]
                if hermi == 1 and i == j:
                    selected = np.tril(selected)
                np.testing.assert_array_equal(actual.get(), ids[section][selected])

    def test_host_pair_expansion(self):
        from pyscf import gto
        from pyscf.df.addons import make_auxmol
        from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        aux = make_auxmol(mol, 'def2-universal-jkfit')
        opt = Int3c2eOpt(mol, aux).build()
        for cart in (False, True):
            offsets = opt.mol.ao_loc_nr(cart=cart)
            nao = int(offsets[-1])
            for original in (False, True):
                mapping = np.arange(nao)
                if original:
                    mapping[opt.mol.get_ao_idx(cart)] = np.arange(nao)
                addr, diag = [], []
                for pairs in opt.bas_ij_cache.values():
                    for pair in pairs.get():
                        i, j = divmod(int(pair), opt.mol.nbas)
                        for b in range(offsets[j], offsets[j+1]):
                            for a in range(offsets[i], offsets[i+1]):
                                if i == j:
                                    diag.append(len(addr))
                                addr.append(mapping[a] * nao + mapping[b])
                actual, blocks = opt.pair_and_diag_indices(cart, original)
                np.testing.assert_array_equal(actual.get(), addr)
                np.testing.assert_array_equal(blocks.get(), diag)
                from gpu4pyscf.df.int3c2e_bdiv import _host_ao_pairs
                direct = _host_ao_pairs(opt.mol, opt.bas_ij_cache, cart, original, offsets)
                self.assertIsNotNone(direct)
                np.testing.assert_array_equal(direct[0].get(), addr)
                np.testing.assert_array_equal(direct[1].get(), diag)
                self.assertEqual(direct[0].dtype, np.int64)
                self.assertEqual(direct[1].dtype, np.int64)
                self.assertIsNone(_host_ao_pairs(opt.mol, {}, cart, original, offsets))
                self.assertIsNone(_host_ao_pairs(opt.mol, opt.bas_ij_cache, cart, original,
                                                 offsets[1:]))

    def test_hermite_coulomb_channels(self):
        """Include three-center batches on both sides of the direct-order limit."""
        from pyscf import df as cpu_df, gto
        from gpu4pyscf.df import j_engine_3c2e as md

        def by_atom(mol, values):
            return np.stack([values[:, i:j].sum(axis=1)
                             for i, j in mol.aoslice_by_atom()[:, 2:]])

        rng = np.random.default_rng(1783)
        # Multiple primitives on each center exercise the grouped response.
        primary = [[l, [1.36, .46], [.39, .89]] for l in range(4)]
        fitting = [[l, [2.1, .75], [.83, .41], [.16, .23]] for l in range(7)]
        for cart, offset in ((False, .01), (True, 2.5), (False, 14.1)):
            atoms = [('He', (0, 0, 0)), ('He', (offset, .21, -.33))]
            m = gto.M(atom=atoms, basis=primary, unit='Bohr', cart=cart, verbose=0)
            a = gto.M(atom=atoms, basis=fitting, unit='Bohr', cart=cart, verbose=0)
            c = rng.normal(0., .03, a.nao)
            d = rng.normal(0., .02, (m.nao, m.nao))
            d += d.T
            opt = md.Int3c2eOpt(m, a).build()
            x = opt.mol.apply_C_mat_CT(cp.asarray(d))
            y = opt.auxmol.apply_C_dot(cp.asarray(c), axis=-1)
            dm = opt.auxmol.apply_CT_dot(opt.contract_dm(x, hermi=1), axis=-1)
            v = opt.mol.apply_CT_mat_C(opt.contract_auxvec(y))
            eri = cpu_df.incore.aux_e2(m, a)
            np.testing.assert_allclose(dm.get(), np.einsum('ijp,ij->p', eri, d), atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(v.get(), np.einsum('ijp,p->ij', eri, c), atol=1e-10, rtol=1e-10)
            bra = cpu_df.incore.aux_e2(m, a, intor='int3c2e_ip1', comp=3)
            ket = cpu_df.incore.aux_e2(m, a, intor='int3c2e_ip2', comp=3)
            ref = by_atom(m, -np.einsum('xijp,ij,p->xi', bra, d, c))
            aux = by_atom(a, -.5 * np.einsum('xijp,ij,p->xp', ket, d, c))
            g, h = opt.ej_ip1(x, y)
            np.testing.assert_allclose(g.get(), ref, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(h.get(), aux, atol=1e-10, rtol=1e-10)
            g, _ = opt.ej_ip1(x, y, auxbasis_response=False)
            np.testing.assert_allclose(g.get(), ref, atol=1e-10, rtol=1e-10)

    def test_charge_gradient(self):
        """Signed charges, ragged subgroups and both charge block sizes."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.df import j_engine_3c2e as md

        rng = np.random.default_rng(777)
        basis = [[l, [1.36, .46], [.39, .89]] for l in range(4)]
        atoms = [('He', (0, 0, 0)), ('He', (1.22, .21, -.33))]
        for cart, n in ((False, 137), (True, 593)):
            m = gto.M(atom=atoms, basis=basis, unit='Bohr', cart=cart, verbose=0)
            xyz = rng.normal(0., 4., (n, 3))
            xyz[0] = xyz[1] = 0.
            a = gto.fakemol_for_charges(xyz)
            c = rng.normal(0., .03, n)
            c[::17] = 0.
            d = rng.normal(0., .02, (m.nao, m.nao))
            d += d.T
            opt = md.Int3c2eOpt(m, a).build()
            x = opt.mol.apply_C_mat_CT(cp.asarray(d))
            y = opt.auxmol.apply_C_dot(cp.asarray(c), axis=-1)
            ak, spans = md._charge_gradient_plan(opt)
            self.assertEqual(set(spans[:, 2]), set(range(7)))
            self.assertGreater(ak, 0.)
            with patch.object(md, '_charge_gradient_plan', return_value=None):
                ref = opt.ej_ip1(x, y)
            active = []
            original = md._charge_gradient

            def run(*args):
                active.append(original(*args))
                return active[-1]

            with patch.object(md, '_charge_gradient', run):
                actual = opt.ej_ip1(x, y)
                primary, _ = opt.ej_ip1(x, y, auxbasis_response=False)
            self.assertEqual(active, [True])
            for v, expected in zip(actual, ref):
                np.testing.assert_allclose(v.get(), expected.get(), atol=2e-11, rtol=2e-11)
            np.testing.assert_allclose(primary.get(), ref[0].get(), atol=2e-11, rtol=2e-11)

            # The optional buffer may be refused before dispatch. Keep
            # the regular path for nonuniform or nonfinite exponents.
            with patch.object(cp, 'empty', side_effect=MemoryError):
                self.assertFalse(original(opt, None, None, None, None, None, None))
            for v in (.13, np.nan):
                other = np.append(opt._env, v)
                bas = opt._bas.copy()
                bas[-1, md.PTR_EXP] = len(other) - 1
                with patch.object(opt, '_env', other), patch.object(opt, '_bas', bas):
                    self.assertIsNone(md._charge_gradient_plan(opt))

    def test_symmetric_mgga(self):
        """Use signed weights, a strided grid slice and uneven rectangles."""
        rng = np.random.default_rng(263)
        for n, g in ((47, 71), (384, 67), (385, 139), (803, 173)):
            ao = rng.normal(size=(4, n, g))
            w = rng.normal(size=(5, g + 21))
            r = w[:, 5:5+g]
            v = ao[0] @ np.einsum('cig,cg->gi', ao, r[:4])
            for a in ao[1:]:
                v += (a * r[4]) @ a.T * .5
            work = cp.full(ao.size + 6, -17., dtype=np.float64)
            buf = cp.full(n*n + 6, -31., dtype=np.float64)
            y = numint._symmetric_mgga(cp.asarray(ao), cp.asarray(w)[:, 5:5+g],
                                       work[3:-3], buf[3:-3].reshape(n, n))
            np.testing.assert_allclose(y.get(), .5 * (v + v.T), atol=1.e-11, rtol=1.e-11)
            for x, sentinel in ((buf, -31.), (work, -17.)):
                np.testing.assert_array_equal(x[:3].get(), sentinel)
                np.testing.assert_array_equal(x[-3:].get(), sentinel)

    def test_prepared_coulomb_centers(self):
        from unittest.mock import patch
        from pyscf import df as cpu_df, gto
        from gpu4pyscf.df import j_engine_3c2e as md

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        aux = cpu_df.addons.make_auxmol(mol, 'def2-universal-jkfit')
        opt = md.Int3c2eOpt(mol, aux).build(cutoff=1e-14)
        ints = cpu_df.incore.aux_e2(mol, aux)
        raw = np.random.default_rng(251).standard_normal((mol.nao, mol.nao))
        with patch.object(md.libvhf_md, 'sycl_contract_dm_centers',
                          wraps=md.libvhf_md.sycl_contract_dm_centers) as kernel:
            for hermi, dm in ((0, raw), (1, raw + raw.T)):
                ref = np.einsum('ijP,ji->P', ints, dm)
                value = md.contract_int3c2e_dm(mol, aux, cp.asarray(dm), hermi, opt)
                np.testing.assert_allclose(value.get(), ref, rtol=1e-10, atol=1e-10)
            self.assertEqual(kernel.call_count, 2)

    def test_radial_aux_blocks(self):
        """Preserve angular boundaries, irregular pair tails and the fallback."""
        from unittest.mock import patch
        from gpu4pyscf.df import j_engine_3c2e as md

        l = np.repeat([0, 1, 2, 3, 4], [13, 1, 6, 5, 2])
        k = np.r_[7, 7 + np.cumsum(np.arange(len(l)) % 9 + 1)].astype(np.int32)
        bas = np.zeros((k[-1] - k[0], 8), dtype=np.int32)
        bas[:, md.ANG_OF] = np.repeat(l, np.diff(k))
        mol = SimpleNamespace(nbas=7, mol=SimpleNamespace(nao=3384),
                              _bas=np.zeros((7, 8), dtype=np.int32))
        opt = SimpleNamespace(mol=mol, auxmol=SimpleNamespace(_bas=bas),
                              ksh_offsets=k)
        offsets = np.array([0, 1, 128, 256, 385, 1409], dtype=np.int32)
        p, s = md._radial_aux_blocks(opt, offsets)
        self.assertEqual(p.dtype, np.int32)
        self.assertEqual(s.dtype, np.int32)
        expect = [i for a, b in zip(offsets, offsets[1:]) for i in range(a, b, 128)]
        np.testing.assert_array_equal(p.get(), expect + [1409])
        np.testing.assert_array_equal(s.get(), k[[0, 6, 12, 13, 14, *range(20, 28)]])
        for bad in ([0], [0, 4, 4], [0, 2**22 + 1]):
            self.assertIsNone(md._radial_aux_blocks(opt, np.array(bad, dtype=np.int32)))
        with patch.object(md.cp, 'asarray', side_effect=[p, MemoryError()]):
            self.assertIsNone(md._radial_aux_blocks(opt, offsets))
        with patch.object(md.cp, 'asarray', side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                md._radial_aux_blocks(opt, offsets)

    def test_radial_coulomb(self):
        """Check both Hermite contractions on nearby and distant centers."""
        from unittest.mock import patch
        from pyscf import df as cpu_df, gto
        from gpu4pyscf.df import j_engine_3c2e as md

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0; He 0 0 10.4',
                    basis='def2-tzvpd', verbose=0)
        aux = cpu_df.addons.make_auxmol(mol, 'def2-universal-jkfit')
        ints = cpu_df.incore.aux_e2(mol, aux)
        rng = np.random.default_rng(3571)
        dm = rng.normal(size=(mol.nao, mol.nao))
        coeff = rng.normal(size=aux.nao)
        with patch.object(md, '_radial_plan', return_value=True):
            opt = md.Int3c2eOpt(mol, aux).build(cutoff=1.e-14)
        with patch.object(md.libvhf_md, 'sycl_contract_dm_ordered', None), \
                patch.object(md.libvhf_md, 'sycl_contract_dm_radial',
                          wraps=md.libvhf_md.sycl_contract_dm_radial) as kernel:
            for hermi, d in ((0, dm), (1, dm + dm.T)):
                actual = md.contract_int3c2e_dm(mol, aux, cp.asarray(d), hermi, opt)
                ref = np.einsum('ijp,ji->p', ints, d)
                np.testing.assert_allclose(actual.get(), ref, atol=1.e-10, rtol=1.e-10)
            self.assertEqual(kernel.call_count, 2)
        with patch.object(md, '_radial_aux_blocks', wraps=md._radial_aux_blocks) as blocks:
            actual = md.contract_int3c2e_auxvec(mol, aux, cp.asarray(coeff), opt)
        self.assertEqual(blocks.call_count, 1)
        ref = np.einsum('ijp,p->ij', ints, coeff)
        np.testing.assert_allclose(actual.get(), ref, atol=1.e-10, rtol=1.e-10)

    def test_ordered_coulomb(self):
        """Check radial runs, irregular tails and the cooperative high orders."""
        from unittest.mock import patch
        from pyscf import df as cpu_df, gto
        from gpu4pyscf.df import j_engine_3c2e as md

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0; He 0 0 15.4', basis='def2-tzvpd', verbose=0)
        basis = [[l, [a, 1.]] for l in range(5)
                 for a in (36., 17., 8., 2., .27, .16, .063)[:7-l]]
        aux = cpu_df.addons.make_auxmol(mol, {'O': basis, 'H': basis[:3],
                                                  'He': basis[:1] + basis[7:9]})
        ints = cpu_df.incore.aux_e2(mol, aux)
        rng = np.random.default_rng(73105)
        dm = rng.normal(size=(mol.nao, mol.nao))
        with patch.object(md, '_radial_plan', return_value=True):
            opt = md.Int3c2eOpt(mol, aux).build(cutoff=1.e-14)
        with patch.object(md.libvhf_md, 'sycl_contract_dm_ordered',
                          wraps=md.libvhf_md.sycl_contract_dm_ordered) as kernel:
            for hermi, d in ((0, dm), (1, dm + dm.T)):
                got = md.contract_int3c2e_dm(mol, aux, cp.asarray(d), hermi, opt)
                ref = np.einsum('ijp,ji->p', ints, d)
                np.testing.assert_allclose(got.get(), ref, atol=1.e-10, rtol=1.e-10)
            self.assertEqual(kernel.call_count, 2)
        loc = np.array([0, 1, 5, 9, 44, 128], dtype=np.int32)
        offsets = np.array([0, 1, 3, 4, 5], dtype=np.int32)
        orders = md._coulomb_orders(offsets, loc, aux)
        np.testing.assert_array_equal(orders[:4], [0, 1, 4, 6])
        np.testing.assert_array_equal(orders[4:], aux._bas[:, gto.ANG_OF])
        loc[-1] += 1
        self.assertIsNone(md._coulomb_orders(offsets, loc, aux))


    def test_spatial_coulomb_pairs(self):
        """Ordering must preserve angular classes and exact pair-to-bound mapping."""
        from pyscf import gto
        from gpu4pyscf.df import j_engine_3c2e as md

        mol = gto.M(atom='N 0 0 0; H 1 0 0; H 0 1 0; H 0 0 1', basis='def2-tzvpd', verbose=0)
        rng = np.random.default_rng(540)
        ids = rng.choice(mol.nbas**2, 733, replace=False).astype(np.uint32)
        q = rng.standard_normal(len(ids)).astype(np.float32)
        spans = [(0, 7), (7, 457), (457, len(ids))]
        pairs, bounds = md._spatial_pairs(mol, ids, q, spans)
        self.assertFalse(np.array_equal(pairs, ids))
        for start, stop in spans:
            old, new = ids[start:stop], pairs[start:stop]
            a, b = np.argsort(old), np.argsort(new)
            np.testing.assert_array_equal(old[a], new[b])
            np.testing.assert_array_equal(q[start:stop][a], bounds[start:stop][b])

    def test_coulomb_pair_sort(self):
        """Compare exact single-pair Schwarz bounds against the device sort."""
        from pyscf import df as cpu_df, gto
        from gpu4pyscf.df import j_engine_3c2e as md
        from gpu4pyscf.gto.mole import RysIntEnvVars
        from gpu4pyscf.scf import jk

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        aux = cpu_df.addons.make_auxmol(mol, 'def2-universal-jkfit')
        m = md.Int3c2eOpt(mol, aux).build(cutoff=1e-8).mol
        envs = RysIntEnvVars.new(
            m.natm, m.nbas, cp.asarray(m._atm), cp.asarray(m._bas),
            cp.asarray(jk._scale_sp_ctr_coeff(m)), cp.asarray(m.ao_loc))
        ls = m.uniq_l_ctr[:, 0]
        for cutoff in (1.e-8, 1.e-12):
            reference = jk._cache_q_cond_and_non0pairs(m, envs, cutoff, tile=1)
            actual = md._cache_q_cond_and_non0pairs(m, envs, cutoff)
            for (i, j), (ids, q, _) in reference.items():
                order = cp.argsort(q)[::-1]
                pairs, bounds = actual[ls[i], ls[j]]
                np.testing.assert_array_equal(bounds.get(), q[order].get())
                np.testing.assert_array_equal(pairs.get(), ids[order].get())

    def test_becke_motion(self):
        """Differentiate a fixed atomic quadrature with moving grid centers."""
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid, radi
        from gpu4pyscf.grad._grid_response import GridResponse, supported

        rng = np.random.default_rng(207)
        for n in (1, 3, 17, 33):
            atom = rng.uniform(-4., 4., (n, 3))
            symbols = (['H', 'Li', 'O'] * n)[:n]
            mol = gto.M(atom=list(zip(symbols, atom)), unit='Bohr', basis='sto-3g',
                        spin=int(symbols.count('H') + symbols.count('Li')) % 2, verbose=0)
            idx = np.arange(157, dtype=np.int32) % n
            dr = rng.normal(size=(len(idx), 3))
            w0, rhs = rng.normal(size=(2, len(idx)))
            rad = np.sqrt(radi.BRAGG_RADII[mol.atom_charges()])
            fac = rad[None, :] / rad[:, None]
            fac = np.clip(.25 * (fac - fac.T), -.5, .5)

            def weights(x):
                dev = np.linalg.norm(x[:, None] - x, axis=2)
                np.fill_diagonal(dev, np.inf)
                r = np.linalg.norm(x[idx, None] + dr[:, None] - x, axis=2)
                mu = (r[:, :, None] - r[:, None, :]) / dev
                u = mu + fac * (1. - mu**2)
                for _ in range(3):
                    u = .5 * (3. - u**2) * u
                w = np.prod(.5 * (1. - u), axis=2)
                return w0 * w[np.arange(len(idx)), idx] / w.sum(axis=1)

            grid = SimpleNamespace(atm_idx=cp.asarray(idx), weights=cp.asarray(weights(atom)),
                                   coords=cp.asarray(atom[idx] + dr),
                                   radii_adjust=radi.treutler_atomic_radii_adjust,
                                   atomic_radii=radi.BRAGG_RADII,
                                   becke_scheme=gen_grid.original_becke)
            self.assertTrue(supported(mol, grid))
            motion = GridResponse(mol, grid)
            motion.weight[:] = cp.asarray(rhs)
            g = motion.gradient()
            np.testing.assert_allclose(g.sum(axis=0), 0., atol=1.e-11)
            for _ in range(3):
                u = rng.normal(size=atom.shape)
                u /= np.linalg.norm(u)
                h = 2.e-5
                diff = (weights(atom + h*u) - weights(atom - h*u)) @ rhs / (2*h)
                self.assertAlmostEqual(np.sum(g * u), diff, delta=1.e-7)
            grid.becke_scheme = gen_grid.stratmann
            self.assertFalse(supported(mol, grid))

    def test_grid_reduction(self):
        """Integrate AO gradients and shift the grid, including ragged tiles."""
        import ctypes
        from gpu4pyscf.grad._grid_response import GridResponse
        rng = np.random.default_rng(951)
        for n, ng, nw in ((31, 125, 2), (128, 64, 4), (67, 197, 4), (9, 513, 2)):
            response = GridResponse(None, SimpleNamespace(weights=cp.empty(ng + 7)))
            ao = rng.normal(size=(10, n, ng))
            w = rng.normal(size=(nw, n, ng))
            wv = rng.normal(size=(4, ng))
            extra, raw = None, cp.asarray(wv)
            if nw == 4:
                b, x, y, z = w
            else:
                extra = ctypes.c_void_p(raw.data.ptr)
                b, x, y, z = w[0] + w[1]*wv[0], w[1]*wv[1], w[1]*wv[2], w[1]*wv[3]
            table = ((1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
            ref = np.array([ao[i]*b + ao[j]*x + ao[k]*y + ao[l]*z for i, j, k, l in table])
            out = cp.empty((n, 3))
            da, dw = cp.asarray(ao), cp.asarray(w)
            self.assertEqual(response.reduce(da, dw, extra, out, 4), 0)
            np.testing.assert_allclose(out.get(), ref.sum(axis=2).T, atol=2.e-11)
            shift = np.zeros((ng + 7, 3))
            shift[4:4+ng] = 2. * ref.sum(axis=1).T
            np.testing.assert_allclose(response.shift.get(), shift, atol=2.e-11)

    def test_vv10_grid_motion(self):
        """Check VV10 point and weight derivatives on an irregular last stripe."""
        from gpu4pyscf.grad._grid_response import GridResponse
        rng = np.random.default_rng(673)
        n = 1163
        xyz = rng.normal(size=(n, 3))
        kappa, omega = rng.uniform(.1, 4., size=(2, n))
        rho, weight = rng.uniform(.01, .4, size=(2, n))
        rw = rho * weight
        beta = .5
        points = np.arange(n)[::37]
        dx = xyz[points, None] - xyz
        rr = (dx * dx).sum(axis=2)
        g = kappa[points, None] + omega[points, None] * rr
        h = kappa + omega * rr
        f = -1.5 * rw / (g * h * (g + h))
        v = -f * (omega[points, None] / g + omega / h +
                  (omega[points, None] + omega) / (g + h))
        grad = 2. * rw[points, None] * np.sum(v[:, :, None] * dx, axis=1)
        mask = cp.arange(n * 2) % 2 == 0
        response = GridResponse(None, SimpleNamespace(weights=cp.empty(n * 2)))
        u, w, e = [cp.empty(n) for _ in range(3)]
        args = [cp.asarray(a) for a in (xyz, rw, omega, kappa, rho)]
        response.vv10(u, w, e, *args, mask, beta)
        shift = response.shift.get()
        np.testing.assert_allclose(shift[2*points], grad, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(shift[1::2], 0., atol=0.)
        np.testing.assert_allclose(shift.sum(axis=0), 0., atol=1.e-10)
        np.testing.assert_allclose(response.weight.get()[2*points],
                                   rho[points] * (beta + f.sum(axis=1)), atol=1.e-11, rtol=1.e-11)

    def test_vv10_denominator_bounds(self):
        """A quartet can overflow or underflow while every pair is finite."""
        n = 8201
        xyz = cp.zeros((n, 3), dtype=np.float64)
        rw = cp.ones(n, dtype=np.float64)
        omega = cp.ones_like(rw)
        out = [cp.empty_like(rw) for _ in range(3)]
        row = numint.libgdft.VXC_vv10_pair_workspace(n)
        for k in (2.**90, 1., 2.**-92):
            # The integrals at coincident points simplify to powers of k.
            kappa = cp.asarray(np.full(n, k))
            with self.subTest(kappa=k):
                self.assertTrue(numint._vv10_pairs(*out, xyz, rw, omega, kappa, row * 17))
                np.testing.assert_allclose(out[0].get(), 1.125*n/k**4, rtol=1e-12, atol=0.)
                np.testing.assert_array_equal(out[1].get(), 0.)
                np.testing.assert_allclose(out[2].get(), -.75*n/k**3, rtol=1e-12, atol=0.)

    def test_vv10_stripe_extent(self):
        """Check both end guards and all three outputs on a ragged suffix."""
        import ctypes
        n = 8259
        rng = np.random.default_rng(84297)
        xyz = rng.normal(size=(n, 3))
        xyz[-1] = xyz[1024]
        rw = rng.uniform(-.02, .02, n)
        omega = rng.uniform(.2, 6., n)
        kappa = rng.uniform(.7, 4., n)
        inputs = list(map(cp.asarray, (xyz, rw, omega, kappa)))
        outputs = [cp.empty(n, dtype=np.float64) for _ in range(3)]
        ptr = ctypes.c_void_p
        stream = ptr(cp.cuda.get_current_stream().ptr)
        row = numint.libgdft.VXC_vv10_pair_workspace(n)
        self.assertEqual(row, 24 * (n + 64 * ((n + 1023) // 1024)))
        reference = None
        # The first suffix rounds up to eight doubles and the final stripe
        # crosses a partial 64-point row. Reuse the exact advertised space.
        for cap in (16, 31):
            size = cap * row
            space = cp.empty(size + 256, dtype=np.uint8)
            space.fill(165)
            for a in outputs:
                a.fill(float('nan'))
            status = numint.libgdft.VXC_vv10_pairs(
                *(ptr(x.data.ptr) for x in (*outputs, *inputs)), ctypes.c_int(n),
                ptr(int(space.data.ptr) + 128), ctypes.c_int(cap), stream)
            self.assertEqual(status, 0)
            result = np.asarray([a.get() for a in outputs])
            self.assertTrue(np.isfinite(result).all())
            self.assertTrue(np.all(space[:128].get() == 165))
            self.assertTrue(np.all(space[-128:].get() == 165))
            if reference is None:
                reference = result
            else:
                np.testing.assert_allclose(result, reference, rtol=1.e-11, atol=1.e-14)
            for i in (0, 63, 64, 959, 960, 1023, 1024, 8191, 8192, n-1):
                r2 = np.sum((xyz - xyz[i])**2, axis=1)
                g = omega[i] * r2 + kappa[i]
                h = omega * r2 + kappa
                e = rw / (g * h * (g + h))
                u = e * (1./g + 1./(g + h))
                direct = 1.5 * np.array([u.sum(), (u * r2).sum(), -e.sum()])
                np.testing.assert_allclose(result[:, i], direct, rtol=1.e-11, atol=1.e-14)

    def test_vv10_weight_guards(self):
        """Recover both directions for signed, zero and extreme target weights."""
        n = 8201
        rng = np.random.default_rng(916)
        xyz = rng.standard_normal((n, 3))
        xyz[1024] = xyz[0]
        rw = rng.uniform(-.01, .01, n)
        omega = 2. ** rng.uniform(-5., 6., n)
        kappa = rng.uniform(.35, 6., n)
        coords, om, kp = map(cp.asarray, (xyz, omega, kappa))
        out = [cp.empty(n, dtype=np.float64) for _ in range(3)]
        row = numint.libgdft.VXC_vv10_pair_workspace(n)
        # Include column and stripe boundaries, and an incomplete last row.
        sample = [0, 1, 63, 64, 1023, 1024, 1087, 1088, 8192, n-1]
        for weight in (-2.**-100, 2.**40, 0., 2.**-101, -2.**41):
            with self.subTest(weight=weight):
                rw[[0, 1088, n-1]] = weight
                args = (coords, cp.asarray(rw), om, kp)
                self.assertTrue(numint._vv10_pairs(*out, *args, row * 17))
                result = np.asarray([a.get() for a in out])
                self.assertTrue(np.isfinite(result).all())
                for i in sample:
                    r2 = np.sum((xyz - xyz[i])**2, axis=1)
                    g = omega[i] * r2 + kappa[i]
                    h = omega * r2 + kappa
                    e = rw / (g * h * (g + h))
                    u = e * (1./g + 1./(g + h))
                    ref = 1.5 * np.array([u.sum(), (u * r2).sum(), -e.sum()])
                    np.testing.assert_allclose(result[:, i], ref, rtol=1e-11, atol=1e-14)

    def test_symmetric_vv10(self):
        """Check both sides of diagonal, stripe and ragged column boundaries."""
        import ctypes
        rng = np.random.default_rng(724)
        for n in (1, 63, 65, 1024, 1163, 8193):
            xyz = cp.asarray(rng.standard_normal((n, 3)))
            rw = cp.asarray(rng.uniform(.01, .15, n))
            omega = cp.asarray(10. ** rng.uniform(-5., 3., n))
            kappa = cp.asarray(rng.uniform(.1, 6., n))
            ref = [cp.empty(n) for _ in range(3)]
            out = [cp.empty(n) for _ in range(3)]
            args = (xyz, rw, omega, kappa)
            err = numint.libgdft.VXC_vv10nlc_fock_eval_UWE(
                *(ctypes.c_void_p(x.data.ptr) for x in (*ref, *args)),
                ctypes.c_int(n), ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            self.assertEqual(err, 0)
            self.assertFalse(numint._vv10_pairs(*out, *args, 0))
            row = numint.libgdft.VXC_vv10_pair_workspace(n)
            self.assertTrue(numint._vv10_pairs(*out, *args, row * 17))
            for a, b in zip(out, ref):
                np.testing.assert_allclose(a.get(), b.get(), rtol=1e-11, atol=1e-14)

    def test_mixed_rys_panels(self):
        """Compare the direct and general paths at nonzero pair offsets."""
        from pyscf import gto
        from gpu4pyscf.df import df

        basis = [[l, [1.23, .71], [.27, .43]] for l in range(4)]
        mol = gto.M(atom='H 0 0 0; H .6 .9 .2', basis={'H': basis}, verbose=0)
        aux = [[l, [.1 * 1.42**n, 1.]] for l in range(6) for n in range(16)]
        obj = df.DF(mol, auxbasis={'H': aux})
        obj.build(build_cderi=False)
        opt = obj.intopt
        # Exercise both ends of the mixed quadrature range as well as a
        # common negative sign. The small auxiliary batches use the general
        # two-dimensional table, independently of the direct recurrence.
        for omega, lr, sr in ((.3, 1., .15), (.01, .2, 1.), (3., -7., -1.)):
            with self.subTest(omega=omega, lr=lr, sr=sr):
                options = dict(ao_pair_batch_size=128, reorder_aux=False,
                               omega=-omega, lr_factor=lr, sr_factor=sr)
                full, _, pairs, offsets = opt.int3c2e_evaluator(**options)
                pieces, _, pairs2, bounds = opt.int3c2e_evaluator(aux_batch_size=512, **options)
                np.testing.assert_array_equal(pairs, pairs2)
                self.assertGreater(len(pairs), 2)
                self.assertGreaterEqual(offsets[-1], 1536)
                self.assertLess(max(np.diff(bounds)), 1536)
                for i in range(len(pairs) - 1):
                    ref = np.hstack([pieces(i, j).get() for j in range(len(bounds) - 1)])
                    np.testing.assert_allclose(full(i).get(), ref, rtol=2e-11, atol=1e-12)

    def test_mixed_rys_overwrites(self):
        """Poison raw buffers, including nonzero offsets and fallback tasks."""
        import ctypes
        from pyscf import gto
        from gpu4pyscf.df import df, int3c2e_bdiv as bd

        overwrites = bd.libvhf_rys.fill_int3c2e_overwrites
        rys = bd._get_rys_table(6, -.3, 1., .15)
        ordinary = bd._get_rys_table(6, 0., 1., 1.)
        for descriptor, n, reorder, sph, expected in (
                (rys, 1535, 0, 1, 0), (rys, 1536, 0, 1, 1),
                (rys, 2048, 1, 1, 0), (rys, 2048, 0, 0, 0),
                (ordinary, 2048, 0, 1, 0)):
            self.assertEqual(overwrites(ctypes.byref(descriptor), n, reorder, sph), expected)

        basis = [[l, [1.1, .8], [.31, .3]] for l in (0, 2, 3)]
        mol = gto.M(atom='H 0 0 0; H .4 .6 -.1', basis={'H': basis}, verbose=0)
        aux = [[l, [.15 * 1.35**n, 1.]] for l in range(6) for n in range(15)]
        obj = df.DF(mol, auxbasis={'H': aux})
        obj.build(build_cderi=False)
        opts = dict(ao_pair_batch_size=64, reorder_aux=False, omega=-.3,
                    lr_factor=1., sr_factor=.15)
        full, _, pairs, offsets = obj.intopt.int3c2e_evaluator(**opts)
        parts, _, split, bounds = obj.intopt.int3c2e_evaluator(aux_batch_size=512, **opts)
        np.testing.assert_array_equal(pairs, split)
        self.assertGreater(len(pairs), 2)
        self.assertGreaterEqual(offsets[-1], 1536)
        self.assertLess(max(np.diff(bounds)), 1536)
        for i, rows in enumerate(np.diff(pairs)):
            n = int(rows) * int(offsets[-1])
            buf = cp.empty(n+16, dtype=np.float64)
            buf[:] = np.nan
            got = full(i, out=buf[8:-8]).get()
            self.assertTrue(np.isfinite(got).all())
            self.assertTrue(np.isnan(buf[:8].get()).all())
            self.assertTrue(np.isnan(buf[-8:].get()).all())
            ref = np.hstack([parts(i, j).get() for j in range(len(bounds)-1)])
            np.testing.assert_allclose(got, ref, rtol=2e-11, atol=1e-12)

    def test_exchange_gradient_plan(self):
        """Each admissible shell triple occurs once, including ragged tails."""
        from gpu4pyscf.df._sparse_exchange import _supported
        from gpu4pyscf.df.grad.rhf import _exchange_gradient_plan

        if not _supported():
            self.skipTest('PVC only')
        groups = np.array([(i, j, 19 + i + j) for i in range(4) for j in range(i+1)]
                          + [(2, 0, 0), (0, 0, 5)], dtype=np.int32)
        widths = np.array([33, 65, 131, 17, 257, 1])
        angular = np.array([0, 1, 2, 3, 4, 0])
        offsets = np.r_[0, widths.cumsum()] + 27
        keys = np.repeat(groups[:, 0] * 100 + groups[:, 1] * 10, groups[:, 2])
        for nao in (600, 3600):
            plan, device = _exchange_gradient_plan(nao, groups, angular, offsets)
            jobs = device.get()
            cover = np.zeros((len(keys), widths.sum()), dtype=np.int32)
            cursor = 0
            for g, (start, count, threads, segment) in enumerate(plan):
                self.assertEqual(start, cursor)
                self.assertGreater(count, 0)
                cursor += count
                for lo, hi, code, shift in jobs[start:cursor]:
                    j = code & 65535
                    self.assertTrue(0 <= lo < hi <= len(keys))
                    self.assertTrue(0 <= shift < widths[j])
                    self.assertTrue(np.all(keys[lo:hi] + angular[j] == code >> 16))
                    if g == len(plan)-1:
                        self.assertEqual(shift, 0)
                    else:
                        self.assertEqual(threads % 16, 0)
                    end = min(shift + segment, widths[j]) if segment else widths[j]
                    base = offsets[j] - offsets[0]
                    cover[lo:hi, base+shift:base+end] += 1
            self.assertEqual(cursor, len(jobs))
            np.testing.assert_array_equal(cover, 1)
        for bad in ((4, 0, 1), (0, 0, 2**28)):
            self.assertIsNone(_exchange_gradient_plan(
                600, np.array([bad], dtype=np.int32), angular, offsets))

    def test_mixed_rys_forces(self):
        """Compare striped direct derivatives to the general FP64 quadrature."""
        from pyscf import gto
        from gpu4pyscf.df import df
        from gpu4pyscf.df.grad import rhf
        from gpu4pyscf.scf.hf import make_rdm1

        coords = [('H', (1.2 * (i % 3), 1.3 * (i // 3 % 3), 1.4 * (i // 9)))
                  for i in range(26)]
        basis = [[l, [1.1 + l * .1, 1.]] for l in range(4)]
        mol = gto.M(atom=coords, basis={'H': basis}, verbose=0)
        obj = df.DF(mol, auxbasis={'H': [[0, [.8, 1.]], [1, [.6, 1.]]]})
        obj.build(build_cderi=False)
        rng = np.random.default_rng(512)
        coeff = cp.asarray(rng.normal(scale=.03, size=(mol.nao, 8)))
        dm = make_rdm1(coeff, cp.full(8, 2.))
        opts = dict(j_factor=0, k_factor=1, hermi=1, omega=-.3, lr_factor=1., sr_factor=.15)
        # Only the dispatch changes at this boundary. The two adjacent
        # screening thresholds admit the same matrix elements.
        tol = np.nextafter(1e-12, np.inf)
        nao = obj.intopt.mol.nao
        rys = rhf._get_rys_table(5, -.3, 1., .15)
        self.assertEqual(rhf._exchange_gradient_stripes(255, rys, tol), 1)
        self.assertGreater(rhf._exchange_gradient_stripes(256, rys, tol), 1)
        self.assertGreater(rhf._exchange_gradient_stripes(nao, rys, tol), 1)
        self.assertEqual(rhf._exchange_gradient_stripes(nao, rys, 1e-12), 1)
        ref = rhf._jk_energy_per_atom(obj.intopt, dm, dm_tol=1e-12, **opts)
        out = rhf._jk_energy_per_atom(obj.intopt, dm, dm_tol=tol, **opts)
        np.testing.assert_allclose(out, ref, rtol=2e-10, atol=1e-11)

    def test_coulomb_table(self):
        from pyscf import df as cpu_df, gto
        from gpu4pyscf.df import df, df_jk

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        obj = df.DF(mol, auxbasis='def2-universal-jkfit')
        obj._fixed_geometry = obj._tabulate_j = obj._fp64_exchange_fit = True
        obj.build(build_cderi=False)
        self.assertIsNone(df_jk._coulomb_table(obj.intopt, mol.nao, max_bytes=0))
        a = cpu_df.incore.aux_e2(mol, obj.auxmol, aosym='s1').reshape(mol.nao**2, -1)
        m = obj.auxmol.intor_symmetric('int2c2e')
        rng = np.random.default_rng(12)
        table = None
        for _ in range(2):
            x = rng.normal(size=(mol.nao, 5)) * .1
            dm = x @ x.T
            vj = df_jk.get_j(obj, cp.asarray(dm))
            self.assertIsNotNone(obj._j_table)
            if table is not None:
                self.assertIs(obj._j_table, table)
            table = obj._j_table
            self.assertIsNotNone(table[3])
            lower = obj._cd_j2c[0]
            aux = obj.intopt.auxmol
            fast, fit = df_jk._table_j(table, cp.asarray(dm), aux, lower)
            direct, plain_fit = df_jk._table_j(table[:3] + (None,), cp.asarray(dm), aux, lower)
            np.testing.assert_allclose(fast.get(), direct.get(), rtol=1.e-9, atol=2.e-9)
            np.testing.assert_allclose(fit.get(), plain_fit.get(), rtol=2.e-7, atol=2.e-7)
            ref = a @ np.linalg.solve(m, a.T @ dm.ravel())
            np.testing.assert_allclose(vj.get().ravel(), ref, rtol=1e-9, atol=2e-9)
        obj.reset()
        self.assertIsNone(obj._j_table)

    def test_spherical_coulomb_table(self):
        from unittest.mock import patch
        from pyscf import df as cpu_df, gto
        from gpu4pyscf.df import df, df_jk, _contracted_fill

        # One water fits in a single mixed-angular-momentum batch. The
        # cluster produces both contracted and conventional shell batches.
        water = [('O', 0., 0.), ('H', 1., 0.), ('H', 0., 1.)]
        atoms = [(element, (x + 3*(i % 3), y + 3*(i // 3), 0.))
                 for i in range(5) for element, x, y in water]
        mol = gto.M(atom=atoms, basis='def2-tzvpd', verbose=0)
        obj = df.DF(mol, auxbasis='def2-universal-jkfit')
        obj._fixed_geometry = obj._tabulate_j = obj._spherical_j = True
        obj.build(build_cderi=False)
        metric = obj.auxmol.intor_symmetric('int2c2e')
        eri = cpu_df.incore.aux_e2(mol, obj.auxmol, aosym='s1').reshape(mol.nao**2, -1)
        rng = np.random.default_rng(41)
        table = None
        for _ in range(2):
            x = rng.normal(size=(mol.nao, 7)) * .1
            dm = x @ x.T
            got = df_jk.get_j(obj, cp.asarray(dm))
            if table is not None:
                self.assertIs(table, obj._j_table)
            table = obj._j_table
            self.assertIsNotNone(table)
            self.assertEqual(table[0].shape, (len(table[1]), len(metric)))
            self.assertIs(table[3][1], table[3][2])
            fit = np.linalg.solve(metric, eri.T @ dm.ravel())
            np.testing.assert_allclose(got.get().ravel(), eri @ fit, rtol=1e-9, atol=2e-9)
            np.testing.assert_allclose(obj._inc_j_cache[-1].get(), fit, rtol=2e-7, atol=2e-7)

        lower = obj._cd_j2c[0]
        self.assertIsNone(df_jk._coulomb_table(obj.intopt, mol.nao, 0, lower, spherical=True))
        with patch.object(_contracted_fill, 'build_coulomb', return_value=None):
            self.assertIsNone(df_jk._coulomb_table(
                obj.intopt, mol.nao, 1 << 30, lower, spherical=True))

        # A refused table must leave the ordinary direct fit operational.
        for error in cp.cuda.memory.OutOfMemoryError:
            obj._j_table = obj._inc_j_cache = None
            obj._tabulate_j = True
            with patch.object(df_jk, '_spherical_coulomb', side_effect=error):
                fallback = df_jk.get_j(obj, cp.asarray(dm))
            self.assertIsNone(obj._j_table)
            self.assertFalse(obj._tabulate_j)
            np.testing.assert_allclose(fallback.get(), got.get(), rtol=1e-9, atol=2e-9)
        obj.reset()
        self.assertIsNone(obj._j_table)

    def test_spherical_coulomb_refinement(self):
        from pyscf import gto
        from gpu4pyscf.df import df, df_jk

        # A unit density excites the ill-conditioned fit. Checking J alone
        # misses an error in the coefficients needed for derivatives.
        water = [('O', 0., 0.), ('H', 1., 0.), ('H', 0., 1.)]
        atoms = [(element, (x + 3*(i % 3), y + 3*(i // 3), 0.))
                 for i in range(6) for element, x, y in water]
        mol = gto.M(atom=atoms, basis='def2-tzvpd', verbose=0)
        obj = df.DF(mol, auxbasis='def2-universal-jkfit')
        obj._fixed_geometry = obj._response_j = True
        obj._spherical_j = obj._tabulate_j = True
        dm = cp.eye(mol.nao)
        matrix = df_jk.get_j(obj, dm).get()
        self.assertIsNotNone(obj._j_table)
        fit = obj._inc_j_cache[-1].get()
        obj._spherical_j = obj._tabulate_j = False
        obj._inc_j_cache = obj._j_table = None
        direct = df_jk.get_j(obj, dm).get()
        np.testing.assert_allclose(matrix, direct, rtol=1.e-9, atol=2.e-9)
        np.testing.assert_allclose(fit, obj._inc_j_cache[-1].get(), rtol=2.e-7, atol=2.e-7)

    def test_occupied_rows(self):
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper

        kernel = libdpnp_helper.sycl_occupied_rows
        rng = np.random.default_rng(47)
        for nocc in (1, 3, 57, 288):
            data = rng.standard_normal((127, nocc))
            order = rng.permutation(len(data))[:51].astype(np.int32)
            idx = cp.asarray(order)
            full = cp.asarray(data)
            part = cp.empty((len(order), nocc))
            numint._occupied_rows(kernel, part, full, idx)
            np.testing.assert_array_equal(part.get(), data[order])
            if nocc == 3:
                # NLC passes the full reusable reduction buffer to the scatter.
                larger = cp.empty((len(order) + 17, nocc))
                larger.fill(np.nan)
                larger[:len(order)] = part
                part = larger
            for _ in range(2):
                numint._occupied_rows(kernel, full, part, idx, scatter=True)
            expected = data.copy()
            expected[order] += data[order]
            expected[order] += data[order]
            np.testing.assert_array_equal(full.get(), expected)

    def test_retained_exchange_storage(self):
        from types import SimpleNamespace
        from gpu4pyscf.df import _exchange_metric as em
        from gpu4pyscf.df.grad.rhf import _retained_exchange_room
        from gpu4pyscf.df._sparse_exchange import _supported
        if not _supported():
            self.skipTest('PVC only')
        # Test disjoint views and both sides of the admission threshold
        # without allocating the corresponding multi-gigabyte arrays.
        n, m, o = 6883, 8135, 288
        model = em.ExchangeGradientMap(None, SimpleNamespace(shape=(m, n)))
        k = o*(o+1)//2
        offset, need = model._triangle_storage(o)
        self.assertEqual(offset % 64, 0)
        self.assertGreaterEqual(offset, n*k)
        self.assertLessEqual(offset+n*k, m*o*o)
        self.assertEqual(need, 8*m*(o*o+k+m)+(64 << 20)+(8 << 30))
        df = SimpleNamespace(_retain_cderi=True, _aux_coef_device=model)
        fit = SimpleNamespace(shape=(n, o, o), flags=SimpleNamespace(c_contiguous=True))
        check = lambda: _retained_exchange_room(df, fit, m, o, need+1)
        self.assertTrue(check())
        self.assertFalse(_retained_exchange_room(df, fit, m, o, need))
        self.assertIsNone(model._triangle_storage(199))
        self.assertIsNone(model._triangle_storage(362))
        df._retain_cderi = False
        self.assertFalse(check())
        df._retain_cderi = True
        fit.flags.c_contiguous = False
        self.assertFalse(check())
        fit.flags.c_contiguous = True
        model.shape = (n, n)
        self.assertIsNone(model._triangle_storage(o))
        self.assertFalse(check())

    def test_exchange_gradient_map(self):
        """Check full pairs, weighted Gram, row ordering and the general fallback."""
        from types import SimpleNamespace
        from scipy import sparse
        from gpu4pyscf.df import _exchange_metric as em
        from gpu4pyscf.df._sparse_exchange import _supported
        from gpu4pyscf.df.grad.rhf import _dm_oo_from_b_mo

        if not _supported() or not hasattr(em._library(), 'exchange_derivative_map_pairs'):
            self.skipTest('PVC only')
        lib = em._library()
        rng = np.random.default_rng(6731)
        for n, occ in ((17, 1), (33, 16), (49, 19), (521, 17), (19, 224)):
            m = n + n//2 + 7
            rows = np.arange(m)
            cart = sparse.csr_matrix((rng.normal(size=m), (rows, rows % n)), shape=(m, n))
            rotation = sparse.diags((np.ones(n), np.full(n-1, -.5)), (0, 1))
            u = np.triu(rng.normal(size=(n, n))) / np.sqrt(n)
            np.fill_diagonal(u, 1.)
            factor = cp.asarray(u)
            model = em.ExchangeGradientMap.plan(lib, factor, cart, rotation)
            self.assertIsNotNone(model)
            self.assertEqual(model.shape, (m, n))
            transform = cart @ (rotation @ u)
            np.testing.assert_allclose(model.dense().get(), transform, atol=2.e-14)
            with self.assertRaises(ValueError):
                model.dense(np.zeros(m, dtype=np.int32))
            order = rng.permutation(m).astype(np.int32)
            fit = rng.normal(size=(n, occ, occ)) / np.sqrt(occ)
            sym = .5 * (fit + fit.transpose(0, 2, 1))
            aux = SimpleNamespace(mol=SimpleNamespace(stdout=None, verbose=0),
                                  _aux_sorting=slice(None), _aux_coef_host=None,
                                  _aux_coef_device=model)
            raw = cp.asarray(fit)
            if n == 17:
                for bad in (np.zeros_like(order), order-1, order+1, order[:-1],
                            order[:, None], order.astype(np.float64)):
                    with self.assertRaises(ValueError):
                        _dm_oo_from_b_mo(aux, raw, cp.asarray(bad), gram_alpha=-.125)
                aux._aux_sorting = slice(1, m)
                with self.assertRaises(ValueError):
                    _dm_oo_from_b_mo(aux, raw, cp.asarray(order), gram_alpha=-.125)
                aux._aux_sorting = slice(None)
            actual, gram = _dm_oo_from_b_mo(aux, raw, cp.asarray(order), gram_alpha=-.125)
            full = np.empty((m, occ*occ))
            full[order] = transform @ sym.reshape(n, -1)
            np.testing.assert_allclose(actual.get().reshape(m, -1), full, atol=4.e-12, rtol=3.e-12)
            np.testing.assert_allclose(gram.get(), -.125*(full @ full.T),
                                       atol=5.e-11, rtol=4.e-12)
            other = _dm_oo_from_b_mo(aux, raw, cp.asarray(order))
            full[order] = transform @ fit.reshape(n, -1)
            np.testing.assert_allclose(other.get().reshape(m, -1), full, atol=4.e-12, rtol=3.e-12)
            np.testing.assert_array_equal(raw.get(), fit)
            np.testing.assert_array_equal(factor.get(), u)
        self.assertIsNone(em.ExchangeGradientMap.plan(object(), factor, cart, rotation))
        for i, j, bad in ((3, 0, 1.e-19), (7, 7, -1.), (0, 8, np.nan)):
            wrong = u.copy()
            wrong[i, j] = bad
            with self.assertRaises(em._Unsupported):
                em.ExchangeGradientMap.plan(lib, cp.asarray(wrong), cart, rotation)

    def test_symmetric_exchange_fit(self):
        from types import SimpleNamespace
        from gpu4pyscf.df.grad.rhf import _dm_oo_from_b_mo, _gradient_transform

        rng = np.random.default_rng(3257)
        for n, m, k in ((1, 1, 1), (41, 25, 11), (127, 96, 32), (257, 191, 17)):
            transform = rng.normal(size=(n, m)) / np.sqrt(m)
            order = rng.permutation(n)
            raw = rng.normal(size=(m, k, k))
            sym = .5 * (raw + raw.transpose(0, 2, 1))
            fit = sym + (raw - sym) * 1.e-6
            aux = SimpleNamespace(mol=SimpleNamespace(stdout=None, verbose=0),
                                  _aux_sorting=slice(None), _aux_coef_host=None,
                                  _aux_coef_device=cp.asarray(transform))
            actual, gram = _dm_oo_from_b_mo(
                aux, cp.asarray(fit), cp.asarray(order), gram_alpha=-.125)
            full = np.empty((n, k * k))
            full[order] = transform @ sym.reshape(m, -1)
            np.testing.assert_allclose(actual.get().reshape(n, -1), full, atol=3.e-12)
            np.testing.assert_allclose(gram.get(), -.125 * (full @ full.T),
                                       atol=3.e-11, rtol=2.e-12)
            # The unrestricted or low-memory path retains both orders.
            expected = np.empty_like(full)
            expected[order] = transform @ fit.reshape(m, -1)
            for device in (True, False):
                if not device:
                    aux._aux_coef_device = None
                    aux._aux_coef_host = transform
                    self.assertIs(_gradient_transform(aux), transform)
                full_order = _dm_oo_from_b_mo(aux, cp.asarray(fit), cp.asarray(order))
                np.testing.assert_allclose(full_order.get().reshape(n, -1), expected,
                                           atol=3.e-12, rtol=2.e-12)

    def test_auxiliary_gram(self):
        from gpu4pyscf.df.grad.rhf import _auxiliary_gram

        rng = np.random.default_rng(3201)
        for n, occ in [(1, 1), (31, 7), (128, 9), (257, 16), (2049, 3)]:
            # No symmetry is required within each occupied pair matrix.
            a = rng.standard_normal((n, occ, occ))
            for scale in (-.5, .0625):
                x = a.reshape(n, -1)
                reference = scale * (x @ x.T)
                result = _auxiliary_gram(cp.asarray(a), scale).get()
                np.testing.assert_array_equal(result, result.T)
                np.testing.assert_allclose(result, reference, rtol=2e-13, atol=1e-12)

    def test_unrestricted_occupied_blocks(self):
        """Compare a single joint projection with two independent NumPy contractions."""
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper

        rng = np.random.default_rng(3008)
        for n, a, b, ng in ((7, 1, 3, 1), (21, 17, 16, 33), (67, 35, 23, 513)):
            with self.subTest(n=n, ng=ng):
                ao = rng.normal(size=(4, n, ng))
                coeff = rng.normal(size=(n, a + b))
                wv = rng.normal(size=(2, 5, ng))
                expected = np.empty_like(coeff)
                densities = []
                for w, cols in zip(wv, (slice(None, a), slice(a, None))):
                    proj = np.einsum('ing,no->iog', ao, coeff[:, cols])
                    r = np.einsum('iog,og->ig', proj, proj[0])
                    r[1:] *= 2.
                    tau = .5 * np.sum(proj[1:]**2, axis=(0, 1))
                    densities.append(np.vstack([r, tau]))
                    grad = np.empty_like(proj)
                    grad[0] = (2 * proj[0] * w[0]
                               + np.einsum('iog,ig->og', proj[1:], w[1:4]))
                    grad[1:] = proj[0] * w[1:4, None] + proj[1:] * w[4]
                    expected[:, cols] = np.einsum('ing,iog->no', ao, grad)

                phi = cp.empty(4 * (a + b) * ng)
                rho = cp.empty((2, 5, ng))
                block = cp.asarray(coeff)
                grid = cp.asarray(ao)
                numint._spin_panel(grid, block, a, phi, rho, libdpnp_helper)
                numint._spin_back(grid, block, a, phi, cp.asarray(wv),
                                  cp.empty_like(phi), libdpnp_helper)
                np.testing.assert_allclose(rho.get(), densities, atol=2e-10, rtol=1e-12)
                np.testing.assert_allclose(block.get(), expected, atol=2e-10, rtol=1e-12)


    def test_occupied_spin_potentials(self):
        """Check separate alpha/beta actions and energies against full matrices."""
        from pyscf import gto
        from gpu4pyscf.df.df import DF
        from gpu4pyscf.dft import gen_grid
        from gpu4pyscf.dft._omol25_scf import OccupiedPotential
        from gpu4pyscf.lib.cupy_helper import tag_array

        mol = gto.M(atom='O 0 0 0; H 1 0 0', spin=1, basis='def2-tzvpd', verbose=0)
        grids = gen_grid.Grids(mol)
        grids.level = 1
        grids.build()
        n = mol.nao
        s = mol.intor_symmetric('int1e_ovlp')
        rng = np.random.default_rng(2493)
        c = np.linalg.qr(rng.normal(size=(2, n, n)))[0]
        c = np.linalg.solve(np.linalg.cholesky(s).T, c)
        occ = (np.arange(n) < np.asarray(mol.nelec)[:, None]).astype(float)
        dm = tag_array(cp.asarray((c * occ[:, None]) @ c.transpose(0, 2, 1)),
                       mo_occ=cp.asarray(occ), mo_coeff=cp.asarray(c))

        def check(state, full, projected):
            # Replace both virtual blocks. Confirm that the two distinct
            # occupied actions survive and that both matrices were updated.
            full = full.get()
            projected = projected.get()
            for k, count in enumerate(mol.nelec):
                x = c[k, :, :count]
                a = projected[k]
                np.testing.assert_allclose(a, a.T, rtol=0., atol=1.e-12)
                np.testing.assert_allclose(a @ x, full[k] @ x, rtol=1.e-9, atol=1.e-9)
                self.assertGreater(np.max(np.abs(a - full[k])), .5)
                self.assertGreater(float(cp.max(cp.abs(state.reference[k] - cp.asarray(a)))), 1.e-5)

        df = DF(mol, auxbasis='def2-universal-jkfit')
        df.cderi_compute_dtype = df.cderi_dtype = np.float64
        ks = df._occupied_k = OccupiedPotential(cp.asarray(s))
        k0 = df.get_jk(dm, with_j=False)[1]
        np.testing.assert_allclose(ks.reference.get(), k0.get())
        b = rng.normal(size=(2, n, n))
        ks.reference = cp.asarray(b + b.transpose(0, 2, 1))
        k1 = df.get_jk(dm, with_j=False)[1]
        check(ks, k0, k1)

        ni = numint.NumInt()
        ni._spin_wb97mv = ni._spin_density = True
        vs = ni._occupied_vxc = OccupiedPotential(cp.asarray(s))
        n0, e0, v0 = ni.nr_uks(mol, grids, 'wb97m-v', dm)
        np.testing.assert_allclose(vs.reference.get(), v0.get())
        vs.reference = ks.reference
        vs.enabled = True
        n1, e1, v1 = ni.nr_uks(mol, grids, 'wb97m-v', dm)
        np.testing.assert_allclose(cp.asnumpy(n0), cp.asnumpy(n1), atol=1.e-10, rtol=1.e-10)
        self.assertAlmostEqual(float(e0), float(e1), places=9)
        check(vs, v0, v1)


    def test_occupied_exchange(self):
        """Check K C, exchange energy and the block reused by the gradient."""
        from pyscf import gto
        from gpu4pyscf.df.df import DF
        from gpu4pyscf.dft._omol25_scf import OccupiedPotential
        from gpu4pyscf.lib.cupy_helper import tag_array

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        df = DF(mol, auxbasis='def2-universal-jkfit')
        df.cderi_compute_dtype = df.cderi_dtype = np.float64
        rng = np.random.default_rng(354)
        s = mol.intor_symmetric('int1e_ovlp')
        n = mol.nao
        a = np.linalg.qr(rng.normal(size=(n, n)))[0]
        c = cp.asarray(np.linalg.solve(np.linalg.cholesky(s).T, a))
        occ = cp.zeros(n)
        occ[:mol.nelectron//2] = 2.
        x = c[:, :mol.nelectron//2]
        dm = tag_array(2. * x @ x.T, mo_coeff=c, mo_occ=occ)
        df._capture_occupied_fit = True
        state = df._occupied_k = OccupiedPotential(cp.asarray(s))
        k = df.get_jk(dm, with_j=False)[1]
        fit, left = df._occupied_fit
        np.testing.assert_allclose(state.reference.get(), k.get())
        b = cp.asarray(rng.normal(size=(n, n)))
        state.reference = b + b.T
        df._occupied_fit = None
        v = df.get_jk(dm, with_j=False)[1]
        fit2, left2 = df._occupied_fit
        np.testing.assert_allclose(left.get(), left2.get())
        np.testing.assert_allclose(fit.get(), fit2.get(), atol=1.e-11, rtol=1.e-11)
        np.testing.assert_allclose(v.get(), v.T.get(), atol=1.e-12)
        np.testing.assert_allclose((k @ x).get(), (v @ x).get(), atol=1.e-9, rtol=1.e-9)
        self.assertAlmostEqual(float(cp.sum(k * dm)), float(cp.sum(v * dm)), places=8)
        self.assertGreater(float(cp.max(cp.abs(v - k))), 1.)

    def test_occupied_mgga_potential(self):
        """Check the full action and energy against an independent AO contraction."""
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid
        from gpu4pyscf.dft._omol25_scf import OccupiedPotential
        from gpu4pyscf.lib.cupy_helper import tag_array

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        grids = gen_grid.Grids(mol)
        grids.level = 1
        grids.build()
        rng = np.random.default_rng(65)
        s = mol.intor_symmetric('int1e_ovlp')
        n = mol.nao
        c = np.linalg.qr(rng.normal(size=(n, n)))[0]
        c = cp.asarray(np.linalg.solve(np.linalg.cholesky(s).T, c))
        occ = cp.zeros(n)
        occ[:mol.nelectron//2] = 2.
        x = c[:, :mol.nelectron//2]
        dm = tag_array(2. * x @ x.T, mo_coeff=c, mo_occ=occ)
        ni = numint.NumInt()
        ni._device_wb97mv = True
        state = ni._occupied_vxc = OccupiedPotential(cp.asarray(s))
        n0, e0, v0 = ni.nr_rks(mol, grids, 'wb97m-v', dm)
        np.testing.assert_allclose(state.reference.get(), v0.get())
        # Force a nonzero update with an unrelated virtual block.
        a = cp.asarray(rng.normal(size=(n, n)))
        state.reference = a + a.T
        state.enabled = True
        n1, e1, v1 = ni.nr_rks(mol, grids, 'wb97m-v', dm)
        self.assertAlmostEqual(n0, n1, places=9)
        self.assertAlmostEqual(e0, e1, places=9)
        np.testing.assert_allclose(v1.get(), v1.T.get(), atol=2e-13)
        np.testing.assert_allclose((v0 @ x).get(), (v1 @ x).get(), atol=2e-10, rtol=2e-10)
        self.assertGreater(float(cp.max(cp.abs(v1 - v0))), 1.)

    def test_bounded_shell_screening(self):
        """The original kernel decides cutoff ties, cancellations and interior peaks."""
        import ctypes as ct
        from gpu4pyscf.dft import gen_grid

        legacy = gen_grid.libgdft.GDFTscreen_index
        bounded = gen_grid.libgdft.GDFTscreen_index_bounded
        env = [0., 0., 0., .5, .75, -.125]
        atm = np.zeros((2, 6), dtype=np.int32)
        atm[:, 1] = [0, 3]
        shells = []

        def add(atom, l, exps, coeffs):
            i = len(env)
            env.extend(exps)
            j = len(env)
            env.extend(coeffs)
            shells.append([atom, l, len(exps), 1, 0, i, j, 0])

        cutoff = 1e-10
        for c in (cutoff, -cutoff, cutoff * (1 - 1e-14), cutoff * (1 + 1e-14)):
            add(0, 0, [1.], [c])
        add(0, 0, [1., 1.], [1., -1.])
        add(0, 4, [1.], [1.])
        add(0, 0, [1., 2.], [1., -1.])
        add(1, 0, [1.e-14], [1.])  # outside the supported exponent range
        add(1, 0, [1.], [1.])
        rng = np.random.default_rng(417)
        for i in range(299):
            n = 1 + i % 8
            add(i % 2, i % 7, 10**rng.uniform(-4, 4, n), rng.normal(size=n))

        dbas = cp.asarray(np.asarray(shells, dtype=np.int32))
        datm = cp.asarray(atm)
        denv = cp.asarray(np.asarray(env, dtype=np.float64))

        def ptr(a):
            return ct.c_void_p(a.data.ptr)

        stream = ct.c_void_p(cp.cuda.get_current_stream().ptr)
        for block in (31, 512, 4096):
            with self.subTest(block=block):
                xyz = np.full((4 * block + 1, 3), 1.e3)
                xyz[:block] = 0.
                xyz[2*block] = 0.
                xyz[3*block-1] = (1., 0., 0.)
                xyz[3*block:4*block] = rng.normal(size=(block, 3)) * 6.
                xyz[-1] = env[3:6]
                coords = cp.asarray(xyz, order='F')
                args = (ct.c_double(np.log(cutoff)), ptr(coords), len(xyz), block,
                        ptr(datm), len(atm), ptr(dbas), len(shells), ptr(denv), stream)

                def run(func):
                    buf = cp.full(5 * len(shells) + 2, -9, dtype=np.int8)
                    self.assertEqual(func(ct.c_void_p(buf.data.ptr + 1), *args), 0)
                    host = buf.get()
                    np.testing.assert_array_equal(host[[0, -1]], [-9, -9])
                    return host[1:-1].reshape(5, -1)

                ref = run(legacy)
                got = run(bounded)
                self.assertTrue(((got == 0) | (got == 1)).all())
                np.testing.assert_array_equal(got, ref)
                self.assertFalse(got[:, 4].any())
                self.assertFalse(got[:2, 5:7].any())
                self.assertTrue(got[2, 5:7].all())
                self.assertTrue(got[4, 8])
                self.assertFalse(got[1, 8])

    def test_shell_screening(self):
        """Include empty blocks, cancellations, a partial group and an active last point."""
        import ctypes
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid

        mol = gto.M(atom='O 0 0 0; H 1 0 0; H 0 1 0', basis='def2-tzvpd', verbose=0)
        mol = numint._GDFTOpt.from_mol(mol)._sorted_mol
        block = 1024
        xyz = np.full((2 * block + 17, 3), 1e3)
        xyz[block:2*block] = np.random.default_rng(141).normal(size=(block, 3)) + 4.
        xyz[-1] = (.1, .2, -.1)
        ref = np.zeros((3, mol.nbas), dtype=np.int8)
        cutoff = np.log(numint.AO_THRESHOLD)
        for ish, b in enumerate(mol._bas):
            r = xyz - mol.atom_coord(b[gto.ATOM_OF])
            rr = np.sum(r*r, axis=1) + 1e-300
            n = b[gto.NPRIM_OF]
            a = mol._env[b[gto.PTR_EXP]:][:n]
            c = mol._env[b[gto.PTR_COEFF]:][:n]
            radial = 1e-300 + np.exp(-rr[:, None] * a) @ c
            large = np.log(np.abs(radial)) + b[gto.ANG_OF] * np.log(rr) * .5 > cutoff
            ref[:, ish] = np.logical_or.reduceat(large, np.arange(0, len(xyz), block))
        self.assertFalse(ref[0].any())
        self.assertTrue(ref[-1].any())
        coords = cp.asarray(xyz, order='F')
        mask = cp.full(ref.shape, -1, dtype=ref.dtype)
        atm = cp.asarray(mol._atm, dtype=np.int32)
        bas = cp.asarray(mol._bas, dtype=np.int32)
        env = cp.asarray(mol._env, dtype=np.float64)

        def ptr(array):
            return ctypes.c_void_p(array.data.ptr)

        err = gen_grid.libgdft.GDFTscreen_index(
            ptr(mask), ctypes.c_double(cutoff), ptr(coords), len(xyz), block,
            ptr(atm), mol.natm, ptr(bas), mol.nbas, ptr(env),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        self.assertEqual(err, 0)
        np.testing.assert_array_equal(mask.get(), ref)

    def test_occupied_mgga_gradient(self):
        from gpu4pyscf.grad.rks import _mgga_occupied_gradient

        rng = np.random.default_rng(427)
        for na, no, ng in ((7, 3, 23), (53, 11, 513), (32, 16, 256)):
            ao = rng.normal(size=(10, na, ng))
            phi = rng.normal(size=(4, no, ng))
            wv = rng.normal(size=(5, ng))
            # Differentiate the AO and MO factors separately, as in the
            # unfused implementation. Include xy, xz and yz twice.
            ref = np.empty((3, na, no))
            w0 = np.einsum('yog,yg->og', phi, wv[:4])
            for x, hess in enumerate(((4, 5, 6), (5, 7, 8), (6, 8, 9))):
                ref[x] = ao[x+1] @ w0.T
                dw = ao[x+1] * wv[0]
                for y, h in enumerate(hess, start=1):
                    dw += ao[h] * wv[y]
                    ref[x] += ao[h] @ (phi[y]*wv[4]).T
                ref[x] += dw @ phi[0].T
            out = _mgga_occupied_gradient(
                cp.asarray(ao), cp.asarray(phi), cp.asarray(wv), cp.empty(phi.shape),
                cp.empty(ref.shape), cp.cuda.cublas._onemkl())
            np.testing.assert_allclose(out.get(), ref, atol=2e-12, rtol=2e-13)

    def test_occupied_gradient_reuse(self):
        from types import SimpleNamespace
        from gpu4pyscf.grad.rks import _take_occupied_gradient as take

        ni, plan = SimpleNamespace(), object()
        grid = SimpleNamespace(coords=object(), weights=object())
        x = cp.asarray(np.eye(4))
        occ = cp.asarray(np.array([2., 0., 2., 0.]))
        grad = cp.zeros((4, 3))
        saved = (plan, grid.coords, grid.weights, 'w', x[:, ::2] * np.sqrt(2.), grad)
        ni._occupied_gradient = saved
        self.assertIs(take(ni, plan, grid, 'w', x, occ), grad)
        self.assertIsNone(take(ni, plan, grid, 'w', x, occ))
        for mismatch in (
                (object(), grid, 'w', x, occ),
                (plan, SimpleNamespace(coords=object(), weights=grid.weights), 'w', x, occ),
                (plan, SimpleNamespace(coords=grid.coords, weights=object()), 'w', x, occ),
                (plan, grid, 'other', x, occ),
                (plan, grid, 'w', x * (1. + 1.e-12), occ),
                (plan, grid, 'w', x, occ * .5),
                (plan, grid, 'w', x, x[0])):
            ni._occupied_gradient = saved
            self.assertIsNone(take(ni, *mismatch))
            self.assertNotIn('_occupied_gradient', vars(ni))

    def test_projected_xc_gradient(self):
        from gpu4pyscf.grad.rks import _projected_xc_gradient

        rng = np.random.default_rng(78)
        for n, o, g in ((7, 3, 23), (53, 11, 513), (32, 16, 1024)):
            ao = rng.normal(size=(10, n, g))
            phi = rng.normal(size=(4, o, g))
            coeff = rng.normal(size=(n, o))
            for terms in (4, 5):
                w = rng.normal(size=(terms, g))
                # Differentiate in the occupied representation, leaving
                # the contraction with the MO coefficients for last.
                w0 = np.einsum('yog,yg->og', phi, w[:4])
                ref = np.empty((n, 3))
                for x, hess in enumerate(((4, 5, 6), (5, 7, 8), (6, 8, 9))):
                    first = ao[x+1]
                    grad = first @ w0.T
                    dw = first * w[0]
                    for y, h in enumerate(hess, start=1):
                        dw += ao[h] * w[y]
                        if terms == 5:
                            grad += ao[h] @ (phi[y]*w[4]).T
                    grad += dw @ phi[0].T
                    ref[:, x] = (coeff * grad).sum(axis=1)
                out = _projected_xc_gradient(
                    cp.asarray(ao), cp.asarray(coeff), cp.asarray(phi), cp.asarray(w),
                    cp.empty(phi.shape), cp.empty((4, n, g)), cp.empty((n, 3)),
                    cp.cuda.cublas._onemkl())
                np.testing.assert_allclose(out.get(), ref, atol=1e-11, rtol=2e-13)

    def test_local_exchange_failure_cleanup(self):
        from unittest.mock import patch
        from gpu4pyscf.df import _exchange_metric as em, _sparse_exchange as sx

        bas = np.zeros((1, 8), dtype=np.int32)
        mol = SimpleNamespace(nao=4096, cart=False, _bas=bas)
        aux = SimpleNamespace(mol=mol, nao=4600, recontract_bas=bas)
        args = (aux, -.3, 1., .15, 64.e9, 1234, 64, 16)
        kernel = SimpleNamespace(exchange_pack_inverse=True, exchange_project=True)
        with patch.object(sx, '_supported', return_value=True), patch.object(
                em, '_library', return_value=kernel):
            plan = em.ExchangeMetric()
            for error in (em._Unsupported, np.linalg.LinAlgError, MemoryError):
                plan.panel = object()
                with patch.object(em.ExchangeMetric, '_prepare', side_effect=error) as attempt:
                    self.assertIsNone(plan.prepare(*args))
                    attempt.assert_called_once()
                self.assertFalse(plan.active)
                self.assertFalse(vars(plan))
            with patch.object(em.ExchangeMetric, '_prepare', side_effect=TypeError('unexpected')):
                with self.assertRaisesRegex(TypeError, 'unexpected'):
                    plan.prepare(*args)

    def test_exchange_coordinates(self):
        """Both triangular factors change while their product and support stay fixed."""
        from gpu4pyscf.df import _exchange_metric as em

        rng = np.random.default_rng(51028)
        lib = em._library()
        for n in (35, 129, 513):
            with self.subTest(n=n):
                weight = rng.normal(size=(3, n))
                group = rng.permutation(n) // 7
                index = (3*group + np.arange(3)[:, None]).astype(np.int32)
                a = np.triu(rng.normal(size=(n, n)) / n**.5) + np.eye(n)
                u = cp.asarray(a)
                dest = cp.empty_like(u)
                bounds = cp.empty(16*n, dtype=np.float64)

                def matrix(w):
                    dense = np.zeros((int(index.max())+1, n))
                    dense[index, np.arange(n)] = w
                    return dense

                changed, new = em._exchange_coordinates(lib, u, dest, bounds, index, weight)
                self.assertIs(changed, dest)
                self.assertFalse(np.array_equal(weight, new))
                np.testing.assert_array_equal(u.get(), a)
                v = changed.get()
                self.assertFalse(np.any(np.tril(v, -1)))
                np.testing.assert_allclose(matrix(weight) @ a, matrix(new) @ v,
                                           rtol=1.e-12, atol=1.e-12)
                # Singular local Gram matrix, distinct supports, missing
                # capability or insufficient scratch all keep the original.
                singular = cp.zeros_like(u)
                unique = np.arange(n, dtype=np.int32)[None, :]
                for api, factor, space, idx, w in (
                        (lib, singular, bounds, index, weight),
                        (lib, u, bounds, unique, weight[:1]),
                        (object(), u, bounds, index, weight),
                        (lib, u, bounds[:1], index, weight)):
                    unchanged, old = em._exchange_coordinates(api, factor, dest, space, idx, w)
                    self.assertIs(unchanged, factor)
                    self.assertIs(old, w)
                with self.assertRaisesRegex(ValueError, 'coordinate layout'):
                    em._exchange_coordinates(lib, u, dest[:, :-1], bounds, index, weight)
        with self.assertRaisesRegex(RuntimeError, 'Gram matrix'):
            broken = SimpleNamespace(exchange_coordinate_gram=lambda *args: 3,
                                     exchange_coordinate_mix=None)
            em._exchange_coordinates(broken, u, dest, bounds, index, weight)

    def test_exchange_field_order(self):
        """Verify the common permutation, all nine bounds, and both gather layouts."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from gpu4pyscf.df import _exchange_metric as em
        from gpu4pyscf.df._sparse_exchange import _supported

        lib = em._library()
        if not _supported() or not hasattr(lib, 'exchange_pack_by_field'):
            self.skipTest('PVC only')
        rng = np.random.default_rng(90531)
        for m, n in ((1, 33), (95, 256), (67, 173)):
            nr, nb = (m+31)//32, (n+31)//32
            pitch, nk = 32*nb+64, 4*nb
            samples = rng.normal(size=(48, n))
            scales = np.exp2(rng.integers(-12, 12, size=n))
            order = rng.permutation(n).astype(np.int32)
            q = em._field_order(samples, scales)
            np.testing.assert_array_equal(np.sort(q), np.arange(n))
            np.testing.assert_array_equal(q//32, np.arange(n)//32)
            u = np.triu(rng.uniform(-1., 1., (n, n)))
            # Poison the unused lower triangle. Some permuted rows of
            # the packed upper triangle fall below the scalar diagonal.
            src = np.where(np.tri(n, k=-1, dtype=bool), np.nan, u)
            packed = cp.empty((pitch, pitch), dtype=np.float64)
            bound = cp.empty((9, nb, nk), dtype=np.float64)
            args = (scales, order, cp.asarray(src), packed, bound)
            self.assertIsNone(em._pack_by_field(lib, None, *args))
            self.assertIsNone(em._pack_by_field(lib, samples*np.nan, *args))
            self.assertIsNone(em._field_probes(SimpleNamespace(nao=n), args[2], 0))
            with patch.object(em, '_field_order', return_value=np.roll(q, 1)):
                self.assertIsNone(em._pack_by_field(lib, samples, *args))
            with patch.object(em, '_field_order', side_effect=MemoryError):
                self.assertIsNone(em._pack_by_field(lib, samples, *args))

            perm = em._pack_by_field(lib, samples, *args)
            self.assertIsNotNone(perm)
            np.testing.assert_array_equal(q[perm.get()], order)
            padded = np.zeros((pitch, pitch))
            padded[:n, :n] = u[q]
            restored = packed.get().reshape(-1, pitch, 16).transpose(1, 0, 2)
            np.testing.assert_array_equal(restored.reshape(pitch, pitch), padded)
            data = abs(padded[:32*nb, :32*nb]).reshape(nk, 8, nb, 32)
            b = bound.get()
            np.testing.assert_allclose(b[0], data.sum(axis=1).max(axis=2).T,
                                       rtol=2.e-15, atol=0.)
            np.testing.assert_array_equal(b[1:], data.max(axis=3).transpose(1, 2, 0))

            x = rng.uniform(-1., 1., (m, n))
            x *= np.exp2(-rng.uniform(0., 37., size=(nr, n)).repeat(32, axis=0)[:m])
            for sources in (np.arange(n, dtype=np.int32), rng.permutation(n).astype(np.int32)):
                y = np.empty_like(x)
                y[:, sources] = x
                dest = cp.full((m+1, n), 19., dtype=np.float64)
                params = (cp.asarray(y), cp.asarray(sources[order]), cp.ones(n, dtype=np.float64), perm,
                          packed, bound, cp.empty((nr*32, pitch), dtype=np.float64),
                          cp.empty((nr*4, pitch), dtype=np.float64),
                          cp.empty((8, nr, pitch//8), dtype=np.float64),
                          cp.empty((nr, nb, (nk+31)//32), dtype=np.uint32), dest)
                self.assertEqual(lib.exchange_project_terms(
                    *map(em._pointer, params), 1, n, m, n, pitch), 0)
                result = dest.get()
                np.testing.assert_array_equal(result[m], 19.)
                budget = 1.25e-9*np.minimum(4*(np.arange(nb)+1), (n+7)//8)
                self.assertTrue((abs(result[:m]-x@u) <= np.repeat(budget, 32)[:n]+1.e-11).all())

    def test_exchange_term_bounds(self):
        """Check all omitted blocks against independently recomputed FP64 bounds."""
        from gpu4pyscf.df._exchange_metric import _library, _pointer
        from gpu4pyscf.df._sparse_exchange import _supported

        lib = _library()
        if not _supported() or not hasattr(lib, 'exchange_project_terms'):
            self.skipTest('PVC only')
        rng = np.random.default_rng(1103)
        for m, n in ((1, 33), (63, 256), (129, 1025), (72, 187), (128, 512),
                     (129, 257), (4097, 257), (161, 1057)):
            with self.subTest(rows=m, auxiliaries=n):
                nr, nb = (m+31)//32, (n+31)//32
                pitch = 32*nb + 64
                nk = 4*nb
                # Wide variation across terms, a zero block and near-cutoff
                # inputs. The last row of output is a guard against overrun.
                u = np.triu(rng.uniform(-1., 1., (n, n)))
                u *= np.exp2(-rng.uniform(0., 36., size=(n, nb)).repeat(32, axis=1)[:, :n])
                x = rng.uniform(-1., 1., (m, n))
                x *= np.exp2(-rng.uniform(0., 32., size=(nr, n)).repeat(32, axis=0)[:m])
                if nr > 1:
                    x[:32] = 0.
                if nr > 2:
                    x[32:64] = 1.25e-9*(1.+rng.uniform(-1.e-7, 1.e-7, (32, n)))

                if (m, n) == (129, 257):
                    # A distinct, well-separated decision in each 32-row block.
                    # The final block has only one row and no paired neighbor.
                    u = np.triu(np.ones_like(u))
                    pattern = (np.arange(m)[:, None]//32 + np.arange(n)//8) % 5
                    x = np.where(pattern < 2, 2.**-8, 2.**-48)

                perm = cp.asarray(rng.permutation(n).astype(np.int32))
                raw = cp.asarray(x)
                mat = cp.asarray(u)
                weight = cp.ones((1, n), dtype=np.float64)
                packed = cp.empty((pitch, pitch), dtype=np.float64)
                bounds = cp.empty((9, nb, nk), dtype=np.float64)
                tmp = cp.empty((nr*32, pitch), dtype=np.float64)
                peak = cp.empty((nr*4, pitch), dtype=np.float64)
                flags = cp.empty((8, nr, pitch//8), dtype=np.float64)
                guard = cp.full((nr+1, nb, (nk+31)//32), 0x57291824, dtype=np.uint32)
                masks = guard[:nr]
                output = cp.full((m+1, n), 19., dtype=np.float64)
                self.assertEqual(lib.exchange_pack_terms(
                    _pointer(mat), _pointer(packed), _pointer(bounds), n, pitch), 0)
                params = (raw, perm, weight, perm, packed, bounds, tmp, peak, flags, masks, output)
                self.assertEqual(lib.exchange_project_terms(
                    *map(_pointer, params), 1, n, m, n, pitch), 0)
                result = output.get()
                np.testing.assert_array_equal(result[m], 19.)
                np.testing.assert_array_equal(guard[-1].get(), 0x57291824)
                # Check zeroed lanes as well as the values used for screening.
                padded = np.zeros((nr*32, pitch))
                padded[:m, :n] = x
                lanes = padded.reshape(nr*4, 8, pitch).transpose(0, 2, 1)
                np.testing.assert_array_equal(tmp.get().reshape(lanes.shape), lanes)
                np.testing.assert_array_equal(peak.get(), abs(lanes).max(axis=2))

                row = np.maximum.reduceat(abs(x), np.arange(0, m, 32), axis=0)
                col = np.maximum.reduceat(abs(u), np.arange(0, n, 32), axis=1)
                inner = np.arange(0, n, 8)
                terms = np.add.reduceat(row[:, :, None]*col[None, :, :], inner, axis=1)
                row_max = np.maximum.reduceat(row, inner, axis=1)
                col_sum = np.maximum.reduceat(
                    np.add.reduceat(abs(u), inner, axis=0), np.arange(0, n, 32), axis=1)
                bound = np.minimum(terms, row_max[:, :, None]*col_sum[None, :, :])
                bits = np.unpackbits(masks.get().view(np.uint8), axis=2, bitorder='little')
                # Cross a row-strip boundary and a column-band boundary.
                # Reconstruct the stable ranking from the actual masks.
                counts = np.add.reduceat(bits.sum(axis=2), np.arange(0, nb, 32), axis=1)
                size = counts.size
                order = flags.get().view(np.uint32).ravel()[size:2*size].reshape(-1, nr)
                for start in range(0, nr, 128):
                    sl = slice(start, start+128)
                    scores = counts[sl].T.astype(np.int64)
                    expected = start + np.argsort(-scores, axis=1, kind='stable')
                    np.testing.assert_array_equal(order[:, sl], expected)
                self.assertFalse(bits[:, :, len(inner):].any())
                used = bits[:, :, :len(inner)].transpose(0, 2, 1)
                if (m, n) == (129, 257):
                    np.testing.assert_array_equal(used, bound > 1.25e-9)
                omitted = np.where(used, 0., bound).sum(axis=1)
                budget = 1.25e-9*np.minimum(4*(np.arange(nb)+1), len(inner))
                self.assertTrue((omitted <= budget).all())
                self.assertTrue((abs(result[:m]-x@u) <= np.repeat(budget, 32)[:n]+1.e-11).all())

    def test_exchange_radial_worker(self):
        """A fresh host worker may compute local bases but may not change them."""
        import threading
        from unittest.mock import patch
        from gpu4pyscf.df import _exchange_metric as em

        main = threading.current_thread()
        observed = []
        radial = em._radial_basis

        def track(symbol):
            observed.append(threading.current_thread())
            return radial(symbol)

        with patch.object(em, 'pyscf_lib', SimpleNamespace(num_threads=lambda: 2)), \
                patch.object(em, '_radial_basis', side_effect=track):
            got = em._radial_blocks(('H', 'C'))
        self.assertEqual(len(observed), 2)
        self.assertIs(observed[0], observed[1])
        self.assertIsNot(observed[0], main)
        self.assertFalse(observed[0].is_alive())
        for symbol, (mat, score, shells) in got.items():
            ref = radial(symbol)
            np.testing.assert_array_equal(mat.toarray(), ref[0])
            np.testing.assert_array_equal(score, ref[1])
            np.testing.assert_array_equal(shells, ref[2])

        def tiny(symbol):
            observed.append(threading.current_thread())
            return np.eye(1), np.ones(1), np.zeros(1, dtype=int)

        with patch.object(em, '_radial_basis', side_effect=tiny):
            with patch.object(em, 'pyscf_lib', SimpleNamespace(num_threads=lambda: 1)):
                em._radial_blocks(('H',))
                self.assertIs(observed[-1], main)
            threads = iter((4, 1))
            with patch.object(em, 'pyscf_lib', SimpleNamespace(num_threads=lambda: next(threads))):
                em._radial_blocks(('H',))
                self.assertIs(observed[-1], main)
            with patch.object(em, 'pyscf_lib', SimpleNamespace(num_threads=lambda: 2)):
                with patch.object(em.ThreadPoolExecutor, 'submit', side_effect=RuntimeError):
                    em._radial_blocks(('H',))
                    self.assertIs(observed[-1], main)
                with em.ThreadPoolExecutor(max_workers=1) as outer:
                    worker = outer.submit(threading.current_thread).result()
                    outer.submit(em._radial_blocks, ('H',)).result()
                    self.assertIs(observed[-1], worker)
        with patch.object(em, 'pyscf_lib', SimpleNamespace(num_threads=lambda: 2)), \
                patch.object(em, '_radial_basis', side_effect=RuntimeError('failed')) as fail:
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                em._radial_blocks(('H',))
            fail.assert_called_once_with('H')

    def test_molecular_coulomb_gradient(self):
        """Direct Cartesian rank-one contraction, plus the stock fallback."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.df.grad import rhf
        from gpu4pyscf.df.grad._auxiliary import molecular_auxiliary
        from gpu4pyscf.df._sparse_exchange import _supported
        from gpu4pyscf.gto.mole import SortedMole

        lib = rhf.libvhf_rys
        if not _supported() or not hasattr(lib, 'molecular_coulomb_gradient'):
            self.skipTest('Rank-one molecular auxiliary gradient unavailable')
        basis = [[l, [.24, .7], [.58, -.31], [1.2, .29]] for l in range(5)]
        xyz = [('He', (i*.71, i%2*.25, i%3*-.4)) for i in range(8)]
        m = gto.M(atom=xyz, unit='Bohr', basis={'He': basis}, cart=True, verbose=0)
        aux = SortedMole.from_mol(m)
        v = np.random.default_rng(738633).uniform(-.5, .5, aux.nao)
        vec = cp.asarray(v)
        gram = np.outer(v, v)
        atom = aux._bas[:, gto.ATOM_OF].repeat(np.diff(aux.ao_loc_nr(cart=True)))
        expected = np.zeros((aux.natm, 3))
        deriv = -aux.intor('int2c2e_ip1_cart', comp=3)
        np.add.at(expected, atom, np.einsum('xij,ji->ix', deriv, gram))
        val = molecular_auxiliary(lib, aux, vec, None, 0., 1., 1.)
        self.assertIsNotNone(val)
        np.testing.assert_allclose(val.get(), expected, atol=2.e-10, rtol=2.e-11)
        self.assertIsNone(molecular_auxiliary(lib, aux, vec, None, .3, 1., 1.))
        self.assertIsNone(molecular_auxiliary(lib, aux, vec[:-1], None, 0., 1., 1.))
        # The generic exchange contraction can be used only if symmetric.
        gram[0, -1] += 1.e-12
        self.assertIsNone(molecular_auxiliary(lib, aux, cp.asarray(gram),
                                             cp.asarray(np.arange(aux.nao)), 0., 1., 1.))

        with patch.object(rhf, 'int2c2e_ip1_per_atom', return_value=expected) as original:
            for fixed in (True, False):
                df = SimpleNamespace(_fixed_geometry=fixed)
                with patch.object(rhf, 'libvhf_rys', SimpleNamespace()):
                    value = rhf._coulomb_auxiliary(aux, aux, vec, 1, df)
                np.testing.assert_array_equal(value.get(), expected)
                np.testing.assert_array_equal(original.call_args[0][1].get(), np.outer(v, v))
            self.assertEqual(original.call_count, 2)

    def test_molecular_auxiliary_gradient(self):
        """Signed symmetric, interleaved Gram and the full s through g metric."""
        from pyscf import gto
        from gpu4pyscf.df.grad import rhf
        from gpu4pyscf.df.grad._auxiliary import molecular_auxiliary
        from gpu4pyscf.df._sparse_exchange import _supported
        from gpu4pyscf.gto.mole import SortedMole

        lib = rhf.libvhf_rys
        if not _supported() or not hasattr(lib, 'molecular_auxiliary_gradient'):
            self.skipTest('Direct molecular auxiliary gradient unavailable')
        basis = [[l, [.19, -.24], [.83, .6], [2.1, .79]] for l in range(5)]
        # Distinct atoms at identical coordinates exercise the origin limit.
        m = gto.M(atom='He 0 0 0; He .728 .123 .333; He 0 0 0; He -2 1 1.5',
                  unit='Bohr', basis={'He': basis}, cart=True, verbose=0)
        aux = SortedMole.from_mol(m)
        loc = aux.ao_loc_nr(cart=True)
        order = np.concatenate([np.arange(loc[i], loc[i+4]).reshape(-1, 4).T.ravel()
                                for i in range(0, aux.nbas, 4)])
        atom = aux._bas[:, gto.ATOM_OF].repeat(np.diff(loc))
        rng = np.random.default_rng(652093)
        gram = rng.uniform(-.5, .5, size=(aux.nao, aux.nao))
        gram += gram.T

        def reference(w):
            with aux.with_range_coulomb(w):
                # int2c2e_ip1 differentiates the electron, not its center.
                d = -aux.intor('int2c2e_ip1_cart', comp=3)
            out = np.zeros((aux.natm, 3))
            np.add.at(out, atom, np.einsum('xij,ji->ix', d, gram))
            return out

        permuted = np.empty_like(gram)
        permuted[np.ix_(order, order)] = gram
        dm, index = cp.asarray(permuted), cp.asarray(order)
        full, lr = reference(0.), reference(.3)
        for omega, a, b in [(0., 1., 1.), (-.3, 1., .15), (.3, 0., 1.), (-.3, .7, -.15)]:
            response = molecular_auxiliary(lib, aux, dm, index, omega, a, b)
            self.assertIsNotNone(response)
            np.testing.assert_allclose(response.get(), b*full+(a-b)*lr,
                                       rtol=2.e-11, atol=2.e-10)
        bad = order.copy()
        bad[-1] = bad[-2]
        self.assertIsNone(molecular_auxiliary(lib, aux, dm, cp.asarray(bad), 0., 1., 1.))
        self.assertIsNone(molecular_auxiliary(lib, aux, dm.T, index, 0., 1., 1.))
        self.assertIsNone(molecular_auxiliary(lib, aux, dm.astype(np.float32), index, 0., 1., 1.))
        for rc in (1, 2):
            decline = SimpleNamespace(molecular_auxiliary_gradient=lambda *args: rc)
            self.assertIsNone(molecular_auxiliary(decline, aux, dm, index, 0., 1., 1.))
        fail = SimpleNamespace(molecular_auxiliary_gradient=lambda *args: 4)
        with self.assertRaisesRegex(RuntimeError, 'auxiliary gradient failed'):
            molecular_auxiliary(fail, aux, dm, index, 0., 1., 1.)

    def test_contracted_exchange_gradient(self):
        """Compare both analytic centers and the auxiliary force to libcint."""
        from types import SimpleNamespace
        from pyscf import gto
        from gpu4pyscf.df.grad import rhf
        from gpu4pyscf.df._sparse_exchange import _supported
        from gpu4pyscf.gto.mole import _scale_sp_ctr_coeff

        lib = rhf.libvhf_rys
        if not _supported() or not hasattr(lib, 'exchange_gradient_contracted'):
            self.skipTest('Contracted exchange gradient unavailable')

        def centers(n):
            basis = [[l, [1.3, .7], [.45, -.17]] for l in range(n)]
            return gto.M(atom='He 0 0 0; He .4 .5 -.1; He -.8 .1 .4',
                         basis={'He': basis}, cart=True, verbose=0)

        mol, aux = centers(4), centers(5)
        nb = mol.nbas
        atm, bas, values = gto.conc_env(
            mol._atm, mol._bas, _scale_sp_ctr_coeff(mol),
            aux._atm, aux._bas, _scale_sp_ctr_coeff(aux))
        bas[:, 7] = atm[bas[:, 0], 1]
        ao = gto.moleintor.make_loc(bas, 'int3c2e_cart').astype(np.int32)
        env = SimpleNamespace(nbas=nb, _env_ref_holder=(
            None, cp.asarray(np.ascontiguousarray(bas)), cp.asarray(values), cp.asarray(ao)))
        self.assertTrue(rhf._contracted_gradient_available(mol, aux, env, -.3, 1., .15, 1.e-7))
        self.assertFalse(rhf._contracted_gradient_available(mol, aux, env, 0., 1., .15, 1.e-7))

        # Two shell pairs of each class. Include diagonal pairs and nonzero
        # auxiliary offsets. The plan must cover the original table exactly.
        groups, ij, loc = [], [], [0]
        for i in range(4):
            for j in range(i+1):
                groups.append((i, j, 2))
                for h, b in ((4+i, j), (4+i, 4+j)):
                    ij.append(h*nb+b)
                    loc.append(loc[-1]+(ao[h+1]-ao[h])*(ao[b+1]-ao[b]))
        offsets = np.arange(10, 16, dtype=np.int32)
        params = (4096, groups, np.arange(5), offsets)
        base, orig = rhf._exchange_gradient_plan(*params)
        plan, jobs, runs = rhf._exchange_gradient_plan(*params, contracted=True)
        self.assertGreater(len(runs), 0)
        self.assertGreater(plan[:, 1].sum(), 0)
        self.assertEqual(plan[:, 1].sum()+runs[:, 2].sum(), len(jobs))
        self.assertEqual(sorted(orig.get().tolist()), sorted(jobs.get().tolist()))
        self.assertEqual(set(runs[:, 0]) & {0, 334}, set())
        with self.assertRaises(ValueError):
            rhf._contracted_gradient_partition(base, orig.get().T)
        shift = int(ao[nb+10]-ao[nb])
        shape = (int(loc[-1]), int(ao[-1]-ao[nb+10]))
        dm = np.random.default_rng(713011).normal(size=shape)
        dm[loc[1]:loc[2]] = 1.e-7
        dm[loc[2]:loc[3]] = -1.e-7
        q = cp.zeros((8, mol.natm, 3), dtype=np.float64)
        w = cp.zeros_like(q)
        error = cp.zeros(1, dtype=np.int32)
        args = (runs, jobs, env, cp.asarray(np.array(ij, dtype=np.uint32)),
                cp.asarray(np.array(loc, dtype=np.int32)), cp.asarray(nb+offsets),
                shift, cp.asarray(dm), q, w, error, -.3, 1., .15, 1.e-7)
        rhf._contracted_gradient(*args)
        self.assertEqual(int(error.get()[0]), 0)
        refq = np.zeros((mol.natm, 3))
        refw = np.zeros((aux.natm, 3))
        centers = []
        for omega in (0., .3):
            with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
                centers.append(gto.conc_env(mol._atm, mol._bas, mol._env,
                                            aux._atm, aux._bas, aux._env))

        def grad(name, shells):
            a, b = [gto.moleintor.getints_by_shell(name, shells, *z, comp=3)
                    for z in centers]
            return -.15*a-.85*b

        table = jobs.get()
        for key, begin, count, _, _ in runs.tolist():
            for lo, hi, tag, off in table[begin:begin+count].tolist():
                self.assertEqual((tag >> 16, off), (key, 0))
                k = nb+10+(tag & 65535)
                a, b = ao[k:k+2]-ao[nb+10]
                for r in range(lo, hi):
                    i, j = divmod(ij[r], nb)
                    t = dm[loc[r]:loc[r+1], a:b]
                    if abs(t).max() <= 1.e-7:
                        continue
                    da = grad('int3c2e_ip1_cart', (i,j,k)).transpose(0,2,1,3)
                    db = grad('int3c2e_ip1_cart', (j,i,k))
                    dc = grad('int3c2e_ip2_cart', (i,j,k)).transpose(0,2,1,3)
                    y = t.ravel() * (.5 if i == j else 1.)
                    refq[bas[i, 0]] += da.reshape(3,-1) @ y
                    refq[bas[j, 0]] += db.reshape(3,-1) @ y
                    refw[bas[k, 0]-mol.natm] += dc.reshape(3,-1) @ y
        np.testing.assert_allclose(q.get().sum(axis=0), refq, atol=2.e-10, rtol=2.e-11)
        np.testing.assert_allclose(w.get().sum(axis=0), refw, atol=2.e-10, rtol=2.e-11)

        # The small plan changes both the thread count of high-angular
        # classes and the shell tiling. Compare the same signed density
        # against the same analytic force reference with that schedule.
        small = (512, groups, np.arange(5), offsets)
        _, original = rhf._exchange_gradient_plan(*small)
        rest, packed, runs = rhf._exchange_gradient_plan(*small, contracted=True)
        self.assertEqual(rest[:, 1].sum()+runs[:, 2].sum(), len(packed))
        self.assertEqual(sorted(original.get().tolist()), sorted(packed.get().tolist()))
        q.fill(0.)
        w.fill(0.)
        rhf._contracted_gradient(runs, packed, *args[2:])
        self.assertEqual(int(error.get()[0]), 0)
        np.testing.assert_allclose(q.get().sum(axis=0), refq, atol=2.e-10, rtol=2.e-11)
        np.testing.assert_allclose(w.get().sum(axis=0), refw, atol=2.e-10, rtol=2.e-11)

    def test_contracted_exchange_fill(self):
        """Exercise the private component-major layout and ordinary f,f fallback."""
        from pyscf import gto
        from pyscf.df import addons
        from gpu4pyscf.df import _contracted_fill as cf
        from gpu4pyscf.df._exchange_metric import ExchangeMetric, _library
        from gpu4pyscf.df._sparse_exchange import _supported

        if not _supported() or not hasattr(cf.bdiv.libvhf_rys, 'exchange_fill_contracted'):
            self.skipTest('Contracted exchange integral build unavailable')
        mol = gto.M(atom='O 0 0 0; H 0 0 1; H 1 0 0', basis='def2-tzvpd', verbose=0)
        aux = addons.make_auxmol(mol, 'def2-universal-jkfit')
        opt = cf.bdiv.Int3c2eOpt(mol, aux).build()
        f, _, offsets, _, ctx = opt.int3c2e_evaluator(
            ao_pair_batch_size=1, reorder_aux=False, return_clone_context=True,
            omega=-.3, lr_factor=1., sr_factor=.15)
        metric = ExchangeMetric()
        # Exercise the same internal builder below the normal size threshold.
        metric.limit = 64
        metric._prepare(_library(), opt.auxmol, -.3, 1., .15)
        metric.active = True
        metric.map_room = metric.index.nbytes
        env = opt.int3c2e_envs
        bas, values = env._env_ref_holder[1:3]
        data = (bas.get().reshape(-1, 8), values.get(), int(env.nbas),
                ctx[0].get(), ctx[1].get(), ctx[2], offsets, metric.cart)
        batches, counts, inverse = cf._layout(*data)
        self.assertEqual({b[0] for b in batches if b is not None},
                         {0, 10, 11, 20, 21, 22, 30, 31, 32})
        self.assertIn(None, batches)
        self.assertTrue(np.all(counts > 0))
        params = (metric, opt, ctx, offsets, f, -.3, 1., .15)
        original = metric.index.get()
        evaluate = cf.build(*params)
        self.assertIsNotNone(evaluate)
        for i, rows in enumerate(np.diff(offsets)):
            n = int(rows)*metric.cart
            work = cp.full(n+16, np.nan, dtype=np.float64)
            dest = cp.empty((int(rows), metric.n), dtype=np.float64)
            expected = f(i)
            reference = metric.project(expected, dest).get()
            block, project = evaluate(i, work[8:-8])
            self.assertEqual(project.__self__ is metric, batches[i] is None)
            actual = block.get()
            self.assertTrue(np.isfinite(actual).all())
            if batches[i] is not None:
                actual = actual[:, inverse]
            np.testing.assert_allclose(actual, expected.get(), atol=2.e-11, rtol=2.e-11)
            np.testing.assert_allclose(project(block, dest).get(), reference,
                                       atol=2*((metric.n+7)//8)*1.25e-9, rtol=2.e-11)
            self.assertTrue(np.isnan(work[:8].get()).all())
            self.assertTrue(np.isnan(work[-8:].get()).all())
        np.testing.assert_array_equal(metric.index.get(), original)
        metric.map_room -= 1
        self.assertIsNone(cf.build(*params))
        metric.map_room += 1
        metric.response = SimpleNamespace(columns=cp.asarray(np.array([0], dtype=np.int32)))
        self.assertIsNotNone(cf.build(*params))
        changed = np.flatnonzero(inverse != np.arange(metric.cart))
        self.assertGreater(len(changed), 0)
        metric.response.columns = cp.asarray(changed[:1].astype(np.int32))
        self.assertIsNone(cf.build(*params))
        self.assertIsNone(cf.build(*params[:-1], .1))
        bad = data[0].copy()
        bad[0, 7] = values.size-2
        self.assertIsNone(cf._layout(bad, *data[1:]))
        invalid = data[3].copy()
        invalid[0] = np.iinfo(np.uint32).max
        self.assertIsNone(cf._layout(*data[:3], invalid, *data[4:]))

    def test_compact_exchange_fill(self):
        """Compare both compact spherical gathers and the full FP64 transform."""
        from unittest.mock import patch
        from pyscf import gto
        from pyscf.df import addons
        from gpu4pyscf.df import df, _contracted_fill as cf
        from gpu4pyscf.df._sparse_exchange import _supported

        if not _supported() or not hasattr(cf.bdiv.libvhf_rys, 'exchange_fill_contracted'):
            self.skipTest('Contracted exchange integral build unavailable')
        mol = gto.M(atom='O 0 0 0; H 0 0 1; H 1 0 0', basis='def2-tzvpd', verbose=0)
        aux = addons.make_auxmol(mol, 'def2-universal-jkfit')
        opt = cf.bdiv.Int3c2eOpt(mol, aux).build()
        f, sorting, offsets, _, ctx = opt.int3c2e_evaluator(
            ao_pair_batch_size=1, reorder_aux=False, return_clone_context=True,
            omega=-.3, lr_factor=1., sr_factor=.15)
        columns = df._auxiliary_columns(opt.auxmol)
        self.assertIsNotNone(columns)
        original = columns[1].get()
        _, tag, inv = df._decompose_j2c(opt.auxmol, sorting, -.3, 1., .15,
                                       return_inv_lt=True, verify_metric=True)
        self.assertEqual(tag, 'cd')
        n = len(inv)
        host_inv = inv.get()
        height = int(np.diff(offsets).max())
        cart = opt.auxmol.nao
        work = cp.empty(height*cart, dtype=np.float64)
        sph = cp.empty((height, n), dtype=np.float64)
        dest = cp.empty((height, n), dtype=np.float64)
        trmm = cp.cuda.cublas._onemkl().onemkl_dtrmm_lower

        def project(x, out, source):
            y = df._apply_auxiliary_columns(source, x, sph)
            return df._trgemm_p8(inv, y, out, nout=n)

        args = (opt, ctx, offsets, f, -.3, 1., .15, columns, project)
        room = original.nbytes
        self.assertIsNone(cf.build_compact(*args, room-1))
        self.assertIsNone(cf.build_compact(*args[:7], None, project, room))
        self.assertIsNone(cf.build_compact(*args[:4], .3, *args[5:], room))
        with patch.object(cf.cp, 'asarray', side_effect=MemoryError):
            self.assertIsNone(cf.build_compact(*args, room))
        evaluate = cf.build_compact(*args, room)
        self.assertIsNotNone(evaluate)
        paths = set()
        for i, size in enumerate(np.diff(offsets)):
            raw = f(i)
            expected = opt.auxmol.apply_CT_dot(raw, axis=1)
            ref = expected.get() @ host_inv
            block, apply = evaluate(i, work)
            view = apply.__self__
            self.assertIs(view.coeff, columns[2])
            paths.add(view.index is columns[1])
            self.assertEqual(block.shape, (int(size), cart))
            result = apply(block, dest)
            np.testing.assert_allclose(result.get(), ref, rtol=2.e-9, atol=1.e-10)
            np.testing.assert_allclose(sph[:size].get(), expected.get(),
                                       rtol=2.e-11, atol=2.e-11)
            result = df._whiten_in_place(inv, sph[:size], trmm)
            np.testing.assert_allclose(result.get(), ref, rtol=2.e-9, atol=1.e-10)
        self.assertEqual(paths, {True, False})
        np.testing.assert_array_equal(columns[1].get(), original)

    def test_joined_exchange_fit(self):
        """Exercise both layouts and the single full-width metric application."""
        from unittest.mock import patch
        from pyscf import gto
        from pyscf.df import addons
        from gpu4pyscf.df import df, _contracted_fill as cf
        from gpu4pyscf.df._sparse_exchange import _supported

        if not _supported() or not hasattr(cf.bdiv.libvhf_rys, 'exchange_fill_contracted'):
            self.skipTest('Contracted exchange integral build unavailable')
        mol = gto.M(atom='O 0 0 0; H 0 0 1; H 1 0 0', basis='def2-tzvpd', verbose=0)
        aux = addons.make_auxmol(mol, 'def2-universal-jkfit')
        opt = cf.bdiv.Int3c2eOpt(mol, aux).build()
        f, sorting, offsets, _, ctx = opt.int3c2e_evaluator(
            ao_pair_batch_size=1, reorder_aux=False, return_clone_context=True,
            omega=-.3, lr_factor=1., sr_factor=.15)
        columns = df._auxiliary_columns(opt.auxmol)
        self.assertIsNotNone(columns)
        _, tag, inv = df._decompose_j2c(opt.auxmol, sorting, -.3, 1., .15,
                                       return_inv_lt=True, verify_metric=True)
        self.assertEqual(tag, 'cd')
        pairs, n = int(offsets[-1]), len(inv)
        work = cp.empty(int(np.diff(offsets).max()) * opt.auxmol.nao, dtype=np.float64)
        out = cp.empty((pairs, n), dtype=np.float64)
        out[:] = -7.
        args = (opt, ctx, offsets, f, -.3, 1., .15, columns, inv)
        room = columns[1].nbytes
        run = df._joined_exchange_fit
        self.assertFalse(run(*args, work, out, room-1))
        self.assertFalse(run(*args, work[:-1], out, room))
        self.assertFalse(run(*args, work, out[:-1], room))
        with patch.object(df.cp, 'empty', side_effect=MemoryError):
            self.assertFalse(run(*args, work, out, room))
        np.testing.assert_array_equal(out.get(), -7.)
        with patch.object(df, '_trgemm_p8', wraps=df._trgemm_p8) as multiply:
            self.assertTrue(run(*args, work, out, room))
            self.assertEqual(multiply.call_count, 1)
            self.assertEqual(multiply.call_args.args[1].shape, (pairs, n))
        expected = np.vstack([opt.auxmol.apply_CT_dot(f(i), axis=1).get()
                              for i in range(len(offsets)-1)])
        np.testing.assert_allclose(out.get(), expected @ inv.get(), rtol=2.e-9, atol=1.e-10)

    def test_local_exchange_metric(self):
        """Compare both the packed product and the unrotated gradient map."""
        from pyscf import gto
        from pyscf.df import addons
        from gpu4pyscf.df._exchange_metric import ExchangeMetric, _library, _rotation
        from gpu4pyscf.df._sparse_exchange import _supported
        from gpu4pyscf.gto.mole import SortedMole

        if not _supported() or not hasattr(_library(), 'exchange_project'):
            self.skipTest('PVC only')

        mol = gto.M(atom='O 0 0 0; H 0 0 1; H 1 0 0', basis='def2-tzvpd', verbose=0)
        aux = addons.make_auxmol(mol, 'def2-universal-jkfit')
        a = SortedMole.from_mol(aux)
        plan = ExchangeMetric()
        # The public dispatch stays off at this size. Exercise two full
        # panels plus a partial panel via the private implementation.
        self.assertIsNone(plan.prepare(a, -.3, 1., .15, 64.e9, 1234, 64, 16))
        plan.limit = 64
        coef = plan._prepare(_library(), a, -.3, 1., .15)
        metric = .15 * aux.intor('int2c2e', hermi=1)
        with aux.with_range_coulomb(.3):
            metric += .85 * aux.intor('int2c2e', hermi=1)
        t = _rotation(aux).toarray()
        n = aux.nao
        lower = np.linalg.cholesky(t.T @ metric @ t)
        original = np.linalg.solve(lower, t.T).T
        np.testing.assert_allclose(original.T @ metric @ original, np.eye(n),
                                   atol=2.e-8, rtol=2.e-8)
        rng = np.random.default_rng(765)
        x = rng.standard_normal((131, a.nao))
        x[32:64] *= 1.e-13
        x[64:96] = 0.
        raw = cp.asarray(x)
        out = cp.full((132, n), 19., dtype=np.float64)
        value = plan.project(raw, out)
        self.assertEqual(value.shape, (131, n))
        np.testing.assert_array_equal(out[-1].get(), 19.)
        # The gradient receives the unscaled, unpermuted dense map.
        dense = x @ coef.get()
        spherical = a.mat_dot_C(raw).get()
        expected = spherical @ original
        # The independently integrated metric has condition number ~1e8.
        # Test forward error on the scale of each transformed column,
        # including entries that cancel to nearly zero.
        eps = np.finfo(metric.dtype).eps * np.linalg.cond(metric)
        scale = np.linalg.norm(expected, axis=0)
        self.assertTrue(np.all(np.linalg.norm(dense-expected, axis=0) <= 4*eps*scale))
        # The fitted Gram matrix must agree with a solve in the original
        # spherical basis, independently of the rotation and Cholesky order.
        gram = spherical @ np.linalg.solve(metric, spherical.T)
        self.assertLess(np.linalg.norm(dense @ dense.T - gram), 4*eps*np.linalg.norm(gram))
        np.testing.assert_allclose(value.get(), dense,
                                   atol=((n+7)//8)*1.25e-9, rtol=2.e-12)
        np.testing.assert_array_equal(value[64:96].get(), 0.)
        with self.assertRaises(ValueError):
            plan.project(raw[:, :-1], out)

    def test_transition_rotation(self):
        """Check the occupied-virtual transform in a rank-deficient AO basis."""
        from unittest.mock import patch
        from gpu4pyscf.dft import _omol25_scf as solver

        rng = np.random.default_rng(913)
        for n, retained, k in ((24, 24, 1), (71, 58, 17), (22, 19, 18)):
            c = np.linalg.qr(rng.normal(size=(n, retained)))[0]
            weight = rng.uniform(.4, 3., size=retained)
            s = (c * weight) @ c.T
            c /= np.sqrt(weight)
            e = np.sort(rng.normal(size=retained))
            e[k] = e[k-1]
            f = rng.normal(size=(n, n))
            f += f.T
            ref = c.T @ f @ c
            gaps = np.maximum(e[None, k:] - e[:k, None], .04)
            src = SimpleNamespace(_closed_shell=k, mo_coeff=cp.asarray(c))
            arg = cp.asarray(f), cp.asarray(s), src, cp.asarray(e)
            for step in range(1, 4):
                out = solver._condition_rotation(*arg, step).get()
                want = ref.copy()
                gain = .7 if step < 3 else 1. + .075 / (gaps*gaps + .36**2)
                want[:k, k:] *= gain
                want[k:, :k] = want[:k, k:].T
                np.testing.assert_allclose(c.T @ out @ c, want, atol=3.e-12, rtol=3.e-12)
                np.testing.assert_array_equal(out, out.T)
            np.testing.assert_array_equal(arg[0].get(), f)
            for step in (0, 4):
                self.assertIs(solver._condition_rotation(*arg, step), arg[0])
            self.assertIs(solver._condition_rotation(*arg[:2], None, arg[3], 1), arg[0])
            self.assertIs(solver._condition_rotation(*arg[:3], arg[3][:-1], 3), arg[0])
            with patch.object(solver.cp, 'maximum', side_effect=MemoryError):
                self.assertIs(solver._condition_rotation(*arg, 3), arg[0])

    def test_transition_charge(self):
        """Only strengthen successful responses during the grid transition."""
        from unittest.mock import Mock
        from gpu4pyscf.dft._omol25_scf import _condition_charge
        f = cp.asarray(np.arange(49., dtype=np.float64).reshape(7, 7))
        first = .6 * f
        for step, gain in enumerate((0., 1.45, 1.1, 1.55, 0.)):
            model = SimpleNamespace(apply=Mock(side_effect=lambda x, orb: .6 * x))
            result = _condition_charge(model, f, None, step)
            factor = 1. + gain * (-1.55 * .4 + 1.2 * .16) if gain else .6
            np.testing.assert_allclose(result.get(), factor * f.get(), atol=1.e-12)
            self.assertEqual(model.apply.call_count, 2 if gain else 1)
        model = SimpleNamespace(apply=lambda x, orb: x)
        self.assertIs(_condition_charge(model, f, None, 2), f)
        model.apply = lambda x, orb: first if x is f else x
        self.assertIs(_condition_charge(model, f, None, 1), first)
        model.apply = Mock(side_effect=[first, MemoryError()])
        self.assertIs(_condition_charge(model, f, None, 3), first)
        model.apply = Mock(side_effect=[first, RuntimeError('submission')])
        with self.assertRaisesRegex(RuntimeError, 'submission'):
            _condition_charge(model, f, None, 1)

    def test_transition_exchange(self):
        """Both partial updates must refer to the last complete coarse K."""
        from gpu4pyscf.df._sparse_exchange import ExchangePrediction, _supported
        if not _supported():
            self.skipTest('PVC only')
        state = dict(fine_steps=0, predicted_step=0, short_transition=True)
        df = SimpleNamespace(_cderi=[cp.zeros((3200, 1), dtype=np.int16)],
                             _cderi_scales=[cp.ones((3200, 1), dtype=np.float32)])
        plan = ExchangePrediction(state, coarse=True)
        self.assertEqual(len(plan.select(df, 64, 2, 2**31)), 3200)
        x = cp.ones((1, 1, 2, 2), dtype=np.float32)
        for n in (384, 704):
            plan.capture(n * x, .5 * x, lower=False)
        plan.complete(3201 * x.astype(np.float64))
        for step, n in ((1, 384), (2, 704)):
            state['fine_steps'] = step
            self.assertEqual(len(plan.select(df, 64, 2, 2**31)), n)
            out = 2 * n * x.astype(np.float64)
            plan.complete(out)
            np.testing.assert_array_equal(out.get(), 3200 + n)
            self.assertEqual(state['predicted_step'], step)

    def test_atomic_response(self):
        """Check sparse charge fitting against the dense first copy of each pair."""
        from unittest.mock import patch
        from gpu4pyscf.df import _exchange_metric as metric
        from gpu4pyscf.df._sparse_exchange import _supported

        if not _supported() or not hasattr(metric._library(), 'exchange_response'):
            self.skipTest('PVC only')
        rng = np.random.default_rng(954)
        n, k, m = 43, 8, 13
        c = np.linalg.qr(rng.normal(size=(n, n)))[0]
        o, v = c[:, :k], c[:, k:]
        gap = rng.uniform(.15, 2., size=(k, n-k))
        orbital = tuple(cp.asarray(a) for a in (o, v, gap))
        z = rng.normal(size=(m, m))
        mat = np.eye(m) + z.T @ z
        rows, cols = np.tril_indices(n)
        pick = rng.permutation(len(rows))[:353]
        i, j = rows[pick], cols[pick]
        raw = np.r_[i*n+j, j[:11]*n+i[:11]].astype(np.int32)
        index = cp.asarray(raw)
        q = rng.normal(scale=.01, size=(m, len(raw))).astype(np.float32)
        packed = cp.asarray(q)
        make = metric.AtomicResponse.plan
        x = make(mat, packed, index, n)
        self.assertIsNotNone(x)
        np.testing.assert_array_equal(index.get(), raw)
        dense = np.zeros((m, n, n))
        dense[:, i, j] = dense[:, j, i] = q[:, :len(i)]
        fock = rng.normal(scale=.005, size=(n, n))
        f = cp.asarray(np.asfortranarray(fock))
        dx = -v @ ((o.T @ fock @ v)/gap).T
        charge = 4 * np.einsum('mij,ij->m', dense, dx @ o.T)
        corr = np.einsum('m,mij->ij', .38*np.linalg.solve(mat, charge), dense)
        result = x.apply(f, orbital)
        np.testing.assert_allclose(result.get(), fock + .91*corr, atol=2.e-13, rtol=1.e-12)
        np.testing.assert_array_equal(f.get(), fock)
        self.assertIs(x.apply(f, None), f)
        huge = f / np.max(np.abs(corr))
        self.assertIs(x.apply(huge, orbital), huge)
        self.assertIsNone(make(mat, packed[:, :-1], index, n))
        self.assertIsNone(make(mat, packed, index, n-1))
        self.assertIsNone(make(mat, packed, index, 1601))
        self.assertIsNone(make(mat*1.e-9, packed, index, n))
        with patch.object(metric, '_library', return_value=None):
            self.assertIsNone(make(mat, packed, index, n))
        with patch.object(x, 'kernel', return_value=1):
            with self.assertRaises(RuntimeError):
                x.apply(f, orbital)

    def test_compact_pulay(self):
        """Check size boundaries and memory declines on both charge paths."""
        from unittest.mock import patch
        from gpu4pyscf.dft.omol25 import _compact_pulay
        from gpu4pyscf.lib import cupy_helper

        with patch.object(cupy_helper, 'get_avail_mem') as available:
            for charge in (0, -1, 2):
                for n in (255, 256, 640, 641, 767):
                    self.assertEqual(_compact_pulay(n, charge, True), (False, n >= 256))
                    self.assertEqual(_compact_pulay(n, charge, False), (False, False))
            available.assert_not_called()
            for n in (768, 1024, 1600, 1601, 2047):
                for charge in (0, -1, 2):
                    for auto in (False, True):
                        screen = auto and n <= 1600
                        available.return_value = 512 * n**2
                        self.assertEqual(_compact_pulay(n, charge, auto), (False, False))
                        available.return_value += 8
                        self.assertEqual(_compact_pulay(n, charge, auto),
                                         (not charge or screen, screen))

    def test_double_fit_charge_probes(self):
        """Project the double fit before rounding the compact probes."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.df._exchange_metric import AtomicResponse
        from gpu4pyscf.dft._omol25_scf import ChargeResponse

        mol = gto.M(atom='O 0 0 0; H 0 1 0; H 1 0 0', basis='sto-3g', verbose=0)
        aux = mol.copy()
        aux.cart = True
        n = mol.nao
        i, j = np.tril_indices(n)
        index = cp.asarray(i*n+j, dtype=np.int32)
        rng = np.random.default_rng(179)
        a = rng.normal(size=(aux.nao, 13))
        b = rng.normal(size=(13, len(i)))
        order = rng.permutation(aux.nao)
        fit = SimpleNamespace(_cderi=[cp.asarray(b)], _cderi_idx=[index],
                              _aux_coef_host=a[np.argsort(order)], _aux_sorting=order,
                              intopt=SimpleNamespace(auxmol=aux))
        df = SimpleNamespace(_rsh_df={0.3: fit})
        o = np.eye(n)[:, :mol.nelec[0]]
        orbitals = o, None, None
        probes = gto.fakemol_for_charges(mol.atom_coords(), expnt=[1.6, 1., 1.])
        ref = gto.intor_cross('int2c2e_cart', probes, aux) @ a @ b
        with patch.object(AtomicResponse, 'plan', return_value=object()) as make:
            actual = ChargeResponse.plan(mol, df, orbitals, sparse=True)
            self.assertIs(actual, make.return_value)
            metric, packed, addr, width = make.call_args.args
            self.assertIs(addr, index)
            self.assertEqual(width, n)
            self.assertEqual(packed.dtype, np.float32)
            np.testing.assert_allclose(packed.get(), ref.astype(np.float32), rtol=2e-7)
            np.testing.assert_allclose(metric, probes.intor_symmetric('int2c2e'))
            np.testing.assert_array_equal(fit._cderi[0].get(), b)
            # A dense response still requires the original FP32 layout.
            self.assertIsNone(ChargeResponse.plan(mol, df, orbitals))
            with patch.object(ChargeResponse, '_probes', side_effect=MemoryError):
                self.assertIsNone(ChargeResponse.plan(mol, df, orbitals, sparse=True))
            make.assert_called_once()
        # Decline inconsistent address maps before building the projection.
        with patch.object(ChargeResponse, '_probes', side_effect=AssertionError):
            for bad in (None, [], [None], [index[:-1]], [index[None, :]], [index.astype(np.int64)]):
                fit._cderi_idx = bad
                self.assertIsNone(ChargeResponse.plan(mol, df, orbitals, sparse=True))
            fit._cderi_idx = [cp.arange(n*n+1, dtype=np.int32)]
            fit._cderi = [cp.empty((13, n*n+1), dtype=np.float64)]
            self.assertIsNone(ChargeResponse.plan(mol, df, orbitals, sparse=True))

    def test_screen_fock(self):
        """Reject a late start and release the response after a memory decline."""
        from unittest.mock import Mock, patch
        from gpu4pyscf.dft._omol25_scf import ChargeResponse, _screen_fock

        mf = SimpleNamespace(mol=object(), with_df=object())
        f, source, energy, target = object(), object(), object(), object()
        st = dict(cyc=3, last_gradient=.7)
        model = Mock()
        model.apply.return_value = target
        with (patch.object(ChargeResponse, '_orbitals', return_value=source),
              patch.object(ChargeResponse, 'plan', return_value=model) as build):
            self.assertIs(_screen_fock(mf, st, source, energy, f), f)
            st.update(cyc=5, last_gradient=.1)
            self.assertIs(_screen_fock(mf, st, source, energy, f), f)
            build.assert_not_called()
            for cycle in (4, 4, 5, 12):
                st.update(cyc=cycle)
                self.assertIs(_screen_fock(mf, st, source, energy, f), target)
            self.assertEqual(model.apply.call_count, 4)
            build.assert_called_once_with(mf.mol, mf.with_df, source, sparse=True)
            st.update(cyc=13)
            self.assertIs(_screen_fock(mf, st, source, energy, f), f)
            st.update(cyc=7)
            model.apply.side_effect = RuntimeError
            with self.assertRaises(RuntimeError):
                _screen_fock(mf, st, source, energy, f)
            model.apply.side_effect = MemoryError
            self.assertIs(_screen_fock(mf, st, source, energy, f), f)
            self.assertIsNone(st['charge_response'])
            self.assertIs(_screen_fock(mf, st, source, energy, f), f)
            self.assertEqual(model.apply.call_count, 6)

    def test_exchange_response(self):
        """Compare sparse preconditioning with the dense linearized density."""
        from gpu4pyscf.df._exchange_metric import ExchangeResponse, _library
        from gpu4pyscf.df._sparse_exchange import _supported

        if not _supported() or not hasattr(_library(), 'exchange_response'):
            self.skipTest('PVC only')
        rng = np.random.default_rng(4267)
        n, nocc, cart = 29, 9, 37
        coeff = np.linalg.qr(rng.normal(size=(n, n)))[0]
        o, v = coeff[:, :nocc], coeff[:, nocc:]
        fock = rng.normal(size=(n, n)) * .002
        fock += fock.T
        gap = rng.uniform(.2, 3., size=(nocc, n-nocc))
        orbitals = tuple(cp.asarray(a) for a in (o, v, gap))
        # Unordered duplicates span the panel boundary. The later raw rows
        # have different values so counting or overwriting them is detectable.
        i, j = np.tril_indices(n)
        first = rng.choice(len(i), size=131, replace=False)
        i, j = i[first], j[first]
        address = np.r_[i*n+j, j[:9]*n+i[:9], i[:5]*n+j[:5]].astype(np.int32)
        addr = cp.asarray(address)
        for m in (1, 17, 31):
            with self.subTest(probes=m):
                col = rng.permutation(cart)[:m].astype(np.int32)
                wt = rng.normal(size=m)
                x = rng.normal(size=(m, m))
                inverse = np.linalg.inv(np.eye(m) + x @ x.T)
                raw = .01 * rng.normal(size=(len(address), cart))
                model = ExchangeResponse(_library(), cart, len(address), col, wt, inverse)
                data = cp.asarray(raw)
                model.gather(data[:73])
                self.assertFalse(model.bind(addr, n))
                model.gather(data[73:])
                self.assertTrue(model.bind(addr, n))
                np.testing.assert_array_equal(addr.get(), address)
                panel = (raw[:, col]*wt).astype(np.float32)
                np.testing.assert_array_equal(model.panel.get(), panel)
                b = np.zeros((n, n, m))
                b[i, j] = b[j, i] = panel[:len(i)]
                dx = -v @ ((v.T @ fock @ o)/gap.T)
                dd = 2 * (dx @ o.T + o @ dx.T)
                dq = np.einsum('ijk,ij->k', b, dd)
                correction = b @ (inverse @ dq)
                self.assertLess(np.abs(correction).max(), .5)
                f = cp.asarray(fock)
                updated = model.apply(f, orbitals)
                np.testing.assert_allclose(updated.get(), fock + .8*correction, atol=2.e-13, rtol=1.e-12)
                np.testing.assert_array_equal(f.get(), fock)
                self.assertIs(model.apply(f, None), f)
                large = f * (1./np.abs(correction).max())
                self.assertIs(model.apply(large, orbitals), large)
                with self.assertRaises(ValueError):
                    model.gather(data[:1])

    def test_local_exchange_screening(self):
        """Verify partial tiles, bit order and the per-slice bound independently."""
        from gpu4pyscf.df._exchange_metric import ExchangeMetric, _library, _pointer
        from gpu4pyscf.df._sparse_exchange import _supported

        if not _supported() or not hasattr(_library(), 'exchange_project'):
            self.skipTest('PVC only')

        rng = np.random.default_rng(2309)
        for m, n in [(1, 33), (63, 256), (129, 1025)]:
            with self.subTest(m=m, n=n):
                metric = ExchangeMetric()
                metric.n = metric.cart = n
                metric.pitch = ld = (n+31)//32*32 + 64
                mr, nb = (m+31)//32, (n+31)//32
                nk = nb*4
                u = np.triu(rng.normal(size=(n, n)))
                u *= np.exp2(-rng.uniform(0, 30, size=(nk, 1)).repeat(8, axis=0)[:n])
                x = rng.normal(size=(m, n))
                x *= np.exp2(-rng.uniform(0, 37, size=(mr, 1)).repeat(32, axis=0)[:m])
                up = cp.asarray(u)
                metric.inverse = cp.empty((ld, ld), dtype=np.float64)
                metric.bounds = cp.empty((nb, nk), dtype=np.float64)
                rc = _library().exchange_pack_inverse(
                    _pointer(up), _pointer(metric.inverse), _pointer(metric.bounds), n, ld)
                self.assertEqual(rc, 0)
                perm = rng.permutation(n).astype(np.int32)
                metric.perm = cp.asarray(perm)
                metric.index = cp.asarray(perm[None, :].copy())
                metric.weight = cp.ones((1, n), dtype=np.float64)
                metric.panel = cp.empty((mr*32, ld), dtype=np.float64)
                metric.peak = cp.empty((mr*4, ld), dtype=np.float64)
                metric.flags = cp.empty((mr, ld//8), dtype=np.float64)
                metric.mask = cp.empty((mr, nb, (nk+31)//32), dtype=np.uint32)
                metric.kernel = _library().exchange_project
                out = cp.full((m+1, n), 17., dtype=np.float64)
                y = metric.project(cp.asarray(x), out).get()
                xx = np.pad(abs(x), ((0, mr*32-m), (0, nb*32-n)))
                uu = np.pad(abs(u), ((0, nb*32-n), (0, nb*32-n)))
                top = xx.reshape(mr, 32, nk, 8).max(axis=(1, 3))
                norm = uu.reshape(nk, 8, nb, 32).sum(axis=1).max(axis=2)
                bits = np.unpackbits(metric.mask.get().view(np.uint8), axis=2, bitorder='little')
                on = top[:, None, :] * norm.T[None, :, :] > 1.25e-9
                np.testing.assert_array_equal(bits[:, :, :nk], on)
                self.assertFalse(bits[:, :, nk:].any())
                np.testing.assert_array_equal(out[-1].get(), 17.)
                np.testing.assert_allclose(y, x @ u, atol=((n+7)//8)*1.25e-9, rtol=1.e-12)

                # Exercise the second entry point independently. The original
                # kernel still obeys the per-slice mask checked above.
                metric.kernel = _library().exchange_project_bounded
                value = metric.project(cp.asarray(x), out).get()
                bits = np.unpackbits(metric.mask.get().view(np.uint8), axis=2, bitorder='little')
                used = np.minimum(4*(np.arange(nb)+1), (n+7)//8)
                products = top[:, None, :] * norm.T[None, :, :]
                budget = 1.25e-9 * used[None, :]
                expected = on.copy()
                for ratio in (8., 48., 192.):
                    tiny = products <= ratio*1.25e-9
                    total = np.where(tiny, products, 0.).sum(axis=2)
                    accept = total <= budget * (1.-1.e-10)
                    expected[accept] = ~tiny[accept]
                actual = bits[:, :, :nk].astype(bool)
                np.testing.assert_array_equal(actual, expected)
                self.assertFalse(bits[:, :, nk:].any())
                omitted = np.where(actual, 0., products).sum(axis=2)
                self.assertTrue((omitted <= budget * (1.+1.e-12)).all())
                np.testing.assert_allclose(value, x @ u, atol=((n+7)//8)*1.25e-9, rtol=1.e-12)
                np.testing.assert_array_equal(out[-1].get(), 17.)

    def test_auxiliary_transform(self):
        from pyscf import gto
        from pyscf.df import addons
        from gpu4pyscf.df.df import _auxiliary_columns, _apply_auxiliary_columns
        from gpu4pyscf.gto.mole import SortedMole

        rng = np.random.default_rng(875)
        for cart in (False, True):
            mol = gto.M(atom='O 0 0 0; H 0 0 1; H 1 0 0', basis='def2-tzvpd',
                        verbose=0, cart=cart)
            aux = SortedMole.from_mol(addons.make_auxmol(mol, 'def2-universal-jkfit'))
            plan = _auxiliary_columns(aux)
            self.assertIsNotNone(plan)
            n = aux.mol.nao
            buf = cp.zeros((25, n + 7))
            for size in (25, 16, 3):
                x = cp.asarray(rng.normal(size=(size, aux.nao)))
                ref = aux.mat_dot_C(x).get()
                y = _apply_auxiliary_columns(plan, x, buf).get()
                np.testing.assert_allclose(y[:, :n], ref, atol=2e-14, rtol=2e-14)
                np.testing.assert_array_equal(y[:, n:], 0.)

    def test_aligned_triangular_product(self):
        from gpu4pyscf.df.df import _trgemm_p8
        rng = np.random.default_rng(3)
        x = rng.normal(size=(23, 1033))
        tri = np.triu(rng.normal(size=(1033, 1033)))
        a = cp.zeros((1088, 1088))
        b = cp.zeros((23, 1088))
        a[:1033, :1033] = cp.asarray(tri)
        b[:, :1033] = cp.asarray(x)
        dest = cp.empty(x.shape)
        actual = _trgemm_p8(a, b, dest, nout=1033)
        np.testing.assert_allclose(actual.get(), x @ tri, atol=1e-11)

    def test_in_place_triangular_product(self):
        from gpu4pyscf.df.df import _whiten_in_place
        rng = np.random.default_rng(291)
        trmm = cp.cuda.cublas._onemkl().onemkl_dtrmm_lower
        for rows, n in ((127, 711), (733, 541), (32768 + 17, 63),
                        (511, 1024), (512, 1025), (523, 1692)):
            x = rng.standard_normal((rows, n))
            a = np.triu(rng.standard_normal((n, n)))
            v = cp.asarray(x)
            result = _whiten_in_place(cp.asarray(a), v, trmm)
            if rows >= 512:
                self.assertIs(result, v)
            np.testing.assert_allclose(result.get(), x @ a, atol=1e-11, rtol=1e-12)

    def test_padded_eigenproblem(self):
        from gpu4pyscf.dft._omol25_scf import _checked_eigh
        rng = np.random.default_rng(37)
        h = rng.normal(size=(428, 428))
        a = (h.T @ h) - 300.*np.eye(len(h))
        w, v = _checked_eigh(cp.asarray(a))
        w, v = w.get(), v.get()
        np.testing.assert_allclose(w, np.linalg.eigvalsh(a), atol=1e-9)
        np.testing.assert_allclose(v.T @ v, np.eye(len(a)), atol=1e-10)
        np.testing.assert_allclose(a @ v, v * w, atol=1e-9)

    def test_compact_fine_grid(self):
        """Only the private L3 grid requests the new permutation."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid, omol25

        class Observed(Exception):
            pass

        def build(grid):
            grids.append((grid.level, getattr(grid, '_centered_block', None)))
            self.assertFalse(hasattr(grid, '_spatial_block'))
            self.assertFalse(hasattr(grid, '_rks_block_size'))
            if grid.level == 1 or stop_early:
                raise Observed
            return grid

        for n, q, devices, block, options, target in (
                (24, 0, 1, 16384, {}, 16384),
                (24, -2, 1, 16384, {}, 16384),
                (40, 2, 1, 16384, {}, 16384),
                (20, 0, 1, 16384, {}, None),
                (44, 0, 1, 16384, {}, None),
                (24, 0, 2, 16384, {}, None),
                (24, 0, 1, 8192, {}, None),
                (24, 0, 1, 16384, dict(cderi_dtype=np.float64), None),
                (24, 0, 1, 16384, dict(grid_response=True), None),
                (24, 0, 1, 16384, dict(dm0=object()), None),
                (24, 0, 1, 16384, dict(coarse_grid_level=None), None),
                (24, 0, 1, 16384, dict(fine_grid_level=4), None),
                (24, 0, 1, 16384, dict(nlc_grid_level=2), None)):
            mol = gto.M(atom=[('C', (2.*i, 0., 0.)) for i in range(n)],
                        charge=q, basis='def2-tzvpd', verbose=0)
            grids = []
            stop_early = bool(options)
            with (self.subTest(nao=mol.nao, charge=q, devices=devices,
                               block=block, options=options),
                  patch.object(numint, 'num_devices', devices),
                  patch.object(numint, 'MIN_BLK_SIZE', block),
                  patch.object(gen_grid.Grids, 'build', build),
                  patch.object(omol25.gpu_qmmm, '_PointChargeIntegrals', return_value=object())):
                with self.assertRaises(Observed):
                    omol25.evaluate_omol25(mol, **options)
                expected = [(options.get('fine_grid_level', 3), target)]
                if not stop_early:
                    expected.extend([(0, None), (1, None)])
                self.assertEqual(grids, expected)

    def test_compact_grid_fallback(self):
        """A declined centered order returns to the original atomic grouping."""
        from unittest.mock import patch
        from gpu4pyscf.dft import gen_grid
        from gpu4pyscf.lib import cupy_helper

        grid = SimpleNamespace(coords=cp.asarray(np.zeros((16640, 3))), _centered_block=16384)
        mol = SimpleNamespace(natm=2, atom_coords=lambda: np.eye(2, 3))
        order = gen_grid._spatial_order
        old = SimpleNamespace(GDFT_grid_order_bytes=None, GDFT_grid_order=None)
        with patch.object(gen_grid, 'libgdft', old):
            self.assertIsNone(order(grid, mol))
        old.GDFT_grid_center_keys = None
        with patch.object(gen_grid, 'libgdft', old):
            with patch.object(cupy_helper, 'get_avail_mem', return_value=0):
                self.assertIsNone(order(grid, mol))
            with (patch.object(cupy_helper, 'get_avail_mem', return_value=1 << 35),
                  patch.object(cp, 'empty', side_effect=MemoryError) as alloc):
                self.assertIsNone(order(grid, mol))
                self.assertTrue(alloc.called)
                alloc.side_effect = RuntimeError('unexpected device error')
                with self.assertRaisesRegex(RuntimeError, 'unexpected device error'):
                    order(grid, mol)
        self.assertFalse(hasattr(grid, '_spatial_block'))
        self.assertFalse(hasattr(grid, '_rks_block_size'))

    def test_counterfactual_grid_layout(self):
        """Shared grids should use the same layout through the entire batch."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid, numint, omol25, _omol25_scf

        if not hasattr(gen_grid.libgdft, 'GDFT_grid_order'):
            self.skipTest('Spatial ordering unavailable')
        basis = 'def2-tzvpd'
        width = gto.M(atom='C 0 0 0', basis=basis, verbose=0).nao
        count = (3136 + width - 1) // width
        mol = gto.M(atom=[('C', (2. * i, 0., 0.)) for i in range(count)],
                    basis=basis, verbose=0)
        self.assertTrue(3072 <= mol.nao <= 4096)

        class Observed(Exception):
            pass

        def build(grid):
            grids.append((grid.level, getattr(grid, '_spatial_block', None),
                          getattr(grid, '_centered_block', None)))
            if grid.level == 1:
                raise Observed
            return grid

        centered = [(3, 4096, 4096), (0, 4096, 4096), (1, 16384, 4096)]
        ordinary = [(l, None, None) for l in (3, 0, 1)]
        for devices, options, expected in ((1, {}, centered),
                                           (2, {}, ordinary),
                                           (1, dict(grid_response=True), ordinary),
                                           (1, dict(cderi_dtype=np.float64), ordinary),
                                           (1, dict(conv_tol_grad=1.e-5), ordinary)):
            grids = []
            with (self.subTest(devices=devices, options=options),
                  patch.object(numint, 'num_devices', devices),
                  patch.object(gen_grid.Grids, 'build', build),
                  patch.object(omol25.gpu_qmmm, '_PointChargeIntegrals', return_value=object()),
                  patch.object(_omol25_scf.OverlapSolve, 'start') as start):
                with self.assertRaises(Observed):
                    omol25.evaluate_omol25_counterfactuals(mol, [None, None], **options)
                start.assert_not_called()
                self.assertEqual(grids, expected)

    def test_overlap_setup_cleanup(self):
        """Charge or grid setup may fail before the first SCF update."""
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft import omol25, gen_grid, _omol25_scf

        # Only metadata is used. No integral arrays or large solve are needed.
        basis = 'def2-tzvpd'
        width = gto.M(atom='C 0 0 0', basis=basis, verbose=0).nao
        count = (3136 + width - 1) // width
        mol = gto.M(atom=[('C', (2. * i, 0., 0.)) for i in range(count)],
                    basis=basis, verbose=0)
        self.assertTrue(3072 <= mol.nao <= 4096)
        coords = np.zeros((128, 3))
        coords[:, 1] = np.arange(128) + 2.
        steps = ['mm', 'nuclear', 'grid3', 'grid0', 'grid1']

        class SetupFailed(RuntimeError):
            pass

        def observe(label):
            events.append(label)
            if label == fail:
                raise SetupFailed(label)

        def plan(molecule, charges, previous=None):
            self.assertIs(molecule, mol)
            self.assertIsNone(previous)
            observe('nuclear' if charges is mol else 'mm')
            return object()

        def build(grid):
            observe('grid' + str(grid.level))
            return grid

        def start(pending):
            self.assertIsNone(pending.handle)
            pending.handle = 1
            observe('start')

        def finish(pending):
            self.assertEqual(pending.handle, 1)
            pending.handle = None
            observe('join')

        solver = _omol25_scf.OverlapSolve
        with (patch.object(omol25.gpu_qmmm, '_PointChargeIntegrals', plan),
              patch.object(gen_grid.Grids, 'build', build),
              patch.object(omol25.gpu_rks.RKS, 'get_ovlp', lambda mf: cp.eye(1)),
              patch.object(solver, 'start', start),
              patch.object(solver, 'finish', finish)):
            for enough in (True, False):
                free = 64 << 30 if enough else 1 << 30
                for i, fail in enumerate(steps):
                    with self.subTest(fail=fail, enough=enough):
                        events = []
                        with patch.object(cp.cuda.runtime, 'memGetInfo', return_value=(free, 64 << 30)):
                            with self.assertRaisesRegex(SetupFailed, fail):
                                omol25.evaluate_omol25(mol, coords, np.ones(128))
                        expected = steps[:i+1]
                        if enough:
                            expected = ['start', *expected, 'join']
                        self.assertEqual(events, expected)

    def test_overlap_staging(self):
        from unittest.mock import patch
        from pyscf import gto
        from gpu4pyscf.dft import rks
        from gpu4pyscf.dft._omol25_scf import OverlapSolve
        from gpu4pyscf.lib.onemkl_lapack import libonemkl as lib

        rng = np.random.default_rng(1293)
        raw = rng.normal(size=(67, 67))
        source = cp.asarray(raw)
        v = OverlapSolve._private_copy(source, cp.cuda.get_current_stream().ptr)
        np.testing.assert_array_equal(v.get(), (raw + raw.T) * .5)
        np.testing.assert_array_equal(source.get(), raw)

        mol = gto.M(atom='C 0 0 0; C 2 0 0', basis='def2-tzvpd', verbose=0)
        mf = rks.RKS(mol)
        ref = mf.get_ovlp().get()
        n = mol.nao
        self.assertLess(n, 128)
        with patch.object(mf, 'get_ovlp', return_value=None):
            self.assertIsNone(OverlapSolve.stage(mf))
        with patch.object(lib, 'onemkl_dsyevd_workspace', return_value=n*n-1):
            self.assertIsNone(OverlapSolve.stage(mf))
        with (patch.object(lib, 'onemkl_dsyevd_workspace', return_value=4*n*n),
              patch.object(lib, 'onemkl_dsyevd_start', return_value=7) as submit,
              patch.object(lib, 'onemkl_dsyevd_finish', return_value=0) as join):
            with patch.object(cp, 'empty', side_effect=MemoryError):
                self.assertIsNone(OverlapSolve.stage(mf))
            for kind in ('enough', 'tight', 'allocation', 'changed'):
                with self.subTest(kind=kind):
                    submit.reset_mock()
                    join.reset_mock()
                    job = OverlapSolve.stage(mf)
                    q, work = job._staged
                    np.testing.assert_allclose(job.s.get(), ref, atol=1.e-13, rtol=1.e-13)
                    if kind == 'changed':
                        job._staged = (q + 1, work)
                    if kind == 'allocation':
                        with patch.object(cp, 'empty', side_effect=MemoryError):
                            self.assertFalse(job.start_for_setup(0))
                        submit.assert_not_called()
                    else:
                        self.assertEqual(job.start_for_setup(1 << 60 if kind == 'tight' else 0),
                                         kind != 'tight')
                        submit.assert_called_once()
                        ptr = submit.call_args.args[3].value
                        self.assertEqual(ptr == work.data.ptr, kind != 'changed')
                    self.assertIsNone(job._staged)
                    if kind in ('tight', 'allocation'):
                        self.assertIsNone(job.handle)
                        self.assertIsNone(job.scratch)
                        self.assertEqual(join.call_count, int(kind == 'tight'))
                        job.start()
                        self.assertIsNot(job.scratch, work)
                    self.assertTrue(job.finish())
                    self.assertFalse(job.finish())
                    self.assertEqual(join.call_count, 1 + int(kind == 'tight'))
                    np.testing.assert_allclose(job.s.get(), ref, atol=1.e-13, rtol=1.e-13)

    def test_overlap_prefetch(self):
        from gpu4pyscf.dft._omol25_scf import OverlapSolve
        from unittest.mock import patch
        rng = np.random.default_rng(404)
        n = 135
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        for size in (n, 128):
            # One vector must be removed using the usual overlap threshold.
            rot, _ = np.linalg.qr(q[:size, :size])
            s = (rot * np.geomspace(1.e-4, 2., size)) @ rot.T
            s -= (1.e-4 - 5.e-8) * np.outer(rot[:, 0], rot[:, 0])
            a = cp.asarray(s)
            job = OverlapSolve(a)
            job.start()
            try:
                self.assertIsNotNone(job.handle)
                with self.assertRaises(RuntimeError):
                    job.start()
                b = a @ a
                with patch('gpu4pyscf.dft._omol25_scf._checked_eigh',
                           side_effect=AssertionError('unexpected fallback')):
                    x = job(a)
            finally:
                job.finish()
            self.assertIsNone(job.handle)
            self.assertEqual(x.shape, (size, size-1))
            np.testing.assert_array_equal(a.get(), s)
            np.testing.assert_allclose(b.get(), s @ s, atol=1.e-12)
            np.testing.assert_allclose((x.T @ a @ x).get(), np.eye(size-1), atol=1.e-9)

    def test_exchange_during_first_fock(self):
        from contextlib import contextmanager
        from unittest.mock import patch
        from gpu4pyscf.dft import _omol25_scf as solver
        from gpu4pyscf.lib.rys import _check_rsh_factors

        a = cp.diag(cp.arange(1., 129.))
        params = dict(omega=.3, lr_factor=1., sr_factor=.15)
        mol = SimpleNamespace()
        expected = _check_rsh_factors(mol, **params)
        self.assertLess(expected[0], 0)
        mf = SimpleNamespace(get_k=None, get_ovlp=lambda: cp.eye(len(a)))
        fit = SimpleNamespace(_cderi=None)
        calls = []

        @contextmanager
        def context(*key):
            self.assertEqual(key, expected)
            yield fit

        def build(*, omega, lr_factor, sr_factor):
            calls.append((omega, lr_factor, sr_factor))

        df = SimpleNamespace(mol=mol, range_coulomb=context)
        fit.build = build
        free = 64 << 30
        solver_obj = solver.CoarseExchange(mf, dict(cyc=1, fine=False))
        with patch.object(cp.cuda.runtime, 'memGetInfo', return_value=(free, free)):
            solver_obj(mol, a, 1, **params)
            w, v = solver_obj.first_fock(a, df=df)
            self.assertEqual(calls, [expected])
            self.assertTrue(solver._valid_eigenpairs(a, w, v))
            # Repeated full diagonalizations must not schedule a second fit.
            solver_obj.first_fock(a, df=df)
            self.assertEqual(calls, [expected])

            # An exception during the build still joins the private solve
            # before any of the arrays can be released.
            solver_obj(mol, a, 1, **params)
            job = solver.OverlapSolve(a)
            with patch.object(solver, 'OverlapSolve', return_value=job), \
                    patch.object(fit, 'build', side_effect=RuntimeError('test fit')):
                with self.assertRaisesRegex(RuntimeError, 'test fit'):
                    solver_obj.first_fock(a, df=df)
            self.assertIsNone(job.handle)
        with patch.object(cp.cuda.runtime, 'memGetInfo', return_value=(1 << 20, free)):
            solver_obj(mol, a, 1, **params)
            w, v = solver_obj.first_fock(a, df=df)
            self.assertEqual(calls, [expected])
            self.assertTrue(solver._valid_eigenpairs(a, w, v))


    def test_concurrent_fock_padding(self):
        from gpu4pyscf.dft import _omol25_scf as solver
        size = solver._async_eigh_size
        for n in (127, 128, 129, 2047, 2048, 3071, 3072, 3073, 3363, 3456,
                  3584, 4095, 4096, 4097, 6144, 6145):
            old = (n + 127) // 128 * 128 if 128 <= n < 2048 else n
            self.assertEqual(size(n), old)
            target = (n + 255) // 256 * 256 if 3072 <= n <= 6144 else old
            self.assertEqual(size(n, exchange=True), target)
        # Include a negative eigenvalue and an off-diagonal block that
        # puts the spectral radius above the largest diagonal entry.
        a = cp.asarray(np.array([[2., 3., 0.], [3., -1., 0.], [0., 0., 1.]]))
        extended = solver._extend_symmetric(a, 256)
        w, v = cp.linalg.eigh(extended)
        self.assertTrue(solver._valid_eigenpairs(a, w[:3], v[:3, :3], overlap=True))
        self.assertGreater(float(w[3]), float(cp.max(cp.abs(w[:3]))))
        self.assertFalse(solver._valid_eigenpairs(a, w[:3], 1.001*v[:3, :3], overlap=True))

    def test_overlap_recovery(self):
        from unittest.mock import patch
        from gpu4pyscf.dft import _omol25_scf as solver
        a = cp.diag(cp.arange(1., 129.))
        job = solver.OverlapSolve(a)
        job.start()
        try:
            saved = job.finish

            def bad_result():
                if saved():
                    job.v.fill(0.)
                    return True
                return False

            with patch.object(job, 'finish', bad_result), \
                    patch.object(solver, '_checked_eigh', wraps=solver._checked_eigh) as retry:
                x = job(a)
                retry.assert_called_once()
        finally:
            job.finish()
        np.testing.assert_allclose((x.T @ a @ x).get(), np.eye(len(a)), atol=1.e-10)

    def test_packed_fock_solver(self):
        from unittest.mock import patch
        from gpu4pyscf.dft._omol25_scf import _checked_fock, _host_eigh

        # Use a non-square orthogonalizer and clustered eigenvalues.
        rng = np.random.default_rng(732)
        q = np.linalg.qr(rng.normal(size=(177, 177)))[0]
        x = cp.asarray(q[:, :153])
        levels = np.linspace(-5., 4., 177)
        levels[32:35] = levels[32]
        h = cp.asarray((q * levels) @ q.T)
        e, v = _checked_fock(h, None, x=x, solver=_host_eigh)
        np.testing.assert_allclose(e.get(), levels[:153], atol=2.e-12)
        self.assertLess(float(cp.linalg.norm(h @ v - v * e)), 1.e-10)
        self.assertLess(float(cp.linalg.norm(v.T @ v - cp.eye(len(e)))), 1.e-10)

        # A successful status alone cannot establish orthogonality.
        bad = (np.zeros(153), np.zeros((153, 153)))
        with patch('scipy.linalg.eigh', return_value=bad):
            e, v = _host_eigh(x.T @ h @ x)
        np.testing.assert_allclose(e.get(), levels[:153], atol=2.e-10)
        self.assertLess(float(cp.linalg.norm(v.T @ v - cp.eye(len(e)))), 1.e-8)

    def test_eigensolver_retry(self):
        from unittest.mock import patch
        from gpu4pyscf.dft import _omol25_scf as solver
        solve = solver._padded_eigh
        attempts = []

        def faulty(a, size):
            attempts.append(size)
            if len(attempts) == 1:
                return cp.zeros(len(a)), cp.zeros_like(a)
            return solve(a, size)

        a = cp.diag(cp.arange(1., 17.))
        with patch.object(solver, '_padded_eigh', faulty):
            w, _ = solver._checked_eigh(a)
        self.assertEqual(len(attempts), 2)
        self.assertGreater(attempts[1], attempts[0])
        np.testing.assert_allclose(w.get(), np.arange(1., 17.))

    def test_mgga_signed_tau(self):
        """The high/low cross term must include the sign on both sides."""
        # An odd row length exercises the scalar path. The other two
        # include a tail of fewer than four AO rows and a partial group.
        for ng in (259, 260, 1024):
            with self.subTest(ngrids=ng):
                self._check_signed_tau(ng)

    def _check_signed_tau(self, ng):
        import ctypes
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        rng = np.random.default_rng(721)
        n = 23
        ao = rng.standard_normal((4, n, ng))
        w = rng.standard_normal((5, ng))
        w[4, ::9] = 0.
        x, weight = cp.asarray(ao), cp.asarray(w)
        ah, al, bh = [cp.empty(ao.shape, dtype=np.uint16) for _ in range(3)]
        bl = cp.empty((n, ng), dtype=np.uint16)
        err = libdpnp_helper.mgga_bf16_pair(
            *(ctypes.c_void_p(z.data.ptr) for z in (bh, bl, ah, al, x, weight)),
            ctypes.c_int(n), ctypes.c_int(ng),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        self.assertEqual(err, 0)

        def expand(bits):
            return (bits.get().astype(np.uint32) << 16).view(np.float32).astype(np.float64)

        a, da, b, db = map(expand, (ah, al, bh, bl))
        sign = np.where(w[4] < 0., -1., 1.)
        np.testing.assert_array_equal(b[1:], a[1:] * sign)
        full = np.einsum('xig,xg->ig', ao, w[:4])
        np.testing.assert_allclose(b[0] + db, full, rtol=2e-5, atol=1e-12)
        actual = a[0] @ b[0].T + da[0] @ b[0].T + a[0] @ db.T
        ref = ao[0] @ full.T
        for k in (1, 2, 3):
            actual += (.5 * a[k] + da[k]) @ b[k].T
            ref += .5 * (ao[k] * w[4]) @ ao[k].T
        np.testing.assert_allclose(actual + actual.T, ref + ref.T, rtol=2e-5, atol=2e-3)

    def test_projected_spin_gradients(self):
        """Two distinct spin projectors against full AO gradients on the same grid."""
        from pyscf import gto
        from gpu4pyscf.dft import gen_grid
        from gpu4pyscf.grad import rks, uks
        from gpu4pyscf.lib.cupy_helper import tag_array

        mol = gto.M(atom='O 0 0 0; H 1 0 0', spin=1, basis='def2-tzvpd', verbose=0)
        grids = gen_grid.Grids(mol)
        grids.level = 1
        grids.build()
        rng = np.random.default_rng(1827)
        n = mol.nao
        s = np.linalg.cholesky(mol.intor_symmetric('int1e_ovlp'))
        q = np.linalg.qr(rng.normal(size=(2, n, n)))[0]
        c = np.linalg.solve(s.T, q)
        occ = (np.arange(n) < np.asarray(mol.nelec)[:, None]).astype(np.float64)
        dm = tag_array(cp.asarray((c * occ[:, None]) @ c.transpose(0, 2, 1)),
                       mo_coeff=cp.asarray(c), mo_occ=cp.asarray(occ))
        ni = numint.NumInt()
        args = mol, grids, 'wb97m-v', dm
        self.assertIsNone(uks._occupied_gradient(ni, *args))
        ref = uks.get_exc(ni, *args)[1]
        ref_nlc = rks.get_nlc_exc(ni, *args)[1]
        ni._spin_wb97mv = True
        projected = uks._occupied_gradient(ni, *args)
        self.assertIsNotNone(projected)
        np.testing.assert_allclose(projected[1], ref, rtol=2e-9, atol=2e-9)
        nlc = rks.get_nlc_exc(ni, *args)[1]
        np.testing.assert_allclose(nlc, ref_nlc, rtol=2e-9, atol=2e-10)

    def test_spin_wb97mv(self):
        ni = numint.NumInt()
        self.assertIsNone(numint._spin_wb97mv_kernels(ni, 'wb97m-v', None))
        ni._spin_wb97mv = True
        self.assertIsNone(numint._spin_wb97mv_kernels(ni, 'wb97m-v', .2))
        self.assertIsNone(numint._spin_wb97mv_kernels(ni, 'wb97x', .3))
        self.assertIsNotNone(numint._spin_wb97mv_kernels(ni, 'wb97m-v', None))
        rng = np.random.default_rng(477)
        n = 16385
        rho = np.empty((2, 5, n))
        for spin in rho:
            d = 10.**rng.uniform(-13., 4., n)
            spin[0] = d
            spin[1:4] = rng.normal(size=(3, n)) * d**(4/3)
            spin[4] = d**(5/3) * 10.**rng.uniform(-4., 6., n)
        # Both device and Libxc points, plus an entirely polarized block,
        # an all-device block, and a single fallback point.
        rho[0, 0, :5] = [-1.e-15, 0., 1.e-13, 2.e-10, 1.e-5]
        rho[1, 0, :5] = [1., 0., 1.e-14, .1, .1]
        polarized = rho[:, :, :37].copy()
        polarized[1] = 0.
        for block in (rho, polarized, np.ones((2, 5, 128)), polarized[:, :, :1]):
            e, v = cpu_numint.NumInt().eval_xc_eff('wb97m-v', block, deriv=1, spin=1)[:2]
            exc, vxc = ni.eval_xc_eff('wb97m-v', cp.asarray(block), deriv=1, spin=1)[:2]
            self.assertEqual(vxc.shape, block.shape)
            np.testing.assert_allclose(exc.get(), e.ravel(), atol=2e-11, rtol=2e-11)
            np.testing.assert_allclose(vxc.get(), v, atol=1e-8, rtol=1e-8)

    def test_wb97mv(self):
        rng = np.random.default_rng(13)
        # Include tails, both density cutoffs, and the kinetic energy bound.
        n = np.r_[10.**rng.uniform(-14, 5, 16385), 0., 1.e-13, 2.e-13, 2.1e-13]
        g = rng.normal(size=(3, len(n))) * n**(4/3)
        tau = n**(5/3) * 10.**rng.uniform(-4, 6, len(n))
        rho = np.vstack((n, g, tau))
        ref, pot = cpu_numint.NumInt().eval_xc_eff('wb97m-v', rho, deriv=1, spin=0)[:2]
        ni = numint.NumInt()
        self.assertIsNone(numint._device_wb97mv(ni, 'wb97m-v', None))
        ni._device_wb97mv = True
        self.assertIsNone(numint._device_wb97mv(ni, 'wb97m-v', .2))
        kernel = numint._device_wb97mv(ni, 'wb97m-v', None)
        self.assertIsNotNone(kernel)
        inp = cp.asarray(rho)
        exc, vxc = ni.eval_xc_eff('wb97m-v', inp, deriv=1, spin=0)[:2]
        np.testing.assert_allclose(exc.get(), ref.ravel(), atol=2e-11, rtol=2e-11)
        np.testing.assert_allclose(vxc.get(), pot, atol=2e-9, rtol=2e-9)
        w = rng.normal(size=len(n))
        den = cp.empty_like(exc)
        numint._eval_wb97mv(kernel, inp, exc, vxc, cp.asarray(w), den)
        pot *= w
        pot[[0, 4]] *= .5
        np.testing.assert_allclose(den.get(), n*w, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(exc.get(), ref.ravel()*n*w, atol=2e-11, rtol=2e-11)
        np.testing.assert_allclose(vxc.get(), pot, atol=2e-9, rtol=2e-9)

    def test_cderi_scale_bound(self):
        from gpu4pyscf.lib.dpnp_helper import _cderi_max

        for n in (1, 257, 1024, 4097, 2**23 + 17):
            scales = np.ones(n, dtype=np.float32)
            self.assertEqual(_cderi_max(cp.asarray(scales), True), 0.)
            scales[-1] = 2.**-13
            self.assertEqual(_cderi_max(cp.asarray(scales), True), 2.**-13)
            self.assertEqual(_cderi_max(scales, True), 2.**-13)
            scales[0] = -19.
            self.assertEqual(_cderi_max(cp.asarray(scales), False), 19.)
        values = np.arange(123, dtype=np.float32).reshape(3, 41)
        self.assertEqual(_cderi_max(cp.asarray(values)[:, ::3], False), 121.)

    def test_quantization_tail(self):
        from gpu4pyscf.lib.dpnp_helper import fill_symmetric, quantize_f64_to_i16_blk
        rng = np.random.default_rng(14)
        n, nl, pairs = 17, 39, 139
        i, j = (x[:pairs] for x in np.tril_indices(n))
        addr = cp.asarray(i*n+j, dtype=np.int32)
        vals = rng.normal(size=(pairs, nl))
        vals[12:16] = 0.
        src = cp.asarray(vals)
        for groups in (1, 4, 16):
            q = cp.empty((nl, pairs), dtype=np.int16)
            scales = cp.empty((nl, 3*groups), dtype=np.float32)
            quantize_f64_to_i16_blk(q, scales, src, 0, nl, 0, 3, 0)
            out = fill_symmetric(q.T, addr, n, 0, nl, scales=scales).get()
            width = 64 // groups
            padded = np.pad(vals, ((0, 192-pairs), (0, 0)))
            maxima = np.max(np.abs(padded.reshape(-1, width, nl)), axis=1)
            scale = np.where(maxima > 0., maxima / 32767, 1.).astype(np.float32)
            np.testing.assert_array_equal(scales.get(), scale.T)
            sc = scale.repeat(width, axis=0)[:pairs].astype(float)
            target = np.rint(vals/sc).clip(-32767, 32767)*sc
            np.testing.assert_allclose(out[i, j], target, atol=2e-12)
            np.testing.assert_array_equal(out[j, i], out[i, j])

    def test_restricted_energy_traces(self):
        from gpu4pyscf.dft._omol25_scf import PotentialEnergy

        kernel = getattr(cp.cuda.cublas._onemkl(), 'rks_assemble', None)
        if kernel is None:
            self.skipTest('Requires the PVC energy kernel')
        n = 73
        mf = SimpleNamespace(mol=SimpleNamespace(nao=n), scf_summary={},
                             energy_elec=lambda *args: 'fallback')
        rng = np.random.default_rng(817)
        d, j, k, v, core = rng.normal(size=(5, n, n))
        one = np.sum(core * d.T)
        coul = .5 * np.sum(j * d.T)
        exx = -.25 * np.sum(k * d.T)
        for flags in range(32):
            plan = PotentialEnergy(mf, kernel)
            dm, vj, vk, xc, h = [cp.asarray(a, order='F' if flags & (1 << i) else 'C')
                                for i, a in enumerate((d, j, k, v, core))]
            # No core matrix on the first call.
            v0 = plan.assemble(dm, vj, vk, xc.copy(), 1., -.2)
            self.assertAlmostEqual(v0.ecoul, coul, 10)
            self.assertAlmostEqual(v0.exx, exx, 10)
            self.assertEqual(plan.energy(dm, h, v0), 'fallback')
            vhf = plan.assemble(dm, vj, vk, xc, 1., -.2)
            np.testing.assert_allclose(vhf.get(), v + (j - .5*k), atol=3.e-14)
            np.testing.assert_allclose(plan.energy(dm, h, vhf),
                                       [one + coul + 1. + exx, coul + 1. + exx], atol=1.e-11)
            self.assertAlmostEqual(mf.scf_summary['e1'], one, 10)
            self.assertAlmostEqual(mf.scf_summary['exx'], exx, 10)
            self.assertEqual(mf.scf_summary['enlc'], -.2)
            self.assertEqual(plan.energy(dm, h, vhf), 'fallback')
            self.assertIsNone(plan.assemble(dm, vj, vk, dm, 1., -.2))
            self.assertIsNone(plan.assemble(dm, vj, vk, xc[:, ::2], 1., -.2))
            vhf = plan.assemble(dm, vj, vk, xc, 1., -.2)
            self.assertEqual(plan.energy(dm.copy(), h, vhf), 'fallback')
            vhf = plan.assemble(dm, vj, vk, xc, 1., -.2)
            self.assertEqual(plan.energy(dm, h.copy(), vhf), 'fallback')
            vhf = plan.assemble(dm, vj, vk, xc, 1., -.2)
            self.assertEqual(plan.energy(dm, h, v0), 'fallback')


    def test_split_occupied_fit(self):
        from gpu4pyscf.df import _sparse_exchange as sx
        from gpu4pyscf.lib.dpnp_helper import split_to_fp16_pair

        if not sx._supported() or not hasattr(sx.libdpnp_helper, 'spk_occupied_fit'):
            self.skipTest('Requires the PVC occupied fit kernel')
        rng = np.random.default_rng(4831)
        n, occ = 3073, 32
        c = rng.standard_normal((n, occ)).astype(np.float32) / 32
        ch = tuple(cp.empty(c.shape, dtype=np.uint16) for _ in range(2))
        split_to_fp16_pair(cp.asarray(c), *ch, pre_scale=1024.)
        r = tuple(cp.empty((n, occ, 64), dtype=np.uint16) for _ in range(2))
        temp = cp.empty(r[0].shape, dtype=np.float32)
        work = cp.empty((occ, occ * 64), dtype=np.float32)
        out = cp.full((96, occ, occ), -71., dtype=np.float32)
        args = ch, r, temp, work, out[1:-1], 2.**-25
        self.assertIsNone(sx.SplitOccupiedFit.plan(ch, r, temp, temp, *args[4:]))
        self.assertIsNone(sx.SplitOccupiedFit.plan(ch, (r[1], r[1]), *args[2:]))
        self.assertIsNone(sx.SplitOccupiedFit.plan(*args[:-1], np.nan))
        self.assertIsNone(sx.SplitOccupiedFit.plan(ch, r, temp[:-1], *args[3:]))
        fit = sx.SplitOccupiedFit.plan(*args)
        self.assertIsNotNone(fit)
        with self.assertRaises(ValueError):
            fit.apply(*r, 0, 65)
        with self.assertRaises(RuntimeError):
            fit.apply(r[1], r[0], 0, 1)

        for start, stop in ((0, 64), (64, 93), (93, 94)):
            # Symmetric signed rank-one auxiliary slices. Reference all
            # entries, including a non-aligned last AO and a single slice.
            a = rng.standard_normal((n, 64)) / 64.
            a[::5] = 0.
            z = c.astype(float).T @ a
            sign = np.where(np.arange(64) % 2, 1., -1.)
            proj = ((a * sign)[:, None, :] * z[None]).astype(np.float32)
            split_to_fp16_pair(cp.asarray(proj), *r, pre_scale=32768.)
            work.fill(np.nan)
            fit.apply(*r, start, stop)
            want = np.einsum('ik,jk,k->kij', z, z, sign)
            got = out[start+1:stop+1].get()
            np.testing.assert_allclose(got, want[:stop-start], rtol=2.e-5, atol=4.e-8)
            np.testing.assert_array_equal(got[:, :16, 16:], got[:, 16:, :16].transpose(0, 2, 1))
        np.testing.assert_array_equal(out[0].get(), -71.)
        np.testing.assert_array_equal(out[-1].get(), -71.)

    def test_occupied_panel_projection(self):
        from gpu4pyscf.df._sparse_exchange import project_occupied

        rng = np.random.default_rng(815)
        for n, m in ((37, 4), (129, 23), (256, 48)):
            a = rng.normal(size=(n, m, 64)).astype(np.float32)
            c = rng.normal(size=(n, m)).astype(np.float32)
            ref = np.einsum('ikL,il->Lkl', a.astype(float), c.astype(float))
            work = None
            for size in (64, 61, 1):
                out = cp.full((66, m, m), -77., dtype=np.float32)
                buf = project_occupied(cp.asarray(a), cp.asarray(c), out[1:1+size], work)
                if work is not None:
                    self.assertIs(work, buf)
                work = buf
                got = out.get()
                np.testing.assert_allclose(got[1:1+size], ref[:size], rtol=2.e-6, atol=5.e-5)
                np.testing.assert_array_equal(got[0], -77.)
                np.testing.assert_array_equal(got[size+1:], -77.)

    def test_four_pair_scales_with_offsets(self):
        from gpu4pyscf.lib.dpnp_helper import quantize_f64_to_i16_blk

        rng = np.random.default_rng(811)
        for n in (65, 124, 128, 259):
            rows = 33
            values = rng.normal(size=(n-64, rows))
            values[8:12] = 0.
            src = cp.asarray(np.pad(values, ((3, 0), (5, 2))))
            blocks = (n + 63) // 64
            storage = cp.full(rows*n + 2, -32768, dtype=np.int16)
            q = storage[1:-1].reshape(rows, n)
            scales = cp.full((rows, 16*blocks), -2., dtype=np.float32)
            quantize_f64_to_i16_blk(q, scales, src, 5, rows, 1, blocks-1, 3)
            a = np.pad(values, ((0, blocks*64 - n), (0, 0)))
            mx = np.max(np.abs(a.reshape(-1, 4, rows)), axis=1)
            factor = np.where(mx > 0, mx / 32767., 1.).astype(np.float32)
            x = values / factor.repeat(4, axis=0)[:len(values)]
            target = np.copysign(np.floor(np.abs(x) + .5), x).clip(-32767, 32767)
            np.testing.assert_array_equal(q.get()[:, 64:], target.T)
            np.testing.assert_array_equal(q.get()[:, :64], -32768)
            np.testing.assert_array_equal(storage.get()[[0, -1]], -32768)
            np.testing.assert_array_equal(scales.get()[:, :16], -2.)
            np.testing.assert_array_equal(scales.get()[:, 16:], factor.T)


    def test_exchange_panel_pack(self):
        """Packed values, scales and every partial block match the general path."""
        from gpu4pyscf.df.df import _pack_auxiliary_block
        from gpu4pyscf.df._exchange_metric import ExchangeMetric, _library
        from gpu4pyscf.df._sparse_exchange import _supported

        if not _supported() or not hasattr(_library(), 'exchange_pack_panel'):
            self.skipTest('PVC exchange pack unavailable')
        rng = np.random.default_rng(918)
        metric = ExchangeMetric()
        for n, ends in ((7, [1, 3, 4, 16, 61, 63]), (32, [64, 192]),
                        (33, [3, 9, 66, 111, 119, 128, 129, 257, 277]),
                        (137, [1, 4, 132, 141, 261])):
            total = ends[-1]
            metric.n = n
            x = rng.normal(size=(total, n))
            x *= np.exp2(rng.integers(-34, 31, size=x.shape))
            x[:, :2] = 0.
            x[:4, -1] = [32767., .5, -1.5, 32766.5]
            v = cp.asarray(x)
            q = cp.full((n, total), -32768, dtype=np.int16)
            s = cp.full((n, 16*((total+63)//64)), -1., dtype=np.float32)
            tail = cp.full((64, n), np.nan)
            ref, sc, carry = q.copy(), s.copy(), tail.copy()
            metric.active = False
            self.assertFalse(metric.pack(q, s, tail, v, 0))
            metric.active = True
            self.assertFalse(metric.pack(q, s, tail[:-1], v, 0))
            self.assertFalse(metric.pack(q, s[:, :-1], tail, v, 0))
            self.assertFalse(metric.pack(q, s, tail, v, 1))
            first = 0
            for end in ends:
                _pack_auxiliary_block(ref, sc, carry, v[first:end], first)
                self.assertTrue(metric.pack(q, s, tail, v[first:end], first))
                np.testing.assert_array_equal(q.get(), ref.get())
                np.testing.assert_array_equal(s.get(), sc.get())
                if end < total and end%64:
                    np.testing.assert_array_equal(tail[:end%64].get(), x[end-end%64:end])
                first = end

    def test_quantization_panel_boundaries(self):
        from gpu4pyscf.df.df import _pack_auxiliary_block
        from gpu4pyscf.lib.dpnp_helper import quantize_f64_to_i16_blk

        rng = np.random.default_rng(82)
        for n, stops in ((269, [5, 11, 37, 64, 83, 246, 258, 269]),
                         (243, [1, 134, 243]), (64, [64])):
            nl = 137
            src = cp.asarray(rng.normal(size=(n, nl)))
            buf = cp.full((64, nl), np.nan)
            blocks = (n + 63) // 64
            for groups in (1, 4, 16):
                q = cp.empty((nl, n), dtype=np.int16)
                scales = cp.empty((nl, blocks*groups), dtype=np.float32)
                ref, ref_sc = cp.empty_like(q), cp.empty_like(scales)
                quantize_f64_to_i16_blk(ref, ref_sc, src, 0, nl, 0, blocks, 0)
                host = np.empty(q.shape, dtype=np.int16)
                host_scales = np.empty(scales.shape, dtype=np.float32)
                host_buf = cp.full((64, nl), np.nan)
                p = 0
                for end in stops:
                    _pack_auxiliary_block(q, scales, buf, src[p:end], p)
                    _pack_auxiliary_block(host, host_scales, host_buf, src[p:end], p)
                    p = end
                np.testing.assert_array_equal(q.get(), ref.get())
                np.testing.assert_array_equal(scales.get(), ref_sc.get())
                np.testing.assert_array_equal(host, ref.get())
                np.testing.assert_array_equal(host_scales, ref_sc.get())

    def test_host_backed_integrals(self):
        """Force the spill path, including a short final auxiliary slice."""
        from pyscf import gto
        from gpu4pyscf.df import df

        mol = gto.M(atom='O 0 0 0; H 0 0 1; H 0 1 0', basis='def2-tzvpd', verbose=0)

        def dense(host, dtype):
            obj = df.DF(mol, auxbasis='def2-universal-jkfit')
            obj._fixed_geometry = True
            obj.cderi_dtype = dtype
            obj.use_gpu_memory = not host
            obj.build()
            self.assertEqual(isinstance(obj._cderi[0], np.ndarray), host)
            self.assertEqual(obj._cderi[0].dtype, dtype)
            if dtype == np.int16:
                self.assertIsNotNone(obj._cderi_scales[0])
            return np.concatenate([a.get() for a, _ in obj.loop(blksize=17)])

        ref = dense(False, np.float64)
        for host in (False, True):
            x = dense(host, np.int16)
            np.testing.assert_allclose(x, ref, rtol=0, atol=ref.max()/65534 + 1e-8)

    def test_exchange_row_weights(self):
        from gpu4pyscf.df._sparse_exchange import _row_weights, _supported
        if not _supported():
            self.skipTest('PVC only')
        rng = np.random.default_rng(381)
        for pitch in (1, 17, 256, 777, 9539):
            s = rng.uniform(0., 2.e-5, size=(9, pitch)).astype(np.float32)
            s[::3, 2::5] = 1.
            s[-1] = 1.
            got = _row_weights(cp.asarray(s)).get()
            expected = np.sum(np.where(s == 1., 0., s.astype(float)**2), axis=1)
            np.testing.assert_allclose(got, expected, rtol=1e-13, atol=0.)

    def test_exchange_panel_budget(self):
        from unittest.mock import patch
        from gpu4pyscf.df import _sparse_exchange as sx

        if not hasattr(sx.libdpnp_helper, 'spk_add_projection'):
            self.skipTest('No sparse projection')
        source = cp.zeros((2538, 1), dtype=np.float32)
        coeff = cp.zeros((1284, 108), dtype=np.float64)
        for nao, capacity in ((768, 7), (1023, 7), (1024, 38), (1284, 38)):
            ex = sx.Exchange()
            ex.nao, ex.nocc = nao, 108
            ex.bh = ex.bl = SimpleNamespace(nbytes=125_000_000)
            with patch('gpu4pyscf.lib.cupy_helper.get_avail_mem', return_value=50.e9):
                ex._panel_cache(source, 1024.)
                self.assertEqual(ex._capacity, capacity)

        df = SimpleNamespace(_cderi=[source], _sparse_exchange=ex)
        ex._panels[64] = object()
        with patch.object(sx.Exchange, 'plan', return_value=None) as plan:
            with patch('gpu4pyscf.lib.cupy_helper.get_avail_mem', return_value=27.e9):
                self.assertIsNone(sx.ProjectionReference.plan(df, coeff, 27.e9))
            plan.assert_not_called()
            self.assertFalse(ex._panels)
            self.assertFalse(ex._can_store(0))
            self.assertIs(df._cderi[0], source)
            ex._panel_cache(source, 1024.)
            self.assertEqual(ex._capacity, 0)
            # A new integral tensor starts with an independent budget.
            df._cderi = [source.copy()]
            with patch('gpu4pyscf.lib.cupy_helper.get_avail_mem', return_value=47.e9):
                ex._panel_cache(df._cderi[0], 1024.)[0] = object()
                self.assertTrue(ex._can_store(1))
                self.assertIsNone(sx.ProjectionReference.plan(df, coeff, 27.e9))
            plan.assert_called_once()
            self.assertFalse(ex._panels)
            self.assertEqual(ex._capacity, 0)
            self.assertGreater(plan.call_args.args[-1], 44.e9)


    def test_occupied_projection_update(self):
        from gpu4pyscf.df._sparse_exchange import ProjectionReference, _supported
        if not _supported():
            self.skipTest('PVC only')
        rng = np.random.default_rng(386)
        n, o, nl = 141, 43, 73
        i, j = np.tril_indices(n)
        keep = (rng.random(len(i)) < .32) | (i == j)
        i, j = i[keep], j[keep]
        raw = rng.normal(0., .03, (nl, len(i))).astype(np.float32)
        b = np.zeros((nl, n, n))
        b[:, i, j] = b[:, j, i] = raw
        df = SimpleNamespace(_cderi=[cp.asarray(raw)], _cderi_idx=[cp.asarray(i*n+j, dtype=np.int32)])
        c0 = np.linalg.qr(rng.normal(size=(n, o)))[0]
        base = cp.asarray(c0)
        self.assertIsNone(ProjectionReference.plan(df, base, 1 << 20))
        ref = ProjectionReference.plan(df, base, 8 << 30)
        self.assertIsNotNone(ref)
        self.assertEqual([x.size for x in ref.data], [64*n*o, (nl-64)*n*o])
        from unittest.mock import patch
        with patch.object(cp.cuda.runtime, 'memGetInfo', return_value=(1 << 20, 8 << 30)):
            self.assertIsNone(ProjectionReference.plan(df, base, 8 << 30))
        with patch.object(ProjectionReference, '__init__', side_effect=MemoryError):
            self.assertIsNone(ProjectionReference.plan(df, base, 8 << 30))
        panels = (b @ c0).transpose(1, 0, 2)
        ref.capture(0, cp.asarray(panels[:, :64], order='C'))
        self.assertIsNone(ref.update(df, base))
        ref.capture(1, cp.asarray(panels[:, 64:], order='C'))
        for noise in (0., .001, .005):
            # Include an arbitrary rotation of every occupied column.
            u = np.linalg.qr(rng.normal(size=(o, o)))[0]
            c = np.linalg.qr(c0 + noise*rng.normal(size=c0.shape))[0] @ u
            update = ref.update(df, cp.asarray(c))
            self.assertIsNotNone(update)
            pieces = []
            for index, (_, rows) in enumerate(update.blocks(df)):
                out = cp.empty((n, len(rows), o), dtype=np.float64)
                update.project(index, out)
                pieces.append(out.get().transpose(1, 0, 2))
            y = np.concatenate(pieces)
            expected = b @ c
            middle = y.transpose(0, 2, 1) @ c
            np.testing.assert_allclose(y, expected @ update.rotation.get(), atol=1.e-7, rtol=0.)
            np.testing.assert_allclose(update.rotation.get() @ middle, c.T @ expected,
                                       atol=1.e-7, rtol=0.)
            np.testing.assert_allclose((y @ middle).sum(axis=0),
                                       (expected @ (c.T @ expected)).sum(axis=0),
                                       atol=1.e-7, rtol=1.e-6)
        self.assertIsNone(ref.update(df, base * 10.))
        df._cderi[0] = df._cderi[0].copy()
        self.assertIsNone(ref.update(df, base))

    def test_exchange_gram(self):
        from gpu4pyscf.df._sparse_exchange import Exchange, _supported
        from gpu4pyscf.lib.cupy_helper import hermi_triu
        from gpu4pyscf.lib.dpnp_helper import split_to_fp16_pair
        if not _supported():
            self.skipTest('PVC only')
        gemm = cp.cuda.cublas._onemkl().onemkl_hgemm_f32
        rng = np.random.default_rng(123)
        op = Exchange()
        for n in (512, 537, 3072, 3073, 3456):
            op.nao = n
            # Integers make the product and all partial sums exact.
            x = rng.integers(-8, 9, (n, 192)).astype(np.float32)
            hi = cp.empty(x.shape, dtype=np.uint16)
            split_to_fp16_pair(cp.asarray(x), hi, cp.empty_like(hi), pre_scale=2.)
            y = cp.ones((n, n), dtype=np.float32)
            for k in (0, 96):
                op.add_gram(gemm, int(hi.data.ptr) + 2*k, int(y.data.ptr), 192, 96, .25)
            out = y.astype(np.float64)
            hermi_triu(out, hermi=1, inplace=True)
            np.testing.assert_array_equal(out.get(), 1. + x @ x.T)

    def test_exchange_gram_pitch(self):
        """Check split words, reference, tail and bounds for both Gram operands."""
        from unittest.mock import patch
        from gpu4pyscf.df import _sparse_exchange as sx
        from gpu4pyscf.lib.cupy_helper import ndarray
        if not sx._supported():
            self.skipTest('PVC only')
        rng = np.random.default_rng(4516)
        n, o, width = 3073, 32, 64
        k = o * width
        x = sx.Exchange()
        x.nao, x.nocc, x.can_split = n, o, True
        x.gather, x.rows_b = range(16), n * 16
        # One shared orbital block, one integral block per permuted AO.
        meta = np.zeros((n, 4), dtype=np.int32)
        meta[:, 0] = rng.permutation(n)
        meta[:, 2], meta[:, 3] = 16 * np.arange(n), 16
        x.meta = cp.asarray(meta)
        def sample(shape):
            a = rng.integers(-3, 4, shape, dtype=np.int8).astype(np.float16)
            a *= np.float16(.125)
            if a.ndim == 4:
                a[:, :, 35:, :] = 0.
            return cp.asarray(a.view(np.uint16))
        x.ah, x.al = (sample((o, 16)) for _ in range(2))
        x.bh, x.bl = (sample((n, 8, width, 2)).reshape(x.rows_b, width) for _ in range(2))
        empty = cp.empty
        def separate(shape, *, dtype):
            if isinstance(shape, tuple):
                raise MemoryError()
            return empty(shape, dtype=dtype)
        with patch.object(cp, 'empty', side_effect=separate):
            small = sx.GramWorkspace.allocate(x, 32)
        self.assertIsInstance(small, tuple)
        self.assertIsNone(sx.GramWorkspace.plan(x, None, small))
        pair = sx.GramWorkspace.allocate(x, n*k)
        work = cp.empty((1, n*k), dtype=np.float32)
        plan = sx.GramWorkspace.plan(x, work, pair)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.stride, k+32)
        self.assertEqual(work.nbytes, pair.nbytes)
        self.assertIsNone(sx.GramWorkspace.plan(x, work[:, :-1], pair))
        expected, residual, saved = [cp.empty((n, o, width), dtype=np.uint16) for _ in range(3)]
        hi = ndarray((2*n*k,), dtype=np.uint16, buffer=work)
        hi = hi[:n*plan.stride].reshape(n, plan.stride)
        lo = pair.reshape(-1)[:hi.size].reshape(hi.shape)
        center = sx.CenteredGram()
        center.exchange, center.scale, center.fused = x, 2., True
        center.reference = [saved]
        self.assertFalse(plan.project(.5, 2., saved=pair[0].reshape(saved.shape)))
        self.assertFalse(plan.project(.5, 2., reference=saved, leading=True))
        for mode in ('leading', 'save', 'full', 'center'):
            leading = mode == 'leading'
            hi.fill(0x7e01)
            lo.fill(0x7e01)
            if mode == 'center':
                center.project(0, expected, residual, .499)
                self.assertTrue(plan.project(.499, 2., reference=saved))
            else:
                x.contract_split(expected, None if leading else residual, .5, 2.)
                self.assertTrue(plan.project(.5, 2., leading=leading,
                                             saved=saved if mode == 'save' else None))
            for dst, src in ((hi, expected), (lo, residual)):
                got = dst.get()
                np.testing.assert_array_equal(got[:, k:], 0x7e01)
                if dst is lo and leading:
                    np.testing.assert_array_equal(got, 0x7e01)
                else:
                    np.testing.assert_array_equal(got[:, :k], src.get().reshape(n, k))
                    np.testing.assert_array_equal(got[:, :k].reshape(n, o, width)[:, :, 35:] & 0x7fff, 0)
            if mode == 'save':
                np.testing.assert_array_equal(saved.get(), expected.get())


    def test_centered_exchange(self):
        """Compare centered operands with FP32 projections for a ragged final block."""
        from gpu4pyscf.df._sparse_exchange import CenteredGram, Exchange, _supported
        from gpu4pyscf.lib.dpnp_helper import split_to_fp16_pair
        if not _supported():
            self.skipTest('PVC only')
        rng = np.random.default_rng(307)
        n, o, nl = 141, 43, 75
        i, j = np.tril_indices(n)
        keep = (rng.random(len(i)) < .20) | (i == j)
        i, j = i[keep], j[keep]
        q = rng.integers(-32767, 32768, (nl, len(i)), dtype=np.int16)
        scale = np.full((nl, (len(i)+63)//64), 3.e-7, dtype=np.float32)
        df = SimpleNamespace(_cderi_idx=[cp.asarray(i*n+j, dtype=np.int32)],
                             _cderi=[cp.asarray(q)], _cderi_scales=[cp.asarray(scale)])
        x = Exchange.plan(df, n, o, 4 * 2**30)
        c = np.linalg.qr(rng.normal(size=(n, o)))[0]
        coeff = cp.asarray(c)
        from unittest.mock import patch
        self.assertIsNone(CenteredGram.start(df, x, coeff, 1024))
        with patch.object(cp, 'empty', side_effect=MemoryError):
            self.assertIsNone(CenteredGram.start(df, x, coeff, 32 * 2**30))
        plan = CenteredGram.start(df, x, coeff, 32 * 2**30)
        self.assertIsNotNone(plan)
        plan.scale = 1024.
        trans = np.linalg.qr(rng.normal(size=(o, o)))[0]
        changed = c + 1.e-4 * rng.normal(size=c.shape)
        aligned, rot = plan.align(df, cp.asarray(changed @ trans), cp.eye(n))
        np.testing.assert_allclose(aligned.get(), changed @ trans @ rot.get(), atol=1.e-7)
        np.testing.assert_allclose(rot.get().T @ rot.get(), np.eye(o), atol=1.e-12)
        self.assertIsNone(plan.align(df, 20.*coeff, cp.eye(n))[0])
        hi, lo = [cp.empty((n, o), dtype=np.uint16) for _ in range(2)]
        shape = (n, o, x.block)
        mean, delta = [cp.empty(shape, dtype=np.uint16) for _ in range(2)]
        projected = cp.empty(shape, dtype=np.float32)
        split_to_fp16_pair(coeff.astype(np.float32), hi, lo, pre_scale=512.)
        alpha = 1./(8192.*512.)
        for ib, _ in enumerate(x.blocks(df, (hi, lo), 8192.)):
            x.contract_split(plan.reference[ib], delta, alpha, plan.scale)
        split_to_fp16_pair(aligned, hi, lo, pre_scale=512.)
        for ib, (_, rows) in enumerate(x.blocks(df, (hi, lo), 8192.)):
            before = plan.reference[ib].get().view(np.float16).astype(np.float32)
            plan.project(ib, mean, delta, alpha, out=projected)
            full = projected.get()
            np.testing.assert_array_equal(full[:, :, len(rows):], 0.)
            change = full * plan.scale - before
            expected = (before + .5 * change).astype(np.float16)
            for save in (True, False):
                if not save:
                    mean.fill(0)
                    delta.fill(0)
                    plan.project(ib, mean, delta, alpha)
                np.testing.assert_array_equal(mean.get().view(np.float16), expected)
                np.testing.assert_array_equal(delta.get().view(np.float16),
                                              (change * 64).astype(np.float16))
            x.contract(projected, alpha)
            np.testing.assert_allclose(full, projected.get(), atol=2.e-8)
        fit = rng.normal(size=(137, o, o)).astype(np.float32)
        tmp = cp.asarray(fit.copy())
        plan.restore(tmp, rot)
        np.testing.assert_allclose(tmp.get(), rot.get() @ fit, atol=3.e-6)
        df._cderi[0] = df._cderi[0].copy()
        self.assertIsNone(plan.align(df, coeff, cp.eye(n))[0])

    def test_centered_force_projection(self):
        """Cross-check both centered outputs and a rotated force fit."""
        from unittest.mock import patch
        from gpu4pyscf.df import _sparse_exchange as sx
        from gpu4pyscf.lib.dpnp_helper import split_to_fp16_pair

        if not sx._supported():
            self.skipTest('PVC only')
        rng = np.random.default_rng(2394)
        n, occ, nl = 3073, 32, 69
        idx = np.arange(n, dtype=np.int32) * (n + 1)
        q = rng.integers(-30000, 30000, (nl, n), dtype=np.int16)
        scale = np.full((nl, (n+63)//64), 2.**-21, dtype=np.float32)
        df = SimpleNamespace(_cderi_idx=[cp.asarray(idx)], _cderi=[cp.asarray(q)],
                             _cderi_scales=[cp.asarray(scale)])
        x = sx.Exchange.plan(df, n, occ, 4 * 2**30)
        c = np.linalg.qr(rng.standard_normal((n, occ)))[0]
        u = np.linalg.qr(rng.standard_normal((occ, occ)))[0]
        a = c @ u
        center = sx.CenteredGram.start(df, x, cp.asarray(a), 10**10)
        self.assertTrue(center.fused)
        self.assertIsNone(sx.CenteredGram.start(df, x, cp.asarray(a), 8 * 10**9))
        center.scale = 2.**16
        split = tuple(cp.empty(a.shape, dtype=np.uint16) for _ in range(2))
        shape = (n, occ, x.block)
        mean, delta, mh, dh = (cp.empty(shape, dtype=np.uint16) for _ in range(4))
        buf = cp.empty(shape, dtype=np.float32)
        out = cp.full((nl, occ, occ), np.nan, dtype=np.float32)
        self.assertIsNone(center.plan_fit(split, 1024., buf[:-1], out))
        with patch.object(cp, 'empty', side_effect=MemoryError):
            self.assertIsNone(center.plan_fit(split, 1024., buf, out))
        fit = center.plan_fit(split, 1024., buf, out)
        self.assertIsNotNone(fit)
        pair = fit.operands[2:4]
        alpha = 1. / (8192. * 1024.)
        split_to_fp16_pair(cp.asarray((a + 1.e-4).astype(np.float32)), *split, pre_scale=1024.)
        for ib, _ in enumerate(x.blocks(df, split, 8192.)):
            x.contract_split(center.reference[ib], delta, alpha, center.scale)
        split_to_fp16_pair(cp.asarray(a.astype(np.float32)), *split, pre_scale=1024.)
        for ib, (_, rows) in enumerate(x.blocks(df, split, 8192.)):
            center.project(ib, mh, dh, alpha, out=buf)
            with self.assertRaises(RuntimeError):
                center.project(ib, mean, mean, alpha)
            with self.assertRaises(ValueError):
                center.project(ib, mean[:-1], delta, alpha)
            for p in (None, pair):
                center.project(ib, mean, delta, alpha, pair=p)
                self.assertTrue(bool(cp.all(mean == mh)))
                self.assertTrue(bool(cp.all(delta == dh)))
            x.contract_split(mean, delta, alpha, center.scale)
            self.assertTrue(bool(cp.all(mean == pair[0])))
            self.assertTrue(bool(cp.all(delta == pair[1])))
            start = ib * x.block
            fit.apply(*pair, start, start + len(rows))
        # Undo the occupied rotation on both indices and compare every
        # element with the unrotated FP64 diagonal-operator reference.
        restored = u @ out.get().astype(np.float64) @ u.T
        ref = c.T @ ((q.astype(np.float64) * 2.**-21)[:, :, None] * c)
        np.testing.assert_allclose(restored, ref, atol=1.e-8, rtol=3.e-5)

    def test_quantized_exchange_decode(self):
        import ctypes
        from types import SimpleNamespace
        from gpu4pyscf.df import _sparse_exchange as sx

        if not sx._supported():
            self.skipTest('PVC only')
        launch = sx.libdpnp_helper.spk_decode_quads
        rng = np.random.default_rng(16824)
        sentinel = 0x7fff
        for n, step, height in ((4, 2, 1), (32, 6, 63), (68, 4, 67), (260, 2, 99)):
            slots = sx._align(2*n + 1, 16)
            physical = rng.permutation(np.arange(2*n, dtype=np.int32)).reshape(n, 2)
            physical[0, 1] = -1
            loc = physical.copy()
            merge = sx._index_library().spk_adjacent_stores
            self.assertGreaterEqual(merge(sx._host_ptr(loc), n, slots), 1)
            pitch = ((n + 63) // 64) * (64 >> step)
            q = rng.integers(-32768, 32768, (height, n), dtype=np.int16)
            q[:, :4] = [-32768, -1, 0, 32767]
            s = np.exp2(rng.uniform(-52., -13., (height, pitch))).astype(np.float32)
            if n >= 32:
                # Distinguish a rounded float product from a fused residual.
                q[0, 0] = -27490
                s[0, 0] = np.float32(2.84573892228579e-10)
            x = sx.Exchange()
            x._adjacent, x.shift, x.pitch, x.nocc = True, step, pitch, 32
            x.loc = cp.asarray(loc)
            x.gather = cp.asarray(np.arange(16, dtype=np.int32))
            x.ah, x.al = [cp.zeros((32, 16), dtype=np.uint16) for _ in range(2)]
            x.bh, x.bl = [cp.full((slots, 64), sentinel, dtype=np.uint16) for _ in range(2)]
            coeff = tuple(cp.zeros((16, 32), dtype=np.uint16) for _ in range(2))
            df = SimpleNamespace(_cderi=[cp.asarray(q)], _cderi_scales=[cp.asarray(s)])
            args = tuple(sx._ptr(a) for a in (
                df._cderi[0], df._cderi_scales[0], x.loc, x.bh, x.bl))
            size = min(64, height)
            tail = (n, 64, size, pitch, step, ctypes.c_float(2048), None, slots, height, 0)
            for index, invalid in ((0, n-1), (3, 0), (4, 1), (5, ctypes.c_float(.75)),
                                   (7, slots-1), (8, size-1), (9, 2)):
                bad = list(tail)
                bad[index] = invalid
                self.assertEqual(launch(*args, *bad, sx._stream()), 1)
            self.assertTrue((x.bh.get() == sentinel).all() and (x.bl.get() == sentinel).all())
            self.assertEqual(launch(*args, *tail, sx._stream()), 0)
            self.assertTrue((x.bh.get() != sentinel).any())
            permutation = rng.permutation(height).astype(np.int32)
            for pick in (None, cp.asarray(permutation)):
                indices = np.arange(height) if pick is None else permutation
                for scale, first in ((2048., None), (2048., 0), (2048., 64), (.5, None)):
                    x.bh.fill(sentinel)
                    x.bl.fill(sentinel)
                    expected = [np.full((slots, 64), sentinel, dtype=np.uint16) for _ in range(2)]
                    it = x.blocks(df, coeff, scale, pick, leading_from=first)
                    for ib, ((high, low), sub) in enumerate(it):
                        rows = indices[ib*64:ib*64+len(sub)]
                        a = np.zeros((n, 64), dtype=np.float32)
                        a[:, :len(rows)] = (q[rows].astype(np.float32)
                                            * s[rows][:, np.arange(n) >> step] * np.float32(scale)).T
                        h = a.astype(np.float16)
                        h[np.abs(h) < 2.**-14] = 0.
                        l = ((a - h.astype(np.float32)) * np.float32(1024.)).astype(np.float16)
                        for j, bits in enumerate((h.view(np.uint16), l.view(np.uint16))):
                            if j == 1 and first is not None and ib*64 >= first:
                                continue
                            for col in physical.T:
                                keep = col >= 0
                                expected[j][col[keep]] = bits[keep]
                        for target, actual in zip(expected, (high, low)):
                            packed = target.reshape(-1, 2, 64).transpose(0, 2, 1)
                            np.testing.assert_array_equal(packed.reshape(slots, 64), actual.get())

    def test_paired_exchange_stores(self):
        import ctypes
        from gpu4pyscf.df import _sparse_exchange as sx
        if not sx._supported():
            self.skipTest('PVC only')
        lib = sx.libdpnp_helper
        cpu = sx._index_library().spk_adjacent_stores
        rng = np.random.default_rng(4416)
        for n, take, step in ((31, 1, 2), (32, 64, 4), (129, 63, 6), (257, 32, 2)):
            slots = sx._align(2 * n + 3, 16)
            loc = np.full((n, 2), -1, dtype=np.int32)
            loc[:3] = [[1, 4], [0, -1], [2, 3]]
            loc[3:] = rng.permutation(np.arange(6, 2*n, dtype=np.int32)).reshape(-1, 2)
            if n > 32:
                loc[32, 1] = 5
            before = loc.copy()
            raw = cp.asarray(before)
            self.assertEqual(cpu(sx._host_ptr(loc), n, (1 << 24) + 16), 0)
            count = cpu(sx._host_ptr(loc), n, slots)
            self.assertGreater(count, 1)
            self.assertEqual(np.count_nonzero(loc >= 1 << 24), count - 1)
            self.assertEqual(loc[0, 0], -1)
            self.assertEqual(loc[1, 0], 1 << 24)
            if n > 32:
                self.assertEqual(loc[0, 1], 4)
                self.assertEqual(loc[32, 1], 5)
            packed = cp.asarray(loc)
            pitch = (n + (1 << step) - 1) >> step
            q = cp.asarray(rng.integers(-32768, 32768, (67, n), dtype=np.int16))
            scales = cp.asarray(np.exp2(rng.uniform(-36., -14., (67, pitch))).astype(np.float32))
            rows = cp.asarray(rng.choice(67, take, replace=False).astype(np.int32))
            for use_rows in (None, sx._ptr(rows)):
                a, b, h, l = [cp.full((slots, 64), 91, dtype=np.uint16) for _ in range(4)]
                head = (sx._ptr(q), sx._ptr(scales))
                tail = (n, 64, take, pitch, step, ctypes.c_float(.5), use_rows)
                self.assertEqual(lib.spk_decode_selected(
                    *head, sx._ptr(raw), sx._ptr(a), sx._ptr(b), *tail, sx._stream()), 0)
                args = (*head, sx._ptr(packed), sx._ptr(h), sx._ptr(l), *tail)
                self.assertNotEqual(lib.spk_decode_adjacent(*args, 0, sx._stream()), 0)
                self.assertEqual(lib.spk_decode_adjacent(*args, slots, sx._stream()), 0)
                np.testing.assert_array_equal(a.get(), h.get())
                np.testing.assert_array_equal(b.get(), l.get())

                # The compact fit uses the same destinations but has
                # direct FP32 input, including nonsequential rows.
                values = cp.asarray(rng.normal(0., .13, (67, n)).astype(np.float32))
                aa, bb, hh, ll = [cp.full((slots, 64), 91, dtype=np.uint16) for _ in range(4)]
                tail = (n, 64, take, ctypes.c_float(2.), use_rows)
                self.assertEqual(lib.spk_pack_f32(
                    sx._ptr(values), sx._ptr(raw), sx._ptr(aa), sx._ptr(bb),
                    *tail, sx._stream()), 0)
                args = (sx._ptr(values), sx._ptr(packed), sx._ptr(hh), sx._ptr(ll), *tail)
                self.assertEqual(lib.spk_pack_adjacent(*args, 0, sx._stream()), 1)
                self.assertEqual(lib.spk_pack_adjacent(*args, slots, sx._stream()), 0)
                np.testing.assert_array_equal(aa.get(), hh.get())
                np.testing.assert_array_equal(bb.get(), ll.get())

    def test_compact_projection_update(self):
        import ctypes
        from gpu4pyscf.df import _sparse_exchange as sx
        from unittest.mock import patch

        if not sx._supported():
            self.skipTest('PVC only')
        lib = sx.libdpnp_helper
        run = lib.spk_update_projection
        rng = np.random.default_rng(9021)
        n, nl = 769, 67
        # Consecutive off-diagonal pairs, an incomplete row and diagonals.
        i, j = np.tril_indices(n)
        mask = (i - j < 23)
        addr = (i * n + j)[mask].astype(np.int32)
        values = rng.normal(0., .03, (nl, len(addr))).astype(np.float32)
        for o in (20, 32):
            df = SimpleNamespace(_cderi=[cp.asarray(values)], _cderi_idx=[cp.asarray(addr)])
            coeff = rng.normal(0., .02, (n, o))
            base = cp.asarray(coeff)
            ref = sx.ProjectionReference.plan(df, base, 12 << 30)
            self.assertIsNotNone(ref)
            x = ref.exchange
            self.assertTrue(x.direct and x._adjacent)
            ref.capture(0, cp.asarray(rng.normal(size=(n, 64, o))))
            ref.capture(1, cp.asarray(rng.normal(size=(n, 3, o))))
            delta = ref.update(df, cp.asarray(coeff + .001 * rng.normal(size=(n, o))))
            self.assertIsNotNone(delta)
            calls = []

            def check(*args):
                args = list(args)
                for k, value in ((5, args[6]), (9, 63), (16, ctypes.c_size_t(n * 64 * o - 1))):
                    old, args[k] = args[k], value
                    self.assertEqual(run(*args), 1)
                    args[k] = old
                calls.append(run(*args))
                return calls[-1]

            for k, (_, rows) in enumerate(delta.blocks(df)):
                target = cp.empty((n, len(rows), o), dtype=np.float64)
                with patch.object(lib, 'spk_update_projection', side_effect=check):
                    delta.project(k, target)
                # Explicit old projection, transpose and FP64 addition.
                old = cp.empty_like(target)
                x.contract(delta.temp, delta.alpha)
                self.assertEqual(lib.spk_add_projection(
                    sx._ptr(ref.data[k]), sx._ptr(delta.temp), sx._ptr(old),
                    n, o, len(rows), sx._stream()), 0)
                np.testing.assert_array_equal(old.get(), target.get())
                if k == 0:
                    with patch.object(lib, 'spk_update_projection', return_value=1):
                        delta.project(k, target)
                    np.testing.assert_array_equal(old.get(), target.get())
                    with patch.object(lib, 'spk_update_projection', return_value=2):
                        with self.assertRaises(RuntimeError):
                            delta.project(k, target)
            self.assertEqual(calls, [0])

    def test_coarse_exchange_rows(self):
        from gpu4pyscf.df._sparse_exchange import Exchange, _supported
        if not _supported():
            self.skipTest('PVC only')
        x = Exchange()
        block = x.block
        n = 10 * block + 3
        scale = np.repeat(np.arange(n, dtype=np.float32)[:, None] // 4, 3, axis=1) * 2.e-7
        scale[-block:, :2] = 1.  # sentinels for two empty groups
        saved = scale.copy()
        df = SimpleNamespace(_cderi=[cp.zeros((n, block), dtype=np.int16)],
                             _cderi_scales=[cp.asarray(scale)])
        rank = np.argsort(-np.sum(np.where(scale == 1., 0., scale.astype(float)**2),
                                  axis=1), kind='stable')
        rows = x.coarse_rows(df)
        self.assertEqual(rows.dtype, np.int32)
        np.testing.assert_array_equal(rows.get(), rank[:5*block])
        np.testing.assert_array_equal(df._cderi_scales[0].get(), saved)
        x.direct = True
        self.assertIsNone(x.coarse_rows(df))
        x.direct = False
        df._cderi = [df._cderi[0][:8*block]]
        self.assertIsNone(x.coarse_rows(df))

    def test_exchange_preconditioner_tail(self):
        from gpu4pyscf.df._sparse_exchange import _leading_only_start
        cut = _leading_only_start
        self.assertEqual(cut(np.zeros(129), 64), 129)
        self.assertEqual(cut(np.full(512, np.nan), 64), 512)
        self.assertEqual(cut(np.ones(512), 64), 512)
        self.assertEqual(cut(np.r_[1., np.zeros(510)], 64), 320)
        self.assertEqual(cut(np.r_[np.ones(380), np.zeros(132)], 64), 384)
        for n in (255, 512, 1027, 4097):
            for alpha in (0., .5, 1., 1.5, 3.):
                w = np.arange(1., n + 1)**(-alpha)
                k = cut(w, 64)
                self.assertTrue(k == n or k % 64 == 0)
                self.assertGreaterEqual(5 * k, 3 * n)
                self.assertLessEqual(w[k:].sum(), .02 * w.sum())

    def test_exchange_prediction(self):
        from gpu4pyscf.df._sparse_exchange import ExchangePrediction, _supported
        if not _supported():
            self.skipTest('PVC only')
        state = dict(fine_steps=1, predicted_step=0)
        scale = np.arange(1, 266, dtype=np.float32)[:, None] * 1.e-7
        scale[0] = 1.  # sentinel for an all-zero block
        df = SimpleNamespace(_cderi=[cp.zeros(scale.shape, dtype=np.int16)],
                             _cderi_scales=[cp.asarray(scale)])
        plan = ExchangePrediction(state)
        self.assertIsNone(plan.select(df, 64, 3, 0))
        rows = plan.select(df, 64, 3, 2**31)
        np.testing.assert_array_equal(rows.get(), np.arange(264, -1, -1))
        x = cp.arange(9, dtype=np.float32).reshape(1, 1, 3, 3)
        plan.capture(x, .5*x, lower=True)
        plan.complete(cp.zeros(x.shape, dtype=np.float64))
        self.assertEqual(state['predicted_step'], 0)
        state['fine_steps'] = 2
        subset = plan.select(df, 64, 3, 2**31)
        np.testing.assert_array_equal(subset.get(), rows.get()[:64])
        out = cp.ones(x.shape, dtype=np.float64)
        plan.complete(out)
        expected = np.array([[0., 5., 10.], [5., 8., 13.], [10., 13., 16.]])
        np.testing.assert_allclose(out[0, 0].get(), 1. - expected)
        self.assertEqual(state['predicted_step'], 2)
        state['fine_steps'] = 4
        self.assertIsNone(plan.select(df, 64, 3, 2**31))

    def test_exchange_across_grids(self):
        from gpu4pyscf.df._sparse_exchange import ExchangePrediction, _supported
        if not _supported():
            self.skipTest('PVC only')
        state = dict(fine_steps=0, predicted_step=0)
        df = SimpleNamespace(_cderi=[cp.zeros((1280, 1), dtype=np.int16)],
                             _cderi_scales=[cp.ones((1280, 1), dtype=np.float32)])
        plan = ExchangePrediction(state, coarse=True)
        self.assertEqual(len(plan.select(df, 64, 2, 2**31)), 1280)
        x = cp.ones((1, 1, 2, 2), dtype=np.float32)
        for n in (192, 320):
            plan.capture(n * x, .5 * x, lower=False)
        plan.complete(1281 * x.astype(np.float64))
        for step, n in ((1, 192), (2, 192), (3, 320)):
            state['fine_steps'] = step
            self.assertEqual(len(plan.select(df, 64, 2, 2**31)), n)
            out = 2 * n * x.astype(np.float64)
            plan.complete(out)
            np.testing.assert_array_equal(out.get(), 1280 + n)
            self.assertEqual(state['predicted_step'], step)
        state['fine_steps'] = 4
        self.assertIsNone(plan.select(df, 64, 2, 2**31))
        # Rebuilt ERIs, even of the same shape, invalidate both tails.
        state['fine_steps'] = 1
        df._cderi[0] = cp.zeros_like(df._cderi[0])
        self.assertIsNone(plan.select(df, 64, 2, 2**31))

    def test_exchange_occupied_tails(self):
        from gpu4pyscf.df._sparse_exchange import Exchange, _supported
        from gpu4pyscf.lib.dpnp_helper import split_to_fp16_pair
        if not _supported():
            self.skipTest('PVC only')
        # A sparse pattern with shared rows, an incomplete auxiliary panel
        # and an empty row. Use both sides of the FP16 normal boundary.
        n, nl = 67, 51
        i, j = np.tril_indices(n - 1)
        keep = (i + j) % 5 == 0
        pairs = cp.asarray(i[keep]*n + j[keep], dtype=np.int32)
        rng = np.random.default_rng(730)
        integrals = rng.uniform(-.25, .25, (nl, len(pairs))).astype(np.float32)
        for o in (1, 16, 17, 31, 32, 33, 63):
            df = SimpleNamespace(_cderi_idx=(pairs, None), _cderi=[cp.asarray(integrals)])
            op = Exchange.plan(df, n, o, 4 * 2**30)
            self.assertIsNotNone(op)
            c = cp.asarray(rng.uniform(-1., 1., (n, o)).astype(np.float32))
            hi = cp.empty(c.shape, dtype=np.uint16)
            lo = cp.empty_like(hi)
            split_to_fp16_pair(c, hi, lo, pre_scale=16.)
            for _ in op.blocks(df, (hi, lo), 16.):
                original = cp.empty((n, o, 64), dtype=np.float32)
                saved = cp.empty_like(original)
                ref_hi = cp.empty(original.shape, dtype=np.uint16)
                ref_lo = cp.empty_like(ref_hi)
                got_hi, got_lo = cp.empty_like(ref_hi), cp.empty_like(ref_hi)
                alpha = 1. / 256.
                op.contract(original, alpha)
                for scale in (2.**-11, 128.):
                    split_to_fp16_pair(original, ref_hi, ref_lo, pre_scale=scale)
                    op.contract_split(got_hi, got_lo, alpha, scale, out=saved)
                    np.testing.assert_array_equal(saved.get(), original.get())
                    np.testing.assert_array_equal(got_hi.get(), ref_hi.get())
                    np.testing.assert_array_equal(got_lo.get(), ref_lo.get())

    def test_sparse_exchange(self):
        for groups in (1, 4, 16):
            with self.subTest(groups=groups):
                self._check_sparse_exchange(groups)

    def test_two_exchange_prefixes(self):
        from gpu4pyscf.df._sparse_exchange import ExchangePrediction, _supported
        if not _supported():
            self.skipTest('PVC only')
        state = dict(fine_steps=1, predicted_step=0)
        df = SimpleNamespace(_cderi=[cp.zeros((1280, 1), dtype=np.int16)],
                             _cderi_scales=[cp.ones((1280, 1), dtype=np.float32)])
        plan = ExchangePrediction(state)
        self.assertEqual(len(plan.select(df, 64, 2, 2**31)), 1280)
        x = cp.ones((1, 1, 2, 2), dtype=np.float32)
        for n in (192, 320):
            self.assertEqual(plan.cut, n)
            plan.capture(n * x, .5 * x, lower=False)
        self.assertEqual(plan.cut, -1)
        plan.complete(1281 * x.astype(np.float64))
        for step, n in ((2, 192), (3, 320)):
            state['fine_steps'] = step
            self.assertEqual(len(plan.select(df, 64, 2, 2**31)), n)
            out = 2 * n * x.astype(np.float64)
            plan.complete(out)
            np.testing.assert_array_equal(out.get(), 1280 + n)
            self.assertEqual(state['predicted_step'], step)
        df._cderi[0] = cp.zeros_like(df._cderi[0])
        self.assertIsNone(plan.select(df, 64, 2, 2**31))

    def test_sparse_exchange_f32(self):
        self._check_sparse_exchange(None)

    def _check_sparse_exchange(self, groups):
        from gpu4pyscf.df._sparse_exchange import Exchange, _supported
        from gpu4pyscf.lib.dpnp_helper import split_to_fp16_pair
        if not _supported():
            self.skipTest('PVC only')
        rng = np.random.default_rng(7)
        # Cover a partial occupied tile and at least four subgroups
        # sharing one packed integral panel.
        direct = groups is None
        if direct:
            n, o, nl = 257, 81, 71
            groups = 4
        else:
            n, o, nl = (173, 71, 71) if groups == 4 else (83, 29, 151)
        i, j = np.tril_indices(n)
        take = (rng.random(len(i)) < .23) | (i == j)
        i, j = i[take], j[take]
        # Include reverse orientations with deliberately different scales.
        i, j = np.r_[i, j[i != j][:21]], np.r_[j, i[i != j][:21]]
        addr = cp.asarray(i*n+j, dtype=np.int32)
        q = rng.integers(-32767, 32768, (nl, len(i)), dtype=np.int16)
        blocks = (len(i) + 63) // 64
        sc = rng.uniform(1.e-7, 1.e-6, size=(nl, blocks * groups)).astype(np.float32)
        b = np.zeros((n, n, nl))
        for k in reversed(range(len(i))):
            b[i[k], j[k]] = b[j[k], i[k]] = q[:, k]*sc[:, k//(64 // groups)]
        if direct:
            q = q * sc[:, np.arange(len(i)) // (64 // groups)]
            self.assertEqual(q.dtype, np.float32)
        df = SimpleNamespace(_cderi_idx=(addr, None), _cderi=[cp.asarray(q)],
                             _cderi_scales=None if direct else [cp.asarray(sc)])
        self.assertIsNone(Exchange.plan(df, n, o, 0))
        if direct:
            self.assertIsNone(Exchange.plan(df, n, o, 2**30))
        op = Exchange.plan(df, n, o, 4 * 2**30)
        self.assertIsNotNone(op)
        self.assertEqual(op.direct, direct)
        if direct:
            self.assertEqual(op.block_order(nl), [0, 64])
        coeff = rng.normal(size=(n, o)).astype(np.float32)
        hi = cp.empty(coeff.shape, dtype=np.uint16)
        lo = cp.empty_like(hi)
        split_to_fp16_pair(cp.asarray(coeff), hi, lo, pre_scale=512.)
        ref = np.einsum('ijl,jo->iol', b, coeff)
        def leading(x, scale):
            return (x * scale).astype(np.float16).astype(np.float64) / scale
        first = np.einsum('ijl,jo->iol', leading(b, 8192.), leading(coeff, 512.))
        out = cp.empty((n, o, 64), dtype=np.float32)
        start = 0
        for _, sub in op.blocks(df, (hi, lo), 8192.):
            op.contract(out, 1./(8192.*512.))
            result = out.get()
            self.assertTrue(op.can_split)
            alpha = 1./(8192.*512.)
            rh = cp.empty(out.shape, dtype=np.uint16)
            rl = cp.empty_like(rh)
            test_h, test_l = cp.empty_like(rh), cp.empty_like(rl)
            split_to_fp16_pair(out, rh, rl, pre_scale=1024.)
            for keep in (False, True):
                test_h.fill(1)
                test_l.fill(1)
                out.fill(0.)
                op.contract_split(test_h, test_l, alpha, 1024., out=out if keep else None)
                np.testing.assert_array_equal(test_h.get(), rh.get())
                np.testing.assert_array_equal(test_l.get(), rl.get())
                np.testing.assert_array_equal(out.get(), result if keep else 0.)
            op.contract(out, alpha, coarse=True)
            split_to_fp16_pair(out, rh, rl, pre_scale=1024.)
            op.contract_split(test_h, None, alpha, 1024.)
            np.testing.assert_array_equal(test_h.get(), rh.get())
            stop = start + len(sub)
            np.testing.assert_allclose(result[:, :, :len(sub)], ref[:, :, start:stop],
                                       atol=3e-7, rtol=2e-6)
            np.testing.assert_array_equal(result[:, :, len(sub):], 0.)
            self.assertTrue(op.supports_coarse())
            op.contract(out, 1./(8192.*512.), coarse=True)
            result = out.get()
            np.testing.assert_allclose(result[:, :, :len(sub)], first[:, :, start:stop],
                                       atol=3e-7, rtol=2e-6)
            np.testing.assert_array_equal(result[:, :, len(sub):], 0.)
            start = stop
        self.assertEqual(start, nl)

        offsets = op.block_order(nl)
        for start, (_, sub) in zip(offsets, op.blocks(df, (hi, lo), 8192., offsets=offsets)):
            op.contract(out, 1./(8192.*512.))
            expected = ref[:, :, start:start+len(sub)]
            np.testing.assert_allclose(out.get()[:, :, :len(sub)], expected, atol=3e-7, rtol=2e-6)

        # A subset in noncontiguous order must gather the requested rows
        # and any associated scale factors, including the tail.
        order = rng.permutation(nl).astype(np.int32)[:-2]
        start = 0
        for _, sub in op.blocks(df, (hi, lo), 8192., cp.asarray(order)):
            op.contract(out, 1./(8192.*512.))
            stop = start + len(sub)
            result = out.get()
            np.testing.assert_allclose(result[:, :, :len(sub)], ref[:, :, order[start:stop]],
                                       atol=3e-7, rtol=2e-6)
            np.testing.assert_array_equal(result[:, :, len(sub):], 0.)
            start = stop
        self.assertEqual(start, len(order))
        if direct:
            from unittest.mock import patch
            df._cache_exchange_panels = True
            df.mol = SimpleNamespace(nelectron=2*o)
            scratch = op.bh, op.bl
            with patch('gpu4pyscf.lib.cupy_helper.get_avail_mem', return_value=50.e9):
                cached = dict(zip(offsets, (buf for buf, _ in op.blocks(df, (hi, lo), 8192.))))
                for p, ((bh, bl), sub) in zip(offsets[::-1], op.blocks(
                        df, (hi, lo), 8192., offsets=offsets[::-1])):
                    self.assertIs(cached[p][0], bh)
                    self.assertIs(cached[p][1], bl)
                    op.contract(out, 1./(8192.*512.))
                    np.testing.assert_allclose(out.get()[:, :, :len(sub)], ref[:, :, p:p+len(sub)],
                                               atol=3e-7, rtol=2e-6)
                    np.testing.assert_array_equal(out.get()[:, :, len(sub):], 0.)
                stream = op.blocks(df, (hi, lo), 4096.)
                self.assertIsNot(next(stream)[0][0], cached[0][0])
                stream.close()
                self.assertIs(op.bh, scratch[0])
                self.assertIs(op.bl, scratch[1])
            with patch('gpu4pyscf.lib.cupy_helper.get_avail_mem', return_value=10.e9):
                df._cderi[0] = df._cderi[0].copy()
                self.assertIs(next(op.blocks(df, (hi, lo), 4096.))[0][0], scratch[0])
                self.assertFalse(op._panels)
            with patch('gpu4pyscf.lib.cupy_helper.get_avail_mem', return_value=50.e9):
                # The first allocation succeeds and the second fails.
                # Complete both contractions with the original buffers.
                outcomes = (cp.zeros_like(scratch[0]), MemoryError())
                with patch.object(cp, 'zeros_like', side_effect=outcomes) as alloc:
                    for p, ((bh, bl), sub) in zip(offsets, op.blocks(df, (hi, lo), 8192.)):
                        self.assertIs(bh, scratch[0])
                        self.assertIs(bl, scratch[1])
                        op.contract(out, 1./(8192.*512.))
                        np.testing.assert_allclose(out.get()[:, :, :len(sub)],
                                                   ref[:, :, p:p+len(sub)], atol=3e-7, rtol=2e-6)
                    self.assertEqual(alloc.call_count, 2)
                    self.assertFalse(op._panels)

    def test_sparse_gradient(self):
        from gpu4pyscf.df._sparse_exchange import ExchangeGradient, _supported
        if not _supported():
            self.skipTest('PVC only')
        rng = np.random.default_rng(15)
        n, o, nl = 117, 37, 51
        i, j = np.nonzero(rng.random((n, n)) < .18)
        coeff = rng.normal(0., .06, (n, o)).astype(np.float32)
        t = rng.normal(0., .05, (nl, o, n)).astype(np.float32)
        op = ExchangeGradient.plan(cp.asarray(i*n+j), cp.asarray(coeff))
        self.assertIsNotNone(op)
        out = cp.full((len(i), nl+7), -27., dtype=np.float64)
        op.contract(cp.asarray(t), -.5, out[:, 3:3+nl])
        ref = -.5 * np.einsum('io,loj->ijl', coeff.astype(float), t)[i, j]
        y = out.get()
        np.testing.assert_allclose(y[:, 3:3+nl], ref, rtol=3e-5, atol=6e-7)
        np.testing.assert_array_equal(y[:, :3], -27.)
        np.testing.assert_array_equal(y[:, 3+nl:], -27.)

    def test_onemkl_gemm_large_k(self):
        from gpu4pyscf.lib import cutensor
        rng = np.random.default_rng(535)
        M, K = 6, 2_217_121
        for dtype, atol in ((np.float64, 1e-9), (np.float32, 2e-2)):
            a_h = rng.standard_normal((M, K)).astype(dtype)
            b_h = rng.standard_normal((K,)).astype(dtype)
            ref = a_h.astype(np.float64) @ b_h.astype(np.float64)
            out = cutensor.contract('mk,k->m', cp.asarray(a_h), cp.asarray(b_h)).get()
            np.testing.assert_allclose(out, ref, atol=atol, rtol=1e-5)

    def test_onemkl_syrk_large_k(self):
        """Regression for Intel oneMKL PVC syrk silent corruption on large operands (>1 GiB / k>65536)."""
        from gpu4pyscf.df.grad.rhf import _auxiliary_gram
        from gpu4pyscf.lib.cupy_helper import hermi_triu
        # Build a rank-4 matrix (n=4096, k=163840 -> 5.37 GiB) on GPU so we
        # know the exact analytic Gram matrix A @ A.T = U @ (V.T @ V) @ U.T to FP64 precision.
        n, k, r = 4096, 163840, 4
        rng = np.random.default_rng(20261229)
        u_h = rng.standard_normal((n, r))
        v_h = rng.standard_normal((k, r)) * 1e-2
        ref = -0.5 * (u_h @ (v_h.T @ v_h) @ u_h.T)
        a_d = cp.asarray(u_h) @ cp.asarray(v_h).T  # (n, k) C-contiguous FP64 = 5.37 GiB
        # 1. Verify _auxiliary_gram (chunked FP64 GEMM path)
        out_ag = _auxiliary_gram(a_d, -0.5).get()
        np.testing.assert_allclose(out_ag, ref, rtol=1e-11, atol=1e-10)
        # 2. Verify direct C++ onemkl_dsyrk fallback on the exact same 5.37 GiB matrix
        out_syrk = cp.empty((n, n), dtype=np.float64)
        cp.cuda.cublas._onemkl().onemkl_dsyrk(
            0, 1, n, k, -0.5, int(a_d.data.ptr), k, 0.0, int(out_syrk.data.ptr), n)
        hermi_triu(out_syrk, hermi=1, inplace=True)
        np.testing.assert_allclose(out_syrk.get(), ref, rtol=1e-11, atol=1e-10)
        del a_d, out_syrk
        cp.get_default_memory_pool().free_all_blocks()
