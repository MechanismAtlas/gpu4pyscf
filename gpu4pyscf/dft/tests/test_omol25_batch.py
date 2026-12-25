# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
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

import unittest
from types import SimpleNamespace

import cupy as cp
import numpy as np
from pyscf import df, gto
from pyscf.qmmm import mm_mole

from gpu4pyscf.dft import rks, uks
from gpu4pyscf.dft._omol25_scf import (
    CoarseExchange, GridCorrection, OccupiedSolver, _OrbitalStep, _occupied_eig)
from gpu4pyscf.dft.omol25 import evaluate_omol25, evaluate_omol25_counterfactuals
from gpu4pyscf.qmmm import itrf


def water():
    return gto.M(atom='O 0 0 0; H 0.768 0.594 0; H -0.768 0.594 0',
                 basis='def2-tzvpd', verbose=0)


class OccupiedSpace(unittest.TestCase):
    def test_singlet_rotation(self):
        from gpu4pyscf.dft.omol25 import _singlet_guess

        c = cp.asarray(np.stack([np.eye(6)] * 2))
        diagonalize = lambda: (None, c.copy())
        eig = _singlet_guess(diagonalize, 3)
        _, rotated = eig()
        expected = cp.asnumpy(c).copy()
        angle = np.deg2rad(20.)
        expected[1, 2:4, 2:4] = [[np.cos(angle), -np.sin(angle)],
                                  [np.sin(angle), np.cos(angle)]]
        np.testing.assert_allclose(cp.asnumpy(rotated), expected, atol=1.e-14)
        np.testing.assert_array_equal(cp.asnumpy(eig()[1]), cp.asnumpy(c))
        for n in (0, 6):
            with self.assertRaises(ValueError):
                _singlet_guess(diagonalize, n)()

    @unittest.skipUnless(getattr(cp, '__gpu4pyscf_cupy_facade__', False), 'SYCL')
    def test_broken_symmetry_singlet(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 2.5', basis='def2-tzvpd', verbose=0)
        with self.assertRaises(TypeError):
            evaluate_omol25(mol, unrestricted_singlet='yes')
        with self.assertRaises(ValueError):
            evaluate_omol25(SimpleNamespace(spin=2), unrestricted_singlet=True)
        a, b = evaluate_omol25_counterfactuals(
            mol, [None, None], unrestricted_singlet=True, return_dm=True)
        self.assertTrue(a['converged'] and b['converged'])
        s = mol.intor_symmetric('int1e_ovlp')
        alpha, beta = a['dm'] @ s
        self.assertAlmostEqual(alpha.trace(), 1., places=6)
        self.assertAlmostEqual(beta.trace(), 1., places=6)
        self.assertLess(np.trace(alpha @ beta), .2)
        warm = evaluate_omol25(mol, unrestricted_singlet=True, dm0=a['dm'])
        self.assertTrue(warm['converged'])
        fixed = evaluate_omol25(mol, unrestricted_singlet=True, level_shift=0.)
        self.assertTrue(fixed['converged'])
        for other in (warm, b, fixed):
            self.assertAlmostEqual(a['energy'], other['energy'], delta=1.e-6)
            np.testing.assert_allclose(a['grad_qm'], other['grad_qm'], atol=3.e-5)

    def test_dissociation_with_independent_atomic_start(self):
        # A small orbital gradient can also describe a restricted saddle.
        # Use one electron on each atom for the independent reference.
        from pyscf import dft

        for distance in (1.9, 3.5, 6.0):
            with self.subTest(distance=distance):
                mol = gto.M(atom=[('H', (0., 0., 0.)), ('H', (0., 0., distance))],
                            basis='def2-tzvpd', verbose=0)
                ref = dft.UKS(mol, xc='wb97m-v').density_fit(
                    auxbasis='def2-universal-jkfit')
                ref.grids.level = 3
                ref.nlcgrids.level = 1
                ref.small_rho_cutoff = 0.
                ref.conv_tol = 1.e-11
                ref.conv_tol_grad = 1.e-8
                ref.max_cycle = 100
                ref.level_shift = .15

                def release(state):
                    if state['cycle'] >= 6:
                        ref.level_shift = 0.

                ref.callback = release
                rows = mol.aoslice_by_atom()[:, 2]
                initial = np.eye(mol.nao)[rows]
                energy = ref.kernel(dm0=np.einsum('si,sj->sij', initial, initial))
                self.assertTrue(ref.converged)
                grad = ref.nuc_grad_method()
                grad.auxbasis_response = True
                grad.grid_response = False
                g = grad.kernel()
                r = evaluate_omol25(mol, unrestricted_singlet=True, return_dm=True)
                self.assertTrue(r['converged'])
                self.assertLess(abs(r['energy'] - energy) * 27211.386245988 / mol.natm, .15)
                self.assertLess(abs(r['grad_qm'] - g).max() * 51422.0675, 5.)
                s = mol.intor_symmetric('int1e_ovlp')
                a, b = r['dm'] @ s
                x, y = ref.make_rdm1() @ s
                self.assertAlmostEqual(np.trace(a @ b), np.trace(x @ y), delta=.001)


    def test_spin_projectors(self):
        from gpu4pyscf.df.df_jk import factorize_dm
        rng = np.random.default_rng(51)
        coeff = np.array([np.linalg.qr(rng.normal(size=(10, 9)))[0] for _ in range(2)])
        for counts in ((4, 3), (2, 0)):
            trial = _OrbitalStep(coeff, np.tile(np.arange(9.), (2, 1)), counts)
            dm = trial.trial_density(rng.normal(size=trial.size))
            a, right = factorize_dm(dm, hermi=1)
            self.assertIsNone(right)
            self.assertEqual(a.shape, (2, 10, max(counts)))
            for s, n in enumerate(counts):
                d, x = cp.asnumpy(dm[s]), cp.asnumpy(a[s])
                np.testing.assert_allclose(x @ x.T, d, atol=1.e-13)
                np.testing.assert_allclose(d @ d, d, atol=1.e-13)
                self.assertAlmostEqual(np.trace(d), n)

    @unittest.skipUnless(getattr(cp, '__gpu4pyscf_cupy_facade__', False), 'SYCL')
    def test_spin_grid_blocks(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 .97', spin=1, basis='def2-tzvpd', verbose=0)
        mf = uks.UKS(mol, xc='wb97m-v')
        mf.grids.level = 3
        mf.grids.build()
        n = mol.nao
        x = np.linalg.inv(np.linalg.cholesky(mol.intor_symmetric('int1e_ovlp'))).T
        trial = _OrbitalStep([x, x], [np.arange(n)] * 2, mol.nelec)
        dm = trial.trial_density(np.random.default_rng(34).normal(size=trial.size))
        ni = mf._numint
        reference = ni.nr_uks(mol, mf.grids, mf.xc, dm)
        ni._spin_density = True
        actual = ni.nr_uks(mol, mf.grids, mf.xc, dm)
        for a, b in zip(actual, reference):
            np.testing.assert_allclose(cp.asnumpy(a), cp.asnumpy(b), rtol=1.e-10, atol=1.e-10)

    def test_grid_correction(self):
        coarse, fine = object(), object()
        state = dict(fine_steps=0, predicted_step=0, last_gradient=1.)
        calls = []

        def integrate(mol, grid, xc, dm):
            calls.append(grid)
            w = 1. if grid is coarse else 3.
            return 2., .5 * w * float(cp.sum(dm * dm)), w * dm

        approx = GridCorrection(integrate, coarse, fine, state)
        d0, d1 = cp.eye(2), 1.25 * cp.eye(2)
        approx(None, coarse, None, d0)
        state['fine_steps'] = 1
        _, energy, v = approx(None, fine, None, d0)
        self.assertEqual(energy, 3.)
        # The SCF driver adds other potential components in place.
        v += 7.
        state['fine_steps'] = 2
        _, energy, v = approx(None, fine, None, d1)
        self.assertEqual(energy, 1.25**2 + 2. + 1.)
        np.testing.assert_allclose(v.get(), (d1 + 2. * d0).get())
        self.assertEqual(state['predicted_step'], 2)
        state.update(fine_steps=3, last_gradient=.003)
        _, energy, v = approx(None, fine, None, d1)
        self.assertEqual(energy, 3. * 1.25**2)
        np.testing.assert_allclose(v.get(), (3. * d1).get())
        state.update(fine_steps=4, last_gradient=1.)
        approx(None, fine, None, d1)
        self.assertEqual(state['predicted_step'], 2)
        self.assertEqual(calls, [coarse, fine, coarse, coarse, fine, fine])

    def test_retained_subspace(self):
        rng = np.random.default_rng(6)
        q, _ = np.linalg.qr(rng.normal(size=(22, 22)))
        w = np.geomspace(1e-7, 1., len(q))
        s = (q * w) @ q.T
        c = q[:, 2:] / np.sqrt(w[2:])
        perturb = rng.normal(size=(20, 20)) * .001
        f = np.diag(np.linspace(-.45, 1.45, 20)) + perturb + perturb.T
        h = s @ c @ f @ c.T @ s
        h = .5 * (h + h.T)
        e, x = _occupied_eig(cp.asarray(h), cp.asarray(c), 5)
        e, x = cp.asnumpy(e), cp.asnumpy(x)
        np.testing.assert_allclose(x.T @ s @ x, np.eye(20), atol=2e-9)
        np.testing.assert_allclose(e[:5], np.linalg.eigvalsh(c.T @ h @ c)[:5], atol=1e-9)
        np.testing.assert_allclose(x[:, 5:].T @ h @ x[:, :5], 0., atol=2e-9)
        np.testing.assert_allclose(np.diag(x.T @ h @ x), e, atol=2e-9)

    def test_refresh_and_fallback(self):
        rng = np.random.default_rng(5243)
        n, nocc = 28, 6
        s = cp.eye(n)
        calls = []

        def full(h, overlap, **kwargs):
            calls.append(1)
            return cp.linalg.eigh(h)

        mf = SimpleNamespace(eig=full, mol=SimpleNamespace(nelectron=2*nocc))
        solver = OccupiedSolver(mf)
        energies = np.r_[np.linspace(-2., -.4, nocc), np.linspace(.3, 2., n-nocc)]
        for step in range(9):
            delta = rng.normal(scale=.005, size=(n, n))
            h = np.diag(energies) + delta + delta.T
            e, c = solver(cp.asarray(h), s)
            target, u = np.linalg.eigh(h)
            co = c.get()[:, :nocc]
            np.testing.assert_allclose(e.get()[:nocc], target[:nocc], atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(co @ co.T, u[:, :nocc] @ u[:, :nocc].T, atol=1.e-9)
            np.testing.assert_allclose((c.T @ c).get(), np.eye(n), atol=1.e-9)
        self.assertEqual(len(calls), 1)
        # A formerly virtual orbital drops below all occupied levels.
        energies[nocc] = -3.
        frame = solver.reference
        h = (frame * cp.asarray(energies)) @ frame.T
        e, c = solver(h, s)
        self.assertEqual(len(calls), 2)
        self.assertAlmostEqual(float(e[0]), -3., places=9)
        np.testing.assert_allclose(solver.reference.get(), c.get(), atol=1.e-10)

    def test_crossing_requires_full_solve(self):
        # The diagonal suggests a gap but the virtual block has a lower state.
        h = np.diag([-.18, -.02, .02, .06])
        h[2, 3] = h[3, 2] = .1
        self.assertIsNone(_occupied_eig(cp.asarray(h), cp.eye(4), 2))
        h = cp.asarray(np.diag([-.2, -.1, -.1, .3]))
        self.assertIsNone(_occupied_eig(h, cp.eye(4), 2))
        self.assertIsNone(_occupied_eig(h, cp.eye(4), 0))
        self.assertIsNone(_occupied_eig(h, cp.eye(4), 4))

    def test_fine_exchange_never_predicted(self):
        mol = water()
        s = cp.asarray(mol.intor_symmetric('int1e_ovlp'))
        eig, v = cp.linalg.eigh(s)
        state = dict(cyc=2, fine=False)
        calls = []

        def full(mol, dm):
            calls.append(state['cyc'])
            return 2 * dm

        mf = SimpleNamespace(get_k=full, get_ovlp=lambda: s)
        prediction = CoarseExchange(mf, state)
        prediction.prepare(mol, v / cp.sqrt(eig))
        np.testing.assert_allclose(cp.asnumpy(prediction.root @ prediction.root),
                                   cp.asnumpy(s), atol=1e-10)
        dm = cp.eye(mol.nao)
        prediction(mol, dm)
        state.update(cyc=3)
        prediction(mol, dm)
        state.update(cyc=4, fine=True)
        np.testing.assert_array_equal(cp.asnumpy(prediction(mol, dm)), 2*np.eye(mol.nao))
        self.assertEqual(calls, [2, 4])
        self.assertIsNone(prediction.anchor)


class FixedGeometry(unittest.TestCase):
    @unittest.skipUnless(getattr(cp, '__gpu4pyscf_cupy_facade__', False), 'SYCL')
    def test_doublet_initial_densities(self):
        from unittest.mock import patch
        from gpu4pyscf.scf import uhf

        mol = gto.M(atom='O 0 0 0; H 0 0 .968', spin=1, basis='def2-tzvpd', verbose=0)
        attempts = []
        original = uhf.UHF.get_init_guess

        def record(mf, mol=None, key='minao', **kw):
            attempts.append(key)
            return original(mf, mol, key, **kw)

        with patch.object(uhf.UHF, 'get_init_guess', record):
            result = evaluate_omol25(mol, max_cycle=50)
            self.assertEqual(attempts, ['atom', 'minao'])
            self.assertTrue(result['converged'])
            self.assertGreater(result['cycles'], 8)
            self.assertLessEqual(result['cycles'], 50)
            attempts.clear()
            single = evaluate_omol25(mol, max_cycle=35, level_shift=.05)
            self.assertEqual(attempts, ['minao'])
            self.assertLessEqual(single['cycles'], 35)
            self.assertTrue(single['converged'])
            self.assertAlmostEqual(result['energy'], single['energy'], delta=5.e-6)
            np.testing.assert_allclose(result['grad_qm'], single['grad_qm'], atol=4.e-5)

    def test_occupied_distance(self):
        from gpu4pyscf.dft._omol25_scf import FixedGeometry as Workspace

        rng = np.random.default_rng(4492)
        n, k = 32, 7
        state = Workspace()
        x = rng.normal(size=(n, n))
        s = x @ x.T + np.eye(n)
        c = np.linalg.inv(np.linalg.cholesky(s).T)
        state.s = cp.asarray(s)
        state.coeff = cp.asarray(c)
        rotate = np.linalg.qr(rng.normal(size=(k, k)))[0]
        for theta in (0., .05, .3, 1.):
            d = c[:, :k].copy()
            d[:, -1] = np.cos(theta) * c[:, k-1] + np.sin(theta) * c[:, k]
            dm = SimpleNamespace(mo_coeff=cp.asarray(d @ rotate))
            self.assertAlmostEqual(state.distance(dm, k), np.sin(theta), delta=2.e-7)
        self.assertEqual(state.distance(object(), k), 0.)

    def test_exchange_response(self):
        from gpu4pyscf.dft._omol25_scf import FixedGeometry as Workspace

        state = Workspace()
        state.k = cp.eye(3)
        state.root = cp.diag(cp.asarray([1., 2., 3.]))
        state.weight = cp.ones((3, 3)) * .2
        state.dm = cp.eye(3)
        delta = cp.ones((3, 3)) * .01
        np.testing.assert_allclose(state.predict_k(state.dm).get(), np.eye(3))
        plus = state.predict_k(state.dm + delta)
        minus = state.predict_k(state.dm - delta)
        np.testing.assert_allclose((plus + minus).get(), 2 * np.eye(3), atol=1.e-14)
        np.testing.assert_allclose(plus.get(), plus.T.get(), atol=1.e-14)
        self.assertAlmostEqual(float(plus[2, 2]), 1.2025)


    def test_first_build_is_exchange(self):
        mf = rks.RKS(water(), xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
        obj = mf.with_df
        obj._fixed_geometry = True
        obj._exchange_cutoff = 5.e-7
        obj.cderi_dtype = np.int16
        with obj.range_coulomb(.3, 1., .15) as rsh:
            self.assertIs(rsh.auxmol, obj.auxmol)
            self.assertEqual(rsh.auxmol.omega, .3)
            self.assertEqual(rsh.int3c2e_cutoff, obj._exchange_cutoff)
        self.assertEqual(obj.auxmol.omega, 0.)
        self.assertEqual(obj.mol.omega, 0.)

    def test_direct_coulomb_energy(self):
        mol = water()
        mf = rks.RKS(mol, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
        obj = mf.with_df
        obj._fixed_geometry = obj._refine_coulomb = True
        obj.int3c2e_cutoff = 1.e-12
        dm = cp.asarray(mf.get_init_guess(key='minao'))
        vj = mf.get_j(mol, dm, 1)
        expected = .5 * float(cp.sum(dm * vj))
        grad = mf.nuc_grad_method()
        grad.jk_energy_per_atom(dm, j_factor=1, k_factor=0, hermi=1)
        self.assertAlmostEqual(obj._last_grad_ej, expected, places=8)

    def test_spin_coulomb_gradient(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 .968', basis='def2-tzvpd', spin=1, verbose=0)
        aux = 'def2-universal-jkfit'
        mf = uks.UKS(mol, xc='wb97m-v').density_fit(auxbasis=aux)
        obj = mf.with_df
        obj._fixed_geometry = obj._refine_coulomb = True
        obj.int3c2e_cutoff = 1.e-12
        dm = cp.asarray(mf.get_init_guess(key='minao'))
        # The Coulomb term depends on the total density, including the
        # cross term between unequal alpha and beta occupations.
        total = dm[0] + dm[1]
        vj = mf.get_j(mol, total, 1)
        expected = .5 * float(cp.sum(total * vj))
        grad = mf.nuc_grad_method()
        args = dict(j_factor=1, k_factor=0, hermi=1)
        original = uks.UKS(mol, xc='wb97m-v').density_fit(auxbasis=aux)
        ref = original.nuc_grad_method().jk_energy_per_atom(dm, **args)
        actual = grad.jk_energy_per_atom(dm, **args)
        np.testing.assert_allclose(actual, ref, atol=2.e-8, rtol=2.e-8)
        self.assertAlmostEqual(obj._last_grad_ej, expected, places=8)

    def test_signed_point_charges(self):
        mol = water()
        rng = np.random.default_rng(11)
        coords = rng.normal(size=(139, 3))
        coords *= 6. / np.linalg.norm(coords, axis=1)[:, None]
        q = rng.uniform(-.1, .1, len(coords))
        mm = mm_mole.create_mm_mol(coords, q, unit='Ang')
        plan = itrf._PointChargeIntegrals(mol, mm)
        h = mol.intor('int1e_grids', grids=mm.atom_coords())
        np.testing.assert_allclose(cp.asnumpy(plan.potential()), -np.einsum('g,gij->ij', q, h),
                                   atol=1e-9, rtol=1e-9)
        dm = rks.RKS(mol).get_init_guess(key='minao')
        gra, grb = plan.gradient(dm)
        qa, qb = itrf._mm_grad_rys(mol, mm, dm)
        np.testing.assert_allclose(gra, qa, atol=2e-8)
        np.testing.assert_allclose(grb, qb, atol=2e-8)
        np.testing.assert_allclose(gra.sum(0) + grb.sum(0), 0., atol=1e-10)
        other = mm_mole.create_mm_mol(coords, -q, unit='Ang')
        reversed_plan = itrf._PointChargeIntegrals(mol, other, plan)
        self.assertIs(reversed_plan.opt, plan.opt)
        np.testing.assert_allclose(cp.asnumpy(reversed_plan.potential()),
                                   -cp.asnumpy(plan.potential()), atol=1e-9)
        moved = mm_mole.create_mm_mol(coords + 1., q, unit='Ang')
        self.assertIsNot(itrf._PointChargeIntegrals(mol, moved, plan).opt, plan.opt)

    def test_charge_sweep(self):
        mol = water()
        xyz = np.array([[1.1, 3., 0.], [3.4, 4.5, .23], [-2., -1., 2.]])
        q = np.array([.13, 0., -.27])
        envs = [(xyz, q), (xyz, q*.5), None, (xyz, np.zeros_like(q)), (xyz+1., q)]
        out = evaluate_omol25_counterfactuals(mol, iter(envs), return_dm=True)
        self.assertEqual(len(out), len(envs))
        s = mol.intor_symmetric('int1e_ovlp')
        for env, result in zip(envs, out):
            self.assertTrue(result['converged'])
            self.assertAlmostEqual(np.trace(result['dm'] @ s), mol.nelectron, places=6)
            mf = rks.RKS(mol, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
            if env is not None and np.any(env[1]):
                mf = itrf.add_mm_charges(mf, *env, unit='Ang')
            mf.grids.level, mf.nlcgrids.level = 3, 1
            mf.small_rho_cutoff = 0
            mf.conv_tol = 1e-10
            e = float(mf.kernel())
            self.assertTrue(mf.converged)
            grad = mf.nuc_grad_method()
            grad.auxbasis_response = True
            grad.grid_response = False
            ref = np.asarray(grad.kernel())
            self.assertLess(abs(e-result['energy'])*27211.386245988/mol.natm, .15)
            force_scale = 27211.386245988/.529177210903
            self.assertLess(np.max(abs(ref-result['grad_qm']))*force_scale, 5.)
            if env is None:
                self.assertIsNone(result['grad_mm'])
            else:
                self.assertEqual(result['grad_mm'].shape, xyz.shape)
                np.testing.assert_array_equal(result['grad_mm'][env[1] == 0], 0.)
                if np.any(env[1]):
                    ref = np.asarray(grad.grad_nuc_mm()) + np.asarray(grad.grad_hcore_mm(mf.make_rdm1()))
                    self.assertLess(np.max(abs(ref-result['grad_mm']))*force_scale, 5.)

    def test_auxiliary_density(self):
        mol = water()
        out = evaluate_omol25(mol, return_ri_rho=True, return_dm=True)
        self.assertTrue(out['converged'])
        aux = df.addons.make_auxmol(mol, 'def2-universal-jkfit')
        fit = out['observables']['ri_rho_coeff']
        rhs = np.einsum('ijP,ij->P', df.incore.aux_e2(mol, aux), out['dm'])
        np.testing.assert_allclose(aux.intor('int2c2e') @ fit, rhs, rtol=2e-6, atol=2e-6)

    def test_empty_and_invalid(self):
        mol = water()
        self.assertEqual(evaluate_omol25_counterfactuals(mol, []), [])
        with self.assertRaises(ValueError):
            evaluate_omol25_counterfactuals(mol, [(None, [.3])])


if __name__ == '__main__':
    unittest.main()
