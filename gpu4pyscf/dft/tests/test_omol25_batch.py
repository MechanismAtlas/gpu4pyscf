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

from gpu4pyscf.dft import rks
from gpu4pyscf.dft._omol25_scf import (
    CoarseExchange, GridCorrection, OccupiedSolver, _occupied_eig)
from gpu4pyscf.dft.omol25 import evaluate_omol25, evaluate_omol25_counterfactuals
from gpu4pyscf.qmmm import itrf


def water():
    return gto.M(atom='O 0 0 0; H 0.768 0.594 0; H -0.768 0.594 0',
                 basis='def2-tzvpd', verbose=0)


class OccupiedSpace(unittest.TestCase):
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
