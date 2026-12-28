# Licensed under the Apache License, Version 2.0.
"""Regression checks for fixed-geometry field order and FP64 pairing."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import counterfactuals as cf
import perturbations


class FieldSeries(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[1., 0., 2.], [0., 1., 2.], [-1., 2., 3.]])
        self.charges = np.array([.2, -.3, 0.])
        self.mol = SimpleNamespace(natm=2, atom_coords=lambda unit=None: np.eye(2, 3))
        self.inputs = self.mol, self.xyz, self.charges

    def test_ordinary_inputs(self):
        with patch.object(cf, 'enzyme', return_value=self.inputs):
            mol, todo = cf.prepare('bundle', Path('refs'), cf.CASES)
        self.assertIs(mol, self.mol)
        self.assertEqual([p.name for _, _, p in todo],
                         [f'fp64_{key}.npz' for key in cf.CASES])

    def test_both_orders_share_exact_references(self):
        with patch.object(perturbations, 'displaced', return_value=self.inputs) as build:
            _, forward = cf.prepare('bundle', Path('r'), ['native', 'vac'], 11)
            _, backward = cf.prepare('bundle', Path('r'), ['vac', 'native'], 11)
            _, changed = cf.prepare('bundle', Path('r'), ['quad', 'half'], 23)
            self.assertEqual(build.call_count, 3)
            build.assert_called_with('bundle', 23)
        self.assertEqual([p.name for _, _, p in forward],
                         ['fp64_d11.npz', 'fp64_d11_vac.npz'])
        self.assertEqual([p.name for _, _, p in changed],
                         ['fp64_d23_quad.npz', 'fp64_d23_half.npz'])
        for (k, a, p), (kk, b, pp) in zip(forward, reversed(backward)):
            self.assertEqual((k, p), (kk, pp))
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(backward[0][1][1], 0.)
        np.testing.assert_array_equal(backward[1][1][1], self.charges)
        self.assertEqual(changed[0][1][0].shape, (len(self.xyz) + 4, 3))
        np.testing.assert_array_equal(changed[1][1][1], .5 * self.charges)

    def test_invalid_indices(self):
        with patch.object(perturbations, 'displaced') as build:
            for i in (0, -1, len(perturbations.QM_SIGMA) + 1):
                with self.assertRaises(ValueError):
                    cf.prepare('bundle', Path('r'), ['native'], i)
            build.assert_not_called()

    def test_displaced_force_gate(self):
        xyz, q = self.xyz, self.charges
        qm, mm = np.zeros((2, 3)), np.zeros_like(xyz)
        r = dict(grad_qm=qm.copy(), grad_mm=mm.copy(), energy=-1., converged=True)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fp64_d11.npz'
            np.savez(path, e_tot=-1., g_qm=qm, g_mm=mm, mm_charges=q,
                     qm_coords_bohr=self.mol.atom_coords(), mm_coords_ang=xyz)
            for error, ok in ((0., True), (4.9, True), (5.01, False)):
                r['grad_qm'][1, 2] = error * cf.BOHR_ANGSTROM / cf.HARTREE_MEV
                score = cf.compare(self.mol, (xyz, q), r, path)
                self.assertAlmostEqual(score['max_qm_meV_A'], error)
                self.assertEqual(score['ok'], ok)
            r['grad_qm'].fill(0.)
            for error, ok in ((4.99, True), (5.01, False)):
                r['grad_mm'][0, 1] = error * cf.BOHR_ANGSTROM / cf.HARTREE_MEV
                score = cf.compare(self.mol, (xyz, q), r, path)
                self.assertAlmostEqual(score['max_mm_meV_A'], error)
                self.assertEqual(score['ok'], ok)
            r['grad_mm'].fill(0.)
            self.assertTrue(cf.compare(self.mol, (xyz, q), r, path)['ok'])
            bad = dict(r, converged=False)
            self.assertFalse(cf.compare(self.mol, (xyz, q), bad, path)['ok'])
            for other in ((xyz, -q), (xyz + 1.e-6, q)):
                with self.assertRaises(AssertionError):
                    cf.compare(self.mol, other, r, path)
            with self.assertRaises(ValueError):
                cf.compare(self.mol, (xyz, q), dict(r, grad_mm=mm[:-1]), path)
            r['grad_mm'][2, 1] = 1.e-18
            with self.assertRaises(AssertionError):
                cf.compare(self.mol, (xyz, q), r, path)


if __name__ == '__main__':
    unittest.main()
