# Licensed under the Apache License, Version 2.0.
"""Checks for the UKS orbital stability diagnostic."""

import importlib.util
import unittest

import numpy as np

import labels
import spin_restart
import stability


class OccupiedPath(unittest.TestCase):
    def test_metric_and_equal_angle_limit(self):
        rng = np.random.default_rng(8695)
        z = rng.normal(size=(6, 6))
        s = z.T @ z + np.eye(6)
        u = np.linalg.inv(np.linalg.cholesky(s)).T
        x = u[:, :3]
        y = x.copy()
        y[:, 1] = np.cos(.75) * x[:, 1] + np.sin(.75) * u[:, 4]
        mix = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        path = stability._arc(x, y @ mix, s)
        np.testing.assert_allclose(path(0.), x @ x.T, atol=1.e-13)
        np.testing.assert_allclose(path(1.), y @ y.T, atol=1.e-13)
        for t in (-.25, -.125, .125, .25):
            d = path(t)
            np.testing.assert_allclose(d @ s @ d, d, atol=1.e-13)
            self.assertAlmostEqual(np.trace(s @ d), 3.)
            self.assertAlmostEqual(u[:, 4] @ s @ d @ s @ x[:, 1], .5 * np.sin(1.5*t))

    def test_frontier_zero_beta(self):
        coeff = np.stack([np.eye(2), np.eye(2)])
        occ = np.array([[1, 0], [0, 0]])
        x = stability._occupied(coeff, occ)
        y = stability._frontier(coeff, occ, 0, .48)
        self.assertIsNone(stability._frontier(coeff, occ, 1, .48))
        np.testing.assert_array_equal(coeff[0], np.eye(2))
        report, seed = stability._probe(lambda d: -float(d[0, 1, 1]), x, y, np.eye(2), 0., .25)
        self.assertTrue(report['descent'])
        self.assertAlmostEqual(seed[0, 1, 1], np.sin(.48)**2)
        np.testing.assert_array_equal(seed[1], 0.)
        for sample in report['samples']:
            h = sample['step']
            self.assertAlmostEqual(sample['curvature_Ha'], -2*(np.sin(.48*h)/h)**2)

    def test_narrow_double_well(self):
        a = np.eye(2)[:, :1]
        b = np.array([[np.cos(1.)], [np.sin(1.)]])

        def energy(d):
            p = d[0, 1, 1]
            return float(p * (p - .032 + .01 * d[0, 0, 1]))

        report, seed = stability._probe(energy, [a, a], [b, a], np.eye(2), 0., .25)
        self.assertTrue(report['descent'])
        self.assertEqual(report['restart_step'], -.125)
        self.assertEqual([s['step'] for s in report['samples']], [.25, .125, .0625])
        self.assertGreater(report['samples'][0]['minus_Ha'], 0.)
        self.assertAlmostEqual(energy(seed), report['samples'][1]['minus_Ha'])
        np.testing.assert_allclose(seed @ seed, seed, atol=1.e-14)

        def one_radius(d):
            p = d[0, 1, 1]
            return float(p * (p - .008) * (p - .03))

        report, seed = stability._probe(one_radius, [a, a], [b, a], np.eye(2), 0., .25)
        self.assertFalse(report['descent'])
        self.assertIsNone(seed)
        self.assertIsNone(report['restart_step'])
        self.assertEqual(len(report['samples']), 3)

    def test_decline_slope_noise_and_invalid_modes(self):
        a = np.eye(2)[:, :1]
        b = np.array([[.6], [.8]])
        for e in (lambda d: float(d[0, 1, 0]), lambda d: -1.e-12,
                  lambda d: float(d[0, 1, 1])):
            report, seed = stability._probe(e, [a, a], [b, b], np.eye(2), 0., .25)
            self.assertFalse(report['descent'])
            self.assertIsNone(seed)
        with self.assertRaises(ValueError):
            stability._arc(a, b*2, np.eye(2))
        with self.assertRaises(ValueError):
            stability._probe(lambda d: float('nan'), [a, a], [b, b], np.eye(2), 0., .25)
        with self.assertRaises(ValueError):
            stability._probe(lambda d: 0., [a, a], [b, b], np.eye(2), float('inf'), .25)
        with self.assertRaises(ValueError):
            stability._occupied([np.eye(2)], [np.array([.5, .5])])


class FrontierRestart(unittest.TestCase):
    def test_paired_spin_rotation(self):
        rng = np.random.default_rng(1021)
        x = rng.normal(size=(8, 8))
        s = x.T @ x + np.eye(len(x))
        c = np.linalg.inv(np.linalg.cholesky(s)).T
        both = np.stack([c, c])
        a = .2
        out = spin_restart.rotate(both, 3, a)
        np.testing.assert_array_equal(both[0], c)
        np.testing.assert_array_equal(both[1], c)
        for i, sign in enumerate((1, -1)):
            m = c.T @ s @ out[i]
            ref = np.eye(8)
            ref[2:4, 2:4] = [[np.cos(a), -sign*np.sin(a)], [sign*np.sin(a), np.cos(a)]]
            np.testing.assert_allclose(m, ref, atol=2.e-14)
            np.testing.assert_allclose(out[i].T @ s @ out[i], np.eye(8), atol=2.e-14)
        restored = spin_restart.rotate(out, 3, -a)
        np.testing.assert_allclose(restored, both, atol=2.e-14)
        for n, angle in ((0, a), (8, a), (4, 0.), (4, float('nan'))):
            with self.assertRaises(ValueError):
                spin_restart.rotate(both, n, angle)

    def test_require_blind_singlet(self):
        g = dict(id='h', numbers=[1, 1], positions_A=[[0, 0, 0], [0, 0, 1]],
                 charge=0, multiplicity=1)
        with self.assertRaisesRegex(ValueError, 'geometry-only'):
            spin_restart.diagnostic(g)
        g['unrestricted_singlet'] = True
        with self.assertRaisesRegex(ValueError, 'geometry-only'):
            spin_restart.diagnostic(dict(g, energy_Ha=-1.))
        with self.assertRaisesRegex(ValueError, 'Invalid start'):
            spin_restart.diagnostic(g, angle=0.)



class Diagnostic(unittest.TestCase):
    def setUp(self):
        self.g = dict(id='test', charge=0, numbers=[1, 1, 1], multiplicity=2,
                      positions_A=[[0., 0., 0.], [.74, 0., 0.], [1.7, 1.8, .2]])

    def test_geometry_only(self):
        for row in (dict(self.g, energy_eV=-123.), dict(self.g, multiplicity=1)):
            with self.assertRaises(ValueError):
                stability.diagnostic(row)

    @unittest.skipUnless(importlib.util.find_spec('pyscf'), 'Requires PySCF')
    def test_real_doublet(self):
        result = stability.diagnostic(self.g, restarts=0, forces=True)
        self.assertEqual(labels.fingerprint(self.g), result['geometry_sha256'])
        self.assertNotIn('energy_Ha', result)
        attempt, = result['attempts']
        self.assertTrue(attempt['converged'])
        self.assertTrue(np.isfinite(attempt['energy_Ha']))
        self.assertTrue(np.isfinite(attempt['gradient_Ha_Bohr']).all())
        self.assertEqual(np.shape(attempt['gradient_Ha_Bohr']), (3, 3))
        for spin in ('alpha', 'beta'):
            self.assertEqual(len(attempt[spin]['samples']), 2)


if __name__ == '__main__':
    unittest.main()
