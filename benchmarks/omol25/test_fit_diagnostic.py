# Licensed under the Apache License, Version 2.0.
"""Cross-check frozen-density components with independent total energies."""

import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np

import fit_diagnostic
import labels


class EnergyReport(unittest.TestCase):
    def setUp(self):
        self.g = dict(id='m', numbers=[1, 1], charge=0, multiplicity=1,
                      positions_A=[[0., 0., 0.], [.8, 0., 0.]])
        self.target = dict(self.g, energy_eV=0.)
        scale = .002 / labels.UNITS['ase2014'][0]
        self.row = dict(id='m', geometry_sha256=labels.fingerprint(self.g),
                        converged=True, method='frozen-density-diagnostic',
                        fitted_Ha=scale, change_j_basis_Ha=-.75*scale,
                        change_to_direct_j_Ha=.5*scale, change_to_direct_k_Ha=-.25*scale)

    def test_signed_components(self):
        data = fit_diagnostic.summarize([self.target], [self.row])
        groups = data['frozen_energy']
        self.assertEqual(groups['jkfit']['within_energy_limit'], 0)
        self.assertEqual(groups['jfit_direct_k']['within_energy_limit'], 1)
        self.assertAlmostEqual(groups['jfit_only']['median_abs_meV_atom'], .25)
        self.assertAlmostEqual(groups['direct_k_only']['max_abs_meV_atom'], .75)
        self.assertAlmostEqual(groups['direct_jk']['max_abs_meV_atom'], 1.25)

    def test_no_reference_substitution(self):
        for changes in [dict(method='fp64'), dict(geometry_sha256='wrong'),
                        dict(change_to_direct_k_Ha=float('nan'))]:
            with self.assertRaises(ValueError):
                fit_diagnostic.summarize([self.target], [dict(self.row, **changes)])
        data = fit_diagnostic.summarize([self.target], [dict(self.row, converged=False)])
        self.assertEqual((data['total'], data['converged']), (1, 0))
        self.assertIsNone(data['frozen_energy']['jkfit']['median_abs_meV_atom'])


class InitialGuess(unittest.TestCase):
    def test_first_beta_pair_only(self):
        def eig():
            return np.zeros((2, 4)), np.stack([np.eye(4), np.eye(4)])

        mf = SimpleNamespace(mol=SimpleNamespace(nelec=(2, 2)), eig=eig)
        labels.rotate_initial_beta(mf)
        _, v = mf.eig()
        self.assertIs(mf.eig, eig)
        np.testing.assert_array_equal(v[0], np.eye(4))
        a = np.deg2rad(20.)
        expected = np.eye(4)
        expected[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        np.testing.assert_allclose(v[1], expected)
        np.testing.assert_array_equal(mf.eig()[1][1], np.eye(4))


@unittest.skipUnless(importlib.util.find_spec('pyscf'), 'requires PySCF')
class FrozenDensity(unittest.TestCase):
    def test_geometry_only(self):
        row = dict(id='mol', numbers=[1, 1], charge=0, multiplicity=1,
                   positions_A=[[0., 0., 0.], [.8, 0., 0.]], energy_eV=0.)
        with self.assertRaisesRegex(ValueError, 'geometry-only'):
            fit_diagnostic.diagnostic(row)

    def test_separate_coulomb_and_exchange(self):
        from pyscf import dft, gto, lib

        with lib.with_omp_threads(1):
            for spin, ks in [(0, dft.RKS), (1, dft.UKS)]:
                with self.subTest(spin=spin):
                    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', charge=spin,
                                spin=spin, basis='sto-3g', verbose=0)

                    def build():
                        obj = ks(mol, xc='wb97m-v')
                        obj.grids.level = obj.nlcgrids.level = 0
                        obj.small_rho_cutoff = 0.
                        obj.chkfile = None
                        return obj

                    jk = 'def2-universal-jkfit'
                    base = build().density_fit(auxbasis=jk)
                    base.conv_tol = 1.e-11
                    with self.assertRaisesRegex(ValueError, 'converge'):
                        fit_diagnostic.components(base, None)
                    base.kernel()
                    self.assertTrue(base.converged)
                    dm = np.asarray(base.make_rdm1())
                    parts = fit_diagnostic.components(base, dm)
                    self.assertAlmostEqual(parts['fitted_Ha'], base.e_tot, places=8)
                    k = parts['change_to_direct_k_Ha']
                    # Hold the original J fit fixed to check the exchange term alone.
                    trial = build().density_fit(auxbasis=jk, only_dfj=True)
                    self.assertAlmostEqual(trial.energy_tot(dm=dm), base.e_tot + k, places=8)
                    trial = build().density_fit(auxbasis='def2-universal-jfit', only_dfj=True)
                    self.assertAlmostEqual(trial.energy_tot(dm=dm),
                                           base.e_tot + k + parts['change_j_basis_Ha'], places=8)
                    self.assertAlmostEqual(build().energy_tot(dm=dm),
                                           base.e_tot + k + parts['change_to_direct_j_Ha'], places=8)
