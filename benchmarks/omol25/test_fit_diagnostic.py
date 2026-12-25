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

    def test_relaxed_results_are_separate(self):
        target = dict(self.target, forces_eV_A=np.zeros((2, 3)).tolist())
        grads = dict(fixed=[[0.] * 3] * 2, response=[[.01] * 3] * 2)
        detail = dict(converged=True, energy_Ha=0., jkfit_gradients_Ha_Bohr=grads,
                      alternate_gradients_Ha_Bohr=grads)
        row = dict(self.row, method='relaxed-fit-diagnostic', relaxation=detail)
        results = fit_diagnostic.summarize([target], [row])['self_consistent']
        self.assertEqual(results['jkfit_fixed']['passed'], 0)
        self.assertEqual(results['alternate_fixed']['passed'], 1)
        self.assertEqual(results['alternate_response']['passed'], 0)
        self.assertNotIn('energy_Ha', row)
        self.assertNotIn('gradient_Ha_Bohr', row)
        detail['converged'] = False
        results = fit_diagnostic.summarize([target], [row])['self_consistent']
        self.assertEqual(results['jkfit_fixed']['converged'], 1)
        self.assertEqual(results['alternate_fixed']['converged'], 0)
        self.assertIsNone(results['alternate_response']['max_force_meV_A'])
        detail['converged'] = 1
        with self.assertRaises(ValueError):
            fit_diagnostic.summarize([target], [row])
        with self.assertRaises(ValueError):
            fit_diagnostic.summarize([target], [row, dict(self.row, id='n')])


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

    def test_element_radii_for_ecp_response(self):
        from pyscf import dft, gto, lib
        from pyscf.grad import rks

        with lib.with_omp_threads(1):
            mol = gto.M(atom='Hg 0 0 0; H 0 0 1.6', basis='def2-svp',
                        ecp={'Hg': 'def2-svp'}, spin=1, verbose=0)
            charges = mol.atom_charges().copy()
            self.assertEqual(charges.tolist(), [20, 1])
            grid = dft.gen_grid.Grids(mol)
            grid.level = 0
            grid.build()
            response = fit_diagnostic._response_grid(grid)
            self.assertIsNot(response.mol, mol)
            self.assertEqual(response.mol.atom_charges().tolist(), [80, 1])
            energy = list(rks.grids_noresponse_cc(grid))
            moved = list(rks.grids_response_cc(response))
            self.assertEqual(len(energy), len(moved))
            for (x, w), (y, v, _) in zip(energy, moved):
                np.testing.assert_allclose(x, y, atol=1.e-12, rtol=0.)
                np.testing.assert_allclose(w, v, atol=2.e-11, rtol=1.e-12)
            np.testing.assert_array_equal(mol.atom_charges(), charges)
            self.assertIs(grid.mol, mol)

    def test_relaxation_and_derivative_conventions(self):
        from pyscf import dft, gto, lib

        with lib.with_omp_threads(1):
            mol = gto.M(atom='H 0 0 0; H 0 0 0.82', basis='sto-3g', verbose=0)
            mf = dft.RKS(mol, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
            mf.grids.level = mf.nlcgrids.level = 0
            mf.small_rho_cutoff = 0.
            mf.chkfile = None
            mf.kernel()
            dm = np.asarray(mf.make_rdm1())
            parts = fit_diagnostic.components(mf, dm)
            with self.assertRaisesRegex(ValueError, 'frozen-density'):
                fit_diagnostic.relaxed_diagnostic(mf, dm, dict(parts, fitted_Ha=0.))
            r = fit_diagnostic.relaxed_diagnostic(mf, dm, parts)
            self.assertTrue(r['converged'])
            for key in ('jkfit', 'alternate'):
                result = r[key + '_gradients_Ha_Bohr']
                self.assertEqual(set(result), {'fixed', 'response'})
                self.assertEqual(np.shape(result['fixed']), (2, 3))
                np.testing.assert_allclose(np.sum(result['response'], axis=0), 0.,
                                           atol=1.e-9)
            self.assertTrue(np.allclose(dm, mf.make_rdm1()))
            self.assertEqual(mf.with_df.auxbasis, 'def2-universal-jkfit')
