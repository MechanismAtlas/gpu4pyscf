# Licensed under the Apache License, Version 2.0.
"""Fail-closed corruption & round-trip regression suite for EE QC + typed EE shards."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_QC_SPEC = importlib.util.spec_from_file_location('_omol25_qc', _ROOT / 'gpu4pyscf' / 'dft' / '_omol25_qc.py')
qc = importlib.util.module_from_spec(_QC_SPEC)
_QC_SPEC.loader.exec_module(qc)

_EE_SPEC = importlib.util.spec_from_file_location('ee_shards', _ROOT / 'benchmarks' / 'omol25' / 'ee_shards.py')
ee = importlib.util.module_from_spec(_EE_SPEC)
_EE_SPEC.loader.exec_module(ee)


def _valid_record():
    inp = {
        'parent_snapshot_id': 'snap_0001',
        'probe_type': 'native',
        'z_qm': [8, 1, 1],
        'r_qm_ang': [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
        'charge': 0,
        'multiplicity': 1,
        'is_pbc': True,
        'lattice_ang': np.eye(3) * 20.0,
        'r_mm_ang': [[3.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        'q_mm': [-0.8, 0.8],
        'a_mm_ang': [0.66, 0.31],
        'mm_width_convention': 'gaussian_a_zeta_inv_a2_erf_r_over_a',
        'ewald_bg_convention': 'zero_mean_point_ewald',
        'fragment_id': np.array([0, 0, 0], dtype=np.int32),
        'boundary_meta': {'n_links': 0, 'n_virtual_sites': 0, 'links': [], 'virtual_sites': []},
        'fragment_meta': {'n_fragments': 1, 'fragment_atom_counts': [3]},
        'classical_tier_meta': {'tier_label': 'tier_S', 'n_promoted_waters': 0, 'e_lj_cross_promoted_water_ha': 0.0},
    }
    q_tl = np.zeros((3, 3, 3), dtype=np.float64)
    q_tl[:, 0, 0] = 0.2
    q_tl[:, 1, 1] = -0.1
    q_tl[:, 2, 2] = -0.1
    res = {
        'converged': True,
        'energy': -76.4321,
        'energy_scf_raw': -76.4321,
        'grad_qm': np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.005], [0.0, 0.0, -0.005]]),
        'grad_mm': np.array([[0.002, 0.0, 0.0], [-0.002, 0.0, 0.0]]),
        'observables': {
            'primary_conservative_target': 'periodic_total',
            'split_derivatives_conservative': False,
            'e_total_periodic': -76.4321,
            'e_emb': -76.4310,
            'e_qm_img': -0.0011,
            'e_vv10': 0.012,
            'e_hfk': -8.5,
            'e_nuc': 9.1,
            'q_qm_formal': 0.0,
            'q_mm_sum': 0.0,
            'q_cell_sum': 0.0,
            'ewald_bg_convention': 'zero_mean_point_ewald',
            'mm_width_convention': 'gaussian_a_zeta_inv_a2_erf_r_over_a',
            'mm_ewald_pot': (np.zeros(3), np.zeros((3, 3)), np.zeros((3, 3, 3))),
            'phi_mm_far_au': np.zeros(3),
            'E_mm_far_au': np.zeros((3, 3)),
            'gradE_mm_far_au': np.zeros((3, 3, 3)),
            'ri_rho_coeff': np.ones(12, dtype=np.float64) * 0.1,
            'ri_rho_nelec': 10.0002,
            'ri_rho_auxbasis': 'def2-universal-jfit',
            'becke_spin_pop': np.zeros(3, dtype=np.float64),
            'grids_level': 4,
            'nlcgrids_level': 1,
            'ewald_charge_partition': 'becke',
            'ewald_eta_bohr_inv': 0.18,
            'ewald_b_Ha_e2': 0.0012,
            'rcut_hcore_bohr': 18.0,
            's2': 0.0,
            's2_dev': 0.0,
            'lumo_Ha': 0.05,
            'frozen_work_fwd_Ha': -0.012,
            'frozen_work_rev_Ha': -0.018,
            'polarization_relax_Ha': -0.003,
            'variational_bracket_ok': True,
            'frozen_work_same_internal_op': True,
            'mbis_converged': True,
            'mbis_charges': np.array([-0.8, 0.4, 0.4]),
            'mbis_pop_e': np.array([8.8, 0.6, 0.6]),
            'mbis_dipoles': np.zeros((3, 3)),
            'mbis_quadrupoles': q_tl,
            'mbis_quadrupole_convention': 'traceless_half_3M_minus_trI',
            'mbis_m3_bohr3': np.array([5.0, 1.0, 1.0]),
            'mbis_widths': np.array([0.6, 0.3, 0.3]),
            'ovlp_min_eig': 1.5e-4,
            'ovlp_n_removed': 0,
            'homo_Ha': -0.35,
        },
    }
    return inp, res


class FailClosedQCAndEEShardTest(unittest.TestCase):
    def test_astra_fail_open_regressions_all_rejected(self):
        # 1. Missing gradients on PBC MM record MUST fail closed.
        r_missing = dict(converged=True, energy=-2.0)
        out = qc.validate_omol25_result(r_missing, is_pbc=True, has_mm=True, strict_warnings=True)
        self.assertFalse(out['passed'])
        self.assertIn('missing_grad_qm', out['hard_failures'])
        self.assertIn('missing_grad_mm', out['hard_failures'])

        # 2. NaNs in auxiliary observables and extreme force MUST fail closed.
        bad = dict(
            **r_missing,
            grad_qm=[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            grad_mm=[[1.0, 0.0, 0.0]],
            observables=dict(
                ri_rho_coeff=[np.nan],
                s2_dev=np.nan,
                ovlp_min_eig=np.nan,
                homo_Ha=np.nan,
                mbis_converged=True,
                mbis_charges=[0.0, 0.0],
                mbis_m3_bohr3=[np.nan],
            ),
        )
        out_bad = qc.validate_omol25_result(
            bad, nelectron=2, charge=0, is_pbc=True, has_mm=True, expect_mbis=True, strict_warnings=True
        )
        self.assertFalse(out_bad['passed'])
        for k in ('ri_rho_coeff', 's2_dev', 'ovlp_min_eig', 'homo_Ha', 'mbis_m3_bohr3'):
            self.assertIn(f'nonfinite_observable:{k}', out_bad['hard_failures'])

        # 3. Sentinel comparison against reference missing gradients MUST fail closed.
        sent = qc.compare_fp64_sentinel(bad, r_missing, natm=2)
        self.assertFalse(sent['passed'])
        self.assertEqual(sent['reason'], 'missing_grad_qm')

        # 4. Fractional atomic number Z=1.9 MUST fail closed.
        z_bad = qc.validate_omol25_input([1.9], [[0.0, 0.0, 0.0]], 0, 2)
        self.assertFalse(z_bad['passed'])
        self.assertTrue(any('non_integer_atomic_numbers' in r for r in z_bad['reasons']))

    def test_ee_shard_roundtrip_and_single_field_corruption_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = ee.EEShardWriter(
                tmp, 'shard_00001', producer_git_sha='deadbeef', dft_settings_hash='cfg123'
            )
            inp, res = _valid_record()
            sent = dict(res, energy=res['energy'] + 1e-7)
            r0 = writer.add_record('rec_ok', inp, res, fp64_sentinel_result=sent)
            self.assertTrue(r0['promoted'], r0['failures'])

            # Duplicate digest rejected
            r_dup = writer.add_record('rec_dup', inp, res)
            self.assertFalse(r_dup['promoted'])

            # Single-field corruptions: every one MUST be quarantined
            corruptions = []
            # a) non-neutral PBC cell
            inp_c = dict(inp, q_mm=[-0.8, 0.6])
            corruptions.append(('non_neutral', inp_c, res, None))
            # b) missing grad_mm
            res_no_mm = dict(res, grad_mm=None)
            corruptions.append(('missing_gmm', dict(inp, parent_snapshot_id='s2'), res_no_mm, None))
            # c) NaN in ri_rho_coeff
            res_nan_ri = dict(res, observables=dict(res['observables'], ri_rho_coeff=np.array([np.nan] * 12)))
            corruptions.append(('nan_ri', dict(inp, parent_snapshot_id='s3'), res_nan_ri, None))
            # d) non-traceless MBIS quadrupole
            bad_q = np.ones((3, 3, 3), dtype=np.float64)
            res_bad_q = dict(res, observables=dict(res['observables'], mbis_quadrupoles=bad_q))
            corruptions.append(('bad_quad', dict(inp, parent_snapshot_id='s4'), res_bad_q, None))
            # e) non-positive Gaussian radius
            corruptions.append(('zero_rad', dict(inp, parent_snapshot_id='s5', a_mm_ang=[0.66, 0.0]), res, None))
            # f) sentinel missing forces
            corruptions.append(('bad_sent', dict(inp, parent_snapshot_id='s6'), res, dict(converged=True, energy=res['energy'])))

            for name, c_inp, c_res, c_sent in corruptions:
                out = writer.add_record(f'bad_{name}', c_inp, c_res, fp64_sentinel_result=c_sent)
                self.assertFalse(out['promoted'], f'Corruption {name} unexpectedly promoted!')

            paths = writer.finalize()
            self.assertIn('quarantine', paths)
            manifest, loaded = ee.read_ee_shard(paths['manifest'])
            self.assertEqual(manifest['schema_version'], 'aether.ee-shard/2')
            self.assertEqual(manifest['n_promoted'], 1)
            self.assertEqual(manifest['n_quarantined'], 1 + len(corruptions))
            self.assertEqual(len(loaded), 1)
            m0 = loaded[0]['meta']
            a0 = loaded[0]['arrays']
            self.assertEqual(m0['primary_conservative_target'], 'periodic_total')
            self.assertFalse(m0['split_derivatives_conservative'])
            self.assertEqual(m0['ri_rho_auxbasis'], 'def2-universal-jfit')
            self.assertEqual(m0['grids_level'], 4)
            self.assertEqual(m0['nlcgrids_level'], 1)
            self.assertAlmostEqual(m0['frozen_work_fwd_Ha'], -0.012)
            self.assertAlmostEqual(m0['polarization_relax_Ha'], -0.003)
            self.assertTrue(m0['variational_bracket_ok'])
            self.assertEqual(m0['boundary_meta']['n_links'], 0)
            self.assertEqual(m0['fragment_meta']['n_fragments'], 1)
            self.assertEqual(m0['classical_tier_meta']['tier_label'], 'tier_S')
            np.testing.assert_allclose(a0['grad_qm_ha_bohr'], res['grad_qm'])
            np.testing.assert_allclose(a0['grad_mm_ha_bohr'], res['grad_mm'])
            np.testing.assert_allclose(a0['becke_spin_pop'], np.zeros(3))
            np.testing.assert_array_equal(a0['fragment_id'], np.array([0, 0, 0], dtype=np.int32))

            # Torn / corrupted payload file detected by readback SHA-256 check
            with paths['npz'].open('ab') as fp:
                fp.write(b'corrupt')
            with self.assertRaises(ValueError):
                ee.read_ee_shard(paths['manifest'])


if __name__ == '__main__':
    unittest.main()
