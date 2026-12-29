# Licensed under the Apache License, Version 2.0.
"""Offline unit tests for Pillar 4 OMol25 runtime QC safety-net and FP64 sentinel hooks."""

import importlib.util
from pathlib import Path
import time
import unittest

import numpy as np

# Load _omol25_qc directly without importing cupy/SYCL so tests run anywhere.
_QC_PATH = Path(__file__).resolve().parents[2] / 'gpu4pyscf' / 'dft' / '_omol25_qc.py'
_SPEC = importlib.util.spec_from_file_location('_omol25_qc', _QC_PATH)
qc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qc)


class RuntimeQCGatesTest(unittest.TestCase):
    def test_input_validation_valid_and_clashes(self):
        ok = qc.validate_omol25_input([8, 1, 1], [[0, 0, 0], [0.757, 0.586, 0], [-0.757, 0.586, 0]], charge=0, multiplicity=1)
        self.assertTrue(ok['passed'])
        self.assertEqual(ok['reasons'], [])

        # Coincident atoms (mirrors real upstream bad records caught in Wave 2)
        clash = qc.validate_omol25_input([6, 6], [[0, 0, 0], [0.0002, 0, 0]], charge=0, multiplicity=1)
        self.assertFalse(clash['passed'])
        self.assertTrue(any(r.startswith('atomic_clash:') for r in clash['reasons']))

        # Odd-electron singlet parity error
        parity = qc.validate_omol25_input([8, 1], [[0, 0, 0], [0, 0, 0.97]], charge=0, multiplicity=1)
        self.assertFalse(parity['passed'])
        self.assertTrue(any(r.startswith('electron_spin_parity_mismatch:') for r in parity['reasons']))

        # Unsupported actinide Z=92
        actinide = qc.validate_omol25_input([92, 9, 9], [[0, 0, 0], [2.0, 0, 0], [-2.0, 0, 0]], charge=0, multiplicity=1)
        self.assertFalse(actinide['passed'])
        self.assertTrue(any('unsupported_elements:[92]' in r for r in actinide['reasons']))

        # Ghost atom Z=0 allowed alongside valid def2-TZVPD 5d ECP element Z=79 (Au)
        ghost = qc.validate_omol25_input([79, 0], [[0, 0, 0], [2.3, 0, 0]], charge=1, multiplicity=1)
        self.assertTrue(ghost['passed'])

    def test_result_validation_hard_gates_and_warnings(self):
        good = {
            'converged': True,
            'energy': -76.4321,
            'energy_scf_raw': -76.4321,
            'grad_qm': np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.005], [0.0, 0.0, -0.005]]),
            'grad_mm': None,
            'observables': {
                'e_vv10': 0.012,
                'e_hfk': -8.5,
                'e_nuc': 9.1,
                'e_qm_img': 0.0,
                'e_emb': -76.4321,
                'ri_rho_nelec': 10.0005,
                'mbis_converged': True,
                'mbis_charges': np.array([-0.8001, 0.4001, 0.4001], dtype=np.float32),
                'ovlp_min_eig': 1.2e-4,
                'ovlp_n_removed': 0,
                'homo_Ha': -0.35,
            },
        }
        t0 = time.perf_counter()
        out = qc.validate_omol25_result(good, nelectron=10, charge=0, expect_mbis=True)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        self.assertTrue(out['passed'])
        self.assertEqual(out['hard_failures'], [])
        self.assertEqual(out['warnings'], [])
        self.assertLess(elapsed_ms, 5.0)

        # Net force failure on finite molecule
        bad_nf = dict(good, grad_qm=np.array([[1e-4, 0, 0], [0, 0, 0], [0, 0, 0]]))
        self.assertFalse(qc.validate_omol25_result(bad_nf, nelectron=10, charge=0)['passed'])
        # Same net force is allowed under external field or PBC
        self.assertTrue(qc.validate_omol25_result(bad_nf, nelectron=10, charge=0, is_pbc=True)['passed'])
        self.assertTrue(qc.validate_omol25_result(bad_nf, nelectron=10, charge=0, external_field=True)['passed'])

        # RI electron count drift
        bad_ri = dict(good, observables=dict(good['observables'], ri_rho_nelec=10.05))
        self.assertFalse(qc.validate_omol25_result(bad_ri, nelectron=10, charge=0)['passed'])

        # MBIS charge drift
        bad_mbis = dict(good, observables=dict(good['observables'], mbis_charges=np.array([-0.8, 0.4, 0.45])))
        self.assertFalse(qc.validate_omol25_result(bad_mbis, nelectron=10, charge=0, expect_mbis=True)['passed'])

        # Soft warnings: overlap near linear dep, spin contamination, unbound vacuum HOMO
        warn_obs = dict(good['observables'], ovlp_min_eig=1.4e-7, ovlp_n_removed=18, s2_dev=0.72, homo_Ha=0.05)
        warn_res = qc.validate_omol25_result(dict(good, observables=warn_obs), nelectron=10, charge=0)
        self.assertTrue(warn_res['passed'])
        self.assertEqual(len(warn_res['warnings']), 4)
        self.assertFalse(qc.validate_omol25_result(dict(good, observables=warn_obs), nelectron=10, charge=0, strict_warnings=True)['passed'])

    def test_fp64_sentinel_determinism_and_comparison(self):
        hits = [qc.should_run_fp64_sentinel(f'frame_{i}', rate=0.001, seed=42) for i in range(20000)]
        # Deterministic across repeated calls
        self.assertEqual(hits[:100], [qc.should_run_fp64_sentinel(f'frame_{i}', rate=0.001, seed=42) for i in range(100)])
        # ~0.1% of 20,000 = ~20 hits (generous 5..50 statistical window)
        self.assertGreaterEqual(sum(hits), 5)
        self.assertLessEqual(sum(hits), 50)
        self.assertFalse(qc.should_run_fp64_sentinel('x', rate=0.0))
        self.assertTrue(qc.should_run_fp64_sentinel('x', rate=1.0))

        base = {'converged': True, 'energy': -100.0, 'grad_qm': np.zeros((10, 3)), 'grad_mm': np.zeros((5, 3))}
        near = {'converged': True, 'energy': -100.0 + 1e-6, 'grad_qm': np.full((10, 3), 1e-5), 'grad_mm': np.zeros((5, 3))}
        far = {'converged': True, 'energy': -100.0 + 1e-3, 'grad_qm': np.full((10, 3), 5e-4), 'grad_mm': np.zeros((5, 3))}
        self.assertTrue(qc.compare_fp64_sentinel(near, base, natm=10)['passed'])
        self.assertFalse(qc.compare_fp64_sentinel(far, base, natm=10)['passed'])


if __name__ == '__main__':
    unittest.main()
