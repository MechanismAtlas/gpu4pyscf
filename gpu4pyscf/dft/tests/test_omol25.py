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
import numpy as np
from pyscf import gto
from gpu4pyscf.dft import rks as gpu_rks, uks as gpu_uks
from gpu4pyscf.dft.omol25 import evaluate_omol25
from gpu4pyscf.qmmm import itrf as gpu_qmmm

HA_TO_MEV = 27211.386245988
BOHR_TO_ANG = 0.529177210903


class KnownValues(unittest.TestCase):
    def test_omol25_rks_qmmm(self):
        mol = gto.M(
            atom='''
                O  0.000  0.000  0.000
                H  0.757  0.586  0.000
                H -0.757  0.586  0.000
                O  2.900  0.000  0.000
                H  3.486  0.757  0.000
                H  3.486 -0.757  0.000
            ''',
            basis='def2-tzvpd',
            charge=0,
            spin=0,
            verbose=0,
        )
        mm_coords = np.array([[0.0, 0.0, 4.0], [2.9, 0.0, -4.0], [5.0, 5.0, 5.0]])
        mm_charges = np.array([0.35, -0.35, 0.0])

        mf_ref = gpu_rks.RKS(mol, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
        mf_ref.verbose = 0
        mf_ref.small_rho_cutoff = 0
        mf_ref.grids.level = 3
        mf_ref.nlcgrids.level = 1
        mf_ref.conv_tol = 1e-10
        mf_ref = gpu_qmmm.add_mm_charges(mf_ref, mm_coords[:2], mm_charges[:2], unit='Ang')
        e_ref = float(mf_ref.kernel())
        g_ref = mf_ref.nuc_grad_method()
        g_ref.auxbasis_response = True
        g_ref.grid_response = False
        gqm_ref = np.asarray(g_ref.kernel(), dtype=np.float64)
        dm_ref = mf_ref.make_rdm1()
        gmm_ref = np.zeros((3, 3), dtype=np.float64)
        gmm_ref[:2] = np.asarray(g_ref.grad_nuc_mm()) + np.asarray(g_ref.grad_hcore_mm(dm_ref))

        res = evaluate_omol25(mol, mm_coords, mm_charges, cderi_dtype=np.int16, return_dm=True)
        self.assertTrue(res['converged'])
        de = abs(res['energy'] - e_ref) * HA_TO_MEV / mol.natm
        df_qm = float(np.max(np.abs(res['grad_qm'] - gqm_ref))) * HA_TO_MEV / BOHR_TO_ANG
        df_mm = float(np.max(np.abs(res['grad_mm'] - gmm_ref))) * HA_TO_MEV / BOHR_TO_ANG
        self.assertLess(de, 0.15)
        self.assertLess(df_qm, 5.0)
        self.assertLess(df_mm, 1.0)
        self.assertEqual(res['grad_mm'].shape, (3, 3))
        np.testing.assert_allclose(res['grad_mm'][2], 0.0, atol=1e-12)

        # Warm-start path
        res_w = evaluate_omol25(mol, mm_coords, mm_charges, cderi_dtype=np.int16, dm0=res['dm'])
        self.assertTrue(res_w['converged'])
        de_w = abs(res_w['energy'] - e_ref) * HA_TO_MEV / mol.natm
        self.assertLess(de_w, 0.15)

    def test_omol25_uks(self):
        mol = gto.M(
            atom='''
                C  0.000  0.000  0.000
                H  1.079  0.000  0.000
                H -0.539  0.934  0.000
                H -0.539 -0.934  0.000
            ''',
            basis='def2-tzvpd',
            charge=0,
            spin=1,
            verbose=0,
        )
        mf_ref = gpu_uks.UKS(mol, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
        mf_ref.verbose = 0
        mf_ref.small_rho_cutoff = 0
        mf_ref.grids.level = 3
        mf_ref.nlcgrids.level = 1
        mf_ref.conv_tol = 1e-10
        e_ref = float(mf_ref.kernel())
        g_ref = mf_ref.nuc_grad_method()
        g_ref.auxbasis_response = True
        g_ref.grid_response = False
        gqm_ref = np.asarray(g_ref.kernel(), dtype=np.float64)

        res = evaluate_omol25(mol, cderi_dtype=np.int16)
        self.assertTrue(res['converged'])
        de = abs(res['energy'] - e_ref) * HA_TO_MEV / mol.natm
        df_qm = float(np.max(np.abs(res['grad_qm'] - gqm_ref))) * HA_TO_MEV / BOHR_TO_ANG
        self.assertLess(de, 0.15)
        self.assertLess(df_qm, 5.0)


if __name__ == '__main__':
    unittest.main()
