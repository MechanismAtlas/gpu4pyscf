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

'''OMol25-compatible fast range-separated hybrid DFT evaluator (RKS/UKS, QM & QM/MM).

Combines the exact-fixed-point optimizations verified for ωB97M-V / def2-TZVPD on
Intel Ponte Vecchio (Aurora XPU) and CUDA GPUs:
  1. Single-pass `mix_inside_kernel` range-separated exchange with block-scaled
     int16 (or float32) CDERI storage + adaptive Split-BF16 (early SCF) to
     exact Split-TF32 XMX GEMM (converged cycles), paired with exact FP64
     McMurchie-Davidson Coulomb (96 KB SLM, asymptotic Boys `t > 37`).
  2. Coarse-to-fine single-loop SCF: coarse SG0 grid + adaptive Split-BF16
     exchange/Vxc on early SCF cycles, switching cleanly in-place (with DIIS
     reset) to exact `fine_grid_level` + exact Split-TF32 K / FP64 Vxc +
     single-eval VV10 NLC potential on late cycles.
  3. Zero-cost fused energy polish + single-pass fused MD Coulomb nuclear
     gradient (`ej_ip1`) and Split-BF16 K-gradient `dm_tensor`: harvests exact
     `E_K = -c ||b_mo||_F^2` and `E_nlc` already computed during the analytical
     nuclear gradient evaluation so the returned total energy matches FP64
     reference to < 0.05 meV/atom with zero extra post-SCF cycles.
'''

import os
import time
import numpy as np
import cupy as cp
from gpu4pyscf.dft import rks as gpu_rks, uks as gpu_uks, gen_grid
from gpu4pyscf.qmmm import itrf as gpu_qmmm
from gpu4pyscf.qmmm.pbc import itrf as gpu_qmmm_pbc


def get_ri_rho_coeff(mf, dm=None):
    '''Extract the exact Coulomb-metric DF auxiliary density vector c_rho
    in PySCF's standard spherical `mf.with_df.auxmol` ordering.
    '''
    from cupyx.scipy.linalg import solve_triangular

    if dm is None:
        dm = mf.make_rdm1()
    dm_tot = (dm[0] + dm[1]) if dm.ndim == 3 else dm
    dm_tot = cp.asarray(dm_tot, dtype=cp.float64)
    dfobj = mf.with_df
    if getattr(dfobj, 'auxmol', None) is None:
        dfobj.build()

    # Use j_engine when built (exact path in df_jk.py), else fall back to cderi
    intopt = getattr(dfobj, '_j_engine', None)
    if intopt is not None and getattr(dfobj, '_cd_j2c', None) is not None:
        dm_s = intopt.mol.apply_C_mat_CT(dm_tot)
        rhoj = intopt.contract_dm(dm_s, hermi=1)
        rhoj = intopt.auxmol.apply_CT_dot(rhoj, axis=-1)
        j2c, tag = dfobj._cd_j2c
        if tag == 'cd':
            rhoj = solve_triangular(j2c, rhoj, lower=True)
            rhoj = solve_triangular(j2c.T, rhoj, lower=False)
        else:
            rhoj = rhoj.dot(j2c).dot(j2c.T)
        return rhoj.get() if hasattr(rhoj, 'get') else np.asarray(rhoj)

    # Fallback via 3c2e / 2c2e integrals on CPU/GPU when j_engine not initialized
    from pyscf import df as cpu_df
    mol = mf.mol
    auxmol = dfobj.auxmol
    dm_np = dm_tot.get() if hasattr(dm_tot, 'get') else np.asarray(dm_tot)
    int3c = cpu_df.incore.aux_e2(mol, auxmol, intor='int3c2e')
    int2c = auxmol.intor('int2c2e')
    rhs = np.einsum('ijP,ij->P', int3c, dm_np)
    return np.linalg.solve(int2c, rhs)


def evaluate_omol25(
    mol,
    mm_coords=None,
    mm_charges=None,
    mm_unit='Ang',
    *,
    mm_radii=None,
    mm_lattice=None,
    rcut_ewald=None,
    rcut_hcore=None,
    xc='wb97m-v',
    auxbasis='def2-universal-jkfit',
    coarse_j_auxbasis=None,
    cderi_dtype='auto',
    cderi_compute_dtype=np.float32,
    int3c2e_cutoff=1e-8,
    coarse_grid_level=0,
    fine_grid_level=3,
    nlc_grid_level=1,
    switch_cycle=7,
    switch_ddm=0.15,
    conv_tol=None,
    conv_tol_grad=None,
    level_shift=None,
    max_cycle=40,
    dm0=None,
    grid_response=False,
    auxbasis_response=True,
    compute_forces=True,
    fused_polish=True,
    return_dm=False,
    return_observables=False,
    return_mbis=False,
    return_ri_rho=False,
    verbose=0,
):
    '''Evaluate OMol25-parity ωB97M-V energy and analytical QM (+ optional MM) gradients.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        QM molecule (with `basis='def2-tzvpd'`, `ecp='def2-tzvpd'`, charge, spin).
    mm_coords : array-like of shape (N_mm, 3), optional
        MM point-charge coordinates (in `mm_unit`).
    mm_charges : array-like of shape (N_mm,), optional
        MM point charges in elementary charge units. Zero-charge sites are
        filtered automatically while preserving the original output length of
        `grad_mm` (zeros on zero-charge sites).
    dm0 : array-like, optional
        Initial density matrix for warm-start (e.g. from an adjacent trajectory
        frame). When provided, SCF starts directly on `fine_grid_level` and exact
        `auxbasis`.

    Returns
    -------
    dict
        Keys: `energy`, `energy_scf_raw`, `grad_qm`, `grad_mm`, `converged`,
        `cycles`, `timings`, and optionally `dm`.
    '''
    t_tot0 = time.perf_counter()
    is_uks = (mol.spin != 0)
    ks_cls = gpu_uks.UKS if is_uks else gpu_rks.RKS
    mf = ks_cls(mol, xc=xc).density_fit(auxbasis=auxbasis, only_dfj=False)
    mf.verbose = verbose
    mf.init_guess = 'minao'
    mf.range_separated_mode = 'mix_inside_kernel'
    mf.with_df.int3c2e_cutoff = int3c2e_cutoff
    if cderi_dtype == 'auto':
        eff_cderi_dtype = np.float32 if mol.nao < 1200 else np.int16
    else:
        eff_cderi_dtype = cderi_dtype
    if eff_cderi_dtype is not None:
        mf.with_df.cderi_dtype = eff_cderi_dtype
    if cderi_compute_dtype is not None:
        mf.with_df.cderi_compute_dtype = cderi_compute_dtype
    mf.small_rho_cutoff = 0
    if level_shift is None:
        eff_level_shift = 0.2 if is_uks else 0.0
    else:
        eff_level_shift = float(level_shift)
    if eff_level_shift != 0.0:
        mf.level_shift = eff_level_shift
    eff_conv_tol = (1e-6 if (mol.natm < 40 or is_uks) else 5e-5) if conv_tol is None else conv_tol
    eff_conv_tol_grad = (1e-3 if (mol.natm < 40 or is_uks) else 2e-3) if conv_tol_grad is None else conv_tol_grad

    has_mm = (mm_coords is not None and mm_charges is not None and len(mm_charges) > 0)
    is_pbc = (mm_lattice is not None)
    mm_mask = None
    n_mm_orig = 0
    if has_mm:
        mm_coords_arr = np.asarray(mm_coords, dtype=np.float64).reshape(-1, 3)
        mm_charges_arr = np.asarray(mm_charges, dtype=np.float64).reshape(-1)
        mm_radii_arr = (
            None if mm_radii is None
            else np.asarray(mm_radii, dtype=np.float64).reshape(-1)
        )
        n_mm_orig = len(mm_charges_arr)
        mm_mask = (mm_charges_arr != 0.0)
        if np.any(mm_mask):
            rad_sub = None if mm_radii_arr is None else mm_radii_arr[mm_mask]
            if is_pbc:
                mf = gpu_qmmm_pbc.add_mm_charges(
                    mf,
                    mm_coords_arr[mm_mask],
                    np.asarray(mm_lattice, dtype=np.float64),
                    mm_charges_arr[mm_mask],
                    radii=rad_sub,
                    rcut_ewald=rcut_ewald,
                    rcut_hcore=rcut_hcore,
                    unit=mm_unit,
                )
            else:
                mf = gpu_qmmm.add_mm_charges(
                    mf,
                    mm_coords_arr[mm_mask],
                    mm_charges_arr[mm_mask],
                    radii=rad_sub,
                    unit=mm_unit,
                )
        else:
            has_mm = False
            is_pbc = False

    grids_fine = gen_grid.Grids(mol)
    grids_fine.level = fine_grid_level
    grids_fine.build()

    use_coarse = (dm0 is None and coarse_grid_level is not None and coarse_grid_level < fine_grid_level)
    if use_coarse:
        grids_coarse = gen_grid.Grids(mol)
        grids_coarse.level = coarse_grid_level
        grids_coarse.build()
        mf.grids = grids_coarse
        if coarse_j_auxbasis:
            mf.with_df.j_auxbasis = coarse_j_auxbasis
    else:
        mf.grids = grids_fine

    do_nlc = mf.do_nlc()
    if do_nlc:
        mf.nlcgrids.level = nlc_grid_level
        mf.nlcgrids.build()

    orig_nlc = mf._numint.nr_nlc_vxc
    orig_get_veff = mf.get_veff
    orig_DIIS = mf.DIIS

    live_diis = [None]
    class _TrackDIIS(orig_DIIS):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            live_diis[0] = self
    mf.DIIS = _TrackDIIS

    st = {
        'cyc': 0,
        'fine': not use_coarse,
        'exact_prec': not use_coarse,
        'dm_prev': None,
        'cached_nlc': None,
    }
    _use_k_sfp16 = (os.environ.get('GPU4PYSCF_K_SPLIT_FP16', '1') == '1')
    _adapt_sbf16_k = (os.environ.get('GPU4PYSCF_ADAPTIVE_SBF16', '0' if _use_k_sfp16 else '1') == '1')
    _always_sbf16_vxc = (
        os.environ.get('GPU4PYSCF_OMOL25_VXC_SBF16', '1') == '1' and
        eff_conv_tol_grad >= 2e-3 and
        not is_uks
    )
    _adapt_sbf16_vxc = (os.environ.get('GPU4PYSCF_ADAPTIVE_VXC_SBF16', '1') == '1')

    def _set_fast_flags(fast_on):
        mf.with_df._prefer_sbf16_k = bool(fast_on and _adapt_sbf16_k)
        for _rdf in getattr(mf.with_df, '_rsh_df', {}).values():
            _rdf._prefer_sbf16_k = bool(fast_on and _adapt_sbf16_k)
        mf._numint._prefer_sbf16_vxc = bool(_always_sbf16_vxc or (fast_on and _adapt_sbf16_vxc))

    _set_fast_flags(use_coarse)

    def _activate_fine(dm_cur):
        st['fine'] = True
        mf.grids = grids_fine
        if getattr(mf.with_df, 'j_auxbasis', None) is not None:
            mf.with_df.j_auxbasis = None
            mf.with_df._j_engine_j = None
            mf.with_df._cd_j2c_j = None
            mf.with_df._j_auxmol = None
            mf.with_df._inc_j_cache = None
        if do_nlc:
            st['cached_nlc'] = orig_nlc(mol, mf.nlcgrids, mf.xc, dm_cur)
        if live_diis[0] is not None:
            d = live_diis[0]
            d._buffer = {}
            d._bookkeep = []
            d._head = 0
            d._H = None
            d._xprev = None
            d._err_vec_touched = False

    if do_nlc:
        def _cached_nlc_vxc(*args, **kwargs):
            if not st['fine']:
                dm_arg = args[3]
                if dm_arg.ndim == 3:
                    return 0.0, 0.0, cp.zeros(dm_arg.shape[1:], dtype=dm_arg.dtype)
                return 0.0, 0.0, cp.zeros_like(dm_arg)
            if st['cached_nlc'] is None:
                st['cached_nlc'] = orig_nlc(*args, **kwargs)
            return st['cached_nlc']
        mf._numint.nr_nlc_vxc = _cached_nlc_vxc

    def _adapt_veff(mol_=None, dm_=None, dm_last=0, vhf_last=0, hermi=1, **kwargs):
        st['cyc'] += 1
        ddm_max = 1e9
        if st['dm_prev'] is not None:
            ddm_max = float(cp.max(cp.abs(dm_ - st['dm_prev'])))
        if not st['fine'] and st['dm_prev'] is not None:
            if (st['cyc'] >= min(4, max(2, switch_cycle - 1)) and ddm_max < switch_ddm) or st['cyc'] >= switch_cycle:
                _activate_fine(dm_)
        if st['fine'] and not st['exact_prec']:
            _exact_ddm = float(os.environ.get('GPU4PYSCF_EXACT_DDM', '0.03'))
            if ddm_max <= _exact_ddm or st['cyc'] >= switch_cycle + 3:
                st['exact_prec'] = True
                _set_fast_flags(False)
        else:
            _set_fast_flags(not st['exact_prec'])
        st['dm_prev'] = dm_.copy()
        return orig_get_veff(mol_, dm_, dm_last, vhf_last, hermi, **kwargs)

    mf.get_veff = _adapt_veff
    mf.conv_tol = eff_conv_tol
    mf.conv_tol_grad = eff_conv_tol_grad
    mf.max_cycle = max_cycle

    t_scf0 = time.perf_counter()
    e_scf = float(mf.kernel(dm0=dm0))
    cycles = int(mf.cycles)
    if not st['fine']:
        # Guard: if SCF converged early on coarse grid/j_auxbasis, switch and finish on exact fine grid.
        dm_mid = mf.make_rdm1()
        _activate_fine(dm_mid)
        e_scf = float(mf.kernel(dm0=dm_mid))
        cycles += int(mf.cycles)
    t_scf = time.perf_counter() - t_scf0

    dm = mf.make_rdm1()
    converged = bool(mf.converged)
    ek_scf = float(mf.scf_summary.get('exx', 0.0))
    enlc_scf = float(st['cached_nlc'][1]) if st['cached_nlc'] is not None else float(mf.scf_summary.get('enlc', 0.0))

    # Restore clean methods before gradients
    mf.with_df._prefer_sbf16_k = False
    for _rdf in getattr(mf.with_df, '_rsh_df', {}).values():
        _rdf._prefer_sbf16_k = False
    mf._numint._prefer_sbf16_vxc = False
    mf.get_veff = orig_get_veff
    mf._numint.nr_nlc_vxc = orig_nlc
    mf.grids = grids_fine

    rsh_map = getattr(mf.with_df, '_rsh_df', None)
    rsh_df = next(iter(rsh_map.values())) if rsh_map else mf.with_df

    g_qm = None
    g_mm = None
    t_gqm = 0.0
    t_gmm = 0.0
    e_final = e_scf

    if compute_forces:
        t0 = time.perf_counter()
        g = mf.nuc_grad_method()
        g.auxbasis_response = auxbasis_response
        g.grid_response = grid_response
        _prev_kgrad_tol = os.environ.get('GPU4PYSCF_KGRAD_DM_TOL')
        if _prev_kgrad_tol is None:
            os.environ['GPU4PYSCF_KGRAD_DM_TOL'] = '1e-7'
        try:
            g_qm = np.asarray(g.kernel(), dtype=np.float64)
        finally:
            if _prev_kgrad_tol is None:
                os.environ.pop('GPU4PYSCF_KGRAD_DM_TOL', None)
        t_gqm = time.perf_counter() - t0

        if has_mm:
            t0 = time.perf_counter()
            dm_mm = (dm[0] + dm[1]) if dm.ndim == 3 else dm
            g_mm_nz = (
                np.asarray(g.grad_nuc_mm(), dtype=np.float64)
                + np.asarray(g.grad_hcore_mm(dm_mm), dtype=np.float64)
            )
            if is_pbc and getattr(g, 'de_ewald_mm', None) is not None:
                g_mm_nz = g_mm_nz + np.asarray(g.de_ewald_mm, dtype=np.float64)
            if np.all(mm_mask):
                g_mm = g_mm_nz
            else:
                g_mm = np.zeros((n_mm_orig, 3), dtype=np.float64)
                g_mm[mm_mask] = g_mm_nz
            t_gmm = time.perf_counter() - t0

        ek_final = ek_scf
        enlc_final = enlc_scf
        if fused_polish:
            ek_grad = getattr(rsh_df, '_last_grad_ek', None)
            if ek_grad is not None and ek_scf != 0.0:
                e_final = e_final - ek_scf + float(ek_grad)
                ek_final = float(ek_grad)
            if do_nlc:
                enlc_grad = getattr(mf._numint, '_last_nlc_energy', None)
                if enlc_grad is not None:
                    e_final = e_final - enlc_scf + float(enlc_grad)
                    enlc_final = float(enlc_grad)
    else:
        ek_final = ek_scf
        enlc_final = enlc_scf

    want_ri = bool(return_observables or return_ri_rho)
    want_mbis = bool(return_observables or return_mbis)
    observables = {}
    if return_observables or want_ri or want_mbis:
        t_obs0 = time.perf_counter()
        observables['e_vv10'] = float(enlc_final)
        observables['e_hfk'] = float(ek_final)
        observables['e_nuc'] = float(mf.scf_summary.get('nuc', 0.0))
        if is_pbc:
            dm_tot = (dm[0] + dm[1]) if dm.ndim == 3 else dm
            qm_ewald_pot = mf.get_qm_ewald_pot(mol, dm_tot, mf.qm_ewald_hess)
            q_qm = mf.get_qm_charges(dm_tot)
            d_qm = mf.get_qm_dipoles(dm_tot)
            Q_qm = mf.get_qm_quadrupoles(dm_tot)
            e_qm_img = float(
                0.5 * (
                    cp.sum(cp.asarray(qm_ewald_pot[0]) * q_qm)
                    + cp.sum(cp.asarray(qm_ewald_pot[1]) * d_qm)
                    + cp.sum(cp.asarray(qm_ewald_pot[2]) * Q_qm)
                )
            )
            observables['e_qm_img'] = e_qm_img
            observables['e_emb'] = float(e_final - e_qm_img)
            if mf.mm_ewald_pot is not None:
                observables['mm_ewald_pot'] = tuple(
                    p.get() if hasattr(p, 'get') else np.asarray(p)
                    for p in mf.mm_ewald_pot
                )
        else:
            observables['e_qm_img'] = 0.0
            observables['e_emb'] = float(e_final)
        if want_ri:
            observables['ri_rho_coeff'] = np.asarray(get_ri_rho_coeff(mf, dm), dtype=np.float32)
        if want_mbis:
            from gpu4pyscf.qmmm import mbis as gpu_mbis
            dm_tot = (dm[0] + dm[1]) if dm.ndim == 3 else dm
            try:
                q_m, d_m, Q_m, _, r2_m, r3_m, r4_m = gpu_mbis.mbis(
                    mol, grids_fine, dm_tot, conv_tol=1e-6, max_cycle=1000, compute_properties=True
                )
                z_eff = np.asarray(mol.atom_charges(), dtype=np.float64)
                observables['mbis_converged'] = True
                observables['mbis_charges'] = np.asarray(q_m, dtype=np.float32)
                observables['mbis_pop_e'] = np.asarray(z_eff - np.asarray(q_m, dtype=np.float64), dtype=np.float32)
                observables['mbis_dipoles'] = np.asarray(d_m, dtype=np.float32)
                observables['mbis_quadrupoles'] = np.asarray(Q_m, dtype=np.float32)
                observables['mbis_r2_bohr2'] = np.asarray(r2_m, dtype=np.float32)
                observables['mbis_m3_bohr3'] = np.asarray(r3_m, dtype=np.float32)
                observables['mbis_r4_bohr4'] = np.asarray(r4_m, dtype=np.float32)
            except AssertionError:
                observables['mbis_converged'] = False
                observables['mbis_charges'] = None
                observables['mbis_pop_e'] = None
                observables['mbis_dipoles'] = None
                observables['mbis_quadrupoles'] = None
                observables['mbis_r2_bohr2'] = None
                observables['mbis_m3_bohr3'] = None
                observables['mbis_r4_bohr4'] = None
        observables['obs_time_s'] = time.perf_counter() - t_obs0

    t_tot = time.perf_counter() - t_tot0
    res = {
        'energy': float(e_final),
        'energy_scf_raw': float(e_scf),
        'grad_qm': g_qm,
        'grad_mm': g_mm,
        'converged': converged,
        'cycles': cycles,
        'timings': {
            'scf': t_scf,
            'grad_qm': t_gqm,
            'grad_mm': t_gmm,
            'total': t_tot,
        },
    }
    if observables:
        res['observables'] = observables
    if return_dm:
        res['dm'] = dm.get() if hasattr(dm, 'get') else np.asarray(dm)
    return res
