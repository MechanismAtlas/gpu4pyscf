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

The coarse SCF stage accelerates initial guesses. The final grid uses
range-separated DF exchange, FP64 McMurchie-Davidson Coulomb and a frozen
VV10 potential. The analytical gradient also supplies exchange and VV10
energies at the converged density. SYCL uses mixed-precision contractions
with FP64 diagonalization and energy accumulation.
'''

import os
import time
import numpy as np
import cupy as cp
from gpu4pyscf.dft import rks as gpu_rks, uks as gpu_uks, gen_grid
from gpu4pyscf.dft._omol25_qc import (
    DEF2_TZVPD_ELEMENTS,  # noqa: F401
    HA_BOHR_TO_MEV_A as _HA_BOHR_TO_MEV_A,
    compare_fp64_sentinel,  # noqa: F401
    should_run_fp64_sentinel,  # noqa: F401
    validate_omol25_input,  # noqa: F401
    validate_omol25_result,  # noqa: F401
)
from gpu4pyscf.lib import logger
from gpu4pyscf.qmmm import itrf as gpu_qmmm
from gpu4pyscf.qmmm.pbc import itrf as gpu_qmmm_pbc

# Exact Basis Set Exchange / Turbomole 7.3 / ORCA 6.0 def2-TZVPD basis for Ba (Z=56).
# PySCF's bundled def2-tzvpd.dat carries a legacy 1-primitive f-shell [0.6576, 1.0]
# instead of the official 4-primitive contracted f-shell, causing a +55..+139 meV
# energy offset and 20..248 meV/A force error against published OMol25 on Ba complexes.
# All other 68 elements (Z=1..55, 57, 72..83) are verified bit-exact vs BSE/ORCA 6.0.
OMOL25_BA_DEF2_TZVPD_F = [
    3,
    [10.0, 0.073],
    [3.2, 0.210],
    [1.0, 0.350],
    [0.32, 0.360],
]


def omol25_def2_tzvpd_basis(symbol: str):
    """Return the exact OMol25/ORCA 6.0 def2-TZVPD basis for `symbol`."""
    from pyscf import gto
    bas = gto.basis.load('def2-tzvpd', symbol)
    if gto.charge(symbol) == 56:
        bas = [
            OMOL25_BA_DEF2_TZVPD_F if (sh[0] == 3 and len(sh) == 2) else sh
            for sh in bas
        ]
    return bas


def ri_rho_nelec(auxmol, c_rho):
    '''Compute the exact analytic electron count integral int rho_tilde(r) d^3r
    for a Coulomb RI auxiliary density vector `c_rho` in `auxmol` ordering.
    '''
    ints = np.zeros(auxmol.nao, dtype=np.float64)
    ao_loc = auxmol.ao_loc_nr()
    inv_sqrt4pi = 1.0 / np.sqrt(4.0 * np.pi)
    for ish in range(auxmol.nbas):
        if auxmol.bas_angular(ish) != 0:
            continue
        es = auxmol.bas_exp(ish)
        cs = auxmol._libcint_ctr_coeff(ish)
        ints[ao_loc[ish]:ao_loc[ish + 1]] = (
            ((np.pi / es)[:, None] ** 1.5 * cs).sum(axis=0) * inv_sqrt4pi
        )
    return float(np.dot(np.asarray(c_rho, dtype=np.float64), ints))


def get_ri_rho_coeff(mf, dm=None):
    '''Extract the exact Coulomb-metric DF auxiliary density vector `c_rho`
    in PySCF's standard spherical auxiliary ordering (FP64).

    When `mf.with_df.j_auxbasis` is set (e.g. `'def2-universal-jfit'`), uses
    the Coulomb auxiliary basis (`_j_auxmol` / `_j_engine_j`); otherwise uses
    `mf.with_df.auxmol` / `j_engine`. Reuses `_inc_j_cache` at zero FLOPs
    whenever the converged density matches the cached Coulomb fit.
    '''
    from cupyx.scipy.linalg import solve_triangular

    if dm is None:
        dm = mf.make_rdm1()
    dm_tot = (dm[0] + dm[1]) if dm.ndim == 3 else dm
    dm_tot = cp.asarray(dm_tot, dtype=cp.float64)
    dfobj = mf.with_df
    if getattr(dfobj, 'auxmol', None) is None:
        dfobj.build()

    use_j_aux = getattr(dfobj, 'j_auxbasis', None) is not None
    # Zero-FLOP reuse when _inc_j_cache already holds the exact full fit
    # for this density matrix and Coulomb auxiliary basis.
    cache = getattr(dfobj, '_inc_j_cache', None)
    if (cache is not None and len(cache) >= 6 and cache[5] is not None
            and cache[2].shape == dm_tot.shape
            and bool(cp.allclose(cache[2], dm_tot, rtol=0.0, atol=1e-12))):
        fit = cache[5]
        return np.asarray(fit.get() if hasattr(fit, 'get') else fit, dtype=np.float64)

    # Use GPU j_engine (_j_engine_j when j_auxbasis is set, else j_engine)
    intopt = getattr(dfobj, '_j_engine_j', None) if use_j_aux else getattr(dfobj, 'j_engine', None)
    cd_j2c = getattr(dfobj, '_cd_j2c_j', None) if use_j_aux else getattr(dfobj, '_cd_j2c', None)
    if intopt is not None and cd_j2c is not None:
        # This observable requests the full fit, independent of the
        # incremental screening history used for the SCF potential.
        dm_s = intopt.mol.apply_C_mat_CT(dm_tot)
        rhoj = intopt.contract_dm(dm_s, hermi=1)
        rhoj = intopt.auxmol.apply_CT_dot(rhoj, axis=-1)
        j2c, tag = cd_j2c
        if tag == 'cd':
            rhoj = solve_triangular(j2c, rhoj, lower=True)
            rhoj = solve_triangular(j2c.T, rhoj, lower=False)
        else:
            rhoj = rhoj.dot(j2c).dot(j2c.T)
        return np.asarray(rhoj.get() if hasattr(rhoj, 'get') else rhoj, dtype=np.float64)

    # Fallback via 3c2e / 2c2e integrals on CPU when j_engine is not initialized
    from pyscf import df as cpu_df
    mol = mf.mol
    auxmol = getattr(dfobj, '_j_auxmol', None) if use_j_aux else dfobj.auxmol
    if auxmol is None:
        auxmol = dfobj.auxmol
    dm_np = dm_tot.get() if hasattr(dm_tot, 'get') else np.asarray(dm_tot)
    int3c = cpu_df.incore.aux_e2(mol, auxmol, intor='int3c2e')
    int2c = auxmol.intor('int2c2e')
    rhs = np.einsum('ijP,ij->P', int3c, dm_np)
    return np.asarray(np.linalg.solve(int2c, rhs), dtype=np.float64)


class _ResumeSpin(Exception):
    """Continue SCF from the lower of the two trial densities."""


class _SpinStall(Exception):
    """Leave the current DIIS subspace without declaring SCF convergence."""


class _NLCReference:
    """Monitor the closed-shell density used to build a frozen VV10 matrix."""

    def __init__(self):
        self.cycle = -1
        self.rebuilt = False
        self.occupied = self.dm = None
        self.checked = False

    def remember(self, cycle, source, dm):
        self.rebuilt = self.cycle >= 0
        self.cycle = cycle
        self.checked = False
        self.occupied = self.dm = None
        occupied = getattr(source, 'occ_coeff', None)
        if occupied is not None and getattr(source, '_closed_shell', 0) == occupied.shape[1]:
            self.occupied = occupied.copy()
        else:
            self.dm = cp.asarray(dm).copy()

    def moved(self, source, dm, s, final=False):
        # For two closed-shell projectors, tr[((D-D0) S)^2] equals
        # 8 (nocc - ||C0.T S C||_F^2). This removes sensitivity to AO
        # conditioning, orbital signs and rotations within either subspace.
        if self.occupied is not None:
            occupied = getattr(source, 'occ_coeff', None)
            c = self.occupied
            if (occupied is not None and occupied.shape == c.shape
                    and getattr(source, '_closed_shell', 0) == c.shape[1]):
                cross = c.T @ (s @ occupied)
                change = 8. * (c.shape[1] - float(cp.sum(cross * cross)))
            else:
                ds = (dm - 2. * (c @ c.T)) @ s
                change = float(cp.sum(ds * ds.T))
        else:
            ds = (dm - self.dm) @ s
            change = float(cp.sum(ds * ds.T))
        self.checked = True
        # After a large rotation the first replacement may itself be
        # stale by convergence. Use the tighter charge-response threshold
        # at acceptance on that path, keeping the looser early trigger.
        limit = .03 if final and self.rebuilt else .25
        return not -1.e-6 <= change < limit**2


def _compact_pulay(nao, charge, automatic):
    """Choose history transfer and trial screening for a cold coarse start."""
    screen = automatic and 256 <= nao <= 1600
    if nao < 768:
        # The smaller fits start a new DIIS history on the fine grid.
        return False, screen
    if charge and not screen:
        return False, False

    from gpu4pyscf.lib.cupy_helper import get_avail_mem
    if 64 * nao**2 >= get_avail_mem(exclude_memory_pool=True) // 8:
        return False, False
    return True, screen


def _tighten_coulomb(df):
    """Restart incremental J once at the final screening precision."""
    if not getattr(df, '_response_j', False):
        # A tight increment on a coarse base would retain its old error.
        df._inc_j_cache = None
        df._response_j = True


def _close_contact(mol):
    """Identify near-coincident nuclei whose forces amplify roundoff."""
    xyz = mol.atom_coords()
    i, j = np.tril_indices(len(xyz), -1)
    return bool(np.any(np.sum((xyz[i] - xyz[j])**2, axis=1) < 1.0))


def _singlet_guess(diagonalize, n_beta):
    """Mix the beta frontier orbitals in the first UKS diagonalization."""
    first = True

    def eig(*args, **kwargs):
        nonlocal first
        energies, coeff = diagonalize(*args, **kwargs)
        if first:
            if not 0 < n_beta < coeff[1].shape[1]:
                raise ValueError('Singlet rotation requires occupied and virtual orbitals')
            angle = np.deg2rad(20.)
            c, s = np.cos(angle), np.sin(angle)
            pair = coeff[1][:, n_beta-1:n_beta+1]
            pair[:] = pair @ cp.asarray([[c, -s], [s, c]], dtype=pair.dtype)
            first = False
        return energies, coeff

    return eig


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
    ewald_charge_partition='mulliken',
    xc='wb97m-v',
    auxbasis='def2-universal-jkfit',
    j_auxbasis=None,
    coarse_j_auxbasis=None,
    cderi_dtype='auto',
    cderi_compute_dtype=np.float32,
    int3c2e_cutoff=None,
    coarse_grid_level=0,
    fine_grid_level=3,
    nlc_grid_level=1,
    switch_cycle=None,
    switch_ddm=0.15,
    conv_tol=None,
    conv_tol_grad=None,
    level_shift=None,
    max_cycle=None,
    dm0=None,
    unrestricted_singlet=False,
    grid_response=False,
    auxbasis_response=True,
    compute_forces=True,
    fused_polish=True,
    return_dm=False,
    return_observables=False,
    return_mbis=None,
    return_ri_rho=None,
    verbose=0,
    _workspace=None,
    _capture_ext_op=False,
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
    mm_radii : array-like of shape (N_mm,), optional
        Gaussian smearing radii (in `mm_unit`, zeta_m = 1 / r_m^2) for MM
        charges. Recommended for periodic QM/MM with diffuse `def2-TZVPD`.
    mm_lattice : array-like of shape (3, 3), optional
        Periodic lattice vectors (rows a1, a2, a3 in `mm_unit`; orthorhombic
        or general triclinic / rhombic dodecahedron) for periodic QM/MM Ewald
        embedding (`gpu4pyscf.qmmm.pbc`).
    j_auxbasis : str or dict, optional
        Permanent auxiliary basis for Coulomb `J` fitting (e.g.
        `'def2-universal-jfit'` to match ORCA's `def2/J` in OMol25), while
        `auxbasis` (default `'def2-universal-jkfit'`) fits exact exchange `K`.
    return_observables : bool, optional
        Return `observables` dict containing `e_vv10`, `e_hfk`, `e_nuc`,
        `e_qm_img`, `e_emb`, `grad_qm_img`, `grad_qm_emb`, `mm_ewald_pot`
        (when periodic), FP64 `ri_rho_coeff` + `ri_rho_auxbasis` +
        `ri_rho_nelec`, and chunked GPU MBIS properties.
    return_mbis, return_ri_rho : bool or None, optional
        Fine-grained overrides for MBIS and RI density extraction (default
        `None` inherits `return_observables`; passing `False` explicitly skips).
    dm0 : array-like, optional
        Initial density matrix for warm-start (e.g. from an adjacent trajectory
        frame). When provided, SCF starts directly on `fine_grid_level` and exact
        `auxbasis`.
    unrestricted_singlet : bool, optional
        For spin zero, use UKS with equal spin populations. Apply a 20 degree
        beta HOMO/LUMO rotation on the first diagonalization unless `dm0` is
        supplied. This is a chemical input for e.g. bond breaking. The
        default remains restricted for spin zero. For a fresh SYCL
        singlet below 2048 AOs, start on the fine grid with a short
        0.1 Ha level shift unless a shift is specified explicitly.
    grid_response : bool, optional
        Include motion of the integration points and partition weights in
        the energy gradient. The default False matches the fixed-grid
        reference. On SYCL, the molecular response calculation below 2048
        AOs also tightens the final SCF and integral thresholds and uses
        FP64 storage for the fitted integrals with automatic settings.
        Explicit tolerance and storage choices take precedence.
    switch_cycle : int, optional
        Latest potential evaluation at which to switch to the fine grid.
        Defaults to five on compact restricted and small unrestricted
        SYCL calculations, seven otherwise. The density-change criterion
        can switch earlier.
    int3c2e_cutoff : float, optional
        Explicit Schwarz cutoff for both Coulomb and exchange screening.
        The default is 1e-8, tightened to 1e-10 on small open shells.
        Large SYCL closed shells using quantized exchange use 5e-07 for
        the range-separated exchange and its derivative only.
        For compact closed shells on the 1e-6 energy test, the default
        direct Coulomb path tightens to 1e-13 during final refinement.
    max_cycle : int, optional
        The default is 40 steps. Compact SYCL closed shells with fewer
        than 40 atoms and 641–2047 AOs get up to 64 when using the default
        coarse start and late Coulomb refinement in an isolated molecule.
        Small open shells and systems containing
        atoms beyond Ar on SYCL get up to 100 steps for slow spin and
        charge relaxation. Small doublets can use the first eight steps to
        compare atomic and MINAO starts. A supplied limit takes precedence.

    Returns
    -------
    dict
        Keys: `energy`, `energy_scf_raw`, `grad_qm`, `grad_mm`, `converged`,
        `cycles`, `timings`, and optionally `dm`.
    '''
    t_tot0 = time.perf_counter()
    user_max_cycle = max_cycle
    if not isinstance(unrestricted_singlet, (bool, np.bool_)):
        raise TypeError('unrestricted_singlet must be boolean')
    if unrestricted_singlet and mol.spin:
        raise ValueError('An unrestricted singlet requires mol.spin == 0')
    is_uks = (mol.spin != 0 or unrestricted_singlet)
    sycl = getattr(cp, '__gpu4pyscf_cupy_facade__', False)
    is_pbc = (mm_lattice is not None)
    # Enable SYCL accelerations and _checked_overlap/_checked_fock for both
    # non-periodic and periodic QM/MM calculations; PBC-specific interactions
    # live in QMMMSCF.get_veff / energy_ewald / grad_ewald.
    molecular = (sycl and isinstance(xc, str) and xc.lower() == 'wb97m-v')
    rks = molecular and not is_uks
    spin_refine = molecular and is_uks and mol.nao < 2048
    large_uks = molecular and is_uks and mol.nao >= 2048
    large_polish = (
        molecular and large_uks and cderi_dtype == 'auto'
    )
    singlet_start = (spin_refine and unrestricted_singlet and dm0 is None
                     and level_shift is None)
    if unrestricted_singlet and level_shift is None:
        # Disable the open-shell shift and the doublet restart.
        level_shift = 0.
    heavy = False
    if molecular:
        # Nuclear charges in the built molecule can be reduced by ECPs.
        from pyscf.gto import charge
        heavy = any(charge(symbol) >= 19 for symbol, _ in mol._atom)
    can_restart = (spin_refine and dm0 is None and level_shift is None
                   and _workspace is None)
    # Close contacts and diffuse heavy-element bases can amplify small
    # orbital errors in the nuclear gradients.
    precise = (rks and cderi_dtype == 'auto' and cderi_compute_dtype == np.float32
               and mol.nao < 2048 and (heavy or _close_contact(mol)))
    compact = (rks and mol.nao < 2048 and not precise and
               cderi_compute_dtype == np.float32)
    # The small-molecule energy test resolves errors introduced by
    # screening incremental density differences at the initial cutoff.
    # Leave tabulated J, explicit cutoffs and reused workspaces alone.
    late_j = (compact and mol.natm < 40 and mol.nao > 640 and
              cderi_dtype == 'auto' and int3c2e_cutoff is None and
              not grid_response and _workspace is None and dm0 is None and
              coarse_grid_level is not None and coarse_grid_level < fine_grid_level and
              (mm_coords is None or mm_charges is None or len(mm_charges) == 0))
    if max_cycle is None:
        if spin_refine or large_uks or heavy or (molecular and grid_response):
            max_cycle = 100
        else:
            max_cycle = 64 if late_j else 40
    # The small tabulated-J path can use FP64 exchange throughout.
    # Avoiding split panels saves launches and keeps the force residual low.
    small = compact and cderi_dtype == 'auto' and mol.nao <= 640
    # DIIS can erase the initial rotation and leave a restricted
    # saddle point. Lower the energy along occupied-virtual rotations
    # before allowing unrestricted DIIS to finish the solve.
    pair_start = (singlet_start and mol.nao <= 640 and max_cycle >= 40
                  and _workspace is None and cderi_dtype == 'auto'
                  and cderi_compute_dtype == np.float32)
    # The density fit of a weighted sum of Coulomb kernels differs
    # from the weighted sum of the two density fits. For diffuse
    # anions this error survives SCF convergence even in FP64.
    separate_exchange = (spin_refine and mol.charge < 0 and mol.nao <= 640
                         and cderi_dtype == 'auto')
    # In small high-spin complexes an early near-degeneracy can
    # trap DIIS at an excited stationary point.
    high_spin = (can_restart and mol.nao <= 1024 and heavy and mol.spin >= 2
                 and max_cycle >= 100 and cderi_dtype == 'auto'
                 and cderi_compute_dtype == np.float32 and coarse_j_auxbasis is None)
    allow_restart = (can_restart and mol.nao <= 640) or high_spin
    # Keep the full Fock matrix during orbital minimization. Larger
    # high-spin complexes also need both exchange fits independently.
    if high_spin and mol.nao > 640:
        separate_exchange = True
    if switch_cycle is None:
        switch_cycle = 5 if compact or spin_refine else 7
    warm = _workspace is not None and _workspace.dm is not None
    retain = _workspace is not None and _workspace.retain
    ks_cls = gpu_uks.UKS if is_uks else gpu_rks.RKS
    mf = ks_cls(mol, xc=xc).density_fit(auxbasis=auxbasis, only_dfj=False)
    if j_auxbasis is not None:
        mf.with_df.j_auxbasis = j_auxbasis
    if warm:
        mf.with_df = _workspace.df
        mf._numint = _workspace.ni
        mf.nlcgrids = _workspace.nlcgrids
        dm0 = _workspace.dm
    if sycl:
        mf.with_df._fixed_geometry = True
        # The spherical table saves repeated direct fits on medium sizes.
        # Above this range the exchange projection needs the same memory.
        spherical_j = (compact and 640 < mol.nao < 1024 and cderi_dtype == 'auto'
                       and j_auxbasis is None and compute_forces and fused_polish
                       and _workspace is None and dm0 is None and not grid_response
                       and int3c2e_cutoff is None and coarse_j_auxbasis is None
                       and (mm_coords is None or mm_charges is None or len(mm_charges) == 0))
        mf.with_df._spherical_j = spherical_j
        mf.with_df._tabulate_j = (j_auxbasis is None) and (spherical_j or ((compact or spin_refine) and mol.nao <= 640))
        mf.with_df._full_precision_gradient = (
            precise or small or (grid_response and (compact or large_uks)) or large_uks
        )
        mf.with_df._fp64_exchange_fit = compact or large_uks
        mf.with_df._cache_exchange_panels = (
            (compact or precise) and cderi_dtype == 'auto' and 768 <= mol.nao <= 1600
            and not grid_response and _workspace is None)
        mf.with_df._refine_coulomb = (rks or spin_refine or large_uks) and fused_polish and j_auxbasis is None
        mf.with_df._last_grad_ej = None
    if _workspace is not None:
        mf._numint._return_nlc_matrix = retain and not warm
        mf._numint._last_nlc_energy = None
        for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
            obj._retain_cderi = retain
            obj._last_grad_ek = None
            obj._occupied_fit = None
    mf.verbose = verbose
    mf.init_guess = 'minao'
    mf.range_separated_mode = ('mix_outside_kernel' if separate_exchange
                               else 'mix_inside_kernel')
    automatic_cutoff = int3c2e_cutoff is None
    exact_nlc = (
        (cderi_dtype == np.float64 and cderi_compute_dtype == np.float64)
        or (grid_response and conv_tol is not None and conv_tol <= 1e-8)
    )
    relax_grid = grid_response and (compact or precise or spin_refine or exact_nlc)
    if automatic_cutoff:
        int3c2e_cutoff = 1.e-12 if relax_grid else (1.e-10 if (spin_refine or large_uks) else 1.e-8)
    mf.with_df.int3c2e_cutoff = int3c2e_cutoff
    if cderi_dtype == 'auto':
        # On medium diffuse systems and large open-shell UKS metalloenzymes,
        # storing factors in FP32 prevents the int16 quantization floor from
        # corrupting near-nullspace modes during final FP64 polish.
        single = mol.nao < 1200 or compact or precise or spin_refine or (large_polish and mol.nao < 3072)
        eff_cderi_dtype = np.float32 if single else np.int16
    else:
        eff_cderi_dtype = cderi_dtype
    # Rounding the stored factors independently at displaced geometries
    # contaminates the derivative even when the last SCF steps use FP64.
    if small or high_spin or separate_exchange or (relax_grid and mol.nao < 2048 and cderi_dtype == 'auto'):
        eff_cderi_dtype = np.float64
    if eff_cderi_dtype is not None:
        mf.with_df.cderi_dtype = eff_cderi_dtype
    full_k = small or high_spin or separate_exchange or (cderi_dtype == np.float64 and mol.nao <= 640)
    if cderi_compute_dtype is not None:
        eff_compute_dt = np.float64 if full_k else cderi_compute_dtype
        for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
            obj.cderi_compute_dtype = eff_compute_dt
            obj._response_j = False
    mf.small_rho_cutoff = 0
    if singlet_start:
        eff_level_shift = .08 if pair_start else .1
    elif high_spin:
        eff_level_shift = .2
    elif level_shift is None:
        eff_level_shift = .4 if spin_refine else (.3 if large_uks else (.2 if is_uks else 0.))
    else:
        eff_level_shift = float(level_shift)
    if eff_level_shift != 0.0:
        mf.level_shift = eff_level_shift
    eff_conv_tol = (1e-6 if (mol.natm < 40 or (is_uks and not large_uks)) else 5e-5) if conv_tol is None else conv_tol
    eff_conv_tol_grad = (1e-3 if (mol.natm < 40 or is_uks) else 2e-3) if conv_tol_grad is None else conv_tol_grad
    if spin_refine:
        # In radicals with nearly degenerate orbitals, small energy changes
        # can coexist with large changes to the nuclear gradient. Above 1024 AOs
        # with ill-conditioned metal overlaps, keep tolerances tight (<2 meV/A)
        # yet above the grids.level=3 / cond(S)~1e8 floor.
        if conv_tol is None:
            eff_conv_tol = 1.e-7
        if conv_tol_grad is None:
            eff_conv_tol_grad = 5.e-6 if mol.nao <= 1024 else 1.e-5
    elif large_uks:
        if conv_tol is None:
            eff_conv_tol = 5e-5 if mol.natm >= 40 else 1.e-6
        if conv_tol_grad is None:
            eff_conv_tol_grad = 2.e-4
    if rks and conv_tol_grad is None:
        # Diffuse neutral molecules can also reach the energy tolerance
        # a cycle or two before the forces agree with the FP64 control.
        if precise or compact:
            eff_conv_tol_grad = 1e-4
        elif mol.nao < 1200:
            eff_conv_tol_grad = 4e-4
    if relax_grid:
        if conv_tol is None:
            eff_conv_tol = 1.e-10 if mol.nao <= 1024 else (1.e-7 if mol.nao < 2048 else 5.e-5)
        if conv_tol_grad is None:
            eff_conv_tol_grad = 1.e-6 if mol.nao <= 1024 else (1.e-5 if mol.nao < 2048 else 1.e-4)
    large = (rks and not large_polish and 2048 <= mol.nao <= 6144 and eff_level_shift == 0. and
             eff_conv_tol_grad >= 2e-3 and cderi_compute_dtype == np.float32)
    # Highly charged large polyanions (e.g. Q=-6 DHFR, nao=4580) hit the
    # Split-FP16 orbital-gradient noise floor (~1.2e-3) with a few meV/A force
    # lag on diffuse anionic atoms. Run full-speed large=True iterations down
    # to |g| < 3e-3, then polish only the final ~2 cycles in FP64 exchange
    # compute + live VV10 (keeping int16 CDERI in 1 tile, no CDERI rebuild).
    large_poly = (large and conv_tol_grad is None and cderi_dtype == 'auto')
    if compact or precise:
        capture_threshold = 4.5e-4 if precise else min(1.6e-3, 5.*eff_conv_tol_grad)
    else:
        capture_threshold = 2.6e-3
    if large and compute_forces:
        mf.with_df._keep_auxiliary_transform = True
    if large and automatic_cutoff and cderi_dtype == 'auto':
        mf.with_df._exchange_cutoff = 5e-07
    mf._numint._fp64_mgga_density = rks
    mf._numint._device_wb97mv = rks
    mf._numint._spin_wb97mv = molecular and is_uks
    mf._numint._spin_density = molecular and is_uks

    # Preserve all quadrature points and their weights. Spatially compact
    # blocks reduce the number of active shells in the AO screening step.
    spatial = False
    # The first solve in a fixed-geometry batch owns all three grids.
    # Later solves reuse the same point order, block size and screening.
    shared_grids = (not warm and 3072 <= mol.nao <= 6144 and cderi_dtype == 'auto')
    if large and sycl and not grid_response and (_workspace is None or shared_grids):
        from gpu4pyscf.dft import numint
        spatial = (numint.num_devices == 1 and numint.MIN_BLK_SIZE == 16384
                   and hasattr(gen_grid.libgdft, 'GDFT_grid_order'))
    use_coarse = (not (singlet_start or high_spin or is_pbc or large_uks)
                  and dm0 is None
                  and coarse_grid_level is not None and coarse_grid_level < fine_grid_level)
    # The predictor only reads the overlap before SCF. Build the independent
    # point-charge plans and grids while the original FP64 solve is in flight.
    # Keep warm workspaces, tight memory and older libraries on eager setup.
    deferred = []
    atomic_grid = spatial and use_coarse and cderi_dtype == 'auto' and _workspace is None
    overlap_setup = (atomic_grid and level_shift is None and 3072 <= mol.nao <= 6144
                     and hasattr(gen_grid.libgdft, 'GDFT_rks_atomic'))
    stage_overlap = False
    if overlap_setup:
        from gpu4pyscf.dft._omol25_scf import OverlapSolve
        overlap_reserve = 12.e9 + 160 * mol.nao**2
        stage_overlap = OverlapSolve._can_stage(mf)
        if not stage_overlap:
            overlap_setup = cp.cuda.runtime.memGetInfo()[0] > overlap_reserve

    def _prepare(func, *args):
        if overlap_setup:
            deferred.append((func, args))
        else:
            func(*args)

    def _charge(name, target, previous=None):
        setattr(mf, name, gpu_qmmm._PointChargeIntegrals(mol, target, previous))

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
        if len(mm_coords_arr) != n_mm_orig or (mm_radii_arr is not None and len(mm_radii_arr) != n_mm_orig):
            raise ValueError('MM coordinates, charges and radii must have the same length')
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
                    ewald_charge_partition=ewald_charge_partition,
                )
            else:
                mf = gpu_qmmm.add_mm_charges(
                    mf,
                    mm_coords_arr[mm_mask],
                    mm_charges_arr[mm_mask],
                    radii=rad_sub,
                    unit=mm_unit,
                )
                if (sycl and rad_sub is None and mf.mm_mol.charge_model == 'point'
                        and mm_mask.sum() >= 128 and mol._bas[:, 1].max() <= 3):
                    previous = _workspace.mm_plan if _workspace is not None else None
                    _prepare(_charge, '_mm_integrals', mf.mm_mol, previous)
                    if retain:
                        _workspace.mm_plan = mf._mm_integrals
        else:
            has_mm = False
            if is_pbc:
                # Zero-charge MM box still requires periodic QM-QM image Ewald
                # when a lattice is declared.
                mf = gpu_qmmm_pbc.add_mm_charges(
                    mf,
                    mm_coords_arr[:1],
                    np.asarray(mm_lattice, dtype=np.float64),
                    np.zeros(1, dtype=np.float64),
                    radii=None if mm_radii_arr is None else mm_radii_arr[:1],
                    rcut_ewald=rcut_ewald,
                    rcut_hcore=rcut_hcore,
                    unit=mm_unit,
                    ewald_charge_partition=ewald_charge_partition,
                )
    elif is_pbc:
        # Periodic cell with no explicit MM sites still requires QM-QM image Ewald.
        # Place the zero-charge sentinel site away from all QM nuclei using mm_unit consistently.
        from pyscf.gto.mole import is_au as _is_au
        _u = 'Bohr' if _is_au(mm_unit) else 'Ang'
        _offset = 10.0 if _is_au(mm_unit) else 5.0
        dummy_pos = np.asarray(mol.atom_coords(unit=_u), dtype=np.float64).max(axis=0, keepdims=True) + _offset
        mf = gpu_qmmm_pbc.add_mm_charges(
            mf,
            dummy_pos,
            np.asarray(mm_lattice, dtype=np.float64),
            np.zeros(1, dtype=np.float64),
            radii=None,
            rcut_ewald=rcut_ewald,
            rcut_hcore=rcut_hcore,
            unit=mm_unit,
            ewald_charge_partition=ewald_charge_partition,
        )

    # The Coulomb operator for the nuclei uses the same point-charge
    # integrals as the MM field. Keep their plans separate so only the MM
    # coefficients change in a fixed-geometry calculation.
    if (molecular and compute_forces and 128 <= mol.nao <= 6144 and mol.omega == 0
            and not mol._pseudo and not mol.nucmod and mol._bas[:, 1].max() <= 3):
        plan = _workspace.nuclear_plan if warm else None
        if plan is None or plan.mol is not mol:
            _prepare(_charge, '_nuclear_plan', mol)
        else:
            mf._nuclear_plan = plan
        if retain:
            _workspace.nuclear_plan = mf._nuclear_plan

    # With a compact basis, submit fewer batches to each PVC tile.
    # The mask, integration buffers and gradient must use the same
    # partition. Only change private grids before building their masks.
    subpanels = None
    wide_grid = False
    if small and mol.nao <= 512 and not grid_response and _workspace is None:
        from gpu4pyscf.dft import numint
        wide_grid = numint.num_devices == 1 and numint.MIN_BLK_SIZE == 16384
    if warm:
        grids_fine = _workspace.grids
    else:
        grids_fine = gen_grid.Grids(mol)
        grids_fine.level = fine_grid_level
        if wide_grid:
            grids_fine._rks_block_size = 24576
        if spatial:
            grids_fine._spatial_block = grids_fine._rks_block_size = 4096
            if cderi_dtype == 'auto':
                grids_fine._centered_block = grids_fine._spatial_block
        elif (compact and cderi_dtype == 'auto' and 768 <= mol.nao <= 1600
              and use_coarse and coarse_grid_level == 0 and fine_grid_level == 3
              and nlc_grid_level == 1 and not has_mm and not grid_response
              and _workspace is None):
            from gpu4pyscf.dft import numint
            if numint.num_devices == 1 and numint.MIN_BLK_SIZE == 16384:
                # Only permute the private fine grid. Keep the default AO
                # width and atomic grouping if centered ordering declines.
                grids_fine._centered_block = numint.MIN_BLK_SIZE
                if dm0 is None and compute_forces and fused_polish:
                    try:
                        subpanels = numint._Subpanels()
                        grids_fine._rks_subpanels = subpanels
                    except MemoryError:
                        subpanels = None
        _prepare(grids_fine.build)

    fit_response = series = False
    if use_coarse:
        grids_coarse = gen_grid.Grids(mol)
        # A retained first field builds the same exchange metric once.
        # The field changes between solves, the orbital and fitting bases
        # do not. Later calls use the existing factor and transform.
        series = (retain and not warm and spatial and compute_forces and fused_polish
                  and switch_cycle == 7 and coarse_grid_level == 0 and fine_grid_level == 3
                  and nlc_grid_level == 1 and conv_tol is None and conv_tol_grad is None
                  and 200 <= mol.nelectron // 2 <= 768 and mol.nelectron % 64 == 0)
        if (large and automatic_cutoff and cderi_dtype == 'auto' and not heavy
                and 3072 <= mol.nao <= 6144
                and (_workspace is None or series)
                and isinstance(auxbasis, str) and auxbasis == 'def2-universal-jkfit'
                and coarse_j_auxbasis is None and level_shift is None
                and mf.range_separated_mode == 'mix_inside_kernel'):
            mf.with_df._local_exchange_metric = True
            if series:
                from gpu4pyscf.df._sparse_exchange import FittedExchange
                _workspace.fitted_exchange = FittedExchange.available()
            fit_response = (sycl and has_mm and compute_forces and switch_cycle == 7
                            and conv_tol is None and conv_tol_grad is None
                            and mf.verbose < logger.INFO)
            mf.with_df._request_exchange_response = fit_response
        grids_coarse.level = coarse_grid_level
        if wide_grid:
            grids_coarse._rks_block_size = 24576
        if spatial:
            grids_coarse._spatial_block = grids_coarse._rks_block_size = 4096
            if cderi_dtype == 'auto':
                grids_coarse._centered_block = grids_coarse._spatial_block
        _prepare(grids_coarse.build)
        mf.grids = grids_coarse
        if coarse_j_auxbasis:
            mf.with_df.j_auxbasis = coarse_j_auxbasis
    else:
        mf.grids = grids_fine

    do_nlc = mf.do_nlc()
    if do_nlc and not warm:
        mf.nlcgrids.level = nlc_grid_level
        if wide_grid:
            mf.nlcgrids._rks_block_size = 24576
        if spatial:
            mf.nlcgrids._spatial_block = mf.nlcgrids._rks_block_size = 16384
            if cderi_dtype == 'auto' and nlc_grid_level == 1:
                mf.nlcgrids._centered_block = 4096
        _prepare(mf.nlcgrids.build)

    orig_nlc = mf._numint.nr_nlc_vxc
    orig_get_veff = mf.get_veff
    orig_DIIS = mf.DIIS
    hooks = ('get_veff', 'get_k', 'get_fock', 'eig', '_eigh', 'get_ovlp', 'check_linear_dependency',
             'check_convergence', 'callback', 'DIIS', 'get_occ', 'make_rdm1', 'get_grad',
             'init_guess_by_minao', 'energy_elec', '_restricted_energy')
    original = {name: vars(mf)[name] for name in hooks if name in vars(mf)}
    had_nlc = 'nr_nlc_vxc' in vars(mf._numint)
    had_rks = 'nr_rks' in vars(mf._numint)

    # The first fine-grid integration gives the correction for the
    # coarse Fock matrix at the same density. Transfer two recent
    # densities to this model when only the XC quadrature changes.
    transfer = screen_trial = False
    if (compact and use_coarse and level_shift is None and switch_cycle == 5
            and coarse_j_auxbasis is None and not grid_response and not warm):
        automatic = (_workspace is None and not has_mm and cderi_dtype == 'auto'
                     and automatic_cutoff)
        transfer, screen_trial = _compact_pulay(mol.nao, mol.charge, automatic)
    # Close nuclear contacts can produce a large transient redistribution
    # of charge. Keep this preconditioner on the restricted FP32 fit, with
    # its usual coarse-grid transition and no transferred DIIS history.
    screen_charge = (precise and not heavy and 768 <= mol.nao <= 1600
                     and mol.charge == 0 and dm0 is None and _workspace is None
                     and use_coarse and switch_cycle == 7 and coarse_j_auxbasis is None
                     and level_shift is None and not grid_response and conv_tol_grad is None)
    live_diis = [None]
    class _TrackDIIS(orig_DIIS):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            live_diis[0] = self

        _device = None
        _general = False

        def get_num_vec(self):
            if self._device is None:
                return super().get_num_vec()
            return self._device.count

        def update(self, s, d, f, *args, **kwargs):
            if transfer or screen_trial:
                source = st.get('shell_input')
                energies = st.get('orbital_energies')
                if screen_trial:
                    from gpu4pyscf.dft._omol25_scf import _screen_fock
                if transfer and not st['fine'] and source is not None:
                    history = st.setdefault('coarse_history', [])
                    history.append((source, f.copy(), energies))
                    del history[:-2]
                elif transfer and st['fine_steps'] == 1:
                    history = st.pop('coarse_history', [])
                    if history and source is not None and correction.delta is not None:
                        # Use the same linearized grid potential and frozen
                        # nonlocal term as the new history. Recompute the
                        # commutators, discarding all coarse DIIS errors.
                        shift = correction.delta[2]
                        if st['cached_nlc'] is not None:
                            shift = shift + st['cached_nlc'][2]
                        for dm, coarse, previous in history:
                            st['shell_input'] = dm
                            trial = coarse + shift
                            if screen_trial:
                                trial = _screen_fock(mf, st, dm, previous, trial)
                            self._mix(s, dm, trial, *args, **kwargs)
                        st['shell_input'] = source
                if screen_trial:
                    f = _screen_fock(mf, st, source, energies, f)
                    if st['cyc'] == 12:
                        st.pop('charge_response', None)
            # Precondition the Fock matrix entering DIIS. Leave the energy
            # and orbital residual evaluations outside DIIS unchanged.
            rotate = False
            if fit_response and 3 <= st['cyc'] <= 11:
                from gpu4pyscf.dft._omol25_scf import ChargeResponse
                if 'fit_response' not in st:
                    models = [obj._exchange_response for obj in mf.with_df._rsh_df.values()
                              if getattr(obj, '_exchange_response', None) is not None]
                    st['fit_response'] = models[0] if len(models) == 1 else None
                model = st['fit_response']
                if model is not None:
                    try:
                        source = st.get('shell_input')
                        energy = st.get('orbital_energies')
                        orbitals = ChargeResponse._orbitals(
                            source, energy, shift=.0125 if short_transition else .025, minimum=.04)
                        if short_transition and 1 <= st['fine_steps'] <= 3:
                            from gpu4pyscf.dft._omol25_scf import _condition_charge
                            trial = _condition_charge(model, f, orbitals, st['fine_steps'])
                            rotate = trial is not f
                            f = trial
                        else:
                            f = model.apply(f, orbitals)
                    except cp.cuda.memory.OutOfMemoryError:
                        st['fit_response'] = None
                if st['cyc'] == 11 or st['fit_response'] is None:
                    st['fit_response'] = None
                    for obj in mf.with_df._rsh_df.values():
                        obj._exchange_response = None
            if rotate:
                from gpu4pyscf.dft._omol25_scf import _condition_rotation
                mixed = self._mix(s, d, f, *args, **kwargs)
                return _condition_rotation(mixed, s, source, energy, st['fine_steps'])
            if not screen_charge or not 4 <= st['cyc'] <= 12:
                return self._mix(s, d, f, *args, **kwargs)
            from gpu4pyscf.dft._omol25_scf import ChargeResponse
            source = st.get('shell_input')
            result = self._mix(s, d, f, *args, **kwargs)
            if st['last_gradient'] < .5 and self.Corth is not None:
                orbitals = ChargeResponse._orbitals(source, st.get('orbital_energies'))
                if orbitals is not None:
                    if 'charge_response' not in st:
                        st['charge_response'] = ChargeResponse.plan(mol, mf.with_df, orbitals)
                    response = st['charge_response']
                    if response is not None:
                        try:
                            result = response.apply(result, orbitals)
                        except cp.cuda.memory.OutOfMemoryError:
                            # A different worker can allocate after our memory check.
                            st['charge_response'] = None
            if st['cyc'] == 12:
                st.pop('charge_response', None)
            return result

        def _mix(self, s, d, f, *args, **kwargs):
            # Keep one representation per history. Losing the occupied
            # factors starts a fresh history with the general CDIIS.
            if not self._general and (compact or precise):
                source = st.get('shell_input')
                if self._device is None:
                    from gpu4pyscf.dft._omol25_scf import _DevicePulay
                    self._device = _DevicePulay.create(self, s, d, f, source)
                if self._device is not None:
                    v = self._device.update(s, d, f, self.Corth, source)
                    if v is not None:
                        st.pop('shell_input', None)
                        return v
                self._device = None
                self._general = True
            return super().update(s, d, f, *args, **kwargs)

        def _sdf_err_vec(self, s, d, f):
            source = st.pop('shell_input', None)
            if source is not None:
                from gpu4pyscf.dft._omol25_scf import _closed_shell_error
                result = _closed_shell_error(s, d, f, self.Corth, source)
                if result is not None:
                    return result
            return super()._sdf_err_vec(s, d, f)

    mf.DIIS = _TrackDIIS

    # A short comparison of two initial spin densities helps distinguish
    # competing solutions. Use the same first fine grid and full functional
    # for each. Their iterations count against the caller's cycle budget.
    compare_spin = (allow_restart and abs(mol.spin) == 1
                    and use_coarse and switch_cycle == 5 and coarse_j_auxbasis is None
                    and max_cycle >= 40 and cderi_dtype == 'auto'
                    and cderi_compute_dtype == np.float32)
    # Some doublets stall long after the first few fine-grid cycles.
    # Leave room for one independent start in the same iteration budget.
    reserve = 40 if compare_spin and max_cycle >= 100 else 0
    trial = None
    spent = 0
    # For a fresh spatial QM/MM solve, use the fitted response to
    # shorten the transition. Require two complete fine-grid builds
    # regardless of how many predicted steps were possible.
    short_transition = (fit_response and spatial and coarse_grid_level == 0 and
                        fine_grid_level == 3 and nlc_grid_level == 1)
    st = {
        'short_transition': short_transition,
        'cyc': 0,
        'fine': not use_coarse,
        'exact_prec': not use_coarse,
        'dm_prev': None,
        'cached_nlc': None,
        'fine_steps': 0,
        'predicted_step': 0,
        'last_gradient': np.inf,
        'refreshed': False,
        'live_nlc_steps': 0,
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
        # Keep the initial potential accurate. A coarse-grid error here
        # can send DIIS down a different path in a diffuse basis.
        fast_vxc = (
            (_always_sbf16_vxc and not st.get('polished') and not st.get('poly_polished'))
            or (fast_on and _adapt_sbf16_vxc)
        )
        mf._numint._prefer_sbf16_vxc = bool(fast_vxc and not (large and st['cyc'] <= 1))

    _set_fast_flags(use_coarse)

    watch_nlc = ((compact or (large and not warm and not large_poly)) and do_nlc
                 and use_coarse and level_shift is None and cderi_dtype == 'auto'
                 and (not grid_response or large))
    nlc_ref = _NLCReference() if watch_nlc else None

    def _reset_diis():
        if live_diis[0] is not None:
            d = live_diis[0]
            d._device = None
            d._general = False
            d._buffer = {}
            d._bookkeep = []
            d._head = 0
            d._H = None
            d._xprev = None
            d._err_vec_touched = False

    def _activate_fine(dm_cur):
        st['fine'] = True
        mf.grids = grids_fine
        if getattr(mf.with_df, 'j_auxbasis', None) != j_auxbasis:
            mf.with_df.j_auxbasis = j_auxbasis
            mf.with_df._j_engine_j = None
            mf.with_df._cd_j2c_j = None
            mf.with_df._j_auxmol = None
            mf.with_df._inc_j_cache = None
        if do_nlc:
            st['cached_nlc'] = orig_nlc(mol, mf.nlcgrids, mf.xc, dm_cur)
            if watch_nlc:
                nlc_ref.remember(st['cyc'], st['shell_input'], dm_cur)
        _reset_diis()

    if do_nlc and not exact_nlc:
        def _cached_nlc_vxc(*args, **kwargs):
            if not st['fine']:
                dm_arg = args[3]
                if dm_arg.ndim == 3:
                    return 0.0, 0.0, cp.zeros(dm_arg.shape[1:], dtype=dm_arg.dtype)
                return 0.0, 0.0, cp.zeros_like(dm_arg)
            if st['cached_nlc'] is None:
                st['cached_nlc'] = orig_nlc(*args, **kwargs)
                if watch_nlc:
                    nlc_ref.remember(st['cyc'], st['shell_input'], args[3])
                if screen_charge and st['refreshed']:
                    st['nlc_density'] = cp.asarray(args[3]).copy()
                    st['nlc_cycle'] = st['cyc']
            return st['cached_nlc']
        mf._numint.nr_nlc_vxc = _cached_nlc_vxc

    def _adapt_veff(mol_=None, dm_=None, dm_last=0, vhf_last=0, hermi=1, **kwargs):
        st['cyc'] += 1
        # The first atomic guess uses a fully FP64 potential. Give only
        # this coarse pass the native sparse projection and symmetric Gram.
        if atomic_grid:
            mf._numint._atomic_vxc_grid = grids_coarse if st['cyc'] == 1 else None
        if large or compact or precise:
            st['shell_input'] = dm_ if getattr(dm_, '_closed_shell', None) else None
        ddm_max = 1e9
        if st['dm_prev'] is not None:
            ddm_max = float(cp.max(cp.abs(dm_ - st['dm_prev'])))
        if not st['fine'] and st['dm_prev'] is not None:
            early = (not compare_spin and st['cyc'] >= min(4, max(2, switch_cycle - 1))
                     and ddm_max < switch_ddm)
            if early or st['cyc'] >= switch_cycle:
                _activate_fine(dm_)
        if st['fine'] and not st['exact_prec']:
            _exact_ddm = float(os.environ.get('GPU4PYSCF_EXACT_DDM', '0.03'))
            if ddm_max <= _exact_ddm or st['cyc'] >= switch_cycle + 3:
                st['exact_prec'] = True
                _set_fast_flags(False)
        else:
            _set_fast_flags(not st['exact_prec'])
        # The precision transition is one way. Stop allocating and reducing
        # a full density difference once both switches are complete.
        st['dm_prev'] = None if st['exact_prec'] else dm_.copy()
        if st['fine']:
            st['fine_steps'] += 1
            if relax_grid and not is_uks and do_nlc:
                if st['live_nlc_steps'] or st['last_gradient'] < .003:
                    st['cached_nlc'] = None
                    st['live_nlc_steps'] += 1
            if spin_refine:
                # Use the default level shift only to stabilize the initial
                # occupied subspace. Keep any explicit caller choice intact.
                if high_spin:
                    if st.get('restarted'):
                        mf.level_shift = 0.1 if st['last_gradient'] > .0003 else 0.
                    elif st['cyc'] > 8:
                        mf.level_shift = 0.
                elif st.get('fresh'):
                    mf.level_shift = 0.12 if st['fine_steps'] <= 8 else None
                elif ((level_shift is None and st['fine_steps'] >= 2)
                        or (singlet_start and st['fine_steps'] >= 8)):
                    if getattr(mf, 'level_shift', None) not in (None, 0, 0.0):
                        mf.level_shift = None
                        _reset_diis()
                # Near convergence recompute the VV10 potential at every
                # density. Require two such energies for the final test.
                threshold = .001 if singlet_start else .003
                if do_nlc and (high_spin or st['live_nlc_steps'] or st['last_gradient'] < threshold
                               or st.get('restarted')):
                    st['cached_nlc'] = None
                    st['live_nlc_steps'] += 1
            if large_uks:
                if level_shift is None and getattr(mf, 'level_shift', 0) not in (None, 0, 0.0):
                    if st['last_gradient'] < .03 or st['fine_steps'] >= 12:
                        mf.level_shift = None
                        _reset_diis()
            if large_polish:
                unshifted = getattr(mf, 'level_shift', 0) in (None, 0, 0.0) or level_shift is not None
                if (not st.get('polished') and unshifted and
                        (st['last_gradient'] < .015 or (st['fine_steps'] >= 16 and st['last_gradient'] < .05))):
                    st['polished'] = True
                    st['exact_prec'] = True
                    st['cached_nlc'] = None
                    st['live_nlc_steps'] = 0
                    _set_fast_flags(False)
                    for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                        obj.cderi_compute_dtype = np.float64
                        obj._sparse_exchange = None
                        obj._loop_work_fp16_by_dev = None
                        obj._sfp16_rhok_by_dev = None
                        vars(obj).pop('_gram_overlap', None)
                        vars(obj).pop('_centered_gram', None)
                        vars(obj).pop('_exchange_prediction', None)
                        vars(obj).pop('_field_exchange', None)
                    _tighten_coulomb(mf.with_df)
                    _reset_diis()
                if st.get('polished') and do_nlc:
                    st['cached_nlc'] = None
                    st['live_nlc_steps'] += 1
            if large_poly:
                if not st.get('poly_polished') and st['last_gradient'] < 3e-3:
                    st['poly_polished'] = True
                    st['exact_prec'] = True
                    st['cached_nlc'] = None
                    st['live_nlc_steps'] = 0
                    _set_fast_flags(False)
                    for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                        obj.cderi_compute_dtype = np.float64
                        obj._sparse_exchange = None
                        obj._jk_buf_by_dev = None
                        obj._loop_work_by_dev = None
                        obj._loop_work_fp16_by_dev = None
                        obj._sfp16_rhok_by_dev = None
                        vars(obj).pop('_gram_overlap', None)
                        vars(obj).pop('_centered_gram', None)
                        vars(obj).pop('_exchange_prediction', None)
                        vars(obj).pop('_field_exchange', None)
                    _tighten_coulomb(mf.with_df)
                    _reset_diis()
                    cp.get_default_memory_pool().free_all_blocks()
                if st.get('poly_polished') and do_nlc:
                    st['cached_nlc'] = None
                    st['live_nlc_steps'] += 1
        if warm and not is_pbc and st['cyc'] == 1:
            # The MM potential lives in hcore. The entire native two-electron
            # potential is unchanged at this initial density (non-PBC only;
            # PBC veff includes charge-dependent Ewald potentials).
            st['cached_nlc'] = _workspace.nlc
            return _workspace.veff
        if warm and correction is not None and st['cyc'] == 2:
            # Very small rotations typically need only two exact updates.
            # For a larger change start with the linearized response.
            distance = _workspace.distance(dm_, mol.nelectron // 2)
            if distance > .006:
                correction.delta = _workspace.delta
                st['respond'] = True
                st['far'] = distance > .03
                st['very_far'] = distance > .15
        if st.get('far') and do_nlc and st['cyc'] == 4:
            st['cached_nlc'] = None
        if st.get('native'):
            st['save_response'] = st['fine'] and st['last_gradient'] < capture_threshold
            st.pop('fine_xc', None)
            st.pop('fine_k', None)
        # For compact matrices the final few FP64 products cost less than
        # extra SCF steps caused by noise near the orbital-gradient cutoff.
        if ((compact and st['fine'] and st['cyc'] >= 8) or
                (spin_refine and st['fine'] and (dm0 is not None or st['cyc'] >= 5)) or
                (large_uks and st['fine'] and st['last_gradient'] < .01) or
                (precise and (dm0 is not None or st['cyc'] >= 10))):
            for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                obj.cderi_compute_dtype = np.float64
                pack = getattr(obj, '_sparse_exchange', None)
                if not getattr(pack, '_panels', None):
                    obj._sparse_exchange = None
                obj._loop_work_fp16_by_dev = None
                obj._sfp16_rhok_by_dev = None
        if spin_projection and st['fine'] and hermi == 1 and hasattr(dm_, 'mo_coeff'):
            if st['fine_steps'] >= 10 or st['last_gradient'] < .005:
                # Release frozen virtual-virtual block so open-shell d/f orbitals
                # relax in the exact full-matrix Vxc and K near convergence.
                if 'occupied_vxc' in st:
                    st['occupied_vxc'].enabled = False
                vars(mf._numint).pop('_occupied_vxc', None)
                for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                    vars(obj).pop('_occupied_k', None)
            else:
                from gpu4pyscf.dft._omol25_scf import OccupiedPotential
                if 'occupied_vxc' not in st:
                    st['occupied_vxc'] = OccupiedPotential(overlap)
                vxc = st['occupied_vxc']
                vxc.enabled = st['cyc'] >= 3 and st['fine_steps'] >= 2
                mf._numint._occupied_vxc = vxc
                if st['cyc'] >= 4:
                    for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                        if getattr(obj, '_occupied_k', None) is None:
                            obj._occupied_k = OccupiedPotential(overlap)
        if predictor is not None:
            # Step 1 uses only the MINAO projector. The first explicit K
            # seeds CoarseExchange. Restore the split products thereafter.
            coarse = not st['fine'] and st['cyc'] == 2
            for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                obj._coarse_exchange = coarse
            step = st['fine_steps']
            full_step = 3 if short_transition else 4
            if (_workspace is None and not grid_response and 3072 <= mol.nao <= 6144
                    and step >= full_step):
                use_gram = (step <= 8 and st['last_gradient'] >= .008 and not st.get('poly_polished'))
                for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                    obj._gram_overlap = predictor.s if use_gram else None
                    if not use_gram:
                        vars(obj).pop('_centered_gram', None)
                if use_gram:
                    st['gram_step'] = step
            # Step 5 of the default coarse schedule is a complete exchange
            # contraction. Only carry its integral rows across the grid
            # change. The grid potential and DIIS history are reset above.
            save = step == 0 and st['cyc'] == 5 and switch_cycle == 7
            if save or 1 <= step <= 4:
                from gpu4pyscf.df._sparse_exchange import ExchangePrediction
                previous = st.get('exchange')
                if save:
                    st['exchange'] = ExchangePrediction(st, coarse=True)
                elif step == 1:
                    if previous is None or not previous.tails:
                        st['exchange'] = ExchangePrediction(st)
                elif step >= full_step or st['last_gradient'] < .004:
                    st.pop('exchange', None)
                for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                    obj._exchange_prediction = st.get('exchange')
        # Reuse a virtual block only within a fixed geometry. The first
        # field captures its fine-grid anchor on fine_steps == 1. Later fields
        # start from the converged reference stored by FixedGeometry.set_response.
        # Near convergence (last_gradient < 0.005), turn off approximate field
        # shortcuts so convergence and gradient capture always run exact full K/Vxc.
        if getattr(_workspace, 'fitted_exchange', False):
            from gpu4pyscf.dft._omol25_scf import OccupiedPotential
            near_conv = st['fine'] and (st['last_gradient'] < .005 or st.get('poly_polished'))
            request = None
            if warm and hasattr(_workspace, 'k') and not near_conv:
                request = OccupiedPotential(_workspace.s)
                request.reference = _workspace.k
                request.enabled = True
            elif not warm and st['fine_steps'] == 1:
                request = st['field_k'] = OccupiedPotential(_workspace.s)
            elif not warm and st['fine_steps'] >= (3 if short_transition else 4) and not near_conv:
                request = st.get('field_k')
                if request is not None and not getattr(request, 'disabled', False):
                    request.enabled = True
                else:
                    request = None
            # A declined final reference must never expose an earlier seed.
            grid_action = None
            if warm and not near_conv:
                grid_action = getattr(_workspace, 'grid_action', None)
            elif st.get('save_response') and hermi == 1:
                from gpu4pyscf.dft.numint import _FieldPotential
                grid_action = _FieldPotential(grids_fine, _workspace.s)
            mf._numint._field_potential = grid_action
            if request is not None:
                request.used = False
            for obj in mf.with_df._rsh_df.values():
                if getattr(obj, '_rotated_metric', False):
                    obj._field_exchange = request
        # Keep the last full K as a reference. Later FP64 contractions
        # need only its action on the current occupied subspace.
        if ((transfer or (precise and mol.nao >= 768 and st['cyc'] >= 9))
                and not warm and dm0 is None and st['fine_steps'] >= 2):
            from gpu4pyscf.dft._omol25_scf import OccupiedPotential
            if 'occupied_k' not in st:
                # A single reference panel set can amortize several
                # occupied-only builds in the medium-size FP32 storage path.
                incremental = (768 <= mol.nao <= 1600 and cderi_dtype == 'auto'
                               and not grid_response and _workspace is None)
                st['occupied_k'] = OccupiedPotential(overlap, incremental=incremental)
            for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                obj._occupied_k = st['occupied_k']
        if (large or precise or compact) and compute_forces:
            # Save the occupied projection only near convergence, when it
            # is likely to match the factors used for the gradient.
            capture = st['fine'] and st['last_gradient'] < capture_threshold
            # The fixed-grid semilocal force can reuse this SCF integration.
            # Discard it on every subsequent density, including a failed check.
            # A changed MM field also gets a fresh gradient on its own
            # fine grid. Reuse requires identical occupied coefficients.
            if not grid_response and (not warm or large):
                mf._numint._capture_xc_gradient = grids_fine if capture and hermi == 1 else None
                vars(mf._numint).pop('_occupied_gradient', None)
            for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                obj._occupied_fit = None
                obj._capture_occupied_fit = capture and (large or obj.cderi_compute_dtype == np.float64)
        if ((compact or precise) and st['fine'] and hermi == 1
                and getattr(dm_, 'mo_coeff', None) is not None):
            from gpu4pyscf.dft._omol25_scf import OccupiedPotential
            if 'occupied_vxc' not in st:
                st['occupied_vxc'] = OccupiedPotential(mf.get_ovlp())
            vxc = st['occupied_vxc']
            vxc.enabled = st['fine_steps'] > 1 and st['exact_prec']
            mf._numint._occupied_vxc = vxc
        # Use a full Coulomb build in the final response steps. Screening
        # small density differences can leave a geometry-dependent error.
        if relax_grid and st['live_nlc_steps']:
            mf.with_df._inc_j_cache = None
            mf.with_df._response_j = True
        elif late_j and st['fine'] and st['exact_prec']:
            _tighten_coulomb(mf.with_df)
        veff = orig_get_veff(mol_, dm_, dm_last, vhf_last, hermi, **kwargs)
        if retain and not warm:
            st['veff'] = veff
        return veff

    mf.get_veff = _adapt_veff
    mf.conv_tol = eff_conv_tol
    mf.conv_tol_grad = eff_conv_tol_grad
    mf.max_cycle = max_cycle
    if warm and large:
        mf.diis_start_cycle = 0
    if spin_refine:
        # The two spin channels of a singlet can relax on very
        # different time scales after breaking the initial symmetry.
        mf.diis_space = 24 if high_spin or singlet_start or heavy else 12
    elif heavy or large_uks:
        mf.diis_space = max(getattr(mf, 'diis_space', 8), 24)

    if rks and dm0 is None and mol.nao <= 1536:
        from gpu4pyscf.dft._omol25_scf import atomic_guess
        mf.init_guess_by_minao = atomic_guess
    host_solve = small and 128 <= mol.nao <= 512
    if molecular:
        from gpu4pyscf.dft._omol25_scf import _checked_overlap, _checked_fock
        mf.check_linear_dependency = _checked_overlap
        if is_uks:
            mf._eigh = _checked_fock
        elif host_solve:
            from functools import partial
            from gpu4pyscf.dft._omol25_scf import _host_eigh
            mf.eig = partial(_checked_fock, solver=_host_eigh)
        else:
            mf.eig = _checked_fock
    if unrestricted_singlet and dm0 is None:
        mf.eig = _singlet_guess(mf.eig, mol.nelec[1])
    if (large or compact or precise) and mf.verbose < logger.INFO:
        from gpu4pyscf.dft._omol25_scf import ClosedShell
        shell = ClosedShell(mf)
        mf.get_occ = shell.get_occ
        mf.make_rdm1 = shell.make_rdm1
        mf.get_grad = shell.get_grad
        if sycl and compact and not has_mm and _workspace is None:
            from gpu4pyscf.dft._omol25_scf import PotentialEnergy
            kernel = getattr(cp.cuda.cublas._onemkl(), 'rks_assemble', None)
            if kernel is not None:
                mf._restricted_energy = PotentialEnergy(mf, kernel)
                mf.energy_elec = mf._restricted_energy.energy
    if large or host_solve or ((compact or precise) and mol.nao >= 768):
        from gpu4pyscf.dft._omol25_scf import OccupiedSolver
        mf.eig = OccupiedSolver(mf, _workspace.coeff if warm else None, host=host_solve)
    pending = None
    predictor = None
    correction = None
    if (large or compact or precise) and use_coarse and level_shift is None:
        from gpu4pyscf.dft._omol25_scf import CoarseExchange, GridCorrection
        if large:
            if stage_overlap:
                pending = OverlapSolve.stage(mf)
            predictor = CoarseExchange(mf, st, pending.s if pending is not None else None)
            mf.get_k = predictor
            mf.get_ovlp = lambda *a, **kw: predictor.s
            if (not warm and 3072 <= mol.nao <= 6144 and cderi_dtype == 'auto'
                    and mf.range_separated_mode == 'mix_inside_kernel'):
                from functools import partial
                solver = partial(predictor.first_fock, df=mf.with_df)
                mf.eig.full = partial(_checked_fock, solver=solver)
            if retain:
                from gpu4pyscf.lib.cupy_helper import get_avail_mem
                st['native'] = get_avail_mem(exclude_memory_pool=True) > 64 * mol.nao**2 + 4.e9
        # Return to full integration sooner when close contacts require
        # tighter convergence. The correction never enters the gradient.
        correction = GridCorrection(mf._numint.nr_rks, grids_coarse, grids_fine, st,
                                    last=3 if precise or short_transition else 4)
        mf._numint.nr_rks = correction
        original_fock = mf.get_fock

        def _initial_fock(h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, *args, **kw):
            if cycle == 1 and not st['fine'] and not precise:
                if large:
                    kw['level_shift_factor'] = .5 if short_transition else .4
                else:
                    kw['level_shift_factor'] = .25 if transfer else .1
            return original_fock(h1e, s1e, vhf, dm, cycle, *args, **kw)
        mf.get_fock = _initial_fock

    if warm and large and _workspace.delta is not None:
        # The first changed density uses the native exchange response.
        # At most three use the grid correction. Always compare two
        # complete fine-grid evaluations before allowing convergence.
        from gpu4pyscf.dft._omol25_scf import GridCorrection
        correction = GridCorrection(mf._numint.nr_rks, _workspace.coarse,
                                    grids_fine, st, last=4)
        mf._numint.nr_rks = correction
        original_k = mf.get_k

        def _warm_k(mol, dm, *args, **kwargs):
            if (st['fine_steps'] == 2 and correction.delta is not None
                    and st['last_gradient'] >= .004):
                st['predicted_step'] = st['fine_steps']
                return _workspace.predict_k(dm)
            return original_k(mol, dm, *args, **kwargs)
        mf.get_k = _warm_k

    spin_projection = (spin_refine and not high_spin and not (heavy and grid_response)
                       and 768 <= mol.nao and _workspace is None and dm0 is None
                       and min(mol.nelec) > 0)
    if (compact or precise or spin_projection) and not warm:
        # The occupied-space XC update needs the same overlap as the SCF.
        overlap = mf.get_ovlp()
        mf.get_ovlp = lambda *a, **kw: overlap
    if not warm and 128 <= mol.nao <= 6144 and (predictor is not None or compact or precise):
        if pending is None:
            from gpu4pyscf.dft._omol25_scf import OverlapSolve
            pending = OverlapSolve(predictor.s if predictor is not None else overlap)
        mf.check_linear_dependency = pending
    if warm:
        mf.get_ovlp = lambda *a, **kw: _workspace.s
        mf.check_linear_dependency = lambda *a, **kw: _workspace.x
        st['ovlp_n_removed'] = int(_workspace.s.shape[0] - _workspace.x.shape[1])
        st['ovlp_min_eig'] = getattr(_workspace, 'ovlp_min_eig', None)
    else:
        orthogonalize = mf.check_linear_dependency

        def _orthogonalize(s, *args, **kw):
            x = orthogonalize(s, *args, **kw)
            st['ovlp_n_removed'] = int(s.shape[0] - x.shape[1])
            min_eig = getattr(orthogonalize, 'min_eig', None)
            if min_eig is None:
                min_eig = getattr(orthogonalize, 'last_min_eig', None)
            st['ovlp_min_eig'] = min_eig
            if retain:
                _workspace.s, _workspace.x = s, x
                _workspace.ovlp_min_eig = min_eig
            if predictor is not None and not st['fine']:
                predictor.prepare(mol, x)
            return x
        mf.check_linear_dependency = _orthogonalize

    if large or large_polish or precise or spin_refine or relax_grid or correction is not None:
        def _observe(env):
            st['last_gradient'] = float(env['norm_gorb'])
            if screen_charge or fit_response or screen_trial:
                st['orbital_energies'] = env.get('mo_energy')
            # An ill-conditioned DIIS fit near a spin crossing can raise
            # the energy and converge to an excited stationary point. Give
            # a stalled solve one energy minimization within its budget.
            if pair_start and not st.get('restarted') and env['cycle'] == 0:
                raise _SpinStall(1, env['mo_coeff'], env['mo_energy'])
            if allow_restart and not st.get('restarted') and not env['scf_conv']:
                count = env['cycle'] + 1
                if trial is not None and count == 4 and trial[0] < float(env['e_tot']):
                    raise _ResumeSpin
                first = 10 if high_spin else (9 if compare_spin else 6)
                threshold = 4.e-5 if high_spin else .006
                if (first <= count <= first + 8 and mf.max_cycle - count >= 26 and
                        st['fine_steps'] >= 2 and st['last_gradient'] > threshold):
                    raise _SpinStall(count, env['mo_coeff'], env['mo_energy'])
            if (precise and do_nlc and st['fine'] and not st['refreshed']
                    and st['last_gradient'] < (4.e-3 if screen_charge else 5.e-3)):
                st['cached_nlc'] = None
                st['refreshed'] = True

        def _converged(env):
            # Compare energies from two consecutive full fine-grid builds.
            if st['fine_steps'] - st['predicted_step'] < 2:
                return False
            if st.get('gram_step', 0) and st['fine_steps'] <= st['gram_step']:
                return False
            if (spin_refine or large_uks or (relax_grid and not exact_nlc)) and do_nlc and st['live_nlc_steps'] < 2:
                return False
            if large_polish:
                if not st.get('polished'):
                    return False
                if do_nlc and st['live_nlc_steps'] < 2:
                    return False
                if level_shift is None and getattr(mf, 'level_shift', 0) not in (None, 0, 0.0):
                    return False
            if large_poly:
                if not st.get('poly_polished'):
                    return False
                if do_nlc and st['live_nlc_steps'] < 2:
                    return False
                if env['norm_gorb'] >= 1e-3:
                    return False
            # A substantial rotation deserves a lower preceding residual
            # and a tighter final tolerance after refreshing VV10.
            if st.get('far') and (st['last_gradient'] >= .0036 or
                                  env['norm_gorb'] >= .93 * eff_conv_tol_grad):
                return False
            # The nuclear forces can lag the orbital gradient by a cycle.
            if large and st['last_gradient'] >= capture_threshold:
                return False
            if (large and compute_forces
                    and conv_tol_grad is None and cderi_dtype == 'auto'
                    and (st['last_gradient']**2 + env['norm_gorb']**2 >= 0.00255**2)):
                return False
            if precise and ((do_nlc and not st['refreshed']) or
                            mf.with_df.cderi_compute_dtype != np.float64):
                return False
            if screen_charge and do_nlc:
                # The residual alone cannot detect motion since a frozen
                # VV10 potential was formed. In the nonorthogonal basis,
                # tr[(delta_D S)^2] is the squared density change in the
                # orthogonal frame. Recompute the potential after a large
                # rotation, then compare two energies on the new surface.
                if 'nlc_density' not in st or st['cyc'] <= st['nlc_cycle']:
                    return False
                if env['norm_gorb'] < 2.e-3:
                    ds = (env['dm'] - st['nlc_density']) @ env['s1e']
                    change = float(cp.sum(ds * ds.T))
                    if not -1.e-7 <= change < .03**2:
                        st['cached_nlc'] = None
                        st.pop('nlc_density')
                        return False
            accepted = (np.isfinite(env['e_tot']) and np.isfinite(env['norm_gorb']) and
                        abs(env['e_tot'] - env['last_hf_e']) < eff_conv_tol and
                        env['norm_gorb'] < eff_conv_tol_grad)
            if watch_nlc:
                # A small orbital residual can describe convergence on a
                # stale VV10 surface after a large orbital rotation. Check
                # once near convergence and again at acceptance. Require
                # two energies on the new surface following any refresh.
                if st['cyc'] <= nlc_ref.cycle or st['cached_nlc'] is None:
                    return False
                if accepted or (not nlc_ref.checked and env['norm_gorb'] < .004):
                    if nlc_ref.moved(st['shell_input'], env['dm'], env['s1e'],
                                     final=accepted):
                        st['cached_nlc'] = None
                        return False
            if accepted and (large or compact or precise) and compute_forces:
                from gpu4pyscf.dft._omol25_scf import projected_pulay
                st['pulay'] = projected_pulay(env['fock'], env['mo_coeff'], env['mo_occ'])
            return accepted

        mf.callback = _observe
        mf.check_convergence = _converged

    t_scf0 = time.perf_counter()
    try:
        retry_launch = False
        if pending is not None:
            if stage_overlap and deferred:
                retry_launch = not pending.start_for_setup(overlap_reserve)
            else:
                pending.start()
        if deferred:
            # Use the same construction order. The existing finally joins
            # the solve even if a constructor or a grid allocation fails.
            t_setup = time.perf_counter()
            for func, args in deferred:
                func(*args)
            deferred.clear()
            # Preserve the original SCF timer. Total wall includes setup.
            t_scf0 += time.perf_counter() - t_setup
        if retry_launch:
            pending.start()
        start_dm = dm0
        if high_spin or compare_spin:
            try:
                atom = mf.get_init_guess(mol, 'atom')
                if high_spin:
                    start_dm = atom
            except (NotImplementedError, KeyError):
                # Some atomic configurations have no built-in guess.
                compare_spin = False
                reserve = 0
        if compare_spin:
            initial = st.copy()
            mf.max_cycle = 4
            mf.level_shift = 0.2
            energy = float(mf.kernel(dm0=atom))
            spent = int(mf.cycles)
            if np.isfinite(energy):
                trial = energy, mf.make_rdm1()
            atom = None
            # Start the MINAO solve independently. The geometry and
            # three-center tensors are identical for the two branches.
            mf.mo_coeff = mf.mo_occ = mf.mo_energy = None
            mf.max_cycle = max_cycle - spent - reserve
            mf.level_shift = eff_level_shift
            st.clear()
            st.update(initial)
            live_diis[0] = None
            mf.grids = grids_coarse
            for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                obj.cderi_compute_dtype = cderi_compute_dtype
                obj._inc_j_cache = None
            _set_fast_flags(True)
        try:
            try:
                e_scf = float(mf.kernel(dm0=start_dm))
            except _ResumeSpin:
                spent += 4
                _, seed = trial
                trial = None
                st.update(last_gradient=np.inf, cached_nlc=None, live_nlc_steps=0,
                          fine_steps=0)
                live_diis[0] = None
                mf.level_shift = 0.2
                mf.max_cycle = max_cycle - spent - reserve
                e_scf = float(mf.kernel(dm0=seed))
            cycles = spent + int(mf.cycles)
        except _SpinStall as stalled:
            cycles, coeff, energy = stalled.args
            cycles += spent
            st['restarted'] = True
        if st.get('restarted'):
            from gpu4pyscf.dft._omol25_scf import spin_restart
            live_diis[0] = None
            if high_spin or pair_start:
                from gpu4pyscf.dft._omol25_uks import spin_seed
                mf.diis_space = 24
                # Leave at least eight steps for ordinary SCF and require
                # convergence again before using the final energy or forces.
                # A stretched singlet can still be close to an unstable
                # solution after 75 iterations. Use any remaining budget to
                # minimize the energy before returning to ordinary DIIS.
                steps = min(91 if pair_start else 75, max_cycle - cycles - 8)
                dm_mid, count = spin_seed(mf, coeff, steps,
                                          tol=1.e-6 if pair_start else 4.e-6)
                if pair_start:
                    mf.level_shift = 0.0
            else:
                dm_mid, count = spin_restart(mf, coeff, energy)
            cycles += count
            mf.max_cycle = max_cycle - cycles - reserve
            e_scf = float(mf.kernel(dm0=dm_mid))
            cycles += int(mf.cycles)
        # If the additional unshifted eigensolve missed the convergence
        # thresholds, continue from that density with fresh DIIS history.
        if high_spin and not mf.converged and mf.cycles < mf.max_cycle and cycles < max_cycle:
            st['restarted'] = True
            live_diis[0] = None
            mf.max_cycle = max_cycle - cycles
            e_scf = float(mf.kernel(dm0=mf.make_rdm1()))
            cycles += int(mf.cycles)
        if reserve and not mf.converged and st['fine'] and cycles < max_cycle:
            # Reuse the molecular integrals only. The seed, Pulay history
            # and density-dependent fields must all belong to this attempt.
            st.update(fresh=True, restarted=True, cached_nlc=None, last_gradient=np.inf,
                      fine_steps=0, live_nlc_steps=0, exact_prec=True, dm_prev=None)
            _set_fast_flags(False)
            live_diis[0] = None
            mf.diis_space = 24
            mf.max_cycle = max_cycle - cycles
            mf.mo_occ = mf.mo_coeff = mf.mo_energy = None
            for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                obj._inc_j_cache = None
            e_scf = float(mf.kernel(dm0=mf.get_init_guess(mol, 'minao')))
            cycles += int(mf.cycles)
        if not st['fine']:
            # Never report convergence on the coarse grid.
            dm_mid = mf.make_rdm1()
            _activate_fine(dm_mid)
            e_scf = float(mf.kernel(dm0=dm_mid))
            cycles += int(mf.cycles)
        if (not mf.converged and st['fine'] and dm0 is None and not warm
                and (user_max_cycle is None or user_max_cycle >= 20)):
            # Clean, bounded recovery for stubborn transition-metal / large-UKS
            # complexes without relaxing any convergence gate: switch to exact
            # FP64 exchange/XC, live VV10, damped/level-shifted stabilization,
            # bounded second-order SOSCF (nao <= 1024), and final unshifted check.
            st.update(exact_prec=True, polished=True, cached_nlc=None, last_gradient=np.inf,
                      live_nlc_steps=2, dm_prev=None)
            _set_fast_flags(False)
            live_diis[0] = None
            for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
                obj.cderi_compute_dtype = np.float64
                obj._inc_j_cache = None
                obj._sparse_exchange = None
                obj._loop_work_fp16_by_dev = None
                obj._sfp16_rhok_by_dev = None
                vars(obj).pop('_gram_overlap', None)
                vars(obj).pop('_centered_gram', None)
                vars(obj).pop('_exchange_prediction', None)
                vars(obj).pop('_field_exchange', None)
                vars(obj).pop('_occupied_k', None)
            _tighten_coulomb(mf.with_df)
            vars(mf._numint).pop('_occupied_vxc', None)
            vars(mf._numint).pop('_field_potential', None)
            st.pop('gram_step', None)
            dm_rec = (
                mf.make_rdm1()
                if (np.isfinite(e_scf) and e_scf < 1e3 and mf.mo_coeff is not None)
                else mf.get_init_guess(mol, 'minao')
            )
            mf.diis_space = 16 if large_uks else 24
            mf.level_shift = 0.25 if mol.nao <= 2048 else 0.30
            mf.damp = 0.25 if mol.nao <= 2048 else 0.35
            mf.max_cycle = 25
            e_scf = float(mf.kernel(dm0=dm_rec))
            cycles += int(mf.cycles)
            dm_rec = mf.make_rdm1() if np.isfinite(e_scf) else dm_rec
            # Always polish unshifted / undamped at the exact target tolerances.
            mf.level_shift = 0.0 if level_shift is None else float(level_shift)
            mf.damp = 0.0
            mf.diis_space = 12 if large_uks else 24
            live_diis[0] = None
            st.update(polished=True, cached_nlc=None, live_nlc_steps=2, last_gradient=np.inf)
            mf.max_cycle = 35
            e_scf = float(mf.kernel(dm0=dm_rec))
            cycles += int(mf.cycles)
            if not mf.converged and is_uks and np.isfinite(e_scf):
                # Unshifted density damping preserves the exact stationary point
                # while eliminating DIIS sloshing in small-gap open-shell metals.
                dm_rec = mf.make_rdm1()
                mf.damp = 0.35
                mf.diis_space = 10
                live_diis[0] = None
                st.update(polished=True, cached_nlc=None, live_nlc_steps=2, last_gradient=np.inf)
                mf.max_cycle = 40
                e_scf = float(mf.kernel(dm0=dm_rec))
                cycles += int(mf.cycles)
                mf.damp = 0.0
            if not mf.converged and mol.nao <= 1024 and not is_pbc and np.isfinite(e_scf):
                try:
                    mf_nt = mf.newton()
                    mf_nt.max_cycle_macro = 6
                    mf_nt.max_cycle_micro = 8
                    mf_nt.conv_tol = eff_conv_tol
                    mf_nt.conv_tol_grad = eff_conv_tol_grad
                    e_nt = float(mf_nt.kernel(mf.mo_coeff, mf.mo_occ))
                    if np.isfinite(e_nt) and mf_nt.converged:
                        e_scf = e_nt
                        mf.e_tot = mf_nt.e_tot
                        mf.mo_coeff = mf_nt.mo_coeff
                        mf.mo_occ = mf_nt.mo_occ
                        mf.mo_energy = mf_nt.mo_energy
                        mf.converged = True
                        mf.scf_summary = dict(mf_nt.scf_summary)
                        cycles += int(getattr(mf_nt, 'cycles', 1))
                except Exception as exc:
                    logger.debug1(mf, 'omol25 newton recovery skipped: %s', exc)
    finally:
        if subpanels is not None:
            subpanels.close()
            grids_fine._rks_subpanels = None
        if pending is not None:
            pending.finish()
            pending = None
        for name in hooks:
            vars(mf).pop(name, None)
        vars(mf).update(original)
        live_diis[0] = None
        predictor = None
        st.pop('charge_response', None)
        st.pop('orbital_energies', None)
        st.pop('nlc_density', None)
        if correction is not None:
            if had_rks:
                mf._numint.nr_rks = correction.integrate
            else:
                vars(mf._numint).pop('nr_rks', None)
            correction = None
        if had_nlc:
            mf._numint.nr_nlc_vxc = orig_nlc
        else:
            vars(mf._numint).pop('nr_nlc_vxc', None)
        for obj in (mf.with_df, *mf.with_df._rsh_df.values()):
            obj._prefer_sbf16_k = False
            if getattr(obj, '_cache_exchange_panels', False):
                obj._sparse_exchange = None
                obj._cache_exchange_panels = False
            obj._capture_occupied_fit = False
            if (retain or warm) and cderi_compute_dtype is not None:
                obj.cderi_compute_dtype = np.float64 if full_k else cderi_compute_dtype
            if st.get('poly_polished'):
                obj._jk_buf_by_dev = None
                obj._loop_work_by_dev = None
                obj._loop_work_fp16_by_dev = None
                obj._sfp16_rhok_by_dev = None
        if st.get('poly_polished'):
            cp.get_default_memory_pool().free_all_blocks()
            vars(obj).pop('_coarse_exchange', None)
            vars(obj).pop('_gram_overlap', None)
            vars(obj).pop('_centered_gram', None)
            vars(obj).pop('_response_j', None)
            vars(obj).pop('_exchange_prediction', None)
            vars(obj).pop('_field_exchange', None)
            vars(obj).pop('_occupied_k', None)
            vars(obj).pop('_fp16_sync_each_fallback', None)
        grid_action = vars(mf._numint).pop('_field_potential', None)
        field_k = st.pop('field_k', None)
        if getattr(_workspace, 'fitted_exchange', False) and not warm:
            # A declined first field must not opt in on a later field.
            _workspace.fitted_exchange = getattr(field_k, 'used', False)
        field_k = None
        st.pop('occupied_k', None)
        st.pop('shell_input', None)
        st.pop('exchange', None)
        if fit_response:
            st.pop('fit_response', None)
            for obj in mf.with_df._rsh_df.values():
                obj._exchange_response = None
        vars(mf._numint).pop('_capture_xc_gradient', None)
        vars(mf._numint).pop('_occupied_gradient', None)
        vars(mf._numint).pop('_atomic_vxc_grid', None)
        mf._numint._return_nlc_matrix = False
        mf._numint._prefer_sbf16_vxc = False
        if rks and not spherical_j and getattr(mf.with_df, '_j_table', None) is not None:
            # The small Cartesian table is already a full-density fit.
            # Keep the usual final refinement for larger systems.
            mf.with_df._refine_coulomb = False
        if not retain:
            mf.with_df._j_table = None
        vars(mf._numint).pop('_occupied_vxc', None)
        st.pop('occupied_vxc', None)
        mf.grids = grids_fine
        st['dm_prev'] = None
    t_scf = time.perf_counter() - t_scf0

    dm = mf.make_rdm1()
    converged = bool(mf.converged)
    ek_scf = float(mf.scf_summary.get('exx', 0.0))
    enlc_scf = float(st['cached_nlc'][1]) if st['cached_nlc'] is not None else float(mf.scf_summary.get('enlc', 0.0))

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
        g._kgrad_dm_tol = 1e-7
        if converged and st.get('pulay') is not None:
            g.make_rdm1e = st.pop('pulay')
        g_qm = np.asarray(g.kernel(), dtype=np.float64)
        g_nlc_explicit = getattr(g, '_last_nlc_grad_explicit', None)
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
        elif mm_mask is not None:
            g_mm = np.zeros((n_mm_orig, 3), dtype=np.float64)

        ek_final = ek_scf
        enlc_final = enlc_scf
        if fused_polish:
            ej_grad = getattr(mf.with_df, '_last_grad_ej', None)
            if ej_grad is not None:
                e_final += ej_grad - float(mf.scf_summary['coul'])
            ek_grad = getattr(rsh_df, '_last_grad_ek', None)
            # For UKS, prefer a final FP64 exchange contraction over the
            # lower precision projection in the two-spin gradient.
            # The final long-range projection alone cannot replace both terms.
            if (not separate_exchange and ek_grad is not None and ek_scf != 0.0 and
                    not (spin_refine and rsh_df.cderi_compute_dtype == np.float64)):
                e_final = e_final - ek_scf + float(ek_grad)
                ek_final = float(ek_grad)
            if do_nlc:
                enlc_grad = getattr(mf._numint, '_last_nlc_energy', None)
                if enlc_grad is not None:
                    e_final = e_final - enlc_scf + float(enlc_grad)
                    enlc_final = float(enlc_grad)
    else:
        g_nlc_explicit = None
        ek_final = ek_scf
        enlc_final = enlc_scf

    finite_ok = (
        bool(np.isfinite(e_final)) and bool(np.isfinite(e_scf))
        and (g_qm is None or bool(np.all(np.isfinite(g_qm))))
        and (g_mm is None or bool(np.all(np.isfinite(g_mm))))
    )
    converged = bool(converged and finite_ok)

    want_ri = bool(return_observables) if return_ri_rho is None else bool(return_ri_rho)
    want_mbis = bool(return_observables) if return_mbis is None else bool(return_mbis)
    observables = {}
    if return_observables or want_ri or want_mbis:
        t_obs0 = time.perf_counter()
        observables['e_vv10'] = float(enlc_final)
        observables['e_hfk'] = float(ek_final)
        observables['e_nuc'] = float(mf.scf_summary.get('nuc', 0.0))
        if st.get('ovlp_min_eig') is not None:
            observables['ovlp_min_eig'] = float(st['ovlp_min_eig'])
        if st.get('ovlp_n_removed') is not None:
            observables['ovlp_n_removed'] = int(st['ovlp_n_removed'])
        if mf.mo_energy is not None and mf.mo_occ is not None:
            mo_e = cp.asnumpy(mf.mo_energy)
            mo_o = cp.asnumpy(mf.mo_occ)
            if mo_e.ndim == 2:
                occ_e = [mo_e[s][mo_o[s] > 0.5] for s in range(2)]
                vir_e = [mo_e[s][mo_o[s] <= 0.5] for s in range(2)]
                occ_vals = [float(a.max()) for a in occ_e if a.size > 0]
                vir_vals = [float(a.min()) for a in vir_e if a.size > 0]
                observables['homo_Ha'] = max(occ_vals) if occ_vals else None
                observables['lumo_Ha'] = min(vir_vals) if vir_vals else None
            else:
                occ_e = mo_e[mo_o > 0.5]
                vir_e = mo_e[mo_o <= 0.5]
                observables['homo_Ha'] = float(occ_e.max()) if occ_e.size > 0 else None
                observables['lumo_Ha'] = float(vir_e.min()) if vir_e.size > 0 else None
        if is_uks and mf.mo_coeff is not None and converged:
            try:
                s2, _ = mf.spin_square()
                s_val = 0.5 * mol.spin
                observables['s2'] = float(s2)
                observables['s2_dev'] = float(s2 - s_val * (s_val + 1.0))
            except Exception as exc:
                observables['s2'] = None
                observables['s2_dev'] = None
                observables['s2_error'] = f'{type(exc).__name__}: {exc}'
        if g_nlc_explicit is not None:
            # Diagnostic only: deleting this explicit term from g_qm omits orbital/Pulay
            # relaxation (-B_x * dx/dR) and is NOT a conservative second-functional gradient.
            observables['grad_nlc_explicit_ao_grid'] = np.asarray(g_nlc_explicit, dtype=np.float64)
            observables['grad_nlc_explicit_is_conservative'] = False
        if compute_forces and g_qm is not None and bool(np.all(np.isfinite(g_qm))):
            net_v = np.sum(g_qm, axis=0)
            if has_mm and g_mm is not None and bool(np.all(np.isfinite(g_mm))):
                net_v = net_v + np.sum(g_mm, axis=0)
            observables['net_force_meV_A'] = float(np.linalg.norm(net_v)) * _HA_BOHR_TO_MEV_A
        if has_mm and getattr(mf, 'mm_mol', None) is not None:
            observables['mm_charge_model'] = str(mf.mm_mol.charge_model)
            observables['q_qm_formal'] = float(mol.charge)
            observables['q_mm_sum'] = float(np.sum(mf.mm_mol.atom_charges()))
            observables['q_cell_sum'] = float(mol.charge + np.sum(mf.mm_mol.atom_charges()))
            if mf.mm_mol.charge_model == 'gaussian':
                zetas_bohr = np.asarray(mf.mm_mol.get_zetas(), dtype=np.float64)
                observables['mm_width_convention'] = 'gaussian_a_zeta_inv_a2_erf_r_over_a'
                observables['mm_zeta_bohr_inv2'] = zetas_bohr
                observables['mm_a_angstrom'] = (1.0 / np.sqrt(zetas_bohr)) * 0.529177210903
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
            ew_eta_b, ew_cut_b = mf.mm_mol.get_ewald_params()
            cell_vol_b3 = abs(float(np.linalg.det(mf.mm_mol.lattice_vectors())))
            observables['primary_conservative_target'] = 'periodic_total'
            observables['e_total_periodic'] = float(e_final)
            observables['e_qm_img'] = e_qm_img
            observables['e_emb'] = float(e_final - e_qm_img)
            observables['split_derivatives_conservative'] = False
            observables['ewald_bg_convention'] = 'zero_mean_point_ewald'
            observables['ewald_charge_partition'] = str(ewald_charge_partition)
            observables['ewald_eta_bohr_inv'] = float(ew_eta_b)
            observables['ewald_b_Ha_e2'] = float(np.pi / (ew_eta_b**2 * cell_vol_b3))
            observables['ewald_cell_volume_bohr3'] = float(cell_vol_b3)
            observables['ewald_mesh'] = tuple(int(x) for x in mf.mm_mol.mesh)
            observables['rcut_ewald_bohr'] = float(ew_cut_b)
            observables['rcut_hcore_bohr'] = float(mf.mm_mol.rcut_hcore)
            observables['qm_multipoles_ao'] = (
                q_qm.get() if hasattr(q_qm, 'get') else np.asarray(q_qm, dtype=np.float64),
                d_qm.get() if hasattr(d_qm, 'get') else np.asarray(d_qm, dtype=np.float64),
                Q_qm.get() if hasattr(Q_qm, 'get') else np.asarray(Q_qm, dtype=np.float64),
            )
            observables['qm_ewald_pot'] = tuple(
                p.get() if hasattr(p, 'get') else np.asarray(p, dtype=np.float64)
                for p in qm_ewald_pot
            )
            if compute_forces and g_qm is not None:
                g_qm_img = getattr(g, 'de_ewald_qm_img', None)
                if g_qm_img is not None:
                    g_qm_img = np.asarray(g_qm_img, dtype=np.float64)
                    # Diagnostic decomposition only: g_qm - g_qm_img omits orbital
                    # response (-I_y * dy*/dR) and is NOT an exact derivative of e_emb.
                    observables['grad_qm_img'] = g_qm_img
                    observables['grad_qm_emb'] = np.asarray(g_qm - g_qm_img, dtype=np.float64)
            if mf.mm_ewald_pot is not None:
                p0, p1, p2 = (
                    p.get() if hasattr(p, 'get') else np.asarray(p, dtype=np.float64)
                    for p in mf.mm_ewald_pot
                )
                observables['mm_ewald_pot'] = (p0, p1, p2)
                observables['mm_ewald_pot_convention'] = 'phi_gradphi_hessphi_div3_au'
                observables['phi_mm_far_au'] = p0
                observables['E_mm_far_au'] = -p1
                observables['gradE_mm_far_au'] = -3.0 * p2
        else:
            observables['primary_conservative_target'] = 'embedded_total'
            observables['e_total_periodic'] = float(e_final)
            observables['e_qm_img'] = 0.0
            observables['e_emb'] = float(e_final)
            observables['split_derivatives_conservative'] = True
            if compute_forces and g_qm is not None:
                observables['grad_qm_img'] = np.zeros_like(g_qm)
                observables['grad_qm_emb'] = np.asarray(g_qm, dtype=np.float64)
        if want_ri:
            c_rho = np.asarray(get_ri_rho_coeff(mf, dm), dtype=np.float64)
            ri_aux = (
                getattr(mf.with_df, '_j_auxmol', None)
                if getattr(mf.with_df, 'j_auxbasis', None) is not None
                else mf.with_df.auxmol
            )
            observables['ri_rho_coeff'] = c_rho
            observables['ri_rho_auxbasis'] = (
                mf.with_df.j_auxbasis if getattr(mf.with_df, 'j_auxbasis', None) is not None
                else mf.with_df.auxbasis
            )
            if ri_aux is not None and len(c_rho) == ri_aux.nao:
                observables['ri_rho_nelec'] = ri_rho_nelec(ri_aux, c_rho)
        if is_uks and dm is not None and dm.ndim == 3 and converged:
            # Per-atom Becke spin population s_i = int w_i(r) (rho_a(r) - rho_b(r)) dr (< 5 ms).
            try:
                from gpu4pyscf.dft import numint as _ni_mod
                _ni_spin = _ni_mod.NumInt()
                rho_a = _ni_spin.get_rho(mol, dm[0], grids_fine)
                rho_b = _ni_spin.get_rho(mol, dm[1], grids_fine)
                w_spin = cp.asarray(grids_fine.weights, dtype=cp.float64) * (rho_a - rho_b)
                w_spin_h = np.asarray(w_spin.get() if hasattr(w_spin, 'get') else w_spin, dtype=np.float64)
                atm_idx_h = np.asarray(
                    grids_fine.atm_idx.get() if hasattr(grids_fine.atm_idx, 'get') else grids_fine.atm_idx,
                    dtype=np.int64,
                )
                valid_g = (atm_idx_h >= 0) & (atm_idx_h < mol.natm)
                observables['becke_spin_pop'] = np.bincount(
                    atm_idx_h[valid_g], weights=w_spin_h[valid_g], minlength=mol.natm
                ).astype(np.float64)
            except Exception as exc:
                observables['becke_spin_pop_error'] = f'{type(exc).__name__}: {exc}'
        elif not is_uks:
            observables['becke_spin_pop'] = np.zeros(mol.natm, dtype=np.float64)
        observables['grids_level'] = int(fine_grid_level)
        observables['nlcgrids_level'] = int(nlc_grid_level)
        if want_mbis:
            from gpu4pyscf.qmmm import mbis as gpu_mbis
            dm_tot = (dm[0] + dm[1]) if dm.ndim == 3 else dm
            try:
                (
                    q_m, d_m, Q_raw_m, oct_m, r2_m, r3_m, r4_m,
                    sh_pops, sh_widths, sh_atm_idx,
                ) = gpu_mbis.mbis(
                    mol, grids_fine, dm_tot, conv_tol=1e-6, max_cycle=2000,
                    compute_properties=True, return_shells=True,
                )
                z_eff = np.asarray(mol.atom_charges(), dtype=np.float64)
                Q_raw_f64 = np.asarray(Q_raw_m, dtype=np.float64)
                Q_tr = np.trace(Q_raw_f64, axis1=1, axis2=2)
                Q_tl = 1.5 * Q_raw_f64 - 0.5 * Q_tr[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]
                # Per-atom outermost (valence) shell width in Bohr.
                val_w = np.zeros(mol.natm, dtype=np.float64)
                sh_w_arr = np.asarray(sh_widths, dtype=np.float64)
                sh_i_arr = np.asarray(sh_atm_idx, dtype=np.int32)
                for a_idx in range(mol.natm):
                    m_a = sh_w_arr[sh_i_arr == a_idx]
                    val_w[a_idx] = float(m_a[-1]) if m_a.size > 0 else 0.0
                observables['mbis_converged'] = True
                observables['mbis_charges'] = np.asarray(q_m, dtype=np.float64)
                observables['mbis_pop_e'] = np.asarray(z_eff - np.asarray(q_m, dtype=np.float64), dtype=np.float64)
                observables['mbis_dipoles'] = np.asarray(d_m, dtype=np.float64)
                observables['mbis_quadrupoles_raw'] = Q_raw_f64
                observables['mbis_quadrupoles'] = Q_tl
                observables['mbis_quadrupole_convention'] = 'traceless_half_3M_minus_trI'
                observables['mbis_octupoles'] = np.asarray(oct_m, dtype=np.float64)
                observables['mbis_r2_bohr2'] = np.asarray(r2_m, dtype=np.float64)
                observables['mbis_m3_bohr3'] = np.asarray(r3_m, dtype=np.float64)
                observables['mbis_r4_bohr4'] = np.asarray(r4_m, dtype=np.float64)
                observables['mbis_widths'] = val_w
                observables['mbis_shell_populations'] = np.asarray(sh_pops, dtype=np.float64)
                observables['mbis_shell_widths_bohr'] = sh_w_arr
                observables['mbis_shell_atom_indices'] = sh_i_arr
            except (AssertionError, MemoryError, RuntimeError) as exc:
                observables['mbis_converged'] = False
                observables['mbis_error'] = f'{type(exc).__name__}: {exc}'
                observables['mbis_charges'] = None
                observables['mbis_pop_e'] = None
                observables['mbis_dipoles'] = None
                observables['mbis_quadrupoles_raw'] = None
                observables['mbis_quadrupoles'] = None
                observables['mbis_octupoles'] = None
                observables['mbis_r2_bohr2'] = None
                observables['mbis_m3_bohr3'] = None
                observables['mbis_r4_bohr4'] = None
                observables['mbis_widths'] = None
        observables['obs_time_s'] = time.perf_counter() - t_obs0

    if retain and not warm and converged:
        if st.get('native'):
            _set_fast_flags(False)
            try:
                _workspace.set_response(mf, dm, grids_coarse, st)
            finally:
                mf._numint._prefer_sbf16_vxc = False
        if (getattr(_workspace, 'fitted_exchange', False) and _workspace.delta is not None
                and grid_action is not None and grid_action.reference is not None):
            _workspace.grid_action = grid_action
        _workspace.set_reference(mf, dm, st['veff'], st['cached_nlc'])
    if _workspace is not None:
        mf._numint._return_nlc_matrix = False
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
    if _capture_ext_op and converged:
        dm_tot_h = (dm[0] + dm[1]) if dm.ndim == 3 else dm
        dm_tot_h = dm_tot_h.get() if hasattr(dm_tot_h, 'get') else np.asarray(dm_tot_h, dtype=np.float64)
        h1e_h = mf.get_hcore()
        h1e_h = h1e_h.get() if hasattr(h1e_h, 'get') else np.asarray(h1e_h, dtype=np.float64)
        mm_ew_h = None
        qm_mp_h = None
        if is_pbc:
            if mf.mm_ewald_pot is not None:
                mm_ew_h = tuple(
                    p.get() if hasattr(p, 'get') else np.asarray(p, dtype=np.float64)
                    for p in mf.mm_ewald_pot
                )
            dm_dev = (dm[0] + dm[1]) if dm.ndim == 3 else dm
            q_qm_e = mf.get_qm_charges(dm_dev)
            d_qm_e = mf.get_qm_dipoles(dm_dev)
            Q_qm_e = mf.get_qm_quadrupoles(dm_dev)
            qm_mp_h = (
                q_qm_e.get() if hasattr(q_qm_e, 'get') else np.asarray(q_qm_e, dtype=np.float64),
                d_qm_e.get() if hasattr(d_qm_e, 'get') else np.asarray(d_qm_e, dtype=np.float64),
                Q_qm_e.get() if hasattr(Q_qm_e, 'get') else np.asarray(Q_qm_e, dtype=np.float64),
            )
        res['_ext_op'] = {
            'dm_tot': np.asarray(dm_tot_h, dtype=np.float64),
            'h1e': np.asarray(h1e_h, dtype=np.float64),
            'e_nuc': float(mf.scf_summary.get('nuc', 0.0)),
            'is_pbc': bool(is_pbc),
            'mm_ewald_pot': mm_ew_h,
            'qm_multipoles': qm_mp_h,
            'energy': float(e_final),
        }
    # The local DIIS subclass has a reference cycle through its methods.
    # Release the closed-over inputs now so the next independent frame
    # can use the same HBM budget even before cyclic collection runs.
    mf = st = mol = None
    return res


def _frozen_work_between(op_density, op_target, op_ref):
    """Evaluate W[D_density, v_target - v_ref] = Tr(D * (h1e_t - h1e_r)) + (e_nuc_t - e_nuc_r)
    + <M(D), mm_ewald_pot_t - mm_ewald_pot_r> at fixed QM geometry."""
    dm = op_density['dm_tot']
    w = float(np.einsum('ij,ji->', dm, op_target['h1e'] - op_ref['h1e']))
    w += float(op_target['e_nuc'] - op_ref['e_nuc'])
    mp = op_density.get('qm_multipoles')
    ew_t = op_target.get('mm_ewald_pot')
    ew_r = op_ref.get('mm_ewald_pot')
    if mp is not None and (ew_t is not None or ew_r is not None):
        for idx in range(3):
            pt = ew_t[idx] if ew_t is not None else 0.0
            pr = ew_r[idx] if ew_r is not None else 0.0
            w += float(np.sum((pt - pr) * mp[idx]))
    return w


def evaluate_omol25_counterfactuals(mol, mm_envs, mm_unit='Ang', **kwargs):
    """Evaluate multiple external charge assignments at one fixed QM geometry.

    Each entry of `mm_envs` is a pair of (coordinates, charges), or None
    for vacuum. Coordinates may vary between entries. Results are in input
    order and have the same keys and units as :func:`evaluate_omol25`.

    When `return_observables=True` (or `compute_frozen_work=True`), also computes
    the frozen-density cross-evaluations W[D_0, v_k - v_0] and W[D_k, v_k - v_0]
    against the first converged reference environment, verifying the variational
    polarization bracket W[D_k, dv] <= E_k - E_0 <= W[D_0, dv] whenever both
    environments share the same internal operator (vacuum vs. periodic).
    """
    from gpu4pyscf.dft._omol25_scf import FixedGeometry

    envs = list(mm_envs)
    workspace = None
    if (len(envs) > 1 and getattr(cp, '__gpu4pyscf_cupy_facade__', False)
            and mol.spin == 0 and not kwargs.get('unrestricted_singlet', False)
            and str(kwargs.get('xc', 'wb97m-v')).lower() == 'wb97m-v'
            and kwargs.get('cderi_dtype', 'auto') == 'auto'
            and kwargs.get('coarse_grid_level', 0) is not None):
        workspace = FixedGeometry()
    compute_frozen_work = kwargs.pop(
        'compute_frozen_work', bool(kwargs.get('return_observables', False))
    )
    results = []
    ext_ops = []
    default_radii = kwargs.pop('mm_radii', None)
    for i, env in enumerate(envs):
        call_kw = kwargs
        if env is None:
            coords, charges, radii = None, None, None
            if 'mm_lattice' in kwargs or 'rcut_ewald' in kwargs or 'rcut_hcore' in kwargs:
                call_kw = dict(kwargs)
                call_kw.pop('mm_lattice', None)
                call_kw.pop('rcut_ewald', None)
                call_kw.pop('rcut_hcore', None)
        elif len(env) == 3:
            coords, charges, radii = env
        elif len(env) == 2:
            coords, charges = env
            radii = default_radii
        else:
            raise ValueError('Each mm_envs entry must be None, (coords, charges), or (coords, charges, radii)')
        if (coords is None) != (charges is None):
            raise ValueError('Provide both MM coordinates and charges, or None for vacuum')
        if workspace is not None:
            workspace.retain = i + 1 < len(envs)
        result = evaluate_omol25(
            mol, coords, charges, mm_unit=mm_unit, mm_radii=radii,
            _workspace=workspace, _capture_ext_op=compute_frozen_work, **call_kw
        )
        ext_ops.append(result.pop('_ext_op', None))
        results.append(result)

    if compute_frozen_work and len(results) > 0:
        ref_idx = next((idx for idx, op in enumerate(ext_ops) if op is not None), None)
        if ref_idx is not None:
            op0 = ext_ops[ref_idx]
            for k, (res_k, op_k) in enumerate(zip(results, ext_ops)):
                if op_k is None:
                    continue
                obs = res_k.setdefault('observables', {})
                w_fwd = _frozen_work_between(op0, op_k, op0)
                w_rev = _frozen_work_between(op_k, op_k, op0)
                de = float(op_k['energy'] - op0['energy'])
                same_op = bool(op_k['is_pbc'] == op0['is_pbc'])
                obs['frozen_work_ref_idx'] = int(ref_idx)
                obs['frozen_work_same_internal_op'] = same_op
                obs['frozen_work_fwd_Ha'] = w_fwd
                obs['frozen_work_rev_Ha'] = w_rev
                obs['delta_e_vs_ref_Ha'] = de
                obs['polarization_relax_Ha'] = float(de - w_fwd)
                if same_op:
                    tol = 1e-5
                    obs['variational_bracket_ok'] = bool((w_rev - tol) <= de <= (w_fwd + tol))
                else:
                    obs['variational_bracket_ok'] = None
    return results
