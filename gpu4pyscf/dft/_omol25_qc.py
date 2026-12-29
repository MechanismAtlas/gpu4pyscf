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

"""Fail-closed (< 1 ms/frame) production QC gates and 0.1% FP64 sentinel hooks for OMol25 / AETHER DFT."""

from __future__ import annotations

import hashlib
import math
import numpy as np

HARTREE_TO_MEV = 27211.386245988
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
HA_BOHR_TO_MEV_A = HARTREE_TO_MEV / BOHR_TO_ANG
HA_BOHR_TO_EV_A = HARTREE_TO_EV / BOHR_TO_ANG

# All 69 native def2-TZVPD elements (Z = 1..57, 72..83; def2-ECP for Z >= 37).
DEF2_TZVPD_ELEMENTS: frozenset[int] = frozenset(range(1, 58)) | frozenset(range(72, 84))

# Observable keys whose values are numeric scalars/arrays/tuples that must NEVER
# contain NaN or Inf when present.
_NUMERIC_OBSERVABLE_KEYS: tuple[str, ...] = (
    'e_vv10', 'e_hfk', 'e_nuc', 'e_qm_img', 'e_emb', 'e_total_periodic',
    'net_force_meV_A', 'ri_rho_nelec', 'ri_rho_coeff',
    'ovlp_min_eig', 'ovlp_n_removed', 's2', 's2_dev', 'homo_Ha', 'lumo_Ha',
    'grad_qm_emb', 'grad_qm_img', 'grad_nlc_explicit_ao_grid',
    'mm_ewald_pot', 'qm_ewald_pot', 'phi_mm_far_au', 'E_mm_far_au', 'gradE_mm_far_au',
    'qm_multipoles_ao', 'mm_zeta_bohr_inv2', 'mm_a_angstrom',
    'q_qm_formal', 'q_mm_sum', 'q_cell_sum',
    'ewald_eta_bohr_inv', 'ewald_b_Ha_e2', 'ewald_cell_volume_bohr3',
    'mbis_charges', 'mbis_pop_e', 'mbis_dipoles', 'mbis_quadrupoles',
    'mbis_quadrupoles_raw', 'mbis_octupoles', 'mbis_r2_bohr2', 'mbis_m3_bohr3',
    'mbis_r4_bohr4', 'mbis_widths', 'mbis_shell_populations', 'mbis_shell_widths_bohr',
    'frozen_work_fwd_Ha', 'frozen_work_rev_Ha', 'delta_e_vs_ref_Ha', 'polarization_relax_Ha',
)


def _is_strict_int(val) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _all_finite_recursive(val) -> bool:
    """Return True iff every numeric leaf inside `val` (scalar, ndarray, list/tuple) is finite."""
    if val is None:
        return True
    if isinstance(val, (bool, np.bool_, str)):
        return True
    if isinstance(val, (int, float, np.number)):
        return math.isfinite(float(val))
    if isinstance(val, np.ndarray):
        if val.dtype.kind not in 'biufc':
            return True
        return bool(np.all(np.isfinite(val)))
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            return True
        try:
            arr = np.asarray(val)
            if arr.dtype != object and arr.dtype.kind in 'biufc':
                return bool(np.all(np.isfinite(arr)))
        except (ValueError, TypeError):
            pass
        return all(_all_finite_recursive(item) for item in val)
    return True


def validate_omol25_input(
    atomic_numbers,
    coords_ang,
    charge: int = 0,
    multiplicity: int = 1,
    *,
    min_dist_ang: float = 0.40,
    allowed_z: frozenset[int] | None = DEF2_TZVPD_ELEMENTS,
) -> dict:
    """Fail-closed pre-flight geometry and electronic-state QC check before GPU SCF.

    Rejects non-integer atomic numbers (e.g. floats like 1.9 or booleans),
    coincident atoms, non-finite coordinates, unsupported elements, and
    electron/multiplicity parity mismatches in < 0.2 ms on CPU.
    """
    reasons: list[str] = []
    raw_zs = list(np.asarray(atomic_numbers, dtype=object).reshape(-1))
    n_atoms = len(raw_zs)

    bad_type_z = [z for z in raw_zs if not _is_strict_int(z)]
    if bad_type_z:
        reasons.append(f'non_integer_atomic_numbers:{bad_type_z[:5]!r}')
        zs = np.array([], dtype=np.int64)
    else:
        zs = np.asarray([int(z) for z in raw_zs], dtype=np.int64)
        neg_z = sorted({int(z) for z in zs if int(z) < 0})
        if neg_z:
            reasons.append(f'negative_atomic_numbers:{neg_z}')

    try:
        xyz = np.asarray(coords_ang, dtype=np.float64)
    except (ValueError, TypeError):
        xyz = np.array([], dtype=np.float64)
        reasons.append('non_numeric_coords')

    if n_atoms == 0:
        reasons.append('empty_molecule')
    if xyz.ndim != 2 or xyz.shape != (n_atoms, 3):
        reasons.append(f'invalid_coords_shape:{xyz.shape}')
    elif not bool(np.all(np.isfinite(xyz))):
        reasons.append('nonfinite_coords')

    charge_ok = _is_strict_int(charge)
    mult_ok = _is_strict_int(multiplicity) and int(multiplicity) >= 1
    if not charge_ok:
        reasons.append(f'non_integer_charge:{charge!r}')
    if not mult_ok:
        reasons.append(f'invalid_multiplicity:{multiplicity!r}')

    if allowed_z is not None and zs.size > 0:
        bad_z = sorted({int(z) for z in zs if int(z) != 0 and int(z) not in allowed_z})
        if bad_z:
            reasons.append(f'unsupported_elements:{bad_z}')

    nelec = int(np.sum(zs)) - int(charge) if (charge_ok and zs.size == n_atoms and n_atoms > 0) else -1
    spin = int(multiplicity) - 1 if mult_ok else -1
    if charge_ok and mult_ok and zs.size == n_atoms and n_atoms > 0:
        if nelec < 0:
            reasons.append(f'negative_nelec:{nelec}')
        elif nelec < spin or (nelec - spin) % 2 != 0:
            reasons.append(f'electron_spin_parity_mismatch:nelec={nelec},mult={int(multiplicity)}')

    d_min = float('inf')
    if n_atoms >= 2 and xyz.shape == (n_atoms, 3) and bool(np.all(np.isfinite(xyz))):
        diff = xyz[:, None, :] - xyz[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        d_min = float(np.min(dist))
        if d_min < float(min_dist_ang):
            reasons.append(f'atomic_clash:d_min={d_min:.4f}A<{min_dist_ang:.2f}A')

    return {
        'passed': len(reasons) == 0,
        'reasons': reasons,
        'metrics': {
            'n_atoms': n_atoms,
            'nelec': nelec,
            'min_dist_ang': d_min,
        },
    }


def validate_omol25_result(
    result: dict,
    *,
    nelectron: int | None = None,
    charge: int | None = None,
    is_pbc: bool = False,
    has_mm: bool = False,
    external_field: bool = False,
    expect_grad_qm: bool = True,
    expect_grad_mm: bool | None = None,
    expect_natm: int | None = None,
    expect_n_mm: int | None = None,
    expect_ri: bool = False,
    expect_mbis: bool = False,
    allow_charged_cell: bool = False,
    net_force_limit_meV_A: float = 0.01,
    max_force_qm_eV_A: float = 30.0,
    max_force_mm_eV_A: float = 15.0,
    ri_nelec_rel_tol: float = 2e-3,
    ri_nelec_abs_tol: float = 0.25,
    mbis_charge_tol: float = 1e-3,
    q_cell_tol: float = 1e-5,
    ovlp_min_eig_warn: float = 1e-6,
    s2_dev_warn: float = 0.50,
    strict_warnings: bool = False,
) -> dict:
    """Fail-closed post-SCF physical conservation & numerical integrity gate (< 1 ms/frame).

    Hard failures quarantine a frame before dataset publication:
      - SCF non-convergence or non-finite energy / raw energy
      - Missing or malformed `grad_qm` / `grad_mm` when expected by task mask
      - Non-finite values in ANY present gradient or observable (never silently skipped!)
      - QM force > `max_force_qm_eV_A` (30 eV/A) or MM force > `max_force_mm_eV_A` (15 eV/A)
      - Finite/non-PBC net translational force >= `net_force_limit_meV_A` (0.01 meV/A)
      - Missing/non-finite RI density when `expect_ri=True`, or electron conservation drift
      - Missing/unconverged/non-finite MBIS when `expect_mbis=True`, charge drift, or non-traceless quadrupole
      - Non-neutral PBC cell (`|q_cell_sum| >= q_cell_tol`) unless `allow_charged_cell=True`
    """
    hard_failures: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, float | int | bool | None] = {}

    if expect_grad_mm is None:
        expect_grad_mm = bool(has_mm and expect_grad_qm)

    if not isinstance(result, dict):
        return {
            'passed': False,
            'hard_failures': ['invalid_result_type'],
            'warnings': [],
            'metrics': {},
        }

    if not bool(result.get('converged', False)):
        hard_failures.append('scf_not_converged')

    energy = result.get('energy')
    energy_raw = result.get('energy_scf_raw', energy)
    if energy is None or not math.isfinite(float(energy)):
        hard_failures.append('nonfinite_energy')
    if energy_raw is None or not math.isfinite(float(energy_raw)):
        hard_failures.append('nonfinite_energy_scf_raw')

    # Fail-closed gradient validation (presence, shape, finiteness, and physical bounds).
    g_qm = result.get('grad_qm')
    g_mm = result.get('grad_mm')
    g_qm_arr = None
    g_mm_arr = None
    if g_qm is None:
        if expect_grad_qm:
            hard_failures.append('missing_grad_qm')
    else:
        g_qm_arr = np.asarray(g_qm, dtype=np.float64)
        if g_qm_arr.ndim != 2 or g_qm_arr.shape[1] != 3 or g_qm_arr.shape[0] == 0:
            hard_failures.append(f'invalid_grad_qm_shape:{g_qm_arr.shape}')
        elif expect_natm is not None and g_qm_arr.shape[0] != int(expect_natm):
            hard_failures.append(f'grad_qm_natm_mismatch:{g_qm_arr.shape[0]}!={int(expect_natm)}')
        elif not bool(np.all(np.isfinite(g_qm_arr))):
            hard_failures.append('nonfinite_grad_qm')
        else:
            f_qm_max = float(np.max(np.linalg.norm(g_qm_arr, axis=1))) * HA_BOHR_TO_EV_A
            metrics['f_qm_max_eV_A'] = f_qm_max
            if f_qm_max >= float(max_force_qm_eV_A):
                hard_failures.append(f'grad_qm_max_exceeded:{f_qm_max:.3f}>={max_force_qm_eV_A}')

    if g_mm is None:
        if expect_grad_mm:
            hard_failures.append('missing_grad_mm')
    else:
        g_mm_arr = np.asarray(g_mm, dtype=np.float64)
        if g_mm_arr.ndim != 2 or g_mm_arr.shape[1] != 3:
            hard_failures.append(f'invalid_grad_mm_shape:{g_mm_arr.shape}')
        elif expect_n_mm is not None and g_mm_arr.shape[0] != int(expect_n_mm):
            hard_failures.append(f'grad_mm_count_mismatch:{g_mm_arr.shape[0]}!={int(expect_n_mm)}')
        elif not bool(np.all(np.isfinite(g_mm_arr))):
            hard_failures.append('nonfinite_grad_mm')
        elif g_mm_arr.shape[0] > 0:
            f_mm_max = float(np.max(np.linalg.norm(g_mm_arr, axis=1))) * HA_BOHR_TO_EV_A
            metrics['f_mm_max_eV_A'] = f_mm_max
            if f_mm_max >= float(max_force_mm_eV_A):
                hard_failures.append(f'grad_mm_max_exceeded:{f_mm_max:.3f}>={max_force_mm_eV_A}')

    # Finite / non-PBC translational invariance check (Newton's 3rd law).
    if (g_qm_arr is not None and g_qm_arr.ndim == 2 and g_qm_arr.shape[1] == 3
            and bool(np.all(np.isfinite(g_qm_arr))) and not is_pbc and not external_field):
        net_vec = np.sum(g_qm_arr, axis=0)
        if has_mm and g_mm_arr is not None and g_mm_arr.ndim == 2 and g_mm_arr.shape[1] == 3 and bool(np.all(np.isfinite(g_mm_arr))):
            net_vec = net_vec + np.sum(g_mm_arr, axis=0)
        net_f = float(np.linalg.norm(net_vec)) * HA_BOHR_TO_MEV_A
        metrics['net_force_meV_A'] = net_f
        if net_f >= float(net_force_limit_meV_A):
            hard_failures.append(f'net_force_exceeded:{net_f:.4f}>={net_force_limit_meV_A}')

    obs = result.get('observables')
    if obs is None:
        obs = {}
    elif not isinstance(obs, dict):
        hard_failures.append('invalid_observables_type')
        obs = {}

    # Fail-closed finiteness sweep over ALL present numeric observables (no silent NaN skipping!).
    for key in _NUMERIC_OBSERVABLE_KEYS:
        if key in obs and obs[key] is not None:
            if not _all_finite_recursive(obs[key]):
                hard_failures.append(f'nonfinite_observable:{key}')

    # Also catch any unknown/extra numeric observable containing NaN/Inf.
    for key, val in obs.items():
        if key not in _NUMERIC_OBSERVABLE_KEYS and val is not None:
            if not _all_finite_recursive(val):
                hard_failures.append(f'nonfinite_observable:{key}')

    # PBC cell neutrality check when reported.
    if is_pbc and not allow_charged_cell and 'q_cell_sum' in obs and obs['q_cell_sum'] is not None:
        q_cell = float(obs['q_cell_sum'])
        if math.isfinite(q_cell):
            metrics['q_cell_sum'] = q_cell
            if abs(q_cell) >= float(q_cell_tol):
                hard_failures.append(f'non_neutral_pbc_cell:{q_cell:+.6f}e')

    # PBC MM Ewald potential presence check when observables exist on a PBC MM run.
    if is_pbc and has_mm and obs and 'mm_ewald_pot' in obs:
        ew = obs['mm_ewald_pot']
        if ew is None or not isinstance(ew, (tuple, list)) or len(ew) != 3:
            hard_failures.append('invalid_mm_ewald_pot_structure')

    # RI density presence and electron count conservation.
    if expect_ri:
        c_rho = obs.get('ri_rho_coeff')
        if c_rho is None:
            hard_failures.append('missing_ri_rho_coeff')
        else:
            c_arr = np.asarray(c_rho, dtype=np.float64)
            if c_arr.ndim != 1 or c_arr.size == 0:
                hard_failures.append(f'invalid_ri_rho_coeff_shape:{c_arr.shape}')
        if obs.get('ri_rho_nelec') is None:
            hard_failures.append('missing_ri_rho_nelec')

    if 'ri_rho_nelec' in obs and obs['ri_rho_nelec'] is not None:
        ne_ri = float(obs['ri_rho_nelec'])
        metrics['ri_rho_nelec'] = ne_ri
        if math.isfinite(ne_ri) and nelectron is not None and int(nelectron) > 0:
            abs_err = abs(ne_ri - float(nelectron))
            rel_err = abs_err / float(nelectron)
            metrics['ri_nelec_rel_err'] = rel_err
            metrics['ri_nelec_abs_err'] = abs_err
            if rel_err >= float(ri_nelec_rel_tol) or abs_err >= float(ri_nelec_abs_tol):
                hard_failures.append(
                    f'ri_nelec_drift:abs={abs_err:.4e},rel={rel_err:.4e}'
                )

    # MBIS convergence, charge conservation, and traceless quadrupole check.
    mbis_q = obs.get('mbis_charges')
    mbis_conv = obs.get('mbis_converged')
    if expect_mbis or mbis_q is not None or mbis_conv is not None:
        if mbis_conv is False or (expect_mbis and (mbis_q is None or mbis_conv is not True)):
            hard_failures.append('mbis_not_converged')
        elif mbis_q is not None:
            q_arr = np.asarray(mbis_q, dtype=np.float64)
            if q_arr.ndim != 1 or q_arr.size == 0:
                hard_failures.append(f'invalid_mbis_charges_shape:{q_arr.shape}')
            elif expect_natm is not None and q_arr.shape[0] != int(expect_natm):
                hard_failures.append(f'mbis_natm_mismatch:{q_arr.shape[0]}!={int(expect_natm)}')
            elif bool(np.all(np.isfinite(q_arr))) and charge is not None:
                q_err = abs(float(np.sum(q_arr)) - float(charge))
                metrics['mbis_charge_err_e'] = q_err
                if q_err >= float(mbis_charge_tol):
                    hard_failures.append(f'mbis_charge_drift:{q_err:.4e}>={mbis_charge_tol:.1e}')
        if 'mbis_quadrupoles' in obs and obs['mbis_quadrupoles'] is not None:
            q2 = np.asarray(obs['mbis_quadrupoles'], dtype=np.float64)
            if (q2.ndim == 3 and q2.shape[1:] == (3, 3) and bool(np.all(np.isfinite(q2)))
                    and obs.get('mbis_quadrupole_convention') == 'traceless_half_3M_minus_trI'):
                max_tr = float(np.max(np.abs(np.trace(q2, axis1=1, axis2=2))))
                metrics['mbis_quad_max_trace'] = max_tr
                if max_tr >= 1e-4:
                    hard_failures.append(f'mbis_quadrupole_not_traceless:{max_tr:.3e}')

    # Soft diagnostic flags (finite values only; non-finite already failed hard above!).
    ovlp_min = obs.get('ovlp_min_eig')
    ovlp_rem = obs.get('ovlp_n_removed')
    if ovlp_min is not None and math.isfinite(float(ovlp_min)):
        metrics['ovlp_min_eig'] = float(ovlp_min)
        if float(ovlp_min) < float(ovlp_min_eig_warn):
            warnings.append(f'ovlp_near_linear_dep:min_eig={float(ovlp_min):.2e}')
    if ovlp_rem is not None and math.isfinite(float(ovlp_rem)) and int(ovlp_rem) > 0:
        metrics['ovlp_n_removed'] = int(ovlp_rem)
        warnings.append(f'ovlp_modes_removed:{int(ovlp_rem)}')

    if 's2_error' in obs and obs['s2_error']:
        hard_failures.append(f'spin_square_failed:{obs["s2_error"]}')
    s2_dev = obs.get('s2_dev')
    if s2_dev is not None and math.isfinite(float(s2_dev)):
        metrics['s2_dev'] = float(s2_dev)
        if abs(float(s2_dev)) > float(s2_dev_warn):
            warnings.append(f'spin_contamination:s2_dev={float(s2_dev):+.3f}')

    homo = obs.get('homo_Ha')
    if homo is not None and math.isfinite(float(homo)):
        metrics['homo_Ha'] = float(homo)
        if not has_mm and not is_pbc and float(homo) >= 0.0:
            warnings.append(f'vacuum_unbound_homo:{float(homo):+.4f}Ha')

    if strict_warnings:
        hard_failures.extend(warnings)

    return {
        'passed': len(hard_failures) == 0,
        'hard_failures': hard_failures,
        'warnings': warnings,
        'metrics': metrics,
    }


def should_run_fp64_sentinel(record_id: str, rate: float = 0.001, seed: int = 0) -> bool:
    """Deterministic hash-based live FP64 sentinel selector (default 0.1%)."""
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    digest = hashlib.blake2b(f'{seed}:{record_id}'.encode('utf-8'), digest_size=8).digest()
    u = int.from_bytes(digest, 'big') / float(1 << 64)
    return u < float(rate)


def compare_fp64_sentinel(
    prod_res: dict,
    fp64_res: dict,
    natm: int,
    *,
    expect_grad_qm: bool = True,
    expect_grad_mm: bool | None = None,
    energy_limit_meV_at: float = 0.15,
    force_limit_meV_A: float = 5.0,
) -> dict:
    """Fail-closed comparison of a production evaluation against its live FP64 sentinel."""
    if not (bool(prod_res.get('converged')) and bool(fp64_res.get('converged'))):
        return {'passed': False, 'reason': 'non_converged'}
    e_p = prod_res.get('energy')
    e_f = fp64_res.get('energy')
    if e_p is None or e_f is None or not (math.isfinite(float(e_p)) and math.isfinite(float(e_f))):
        return {'passed': False, 'reason': 'nonfinite_or_missing_energy'}
    de_meV_at = abs(float(e_p) - float(e_f)) * HARTREE_TO_MEV / max(int(natm), 1)

    gq_p = prod_res.get('grad_qm')
    gq_f = fp64_res.get('grad_qm')
    if expect_grad_qm or (gq_p is not None) or (gq_f is not None):
        if gq_p is None or gq_f is None:
            return {'passed': False, 'reason': 'missing_grad_qm'}
        a_p = np.asarray(gq_p, dtype=np.float64)
        a_f = np.asarray(gq_f, dtype=np.float64)
        if a_p.shape != a_f.shape or a_p.ndim != 2 or a_p.shape != (int(natm), 3):
            return {'passed': False, 'reason': f'grad_qm_shape_mismatch:{a_p.shape}_vs_{a_f.shape}'}
        if not (bool(np.all(np.isfinite(a_p))) and bool(np.all(np.isfinite(a_f)))):
            return {'passed': False, 'reason': 'nonfinite_grad_qm'}
        df_qm = float(np.max(np.abs(a_p - a_f))) * HA_BOHR_TO_MEV_A
    else:
        df_qm = 0.0

    gm_p = prod_res.get('grad_mm')
    gm_f = fp64_res.get('grad_mm')
    need_mm = expect_grad_mm if expect_grad_mm is not None else ((gm_p is not None) or (gm_f is not None))
    if need_mm:
        if gm_p is None or gm_f is None:
            return {'passed': False, 'reason': 'missing_grad_mm'}
        m_p = np.asarray(gm_p, dtype=np.float64)
        m_f = np.asarray(gm_f, dtype=np.float64)
        if m_p.shape != m_f.shape or m_p.ndim != 2 or m_p.shape[1] != 3:
            return {'passed': False, 'reason': f'grad_mm_shape_mismatch:{m_p.shape}_vs_{m_f.shape}'}
        if not (bool(np.all(np.isfinite(m_p))) and bool(np.all(np.isfinite(m_f)))):
            return {'passed': False, 'reason': 'nonfinite_grad_mm'}
        df_mm = float(np.max(np.abs(m_p - m_f))) * HA_BOHR_TO_MEV_A if m_p.size > 0 else 0.0
    else:
        df_mm = 0.0

    passed = (
        math.isfinite(de_meV_at) and math.isfinite(df_qm) and math.isfinite(df_mm)
        and de_meV_at < float(energy_limit_meV_at)
        and df_qm < float(force_limit_meV_A)
        and df_mm < float(force_limit_meV_A)
    )
    out = {
        'passed': passed,
        'dE_meV_at': de_meV_at,
        'max_dF_qm_meV_A': df_qm,
        'max_dF_mm_meV_A': df_mm,
    }
    if not passed:
        out['reason'] = 'threshold_exceeded'
    return out
