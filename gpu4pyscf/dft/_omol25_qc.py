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

"""Zero-cost (< 1 ms/frame) production QC gates and 0.1% FP64 sentinel hooks for OMol25 DFT."""

from __future__ import annotations

import hashlib
import math
import numpy as np

HARTREE_TO_MEV = 27211.386245988
BOHR_TO_ANG = 0.529177210903
HA_BOHR_TO_MEV_A = HARTREE_TO_MEV / BOHR_TO_ANG

# All 69 native def2-TZVPD elements (Z = 1..57, 72..83; def2-ECP for Z >= 37).
DEF2_TZVPD_ELEMENTS: frozenset[int] = frozenset(range(1, 58)) | frozenset(range(72, 84))


def validate_omol25_input(
    atomic_numbers,
    coords_ang,
    charge: int = 0,
    multiplicity: int = 1,
    *,
    min_dist_ang: float = 0.40,
    allowed_z: frozenset[int] | None = DEF2_TZVPD_ELEMENTS,
) -> dict:
    """Pre-flight geometry and electronic-state QC check before launching GPU SCF.

    Catches coincident atoms, non-finite coordinates, unsupported elements, and
    electron/multiplicity parity mismatches in < 0.2 ms on CPU.
    """
    reasons: list[str] = []
    zs = np.asarray(atomic_numbers, dtype=np.int64).reshape(-1)
    xyz = np.asarray(coords_ang, dtype=np.float64)
    n_atoms = int(zs.size)

    if n_atoms == 0:
        reasons.append('empty_molecule')
    if xyz.ndim != 2 or xyz.shape != (n_atoms, 3):
        reasons.append(f'invalid_coords_shape:{xyz.shape}')
    elif not bool(np.all(np.isfinite(xyz))):
        reasons.append('nonfinite_coords')

    if not isinstance(charge, (int, np.integer)):
        reasons.append(f'non_integer_charge:{charge!r}')
    if not isinstance(multiplicity, (int, np.integer)) or int(multiplicity) < 1:
        reasons.append(f'invalid_multiplicity:{multiplicity!r}')

    if allowed_z is not None and n_atoms > 0:
        bad_z = sorted({int(z) for z in zs if int(z) != 0 and int(z) not in allowed_z})
        if bad_z:
            reasons.append(f'unsupported_elements:{bad_z}')

    nelec = int(np.sum(zs)) - int(charge) if isinstance(charge, (int, np.integer)) else -1
    spin = int(multiplicity) - 1 if isinstance(multiplicity, (int, np.integer)) else -1
    if isinstance(charge, (int, np.integer)) and isinstance(multiplicity, (int, np.integer)) and spin >= 0:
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
    expect_mbis: bool = False,
    net_force_limit_meV_A: float = 0.01,
    ri_nelec_rel_tol: float = 2e-3,
    mbis_charge_tol: float = 1e-3,
    ovlp_min_eig_warn: float = 1e-6,
    s2_dev_warn: float = 0.50,
    strict_warnings: bool = False,
) -> dict:
    """Post-SCF physical conservation & numerical integrity gate (< 0.5 ms/frame).

    Hard failures quarantine a frame before dataset publication:
      - SCF non-convergence or non-finite energy/gradient/observable
      - Finite/non-PBC net translational force >= `net_force_limit_meV_A` (0.01 meV/A)
      - RI Coulomb density electron conservation error >= `ri_nelec_rel_tol` (2e-3)
      - MBIS non-convergence or total charge drift >= `mbis_charge_tol` (1e-3 e)

    Soft warnings are logged for provenance (and promoted to failure if `strict_warnings=True`):
      - Overlap near-linear-dependency (`ovlp_min_eig < 1e-6` or `ovlp_n_removed > 0`)
      - Open-shell spin contamination (`|s2_dev| > 0.50`)
      - Unbound vacuum HOMO (`homo_Ha >= 0.0` with no MM/PBC environment)
    """
    hard_failures: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, float | int | bool | None] = {}

    if not bool(result.get('converged', False)):
        hard_failures.append('scf_not_converged')

    energy = result.get('energy')
    energy_raw = result.get('energy_scf_raw', energy)
    if energy is None or not math.isfinite(float(energy)):
        hard_failures.append('nonfinite_energy')
    if energy_raw is None or not math.isfinite(float(energy_raw)):
        hard_failures.append('nonfinite_energy_scf_raw')

    g_qm = result.get('grad_qm')
    g_mm = result.get('grad_mm')
    g_qm_arr = None
    g_mm_arr = None
    if g_qm is not None:
        g_qm_arr = np.asarray(g_qm, dtype=np.float64)
        if not bool(np.all(np.isfinite(g_qm_arr))):
            hard_failures.append('nonfinite_grad_qm')
    if g_mm is not None:
        g_mm_arr = np.asarray(g_mm, dtype=np.float64)
        if not bool(np.all(np.isfinite(g_mm_arr))):
            hard_failures.append('nonfinite_grad_mm')

    # Finite / non-PBC translational invariance check (Newton's 3rd law).
    if g_qm_arr is not None and bool(np.all(np.isfinite(g_qm_arr))) and not is_pbc and not external_field:
        net_vec = np.sum(g_qm_arr, axis=0)
        if has_mm and g_mm_arr is not None and bool(np.all(np.isfinite(g_mm_arr))):
            net_vec = net_vec + np.sum(g_mm_arr, axis=0)
        net_f = float(np.linalg.norm(net_vec)) * HA_BOHR_TO_MEV_A
        metrics['net_force_meV_A'] = net_f
        if net_f >= float(net_force_limit_meV_A):
            hard_failures.append(f'net_force_exceeded:{net_f:.4f}>={net_force_limit_meV_A}')

    obs = result.get('observables') or {}
    for scalar_k in ('e_vv10', 'e_hfk', 'e_nuc', 'e_qm_img', 'e_emb'):
        if scalar_k in obs and obs[scalar_k] is not None and not math.isfinite(float(obs[scalar_k])):
            hard_failures.append(f'nonfinite_{scalar_k}')

    # RI density electron count conservation.
    if 'ri_rho_nelec' in obs and obs['ri_rho_nelec'] is not None:
        ne_ri = float(obs['ri_rho_nelec'])
        metrics['ri_rho_nelec'] = ne_ri
        if not math.isfinite(ne_ri):
            hard_failures.append('nonfinite_ri_rho_nelec')
        elif nelectron is not None and int(nelectron) > 0:
            rel_err = abs(ne_ri - float(nelectron)) / float(nelectron)
            metrics['ri_nelec_rel_err'] = rel_err
            if rel_err >= float(ri_nelec_rel_tol):
                hard_failures.append(f'ri_nelec_drift:{rel_err:.4e}>={ri_nelec_rel_tol:.1e}')

    # MBIS convergence and charge conservation.
    mbis_q = obs.get('mbis_charges')
    mbis_conv = obs.get('mbis_converged')
    if expect_mbis or mbis_q is not None or mbis_conv is not None:
        if mbis_conv is False or (expect_mbis and mbis_q is None):
            hard_failures.append('mbis_not_converged')
        elif mbis_q is not None:
            q_arr = np.asarray(mbis_q, dtype=np.float64)
            if not bool(np.all(np.isfinite(q_arr))):
                hard_failures.append('nonfinite_mbis_charges')
            elif charge is not None:
                q_err = abs(float(np.sum(q_arr)) - float(charge))
                metrics['mbis_charge_err_e'] = q_err
                if q_err >= float(mbis_charge_tol):
                    hard_failures.append(f'mbis_charge_drift:{q_err:.4e}>={mbis_charge_tol:.1e}')

    # Soft diagnostic flags (overlap conditioning, spin contamination, vacuum unbound HOMO).
    ovlp_min = obs.get('ovlp_min_eig')
    ovlp_rem = obs.get('ovlp_n_removed')
    if ovlp_min is not None and math.isfinite(float(ovlp_min)):
        metrics['ovlp_min_eig'] = float(ovlp_min)
        if float(ovlp_min) < float(ovlp_min_eig_warn):
            warnings.append(f'ovlp_near_linear_dep:min_eig={float(ovlp_min):.2e}')
    if ovlp_rem is not None and int(ovlp_rem) > 0:
        metrics['ovlp_n_removed'] = int(ovlp_rem)
        warnings.append(f'ovlp_modes_removed:{int(ovlp_rem)}')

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
    energy_limit_meV_at: float = 0.15,
    force_limit_meV_A: float = 5.0,
) -> dict:
    """Compare a production evaluation against its live unoptimized FP64 sentinel."""
    if not (bool(prod_res.get('converged')) and bool(fp64_res.get('converged'))):
        return {'passed': False, 'reason': 'non_converged'}
    de_meV_at = abs(float(prod_res['energy']) - float(fp64_res['energy'])) * HARTREE_TO_MEV / max(int(natm), 1)
    df_qm = 0.0
    if prod_res.get('grad_qm') is not None and fp64_res.get('grad_qm') is not None:
        df_qm = float(
            np.max(np.abs(np.asarray(prod_res['grad_qm']) - np.asarray(fp64_res['grad_qm'])))
        ) * HA_BOHR_TO_MEV_A
    df_mm = 0.0
    if prod_res.get('grad_mm') is not None and fp64_res.get('grad_mm') is not None:
        df_mm = float(
            np.max(np.abs(np.asarray(prod_res['grad_mm']) - np.asarray(fp64_res['grad_mm'])))
        ) * HA_BOHR_TO_MEV_A
    passed = (
        math.isfinite(de_meV_at) and math.isfinite(df_qm) and math.isfinite(df_mm)
        and de_meV_at < float(energy_limit_meV_at)
        and df_qm < float(force_limit_meV_A)
        and df_mm < float(force_limit_meV_A)
    )
    return {
        'passed': passed,
        'dE_meV_at': de_meV_at,
        'max_dF_qm_meV_A': df_qm,
        'max_dF_mm_meV_A': df_mm,
    }
