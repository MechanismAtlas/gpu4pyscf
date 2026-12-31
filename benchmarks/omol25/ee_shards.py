# Licensed under the Apache License, Version 2.0.
"""Typed, fail-closed Electrostatic Embedding (EE) shard writer and readback loader.

Enforces full input/output QC (`_omol25_qc.py`), content-addressed digests over the
complete QM + MM + lattice + width + settings state, atomic publication (`os.replace`),
explicit quarantine for rejected calculations, and bit-exact readback verification.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any
import numpy as np

# Load _omol25_qc directly without requiring cupy/SYCL so this module works on CPU too.
_QC_PATH = Path(__file__).resolve().parents[2] / 'gpu4pyscf' / 'dft' / '_omol25_qc.py'
_QC_SPEC = importlib.util.spec_from_file_location('_omol25_qc_ee', _QC_PATH)
_qc = importlib.util.module_from_spec(_QC_SPEC)
_QC_SPEC.loader.exec_module(_qc)

EE_SHARD_SCHEMA_VERSION = 'aether.ee-shard/2'
SUPPORTED_EE_SHARD_SCHEMAS = ('aether.ee-shard/1', 'aether.ee-shard/2')


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _canonical_array_bytes(arr: Any, dtype) -> bytes:
    a = np.ascontiguousarray(np.asarray(arr, dtype=dtype))
    if np.issubdtype(a.dtype, np.floating):
        a = a.copy()
        a[a == 0.0] = 0.0  # Canonicalize -0.0 -> +0.0
    return a.tobytes()


def compute_ee_content_digest(record_input: dict[str, Any]) -> str:
    """Compute a collision-resistant SHA-256 over the full QM+MM+lattice+settings state."""
    h = hashlib.sha256()
    meta = {
        'schema': EE_SHARD_SCHEMA_VERSION,
        'parent_snapshot_id': str(record_input['parent_snapshot_id']),
        'probe_type': str(record_input['probe_type']),
        'charge': int(record_input['charge']),
        'multiplicity': int(record_input['multiplicity']),
        'is_pbc': bool(record_input['is_pbc']),
        'dft_settings_hash': str(record_input['dft_settings_hash']),
        'mm_width_convention': str(record_input.get('mm_width_convention', 'none')),
        'ewald_bg_convention': str(record_input.get('ewald_bg_convention', 'none')),
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    h.update(_canonical_array_bytes(record_input['z_qm'], np.int64))
    h.update(_canonical_array_bytes(record_input['r_qm_ang'], np.float64))
    if record_input.get('lattice_ang') is not None:
        h.update(b'|L|')
        h.update(_canonical_array_bytes(record_input['lattice_ang'], np.float64))
    if record_input.get('r_mm_ang') is not None:
        h.update(b'|MM|')
        h.update(_canonical_array_bytes(record_input['r_mm_ang'], np.float64))
        h.update(_canonical_array_bytes(record_input['q_mm'], np.float64))
        if record_input.get('a_mm_ang') is not None:
            h.update(b'|A|')
            h.update(_canonical_array_bytes(record_input['a_mm_ang'], np.float64))
    return h.hexdigest()


def _def2_ecp_core_electrons(z_qm: Any) -> int:
    """Exact def2-TZVPD ECP core electron count (Z=37..54: 28, 55..57: 46, 72..83: 60)."""
    core = 0
    for zi in np.asarray(z_qm, dtype=np.int64).ravel().tolist():
        if 37 <= zi <= 54:
            core += 28
        elif 55 <= zi <= 57:
            core += 46
        elif 72 <= zi <= 83:
            core += 60
    return core


class EEShardWriter:
    """Collects validated EE records and atomically publishes one shard + manifest + quarantine."""

    def __init__(
        self,
        out_dir: str | Path,
        shard_id: str,
        *,
        producer_git_sha: str,
        dft_settings_hash: str,
        expect_ri: bool = True,
        expect_mbis: bool = True,
        allow_charged_cell: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.shard_id = str(shard_id)
        self.producer_git_sha = str(producer_git_sha)
        self.dft_settings_hash = str(dft_settings_hash)
        self.expect_ri = bool(expect_ri)
        self.expect_mbis = bool(expect_mbis)
        self.allow_charged_cell = bool(allow_charged_cell)
        self._records_meta: list[dict[str, Any]] = []
        self._arrays: dict[str, np.ndarray] = {}
        self._quarantined: list[dict[str, Any]] = []
        self._seen_digests: set[str] = set()
        self._seen_ids: set[str] = set()

    def add_record(
        self,
        record_id: str,
        record_input: dict[str, Any],
        dft_result: dict[str, Any],
        *,
        fp64_sentinel_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate one EE calculation fail-closed; promote or quarantine."""
        failures: list[str] = []
        rid = str(record_id).strip()
        if not rid or rid in self._seen_ids:
            failures.append(f'invalid_or_duplicate_record_id:{record_id!r}')

        required_in = ('parent_snapshot_id', 'probe_type', 'z_qm', 'r_qm_ang', 'charge', 'multiplicity', 'is_pbc')
        missing_in = [k for k in required_in if k not in record_input]
        if missing_in:
            failures.append(f'missing_input_fields:{missing_in}')
            return self._record_quarantine(rid, failures, None)

        in_with_hash = dict(record_input)
        in_with_hash.setdefault('dft_settings_hash', self.dft_settings_hash)

        in_qc = _qc.validate_omol25_input(
            in_with_hash['z_qm'],
            in_with_hash['r_qm_ang'],
            charge=in_with_hash['charge'],
            multiplicity=in_with_hash['multiplicity'],
        )
        if not in_qc['passed']:
            failures.extend(f'input:{r}' for r in in_qc['reasons'])

        natm = in_qc['metrics']['n_atoms']
        nelec = in_qc['metrics']['nelec']
        nelec_val = nelec - _def2_ecp_core_electrons(in_with_hash['z_qm']) if nelec >= 0 else -1
        is_pbc = bool(in_with_hash['is_pbc'])
        has_mm = in_with_hash.get('r_mm_ang') is not None and len(in_with_hash.get('q_mm', [])) > 0
        n_mm = 0

        if is_pbc:
            lat = in_with_hash.get('lattice_ang')
            if lat is None:
                failures.append('missing_lattice_for_pbc')
            else:
                lat_arr = np.asarray(lat, dtype=np.float64)
                if lat_arr.shape != (3, 3) or not bool(np.all(np.isfinite(lat_arr))) or abs(float(np.linalg.det(lat_arr))) <= 1e-12:
                    failures.append('invalid_lattice_matrix')

        if has_mm:
            r_mm = np.asarray(in_with_hash['r_mm_ang'], dtype=np.float64)
            q_mm = np.asarray(in_with_hash['q_mm'], dtype=np.float64)
            n_mm = int(q_mm.size)
            if r_mm.shape != (n_mm, 3) or not bool(np.all(np.isfinite(r_mm))):
                failures.append('invalid_r_mm_ang')
            if q_mm.ndim != 1 or not bool(np.all(np.isfinite(q_mm))):
                failures.append('invalid_q_mm')
            if is_pbc and not self.allow_charged_cell and not failures:
                q_cell = float(in_with_hash['charge']) + float(np.sum(q_mm))
                if abs(q_cell) >= 1e-5:
                    failures.append(f'input_non_neutral_pbc_cell:{q_cell:+.6f}e')
            if in_with_hash.get('a_mm_ang') is not None:
                a_mm = np.asarray(in_with_hash['a_mm_ang'], dtype=np.float64)
                if a_mm.shape != (n_mm,) or not bool(np.all(np.isfinite(a_mm))) or bool(np.any(a_mm <= 0.0)):
                    failures.append('invalid_a_mm_ang')

        digest = None
        if not failures:
            digest = compute_ee_content_digest(in_with_hash)
            if digest in self._seen_digests:
                failures.append(f'duplicate_content_digest:{digest[:16]}')

        res_qc = _qc.validate_omol25_result(
            dft_result,
            nelectron=nelec_val if nelec_val >= 0 else None,
            charge=int(in_with_hash['charge']) if _qc._is_strict_int(in_with_hash['charge']) else None,
            is_pbc=is_pbc,
            has_mm=has_mm,
            expect_grad_qm=True,
            expect_grad_mm=has_mm,
            expect_natm=natm if natm > 0 else None,
            expect_n_mm=n_mm if has_mm else None,
            expect_ri=self.expect_ri,
            expect_mbis=self.expect_mbis,
            allow_charged_cell=self.allow_charged_cell,
        )
        if not res_qc['passed']:
            failures.extend(f'result:{r}' for r in res_qc['hard_failures'])

        sentinel_qc = None
        if fp64_sentinel_result is not None:
            sentinel_qc = _qc.compare_fp64_sentinel(
                dft_result,
                fp64_sentinel_result,
                natm=max(natm, 1),
                expect_grad_qm=True,
                expect_grad_mm=has_mm,
            )
            if not sentinel_qc['passed']:
                failures.append(f'fp64_sentinel:{sentinel_qc.get("reason", "failed")}')

        if failures:
            return self._record_quarantine(rid, failures, digest, sentinel_qc=sentinel_qc)

        # Promote record into typed shard arrays (lossless FP64 for pilot).
        idx = len(self._records_meta)
        p = f'r{idx:06d}_'
        self._arrays[p + 'z_qm'] = np.asarray(in_with_hash['z_qm'], dtype=np.int16)
        self._arrays[p + 'r_qm_ang'] = np.asarray(in_with_hash['r_qm_ang'], dtype=np.float64)
        self._arrays[p + 'grad_qm_ha_bohr'] = np.asarray(dft_result['grad_qm'], dtype=np.float64)
        if has_mm:
            self._arrays[p + 'r_mm_ang'] = np.asarray(in_with_hash['r_mm_ang'], dtype=np.float64)
            self._arrays[p + 'q_mm'] = np.asarray(in_with_hash['q_mm'], dtype=np.float64)
            self._arrays[p + 'grad_mm_ha_bohr'] = np.asarray(dft_result['grad_mm'], dtype=np.float64)
            if in_with_hash.get('a_mm_ang') is not None:
                self._arrays[p + 'a_mm_ang'] = np.asarray(in_with_hash['a_mm_ang'], dtype=np.float64)
        if is_pbc:
            self._arrays[p + 'lattice_ang'] = np.asarray(in_with_hash['lattice_ang'], dtype=np.float64)
        if in_with_hash.get('fragment_id') is not None:
            self._arrays[p + 'fragment_id'] = np.asarray(in_with_hash['fragment_id'], dtype=np.int32)

        obs = dft_result.get('observables') or {}
        for arr_key in (
            'ri_rho_coeff', 'becke_spin_pop',
            'mbis_charges', 'mbis_pop_e', 'mbis_dipoles',
            'mbis_quadrupoles', 'mbis_quadrupoles_raw', 'mbis_r2_bohr2',
            'mbis_m3_bohr3', 'mbis_r4_bohr4', 'mbis_widths',
            'grad_qm_emb', 'grad_qm_img', 'grad_nlc_explicit_ao_grid',
            'phi_mm_far_au', 'E_mm_far_au', 'gradE_mm_far_au',
        ):
            if arr_key in obs and obs[arr_key] is not None:
                self._arrays[p + arr_key] = np.asarray(obs[arr_key], dtype=np.float64)

        def _opt_float(src: dict[str, Any], key: str) -> float | None:
            v = src.get(key)
            if v is None:
                return None
            fv = float(v)
            return fv if np.isfinite(fv) else None

        def _opt_int(src: dict[str, Any], key: str) -> int | None:
            v = src.get(key)
            return int(v) if v is not None else None

        def _opt_bool(src: dict[str, Any], key: str) -> bool | None:
            v = src.get(key)
            return bool(v) if v is not None else None

        meta_row = {
            'row_in_shard': idx,
            'record_id': rid,
            'content_sha256': digest,
            'parent_snapshot_id': str(in_with_hash['parent_snapshot_id']),
            'probe_type': str(in_with_hash['probe_type']),
            'charge': int(in_with_hash['charge']),
            'multiplicity': int(in_with_hash['multiplicity']),
            'n_qm': int(natm),
            'n_mm': int(n_mm),
            'is_pbc': bool(is_pbc),
            'primary_conservative_target': str(
                obs.get('primary_conservative_target', 'periodic_total' if is_pbc else 'embedded_total')
            ),
            'split_derivatives_conservative': bool(
                obs.get('split_derivatives_conservative', not is_pbc)
            ),
            'energy_ha': float(dft_result['energy']),
            'energy_scf_raw_ha': float(dft_result.get('energy_scf_raw', dft_result['energy'])),
            'e_qm_img_ha': float(obs.get('e_qm_img', 0.0)),
            'e_emb_ha': float(obs.get('e_emb', dft_result['energy'])),
            'e_vv10_ha': float(obs.get('e_vv10', 0.0)),
            'ewald_bg_convention': str(obs.get('ewald_bg_convention', 'none')),
            'ewald_charge_partition': str(obs.get('ewald_charge_partition', 'none')),
            'ewald_eta_bohr_inv': _opt_float(obs, 'ewald_eta_bohr_inv'),
            'ewald_b_Ha_e2': _opt_float(obs, 'ewald_b_Ha_e2'),
            'rcut_hcore_bohr': _opt_float(obs, 'rcut_hcore_bohr'),
            'mm_width_convention': str(obs.get('mm_width_convention', in_with_hash.get('mm_width_convention', 'none'))),
            'mbis_quadrupole_convention': str(obs.get('mbis_quadrupole_convention', 'none')),
            'ri_rho_auxbasis': str(obs['ri_rho_auxbasis']) if obs.get('ri_rho_auxbasis') is not None else None,
            'ri_rho_nelec': _opt_float(obs, 'ri_rho_nelec'),
            'grids_level': _opt_int(obs, 'grids_level'),
            'nlcgrids_level': _opt_int(obs, 'nlcgrids_level'),
            's2': _opt_float(obs, 's2'),
            's2_dev': _opt_float(obs, 's2_dev'),
            'homo_Ha': _opt_float(obs, 'homo_Ha'),
            'lumo_Ha': _opt_float(obs, 'lumo_Ha'),
            'ovlp_min_eig': _opt_float(obs, 'ovlp_min_eig'),
            'ovlp_n_removed': _opt_int(obs, 'ovlp_n_removed'),
            'frozen_work_fwd_Ha': _opt_float(obs, 'frozen_work_fwd_Ha'),
            'frozen_work_rev_Ha': _opt_float(obs, 'frozen_work_rev_Ha'),
            'polarization_relax_Ha': _opt_float(obs, 'polarization_relax_Ha'),
            'variational_bracket_ok': _opt_bool(obs, 'variational_bracket_ok'),
            'frozen_work_same_internal_op': _opt_bool(obs, 'frozen_work_same_internal_op'),
            'boundary_meta': in_with_hash.get('boundary_meta'),
            'fragment_meta': in_with_hash.get('fragment_meta'),
            'classical_tier_meta': in_with_hash.get('classical_tier_meta'),
            'warnings': list(res_qc['warnings']),
            'sentinel_qc': sentinel_qc,
            'qc_status': 'PASS',
        }
        self._records_meta.append(meta_row)
        self._seen_digests.add(digest)
        self._seen_ids.add(rid)
        return {'promoted': True, 'record_id': rid, 'content_sha256': digest, 'failures': []}

    def _record_quarantine(
        self,
        rid: str,
        failures: list[str],
        digest: str | None,
        sentinel_qc: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            'record_id': rid,
            'content_sha256': digest,
            'qc_status': 'QUARANTINED',
            'failures': list(failures),
        }
        if sentinel_qc is not None:
            entry['sentinel_qc'] = sentinel_qc
        self._quarantined.append(entry)
        return {'promoted': False, 'record_id': rid, 'content_sha256': digest, 'failures': list(failures)}

    def finalize(self) -> dict[str, Path]:
        """Atomically publish shard payload (.npz), manifest (.json), and quarantine (.jsonl)."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.out_dir / f'{self.shard_id}.npz'
        manifest_path = self.out_dir / f'{self.shard_id}.manifest.json'
        quarantine_dir = self.out_dir / 'quarantine'

        tmp_npz = self.out_dir / f'.{self.shard_id}.tmp.{os.getpid()}.npz'
        with tmp_npz.open('wb') as fp:
            np.savez(fp, **self._arrays)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_npz, npz_path)
        payload_sha = _sha256_file(npz_path)

        manifest = {
            'schema_version': EE_SHARD_SCHEMA_VERSION,
            'shard_id': self.shard_id,
            'producer_git_sha': self.producer_git_sha,
            'dft_settings_hash': self.dft_settings_hash,
            'payload_file': npz_path.name,
            'payload_sha256': payload_sha,
            'n_promoted': len(self._records_meta),
            'n_quarantined': len(self._quarantined),
            'records': self._records_meta,
        }
        tmp_man = self.out_dir / f'.{self.shard_id}.tmp.{os.getpid()}.manifest.json'
        tmp_man.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(tmp_man, manifest_path)

        outputs = {'npz': npz_path, 'manifest': manifest_path}
        if self._quarantined:
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            q_path = quarantine_dir / f'{self.shard_id}.quarantine.jsonl'
            tmp_q = quarantine_dir / f'.{self.shard_id}.tmp.{os.getpid()}.quarantine.jsonl'
            with tmp_q.open('w', encoding='utf-8') as fp:
                for row in self._quarantined:
                    fp.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_q, q_path)
            outputs['quarantine'] = q_path
        return outputs


def read_ee_shard(manifest_path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fail-closed readback loader verifying payload digest, schema, shapes, and finiteness."""
    mpath = Path(manifest_path)
    manifest = json.loads(mpath.read_text(encoding='utf-8'))
    if manifest.get('schema_version') not in SUPPORTED_EE_SHARD_SCHEMAS:
        raise ValueError(f'Unsupported EE shard schema: {manifest.get("schema_version")}')
    npz_path = mpath.parent / manifest['payload_file']
    if not npz_path.exists():
        raise FileNotFoundError(f'Missing EE shard payload: {npz_path}')
    actual_sha = _sha256_file(npz_path)
    if actual_sha != manifest['payload_sha256']:
        raise ValueError(f'Payload SHA-256 mismatch (torn/corrupted write): {actual_sha} != {manifest["payload_sha256"]}')

    records_out: list[dict[str, Any]] = []
    with np.load(npz_path, allow_pickle=False) as zf:
        keys = set(zf.files)
        if len(manifest['records']) != int(manifest['n_promoted']):
            raise ValueError('Manifest n_promoted mismatch')
        for row in manifest['records']:
            idx = int(row['row_in_shard'])
            p = f'r{idx:06d}_'
            n_qm = int(row['n_qm'])
            n_mm = int(row['n_mm'])
            arrays: dict[str, np.ndarray] = {}
            for k in sorted(keys):
                if k.startswith(p):
                    arr = np.asarray(zf[k])
                    if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
                        raise ValueError(f'Non-finite array on readback: {k}')
                    arrays[k[len(p):]] = arr
            if arrays['z_qm'].shape != (n_qm,) or arrays['r_qm_ang'].shape != (n_qm, 3):
                raise ValueError(f'QM array shape mismatch in row {idx}')
            if arrays['grad_qm_ha_bohr'].shape != (n_qm, 3):
                raise ValueError(f'grad_qm shape mismatch in row {idx}')
            if n_mm > 0:
                if arrays['r_mm_ang'].shape != (n_mm, 3) or arrays['q_mm'].shape != (n_mm,) or arrays['grad_mm_ha_bohr'].shape != (n_mm, 3):
                    raise ValueError(f'MM array shape mismatch in row {idx}')
            if row['is_pbc'] and arrays['lattice_ang'].shape != (3, 3):
                raise ValueError(f'Lattice shape mismatch in row {idx}')
            records_out.append({'meta': row, 'arrays': arrays})
    return manifest, records_out
