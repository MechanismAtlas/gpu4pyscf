# Copyright 2025-2026 The PySCF Developers. All Rights Reserved.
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

import ctypes
import math
import os
import numpy as np
import cupy as cp
from pyscf.gto.mole import ANG_OF, ATOM_OF, PTR_EXP, PTR_COORD, conc_env
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import asarray, transpose_sum, condense
from gpu4pyscf.gto.mole import SortedGTO, PTR_BAS_COORD, RysIntEnvVars
from gpu4pyscf.scf.jk import _scale_sp_ctr_coeff, _nearest_power2, SHM_SIZE
from gpu4pyscf.df.int3c2e_bdiv import _conc_locs, LMAX, L_AUX_MAX, THREADS
from gpu4pyscf.scf.j_engine import (
    libvhf_md, _cache_q_cond_and_non0pairs, _dm_to_Rt, _Rt_to_dm)

def contract_int3c2e_dm(mol, auxmol, dm, hermi=0, int3c2e_opt=None):
    if int3c2e_opt is None:
        int3c2e_opt = Int3c2eOpt(mol, auxmol).build()
    dm = int3c2e_opt.mol.apply_C_mat_CT(dm)
    auxvec = int3c2e_opt.contract_dm(dm, hermi)
    return int3c2e_opt.auxmol.apply_CT_dot(auxvec, axis=-1)

def contract_int3c2e_auxvec(mol, auxmol, auxvec, int3c2e_opt=None):
    if int3c2e_opt is None:
        int3c2e_opt = Int3c2eOpt(mol, auxmol).build()
    auxvec = int3c2e_opt.auxmol.apply_C_dot(auxvec, axis=-1)
    vj = int3c2e_opt.contract_auxvec(auxvec)
    return int3c2e_opt.mol.apply_CT_mat_C(vj)


def _charge_gradient_plan(opt):
    """Select uncontracted s charges with a common Gaussian width."""
    mol, aux = opt.mol, opt.auxmol
    nc = aux.nbas
    if (mol.omega or not 64 <= nc <= 16384 or aux.natm != nc or
            not 0 < mol.nbas <= 46340 or
            not 0 < len(opt.shl_pair_idx) <= 2**24 or
            not 0 < len(opt._pair_class_spans) <= 128 or
            not getattr(cp, '__gpu4pyscf_cupy_facade__', False) or
            not hasattr(libvhf_md, 'sycl_charge_gradient')):
        return None
    from pyscf.gto.mole import NPRIM_OF
    bas = opt._bas[mol.nbas:]
    if (len(bas) != nc or np.any(bas[:, ANG_OF]) or
            np.any(bas[:, NPRIM_OF] != 1) or
            not np.array_equal(np.sort(bas[:, ATOM_OF] - mol.natm), np.arange(nc))):
        return None
    exp = opt._env[bas[:, PTR_EXP]]
    if not (np.isfinite(exp[0]) and exp[0] > 0. and np.all(exp == exp[0])):
        return None
    order = opt._ll_all
    spans = [(lo, hi, order[lo]) for lo, hi in opt._pair_class_spans]
    if any(l < 0 or l > 6 or not np.all(order[lo:hi] == l) for lo, hi, l in spans):
        return None
    return float(exp[0]), np.asarray(spans, dtype=np.int32)


def _charge_gradient(opt, tbl, out, response, dm, aux, stream):
    """Compute the QM and charge terms together, or decline before writing."""
    plan = _charge_gradient_plan(opt)
    if plan is None:
        return False
    ak, spans = plan
    nc = opt.auxmol.nbas
    try:
        scratch = cp.empty(24*nc, dtype=np.float64)
    except cp.cuda.memory.OutOfMemoryError:
        return False

    def ptr(a):
        return ctypes.c_void_p(a.data.ptr)

    err = libvhf_md.sycl_charge_gradient(
        ptr(out), ptr(response), ptr(dm), ptr(aux), ctypes.byref(tbl['envs']),
        ptr(tbl['shl_pair_idx']), ptr(tbl['pair_loc']), ptr(tbl['pair_loc_p1']),
        ptr(tbl['aux_xyz_loc']), ctypes.c_double(ak), len(opt.shl_pair_idx), nc,
        ctypes.c_void_p(spans.ctypes.data), len(spans), ptr(scratch),
        ctypes.c_size_t(scratch.size), ctypes.c_void_p(stream.ptr))
    if err not in (0, 1):
        raise RuntimeError('sycl_charge_gradient failed')
    return err == 0


def _radial_plan(mol, auxmol, pairs):
    """Use spatially ordered radial contractions for long Coulomb pair lists."""
    if (mol.omega or mol.mol.nao < 2048 or len(pairs) < 2**17 or len(pairs) >= 2**31
            or mol.nbas >= 65536 or not pairs.flags.c_contiguous or pairs.dtype != np.uint32):
        return False
    from gpu4pyscf.lib import multi_gpu
    from gpu4pyscf.lib.onemkl_lapack import libonemkl
    from pyscf.gto.mole import NPRIM_OF
    return (multi_gpu.num_devices == 1 and np.all(auxmol._bas[:, NPRIM_OF] == 1)
            and hasattr(libonemkl, 'md_spatial_pairs')
            and hasattr(libvhf_md, 'sycl_contract_dm_radial')
            and hasattr(libvhf_md, 'sycl_contract_auxvec_radial'))


def _spatial_pairs(mol, pairs, bounds, classes):
    """Permute within angular classes, preserving each pair and its exact bound."""
    from gpu4pyscf.lib.onemkl_lapack import libonemkl
    alpha = np.ascontiguousarray(mol._env[mol._bas[:, PTR_EXP]], dtype=np.float64)
    xyz = np.ascontiguousarray(mol.atom_coords()[mol._bas[:, ATOM_OF]], dtype=np.float64)
    assert pairs.dtype == np.uint32 and pairs.flags.c_contiguous
    assert bounds.dtype == np.float32 and bounds.flags.c_contiguous
    assert bounds.shape == pairs.shape and pairs.ndim == 1
    out, q = np.empty_like(pairs), np.empty_like(bounds)

    def ptr(x):
        return ctypes.c_void_p(x.ctypes.data)

    for i, j in classes:
        if j - i < 64:
            out[i:j], q[i:j] = pairs[i:j], bounds[i:j]
            continue
        err = libonemkl.md_spatial_pairs(ptr(alpha), ptr(xyz), mol.nbas, ptr(pairs[i:j]),
                                         ptr(bounds[i:j]), ptr(out[i:j]), ptr(q[i:j]), j-i)
        if err:
            raise RuntimeError('Coulomb pair ordering failed')
    return out, q


def _coulomb_orders(offsets, loc, auxmol):
    """Recover the orders of the surviving homogeneous pair batches."""
    # A pair of order L has (L+1)(L+2)(L+3)/6 Hermite components.
    sizes = np.array([1, 4, 10, 20, 35, 56, 84], dtype=np.int32)
    first = offsets[:-1]
    lengths = loc[first+1] - loc[first]
    pair = np.searchsorted(sizes, lengths)
    aux = auxmol._bas[:, ANG_OF]
    if (np.any(pair == len(sizes)) or not np.array_equal(sizes[pair], lengths)
            or np.any(aux < 0) or np.any(aux > 4)):
        return None
    return np.concatenate((pair, aux)).astype(np.int32)


def _radial_offsets(auxmol, start):
    """Group complete runs of co-centered primitives within each angular class."""
    offsets = []
    atom = auxmol._bas[:, ATOM_OF]
    i = end = 0
    for count in auxmol.l_ctr_counts:
        end += int(count)
        while i < end:
            offsets.append(start + i)
            i = min(i + 12, end)
            while i < end and atom[i-1] == atom[i]:
                i += 1
    offsets.append(start + end)
    return np.asarray(offsets, dtype=np.int32)


def _radial_aux_blocks(opt, pairs):
    """Partition the radial J back transformation without changing the pair list."""
    k = opt.ksh_offsets
    if (opt.mol.mol.nao > 4096 or opt.mol._bas[:, ANG_OF].max() > 3 or
            not 1 < len(k) < 65536 or not 1 < len(pairs) < 65536 or
            not 0 < pairs[-1] <= 2**22):
        return None
    # Each group of 128 pairs can run independently. Only split the
    # existing intervals so each new interval has a single angular order.
    counts = (np.diff(pairs) + 127) // 128
    total = int(counts.sum())
    if (counts <= 0).any() or total + 1 + len(k) > 65536:
        return None
    starts = np.cumsum(counts) - counts
    idx = np.repeat(np.arange(len(counts)), counts)
    p = np.empty(total + 1, dtype=np.int32)
    p[:-1] = pairs[idx] + (np.arange(total) - starts[idx]) * 128
    p[-1] = pairs[-1]

    # Accumulate six neighboring blocks locally for s, p and d. The
    # original block boundaries preserve complete runs on each center.
    # Leave the higher orders to the original kernels at their usual size.
    order = opt.auxmol._bas[k[:-1] - opt.mol.nbas, ANG_OF]
    edges = np.r_[0, np.flatnonzero(np.diff(order)) + 1, len(order)]
    groups = [k[a:b:6 if order[a] <= 2 else 1] for a, b in zip(edges, edges[1:])]
    shells = np.concatenate(groups + [k[-1:]])
    try:
        return cp.asarray(p), cp.asarray(shells)
    except cp.cuda.memory.OutOfMemoryError:
        return None


class Int3c2eOpt:
    def __init__(self, mol, auxmol):
        self.mol = mol
        self.auxmol = auxmol
        self.int3c2e_envs = None

    def build(self, cutoff=1e-12):
        log = logger.new_logger(self.mol)
        cput0 = log.init_timer()
        mol = self.mol = SortedGTO.from_mol(
            self.mol, decontract=True, diffuse_cutoff=1e200)
        # very high angular momentum basis are processed on CPU
        lmax = mol.uniq_l_ctr[:,0].max()
        assert lmax <= LMAX

        _atm = cp.array(mol._atm)
        _bas = cp.array(mol._bas)
        _env = cp.array(_scale_sp_ctr_coeff(mol))
        ao_loc = cp.array(mol.ao_loc)
        rys_envs = RysIntEnvVars.new(mol.natm, mol.nbas, _atm, _bas, _env, ao_loc)
        # The Hermite offsets are built on the host. Avoid a round trip
        # through device memory for each angular class on SYCL.
        host = getattr(cp, '__gpu4pyscf_cupy_facade__', False)
        self.bas_pair_cache = _cache_q_cond_and_non0pairs(mol, rys_envs, cutoff, host=host)
        log.timer('Initialize q_cond', *cput0)

        auxmol = self.auxmol = SortedGTO.from_mol(
            self.auxmol, decontract=True, diffuse_cutoff=1e200)

        _atm_cpu, _bas_cpu, _env_cpu = conc_env(
            mol._atm, mol._bas, _scale_sp_ctr_coeff(mol),
            auxmol._atm, auxmol._bas, _scale_sp_ctr_coeff(auxmol))
        #NOTE: PTR_BAS_COORD is not updated in conc_env()
        off = _bas_cpu[mol.nbas,PTR_EXP] - auxmol._bas[0,PTR_EXP]
        _bas_cpu[mol.nbas:,PTR_BAS_COORD] += off
        self._atm = _atm_cpu
        self._bas = _bas_cpu
        self._env = _env_cpu

        _atm = cp.array(_atm_cpu, dtype=np.int32)
        _bas = cp.array(_bas_cpu, dtype=np.int32)
        _env = cp.array(_env_cpu, dtype=np.float64)
        ao_loc = _conc_locs(mol.ao_loc, auxmol.ao_loc_nr(cart=True))
        ao_loc = cp.asarray(ao_loc, dtype=np.int32)
        self.int3c2e_envs = RysIntEnvVars.new(
            mol.natm, mol.nbas, _atm, _bas, _env, ao_loc)

        def host_array(x):
            return x if isinstance(x, np.ndarray) else x.get()

        shl_pair_idx = [host_array(x[0]) for x in self.bas_pair_cache.values()]
        q_cond_list = [host_array(x[1]) for x in self.bas_pair_cache.values()]
        # Shorter blocks expose more parallel work for small FP64 Coulomb
        # contractions. Keep the same class boundaries and screening mask.
        small = (getattr(cp, '__gpu4pyscf_cupy_facade__', False)
                 and sum(map(len, shl_pair_idx)) < 1 << 17)
        self._pair_chunk = 512 if small else 1024
        aux_chunk = 8 if small else 16
        sp_offsets = [0]
        pair_class_spans = []
        cur = 0
        for arr in shl_pair_idx:
            n_arr = len(arr)
            if n_arr == 0:
                continue
            pair_class_spans.append((cur, cur + n_arr))
            for o in range(self._pair_chunk, n_arr, self._pair_chunk):
                sp_offsets.append(cur + o)
            cur += n_arr
            sp_offsets.append(cur)
        self.shl_pair_offsets = np.asarray(sp_offsets, dtype=np.int32)
        self.shl_pair_idx = shl_pair_idx = np.hstack(shl_pair_idx)
        self._q_cond_all = np.hstack(q_cond_list).astype(np.float32)
        self._pair_class_spans = pair_class_spans
        self._radial = host and _radial_plan(mol, auxmol, shl_pair_idx)
        if self._radial:
            shl_pair_idx, self._q_cond_all = _spatial_pairs(
                mol, shl_pair_idx, self._q_cond_all, pair_class_spans)
            self.shl_pair_idx = shl_pair_idx
        ls = np.asarray(mol._bas[:,ANG_OF], dtype=np.int32)
        li, lj = np.divmod(shl_pair_idx, mol.nbas)
        ll = ls[li] + ls[lj]
        self._md_ranges = np.asarray([(i, j, ll[i]) for i, j in pair_class_spans],
                                     dtype=np.int32)
        self._ll_all = ll
        xyz_size = (ll+1)*(ll+2)*(ll+3)//6
        self._xyz_size_all = xyz_size
        self.pair_loc = np.cumsum(np.append(np.int32(0), xyz_size.ravel()), dtype=np.int32)
        # Precompute work-weighted block split points for multi-tile load balancing:
        # Hermite expansion cost per shell-pair block scales with sum(nf3_ij * (l_ij + 1)).
        sp_weights = np.diff(self.pair_loc[self.shl_pair_offsets]).astype(np.float64)
        sp_l = ll[self.shl_pair_offsets[:-1]].astype(np.float64)
        self._sp_block_cdf = np.cumsum(sp_weights * (1.0 + sp_l))

        # Precompute static GPU index tables once per geometry instead of every SCF cycle.
        l_aux = auxmol._bas[:,ANG_OF]
        nf3_aux = (l_aux+1)*(l_aux+2)*(l_aux+3)//6
        self.aux_xyz_loc = np.asarray(np.append(0, np.cumsum(nf3_aux)), dtype=np.int32)
        if self._radial:
            self.ksh_offsets = _radial_offsets(auxmol, mol.nbas)
        else:
            ksh_offsets = []
            k0 = k1 = mol.nbas
            for n in auxmol.l_ctr_counts:
                k0, k1 = k1, k1 + n
                ksh_offsets.append(np.arange(k0, k1, aux_chunk, dtype=np.int32))
            ksh_offsets.append(np.int32(k1))
            self.ksh_offsets = np.hstack(ksh_offsets).astype(np.int32)
        self._gpu_cache = {}
        return self

    def _get_gpu_tables(self):
        dev_id = cp.cuda.Device().id
        tbl = self._gpu_cache.get(dev_id)
        if tbl is not None:
            return tbl
        nsp_dm, shm_dm = _int3c2e_dm_scheme()
        nsp_aux, shm_aux = _int3c2e_auxvec_scheme()
        nsp_aux_p1, shm_aux_p1 = _int3c2e_auxvec_scheme(shm_kb=_md_shm_kb('GPU4PYSCF_MD_P1_SHM_KB', 48))
        envs = self.int3c2e_envs if dev_id == self.int3c2e_envs.device.id else self.int3c2e_envs.copy()
        tbl = {
            'envs': envs,
            'shl_pair_idx': cp.asarray(self.shl_pair_idx, dtype=np.int32),
            'pair_ij_offsets': cp.asarray(self.shl_pair_offsets, dtype=np.int32),
            'pair_loc': cp.asarray(self.pair_loc, dtype=np.int32),
            'ksh_offsets': cp.asarray(self.ksh_offsets, dtype=np.int32),
            'aux_loc': cp.asarray(self.auxmol.ao_loc, dtype=np.int32),
            'aux_xyz_loc': cp.asarray(self.aux_xyz_loc, dtype=np.int32),
            'nsp_dm': nsp_dm,
            'shm_dm': shm_dm,
            'nsp_aux': nsp_aux,
            'shm_aux': shm_aux,
            'nsp_aux_p1': nsp_aux_p1,
            'shm_aux_p1': shm_aux_p1,
        }
        self._gpu_cache[dev_id] = tbl
        return tbl

    def _filter_active_pairs(self, keep_mask):
        '''Compact shell pairs to only active entries while preserving (li, lj) homogeneity.'''
        n_tot = len(keep_mask)
        n_act = int(np.count_nonzero(keep_mask))
        if n_act == 0:
            return 'empty'
        if n_act > int(0.95 * n_tot):
            return None
        if (getattr(cp, '__gpu4pyscf_cupy_facade__', False)
                and self.shl_pair_idx.dtype == np.uint32
                and self.shl_pair_idx.shape == (n_tot,) and n_tot < 2**31
                and self.shl_pair_idx.flags.c_contiguous
                and keep_mask.dtype == np.bool_ and keep_mask.ndim == 1
                and keep_mask.flags.c_contiguous):
            from gpu4pyscf.lib.onemkl_lapack import libonemkl
            compact = getattr(libonemkl, 'md_compact_pairs', None)
            if compact is not None:
                nclasses = len(self._md_ranges)
                # Each class contributes at most one partial block.
                capacity = n_act // self._pair_chunk + nclasses
                ids = np.empty(n_act+1, dtype=np.int32)
                offsets = np.empty(capacity+1, dtype=np.int32)
                loc = np.empty(n_act+1, dtype=np.int32)
                cdf = np.empty(capacity, dtype=np.float64)

                def pointers(*args):
                    return [ctypes.c_void_p(a.ctypes.data) for a in args]

                blocks = compact(
                    *pointers(self.shl_pair_idx, keep_mask, self._md_ranges),
                    n_tot, nclasses, self._pair_chunk, n_act, capacity,
                    *pointers(ids, offsets, loc, cdf))
                if blocks > 0:
                    return ids[:n_act], offsets[:blocks+1], loc, cdf[:blocks]
        idx_parts = []
        ll_parts = []
        xyz_parts = []
        sp_offsets = [0]
        cur = 0
        for c0, c1 in self._pair_class_spans:
            m = keep_mask[c0:c1]
            sub = self.shl_pair_idx[c0:c1][m]
            n_sub = len(sub)
            if n_sub == 0:
                continue
            idx_parts.append(sub)
            ll_parts.append(self._ll_all[c0:c1][m])
            xyz_parts.append(self._xyz_size_all[c0:c1][m])
            for o in range(self._pair_chunk, n_sub, self._pair_chunk):
                sp_offsets.append(cur + o)
            cur += n_sub
            sp_offsets.append(cur)
        act_idx = np.hstack(idx_parts).astype(np.int32)
        act_ll = np.hstack(ll_parts)
        act_xyz = np.hstack(xyz_parts)
        act_offsets = np.asarray(sp_offsets, dtype=np.int32)
        act_pair_loc = np.cumsum(np.append(np.int32(0), act_xyz), dtype=np.int32)
        sp_w = np.diff(act_pair_loc[act_offsets]).astype(np.float64)
        sp_l = act_ll[act_offsets[:-1]].astype(np.float64)
        act_cdf = np.cumsum(sp_w * (1.0 + sp_l))
        return act_idx, act_offsets, act_pair_loc, act_cdf

    def contract_dm(self, dm, hermi=0, screen_tol=None, log_q_aux_max=4.0):
        if self.int3c2e_envs is None:
            self.build()
        log = logger.new_logger(self.mol)
        t0 = log.init_timer()
        mol = self.mol
        auxmol = self.auxmol
        ao_loc = mol.ao_loc
        nao = ao_loc[-1]
        naux = auxmol.nao_nr(cart=True)
        assert dm.shape[-1] == nao, 'Requires transforming dm: mol.apply_C_mat_CT(dm)'

        dm_ndim = dm.ndim
        if dm_ndim == 2:
            dm = dm[None]
        n_dm = len(dm)
        dm = cp.asarray(dm.reshape(n_dm,nao,nao), order='C')
        if hermi != 1:
            dm = transpose_sum(dm)

        tbl = self._get_gpu_tables()
        nsp_lookup = tbl['nsp_dm']
        shm_size = tbl['shm_dm']
        shl_pair_idx = tbl['shl_pair_idx']
        pair_ij_offsets = tbl['pair_ij_offsets']
        pair_loc = tbl['pair_loc']
        int3c2e_envs = tbl['envs']
        shl_pair_offsets_h = self.shl_pair_offsets
        pair_loc_h = self.pair_loc
        sp_cdf = self._sp_block_cdf
        act_pair_tables = None

        if screen_tol is not None and n_dm == 1 and len(self.shl_pair_idx) > 0:
            dm_sh = condense('absmax', dm[0], ao_loc)
            dm_p = dm_sh.ravel()[shl_pair_idx].get()
            keep = (self._q_cond_all + np.log(np.maximum(dm_p, 1e-300)) + log_q_aux_max) >= math.log(screen_tol)
            act = self._filter_active_pairs(keep)
            if act == 'empty':
                vj_aux = cp.zeros((1, naux))
                return vj_aux[0] if dm_ndim == 2 else vj_aux
            if act is not None:
                act_idx_h, act_off_h, act_ploc_h, act_cdf = act
                shl_pair_idx = cp.asarray(act_idx_h, dtype=np.int32)
                pair_ij_offsets = cp.asarray(act_off_h, dtype=np.int32)
                pair_loc = cp.asarray(act_ploc_h, dtype=np.int32)
                shl_pair_offsets_h = act_off_h
                pair_loc_h = act_ploc_h
                sp_cdf = act_cdf
                act_pair_tables = (act_idx_h, act_off_h, act_ploc_h)

        sp_blocks = len(shl_pair_offsets_h) - 1
        log.debug1('sp_blocks = %d, shm_size = %d B', sp_blocks, shm_size)

        dm_xyz_size = int(pair_loc_h[-1])
        omega = mol.omega
        from gpu4pyscf.lib import multi_gpu
        n_devs = multi_gpu.num_devices
        if n_devs > 1 and sp_blocks >= n_devs and n_dm == 1:
            # Shard sp_blocks across all devices for near-linear multi-tile scaling.
            dm_xyz_0 = cp.empty(dm_xyz_size)
            _dm_to_Rt(mol, dm[0], shl_pair_idx, pair_loc, int3c2e_envs, out=dm_xyz_0)
            dm_xyz_h = dm_xyz_0.get()
            del dm_xyz_0
            # Work-weighted contiguous split balances high-L (dd/df/ff) blocks across tiles
            cdf = sp_cdf
            tot_w = float(cdf[-1]) if len(cdf) > 0 else 0.0
            if tot_w > 0:
                splits = [0] + [int(np.searchsorted(cdf, tot_w * i / n_devs)) for i in range(1, n_devs)] + [sp_blocks]
            else:
                splits = list(np.linspace(0, sp_blocks, n_devs + 1, dtype=int))
            partials = []
            for d in range(n_devs):
                sb0, sb1 = int(splits[d]), int(splits[d + 1])
                if sb1 <= sb0:
                    continue
                with cp.cuda.Device(d):
                    td = self._get_gpu_tables()
                    dm_xyz_d = cp.asarray(dm_xyz_h)
                    vj_d = cp.zeros(naux)
                    fn_dm = libvhf_md.contract_int3c2e_dm
                    shm_d, nsp_d = td['shm_dm'], td['nsp_dm']
                    if act_pair_tables is not None:
                        sp_idx_d = cp.asarray(act_pair_tables[0], dtype=np.int32)
                        off_d = cp.asarray(act_pair_tables[1][sb0:sb1 + 1], dtype=np.int32)
                        ploc_d = cp.asarray(act_pair_tables[2], dtype=np.int32)
                    else:
                        sp_idx_d = td['shl_pair_idx']
                        off_d = td['pair_ij_offsets'][sb0:sb1 + 1]
                        ploc_d = td['pair_loc']
                    err = fn_dm(
                        ctypes.cast(vj_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(dm_xyz_d.data.ptr, ctypes.c_void_p),
                        ctypes.c_int(1), ctypes.c_int(naux),
                        ctypes.byref(td['envs']), ctypes.c_int(shm_d),
                        ctypes.c_int(sb1 - sb0),
                        ctypes.c_int(auxmol.nbas),
                        ctypes.cast(off_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(sp_idx_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(ploc_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(nsp_d.data.ptr, ctypes.c_void_p),
                        ctypes.c_double(omega),
                        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
                    if err != 0:
                        raise RuntimeError('contract_int3c2e_dm kernel failed')
                    partials.append((d, vj_d, dm_xyz_d, off_d, sp_idx_d, ploc_d))
            vj_sum = np.zeros(naux, dtype=np.float64)
            for d, vj_d, *_rest in partials:
                with cp.cuda.Device(d):
                    vj_sum += vj_d.get().astype(np.float64)
            vj_aux = cp.asarray(vj_sum)[None]
        else:
            dm_xyz = cp.empty(dm_xyz_size)
            vj_aux = cp.zeros((n_dm, naux))
            fn_dm = libvhf_md.contract_int3c2e_dm
            prefix = ()
            # Build four FP64 values per active pair on this same queue.
            # Keep the working buffer below 32 MiB even on very large bases.
            npair = len(shl_pair_idx)
            if omega == 0 and 256 <= npair <= 2**20:
                name = 'sycl_contract_dm_radial' if self._radial else 'sycl_contract_dm_centers'
                prepared = getattr(libvhf_md, name, None)
                if prepared is not None:
                    centers = cp.empty((npair, 4), dtype=np.float64)
                    fn_dm = prepared
                    prefix = (ctypes.c_int(npair), ctypes.c_void_p(centers.data.ptr))
                    # Submit only the matching angular kernels for long
                    # radial lists. The host array is read during launch.
                    if self._radial:
                        ordered = getattr(libvhf_md, 'sycl_contract_dm_ordered', None)
                        if ordered is not None:
                            orders = _coulomb_orders(shl_pair_offsets_h, pair_loc_h, auxmol)
                            if orders is not None:
                                fn_dm = ordered
                                prefix = (ctypes.c_void_p(orders.ctypes.data),
                                          ctypes.c_int(orders.size), *prefix)
            for i_dm in range(n_dm):
                _dm_to_Rt(mol, dm[i_dm], shl_pair_idx, pair_loc, int3c2e_envs, out=dm_xyz)
                err = fn_dm(*prefix,
                    ctypes.cast(vj_aux[i_dm].data.ptr, ctypes.c_void_p),
                    ctypes.cast(dm_xyz.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(1), ctypes.c_int(naux),
                    ctypes.byref(int3c2e_envs), ctypes.c_int(shm_size),
                    ctypes.c_int(sp_blocks),
                    ctypes.c_int(auxmol.nbas),
                    ctypes.cast(pair_ij_offsets.data.ptr, ctypes.c_void_p),
                    ctypes.cast(shl_pair_idx.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_loc.data.ptr, ctypes.c_void_p),
                    ctypes.cast(nsp_lookup.data.ptr, ctypes.c_void_p),
                    ctypes.c_double(omega),
                    ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
                if err != 0:
                    raise RuntimeError('contract_int3c2e_dm kernel failed')
        if hermi == 1:
            vj_aux *= 2
        if dm_ndim == 2:
            vj_aux = vj_aux[0]
        log.timer_debug1('processing contract_int3c2e_dm', *t0)
        return vj_aux

    def contract_auxvec(self, auxvec, screen_tol=None, max_q_aux=20.0,
                        coulomb_norm=None):
        if self.int3c2e_envs is None:
            self.build()
        log = logger.new_logger(self.mol)
        t0 = log.init_timer()
        mol = self.mol
        auxmol = self.auxmol
        naux = auxmol.ao_loc[-1]
        assert auxvec.shape[-1] == naux

        auxvec_ndim = auxvec.ndim
        auxvec = cp.asarray(auxvec.reshape(-1,naux), order='C')
        n_dm = len(auxvec)

        tbl = self._get_gpu_tables()
        nsp_lookup = tbl['nsp_aux']
        shm_size = tbl['shm_aux']
        shl_pair_idx = tbl['shl_pair_idx']
        pair_ij_offsets = tbl['pair_ij_offsets']
        ksh_offsets = tbl['ksh_offsets']
        aux_loc = tbl['aux_loc']
        aux_xyz_loc = tbl['aux_xyz_loc']
        pair_loc = tbl['pair_loc']
        int3c2e_envs = tbl['envs']
        shl_pair_offsets_h = self.shl_pair_offsets
        pair_loc_h = self.pair_loc
        sp_cdf = self._sp_block_cdf
        act_pair_tables = None

        nao = mol.nao
        if screen_tol is not None and n_dm == 1 and len(self.shl_pair_idx) > 0:
            # For a fitted charge with metric M, Schwarz gives
            # |(ij|a)| <= sqrt((ij|ij)) sqrt(a.T M a). The metric norm
            # can be obtained before the second triangular solve. Keep
            # the conservative bound for arbitrary auxiliary vectors.
            if coulomb_norm is None:
                s_aux = max_q_aux * float(cp.sum(cp.abs(auxvec[0])))
            else:
                s_aux = float(coulomb_norm)
            if s_aux <= 0.0:
                vj = cp.zeros((1, nao, nao))
                return vj[0] if auxvec_ndim == 1 else vj
            q_thr = math.log(screen_tol) - math.log(s_aux)
            keep = self._q_cond_all >= q_thr
            act = self._filter_active_pairs(keep)
            if act == 'empty':
                vj = cp.zeros((1, nao, nao))
                return vj[0] if auxvec_ndim == 1 else vj
            if act is not None:
                act_idx_h, act_off_h, act_ploc_h, act_cdf = act
                shl_pair_idx = cp.asarray(act_idx_h, dtype=np.int32)
                pair_ij_offsets = cp.asarray(act_off_h, dtype=np.int32)
                pair_loc = cp.asarray(act_ploc_h, dtype=np.int32)
                shl_pair_offsets_h = act_off_h
                pair_loc_h = act_ploc_h
                sp_cdf = act_cdf
                act_pair_tables = (act_idx_h, act_off_h, act_ploc_h)

        sp_blocks = len(shl_pair_offsets_h) - 1
        ksh_blocks = len(self.ksh_offsets) - 1

        log.debug1('sp_blocks = %d, ksh_blocks = %d, shm_size = %d B',
                   sp_blocks, ksh_blocks, shm_size)

        omega = mol.omega
        vj_xyz_size = int(pair_loc_h[-1])
        from gpu4pyscf.lib import multi_gpu
        n_devs = multi_gpu.num_devices
        if n_devs > 1 and sp_blocks >= n_devs and n_dm == 1:
            aux_xyz_0 = cp.empty(int(self.aux_xyz_loc[-1]))
            libvhf_md.aux_to_Rt(
                ctypes.cast(aux_xyz_0.data.ptr, ctypes.c_void_p),
                ctypes.cast(auxvec[0].data.ptr, ctypes.c_void_p),
                ctypes.byref(int3c2e_envs),
                ctypes.cast(aux_loc.data.ptr, ctypes.c_void_p),
                ctypes.cast(aux_xyz_loc.data.ptr, ctypes.c_void_p),
                ctypes.c_int(auxmol.nbas),
                ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            aux_xyz_h = aux_xyz_0.get()
            del aux_xyz_0
            # Work-weighted sp_blocks split: each tile computes a disjoint slice
            # vj_xyz[lo:hi], balancing high-L blocks and cutting D2H transfer by n_devs.
            cdf = sp_cdf
            tot_w = float(cdf[-1]) if len(cdf) > 0 else 0.0
            if tot_w > 0:
                splits = [0] + [int(np.searchsorted(cdf, tot_w * i / n_devs)) for i in range(1, n_devs)] + [sp_blocks]
            else:
                splits = list(np.linspace(0, sp_blocks, n_devs + 1, dtype=int))
            partials = []
            for d in range(n_devs):
                sb0, sb1 = int(splits[d]), int(splits[d + 1])
                if sb1 <= sb0:
                    continue
                lo = int(pair_loc_h[shl_pair_offsets_h[sb0]])
                hi = int(pair_loc_h[shl_pair_offsets_h[sb1]])
                with cp.cuda.Device(d):
                    td = self._get_gpu_tables()
                    aux_xyz_d = cp.asarray(aux_xyz_h)
                    vj_xyz_d = cp.zeros(vj_xyz_size)
                    fn_aux = libvhf_md.contract_int3c2e_auxvec
                    shm_d, nsp_d = td['shm_aux'], td['nsp_aux']
                    if act_pair_tables is not None:
                        sp_idx_d = cp.asarray(act_pair_tables[0], dtype=np.int32)
                        off_d = cp.asarray(act_pair_tables[1][sb0:sb1 + 1], dtype=np.int32)
                        ploc_d = cp.asarray(act_pair_tables[2], dtype=np.int32)
                    else:
                        sp_idx_d = td['shl_pair_idx']
                        off_d = td['pair_ij_offsets'][sb0:sb1 + 1]
                        ploc_d = td['pair_loc']
                    err = fn_aux(
                        ctypes.cast(vj_xyz_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(aux_xyz_d.data.ptr, ctypes.c_void_p),
                        ctypes.c_int(1), ctypes.c_int(naux),
                        ctypes.byref(td['envs']), ctypes.c_int(shm_d),
                        ctypes.c_int(sb1 - sb0),
                        ctypes.c_int(ksh_blocks),
                        ctypes.cast(off_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(td['ksh_offsets'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(sp_idx_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(ploc_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(td['aux_xyz_loc'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(nsp_d.data.ptr, ctypes.c_void_p),
                        ctypes.c_double(omega),
                        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
                    if err != 0:
                        raise RuntimeError('contract_int3c2e_auxvec kernel failed')
                    partials.append((d, lo, hi, vj_xyz_d, aux_xyz_d, off_d, sp_idx_d, ploc_d))
            vj_xyz_out = np.empty(vj_xyz_size, dtype=np.float64)
            for d, lo, hi, vj_xyz_d, *_rest in partials:
                with cp.cuda.Device(d):
                    vj_xyz_out[lo:hi] = vj_xyz_d[lo:hi].get().astype(np.float64)
            vj = cp.zeros((1, nao, nao))
            _Rt_to_dm(mol, cp.asarray(vj_xyz_out), shl_pair_idx, pair_loc, int3c2e_envs, out=vj[0])
        else:
            aux_xyz = cp.empty(int(self.aux_xyz_loc[-1]))
            vj_xyz = cp.zeros((n_dm, vj_xyz_size))
            vj = cp.zeros((n_dm, nao, nao))
            stream = cp.cuda.get_current_stream()
            fn_aux = libvhf_md.contract_int3c2e_auxvec
            prefix = ()
            if self._radial and omega == 0:
                # One six-word descriptor per shell and a prefix sum for each
                # Hermite component. The native layout is checked at compile time.
                shells = cp.empty((auxmol.nbas, 6), dtype=np.float64)
                sums = cp.empty_like(aux_xyz)
                fn_aux = libvhf_md.sycl_contract_auxvec_radial
                if n_dm == 1 and n_devs == 1:
                    blocks = _radial_aux_blocks(self, shl_pair_offsets_h)
                    if blocks is not None:
                        pair_ij_offsets, ksh_offsets = blocks
                        sp_blocks = len(pair_ij_offsets) - 1
                        ksh_blocks = len(ksh_offsets) - 1
                prefix = (ctypes.c_void_p(shells.data.ptr), ctypes.c_void_p(sums.data.ptr))
            for i_dm in range(n_dm):
                libvhf_md.aux_to_Rt(
                    ctypes.cast(aux_xyz.data.ptr, ctypes.c_void_p),
                    ctypes.cast(auxvec[i_dm].data.ptr, ctypes.c_void_p),
                    ctypes.byref(int3c2e_envs),
                    ctypes.cast(aux_loc.data.ptr, ctypes.c_void_p),
                    ctypes.cast(aux_xyz_loc.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(auxmol.nbas),
                    ctypes.c_void_p(stream.ptr))
                err = fn_aux(*prefix,
                    ctypes.cast(vj_xyz[i_dm].data.ptr, ctypes.c_void_p),
                    ctypes.cast(aux_xyz.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(1), ctypes.c_int(naux),
                    ctypes.byref(int3c2e_envs), ctypes.c_int(shm_size),
                    ctypes.c_int(sp_blocks),
                    ctypes.c_int(ksh_blocks),
                    ctypes.cast(pair_ij_offsets.data.ptr, ctypes.c_void_p),
                    ctypes.cast(ksh_offsets.data.ptr, ctypes.c_void_p),
                    ctypes.cast(shl_pair_idx.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_loc.data.ptr, ctypes.c_void_p),
                    ctypes.cast(aux_xyz_loc.data.ptr, ctypes.c_void_p),
                    ctypes.cast(nsp_lookup.data.ptr, ctypes.c_void_p),
                    ctypes.c_double(omega),
                    ctypes.c_void_p(stream.ptr))
                if err != 0:
                    raise RuntimeError('contract_int3c2e_auxvec kernel failed')
                _Rt_to_dm(mol, vj_xyz[i_dm], shl_pair_idx, pair_loc, int3c2e_envs, out=vj[i_dm])
        log.timer_debug1('processing contract_int3c2e_auxvec', *t0)

        if auxvec_ndim == 1:
            vj = vj[0]
        return vj

    def ej_ip1(self, dm, auxvec, auxbasis_response=True):
        '''Exact FP64 McMurchie-Davidson nuclear gradient of 3-center Coulomb energy:
          ej[atm_i] += sum_{j,k} D_{ij} c_k (d/dR_i i, j | k)
          ej_aux[atm_k] += sum_{i,j} D_{ij} c_k (i, j | d/dR_k k)
        with the same 0.5-on-diagonal convention as sum_ejk_int3c2e_ip1 (caller scales by 2).
        '''
        if self.int3c2e_envs is None:
            self.build()
        mol = self.mol
        auxmol = self.auxmol
        naux = auxmol.ao_loc[-1]
        assert dm.ndim == 2 and dm.shape[0] == mol.nao and dm.shape[1] == mol.nao
        assert auxvec.ndim == 1 and len(auxvec) == naux
        dm = cp.ascontiguousarray(dm, dtype=np.float64)
        auxvec = cp.ascontiguousarray(auxvec, dtype=np.float64)

        tbl = self._get_gpu_tables()
        if not hasattr(self, 'pair_loc_p1'):
            ll1 = self._ll_all + 1
            xyz_p1 = (ll1 + 1) * (ll1 + 2) * (ll1 + 3) // 6
            self.pair_loc_p1 = np.cumsum(np.append(np.int32(0), xyz_p1.ravel()), dtype=np.int32)
        if 'pair_loc_p1' not in tbl:
            tbl['pair_loc_p1'] = cp.asarray(self.pair_loc_p1, dtype=np.int32)

        nsp_lookup, shm_size = tbl['nsp_aux_p1'], tbl['shm_aux_p1']
        shl_pair_idx = tbl['shl_pair_idx']
        pair_ij_offsets = tbl['pair_ij_offsets']
        ksh_offsets = tbl['ksh_offsets']
        aux_loc = tbl['aux_loc']
        aux_xyz_loc = tbl['aux_xyz_loc']
        pair_loc = tbl['pair_loc']
        pair_loc_p1 = tbl['pair_loc_p1']
        int3c2e_envs = tbl['envs']
        sp_blocks = len(self.shl_pair_offsets) - 1
        ksh_blocks = len(self.ksh_offsets) - 1
        omega = mol.omega
        vj_xyz_p1_size = int(self.pair_loc_p1[-1])
        dm_xyz_size = int(self.pair_loc[-1])
        npairs = len(self.shl_pair_idx)
        stream = cp.cuda.get_current_stream()

        aux_xyz = cp.empty(int(self.aux_xyz_loc[-1]), dtype=np.float64)
        err = libvhf_md.aux_to_Rt(
            ctypes.cast(aux_xyz.data.ptr, ctypes.c_void_p),
            ctypes.cast(auxvec.data.ptr, ctypes.c_void_p),
            ctypes.byref(int3c2e_envs),
            ctypes.cast(aux_loc.data.ptr, ctypes.c_void_p),
            ctypes.cast(aux_xyz_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(auxmol.nbas),
            ctypes.c_void_p(stream.ptr))
        if err != 0:
            raise RuntimeError('aux_to_Rt failed in ej_ip1')

        from gpu4pyscf.lib import multi_gpu
        n_devs = multi_gpu.num_devices
        if n_devs > 1 and sp_blocks >= n_devs:
            dm_xyz_0 = cp.empty(dm_xyz_size, dtype=np.float64) if auxbasis_response else None
            if auxbasis_response:
                _dm_to_Rt(mol, dm, shl_pair_idx, pair_loc, int3c2e_envs, out=dm_xyz_0)
            aux_xyz_h = aux_xyz.get()
            dm_xyz_h = dm_xyz_0.get() if dm_xyz_0 is not None else None
            del dm_xyz_0
            cdf = self._sp_block_cdf
            tot_w = float(cdf[-1]) if len(cdf) > 0 else 0.0
            if tot_w > 0:
                splits = [0] + [int(np.searchsorted(cdf, tot_w * i / n_devs)) for i in range(1, n_devs)] + [sp_blocks]
            else:
                splits = list(np.linspace(0, sp_blocks, n_devs + 1, dtype=int))
            partials = []
            for d in range(n_devs):
                sb0, sb1 = int(splits[d]), int(splits[d + 1])
                if sb1 <= sb0:
                    continue
                lo = int(self.pair_loc_p1[self.shl_pair_offsets[sb0]])
                hi = int(self.pair_loc_p1[self.shl_pair_offsets[sb1]])
                with cp.cuda.Device(d):
                    td = self._get_gpu_tables()
                    if 'pair_loc_p1' not in td:
                        td['pair_loc_p1'] = cp.asarray(self.pair_loc_p1, dtype=np.int32)
                    st = cp.cuda.get_current_stream()
                    aux_xyz_d = cp.asarray(aux_xyz_h)
                    vj_p1_d = cp.zeros(vj_xyz_p1_size, dtype=np.float64)
                    off_d = td['pair_ij_offsets'][sb0:sb1 + 1]
                    ej_aux_d = cp.zeros((auxmol.natm, 3), dtype=np.float64) if auxbasis_response else None
                    dm_xyz_d = cp.asarray(dm_xyz_h) if auxbasis_response else None
                    err = libvhf_md.contract_int3c2e_auxvec_p1_fused(
                        ctypes.cast(vj_p1_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(ej_aux_d.data.ptr, ctypes.c_void_p) if ej_aux_d is not None else ctypes.c_void_p(0),
                        ctypes.cast(dm_xyz_d.data.ptr, ctypes.c_void_p) if dm_xyz_d is not None else ctypes.c_void_p(0),
                        ctypes.cast(aux_xyz_d.data.ptr, ctypes.c_void_p),
                        ctypes.byref(td['envs']), ctypes.c_int(td['shm_aux_p1']),
                        ctypes.c_int(sb1 - sb0), ctypes.c_int(ksh_blocks),
                        ctypes.cast(off_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(td['ksh_offsets'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(td['shl_pair_idx'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(td['pair_loc'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(td['pair_loc_p1'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(td['aux_xyz_loc'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(td['nsp_aux_p1'].data.ptr, ctypes.c_void_p),
                        ctypes.c_double(omega),
                        ctypes.c_void_p(st.ptr))
                    if err != 0:
                        raise RuntimeError('contract_int3c2e_auxvec_p1_fused failed')
                    partials.append((d, lo, hi, vj_p1_d, ej_aux_d, aux_xyz_d, dm_xyz_d, off_d))
            vj_p1_h = np.empty(vj_xyz_p1_size, dtype=np.float64)
            ej_aux_sum = np.zeros((auxmol.natm, 3), dtype=np.float64) if auxbasis_response else None
            for d, lo, hi, vj_p1_d, ej_aux_d, *_rest in partials:
                with cp.cuda.Device(d):
                    vj_p1_h[lo:hi] = vj_p1_d[lo:hi].get()
                    if ej_aux_d is not None:
                        ej_aux_sum += ej_aux_d.get()
            vj_p1 = cp.asarray(vj_p1_h)
            ej_aux = cp.asarray(ej_aux_sum) if auxbasis_response else None
        else:
            vj_p1 = cp.zeros(vj_xyz_p1_size, dtype=np.float64)
            ej_aux = cp.zeros((auxmol.natm, 3), dtype=np.float64) if auxbasis_response else None
            dm_xyz = None
            if auxbasis_response:
                dm_xyz = cp.empty(dm_xyz_size, dtype=np.float64)
                _dm_to_Rt(mol, dm, shl_pair_idx, pair_loc, int3c2e_envs, out=dm_xyz)
            if not (auxbasis_response and _charge_gradient(
                    self, tbl, vj_p1, ej_aux, dm_xyz, aux_xyz, stream)):
                err = libvhf_md.contract_int3c2e_auxvec_p1_fused(
                    ctypes.cast(vj_p1.data.ptr, ctypes.c_void_p),
                    ctypes.cast(ej_aux.data.ptr, ctypes.c_void_p) if ej_aux is not None else ctypes.c_void_p(0),
                    ctypes.cast(dm_xyz.data.ptr, ctypes.c_void_p) if dm_xyz is not None else ctypes.c_void_p(0),
                    ctypes.cast(aux_xyz.data.ptr, ctypes.c_void_p),
                    ctypes.byref(int3c2e_envs), ctypes.c_int(shm_size),
                    ctypes.c_int(sp_blocks), ctypes.c_int(ksh_blocks),
                    ctypes.cast(pair_ij_offsets.data.ptr, ctypes.c_void_p),
                    ctypes.cast(ksh_offsets.data.ptr, ctypes.c_void_p),
                    ctypes.cast(shl_pair_idx.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_loc.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_loc_p1.data.ptr, ctypes.c_void_p),
                    ctypes.cast(aux_xyz_loc.data.ptr, ctypes.c_void_p),
                    ctypes.cast(nsp_lookup.data.ptr, ctypes.c_void_p),
                    ctypes.c_double(omega),
                    ctypes.c_void_p(stream.ptr))
                if err != 0:
                    raise RuntimeError('contract_int3c2e_auxvec_p1_fused failed')

        ej = cp.zeros((mol.natm, 3), dtype=np.float64)
        ao_loc_gpu = cp.asarray(mol.ao_loc, dtype=np.int32)
        err = libvhf_md.vj_xyz_to_ej(
            ctypes.cast(ej.data.ptr, ctypes.c_void_p),
            ctypes.cast(dm.data.ptr, ctypes.c_void_p),
            ctypes.cast(vj_p1.data.ptr, ctypes.c_void_p),
            ctypes.byref(int3c2e_envs),
            ctypes.cast(shl_pair_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(pair_loc_p1.data.ptr, ctypes.c_void_p),
            ctypes.c_int(npairs),
            ctypes.cast(ao_loc_gpu.data.ptr, ctypes.c_void_p),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('vj_xyz_to_ej failed')
        return ej, ej_aux

def _md_shm_kb(env_name, default_kb):
    if 'GPU4PYSCF_MD_SHM_KB' in os.environ:
        return int(os.environ['GPU4PYSCF_MD_SHM_KB'])
    return int(os.environ.get(env_name, str(default_kb)))

def _md_shm_size(shm_kb=None):
    if getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        kb = int(shm_kb) if shm_kb is not None else _md_shm_kb('GPU4PYSCF_MD_DM_SHM_KB', 48)
        return kb * 1024
    return SHM_SIZE

def _int3c2e_dm_scheme():
    li = np.arange(LMAX*2+1)
    lk = np.arange(L_AUX_MAX+1)
    order = li[:,None] + lk
    nf3ijkl = (order + 1) * (order + 2) * (order + 3) // 6
    Rt_swap_size = np.array([42, 42, 42, 42, 42, 42, 30])
    Rt_stride = (nf3ijkl + Rt_swap_size-1) // Rt_swap_size
    nsp_max = THREADS // Rt_stride

    unit = order+1 + nf3ijkl
    # On PVC (128 KB SLM/Xe-core), contract_int3c2e uses 8.7 KB static SLM, so
    # 48 KB dynamic SLM keeps total < 64 KB for 2 WGs/Xe-core (1.67x faster than 96 KB).
    nsp_per_block = _md_shm_size(_md_shm_kb('GPU4PYSCF_MD_DM_SHM_KB', 48)) // (unit*8)
    nsp_per_block = np.where(nsp_per_block < nsp_max, nsp_per_block, nsp_max)
    nsp_per_block = _nearest_power2(nsp_per_block)
    nsp_per_block[nsp_per_block>THREADS] = THREADS

    shm_size = int((nsp_per_block * unit).max() * 8)
    nsp_lookup = cp.asarray(nsp_per_block, dtype=np.int32)
    return nsp_lookup, shm_size

def _int3c2e_auxvec_scheme(shm_kb=None):
    li = np.arange(LMAX*2+1)
    lk = np.arange(L_AUX_MAX+1)
    nf3k = (L_AUX_MAX+1)*(L_AUX_MAX+2)*(L_AUX_MAX+3)//6
    order = li[:,None] + lk
    nf3ijkl = (order + 1) * (order + 2) * (order + 3) // 6
    Rt_swap_size = np.array([35, 35, 35, 35, 35, 21, 21])
    Rt_stride = (nf3ijkl + Rt_swap_size-1) // Rt_swap_size
    nfij = (li + 1) * (li + 2) * (li + 3) // 6
    IJ_SIZE = np.array([35, 21, 15, 11, 8, 8, 8])
    Rt_stride_min = (nfij[:,None] + IJ_SIZE-1) // IJ_SIZE
    Rt_stride = np.where(Rt_stride > Rt_stride_min, Rt_stride, Rt_stride_min)

    nsp_max = THREADS // Rt_stride
    unit = order+1 + nf3ijkl #+ order * (order + 1) * (order + 2) // 6
    # contract_auxvec uses only 256 B static SLM, so 62 KB fits 2 WGs/Xe-core (< 64 KB)
    # on PVC (1.81x faster than 96 KB); ej_ip1 uses 8.4 KB static SLM so passes shm_kb=48.
    kb = shm_kb if shm_kb is not None else _md_shm_kb('GPU4PYSCF_MD_AUX_SHM_KB', 62)
    shm_size = _md_shm_size(kb) - nf3k * 8
    nsp_per_block = shm_size // (unit*8)
    nsp_per_block = np.where(nsp_per_block < nsp_max, nsp_per_block, nsp_max)
    nsp_per_block = _nearest_power2(nsp_per_block)
    nsp_per_block[nsp_per_block>THREADS] = THREADS

    shm_size = int(((nsp_per_block * unit).max() + nf3k) * 8)
    nsp_lookup = asarray(nsp_per_block, dtype=np.int32)
    return nsp_lookup, shm_size
