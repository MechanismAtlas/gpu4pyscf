# Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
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

import os
import ctypes
import numpy as np
import cupy as cp
from pyscf import lib
from gpu4pyscf.lib.rys import _get_rys_table
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.utils import splits_by_blocksize
from gpu4pyscf.lib.cupy_helper import (
    contract, ndarray, get_avail_mem, fill_symmetric)
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.grad import uhf as uhf_grad
from gpu4pyscf.df.grad.rhf import (
    int3c2e_scheme, _factorize_dm, _gen_metric_solver, _exchange_gradient_kernel)
from gpu4pyscf.df.int3c2e_bdiv import (
    _split_l_ctr_pattern, argsort_aux, get_ao_pair_loc, int2c2e_ip1_per_atom,
    Int3c2eOpt, int2c2e)
from gpu4pyscf.df import df_jk
from gpu4pyscf.gto.mole import SortedMole
from gpu4pyscf.scf.jk import _check_rsh_factors

__all__ = ['Gradients']

def _dm_oo_from_cderi_uhf(dfobj, dm, hermi, aux_sorting_grad, verbose=None):
    '''Compute UHF dm_oo[spin, u, i, j] directly from SCF-cached cderi.'''
    log = logger.new_logger(dfobj.mol, verbose)
    t0 = log.init_timer()
    dm_l, dm_r = df_jk.factorize_dm(dm, hermi)
    if dm_r is None:
        dm_r = dm_l
    nao, nocc = dm_l.shape[1:]
    n_devs = multi_gpu.num_devices
    dm_l_h = dm_l.get() if n_devs > 1 else None
    dm_r_h = dm_r.get() if (n_devs > 1 and dm_r is not dm_l) else None

    for _attr in ('_jk_buf_by_dev', '_stf32_lo_by_dev', '_sfp16_rhok_by_dev', '_occ_rik_buf_by_dev'):
        if hasattr(dfobj, _attr):
            setattr(dfobj, _attr, None)
    orig_comp_dt = getattr(dfobj, 'cderi_compute_dtype', None)
    _full_prec = bool(
        getattr(dfobj, '_full_precision_gradient', False) or
        getattr(dfobj, '_fp64_exchange_fit', False) or
        orig_comp_dt == np.float64
    )
    _raw0 = dfobj._cderi[0].dtype
    if not _full_prec and _raw0 in (np.float32, np.int16):
        dfobj.cderi_compute_dtype = np.float32

    def proc():
        dev_id = cp.cuda.Device().id
        cderi_sparse = dfobj._cderi[dev_id]
        naux_slice = cderi_sparse.shape[0]
        if naux_slice == 0:
            return np.empty((2, 0, nocc, nocc), dtype=np.float64)
        _raw_dt = cderi_sparse.dtype
        cderi_dt = np.dtype(np.float64 if _full_prec else (np.float32 if _raw_dt in (np.float32, np.int16) else np.float64))
        fl = cp.asarray(dm_l_h if dm_l_h is not None else dm_l, dtype=cderi_dt, order='C')
        fr = fl if dm_r is dm_l else cp.asarray(
            dm_r_h if dm_r_h is not None else dm_r, dtype=cderi_dt, order='C')
        _use_bmo_sfp16 = (
            not _full_prec and
            _raw_dt in (np.float32, np.int16) and
            isinstance(cderi_sparse, cp.ndarray) and
            getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
            os.environ.get('GPU4PYSCF_K_SPLIT_FP16', '1') == '1'
        )
        _use_bmo_stf32 = (
            not _full_prec and
            not _use_bmo_sfp16 and
            _raw_dt in (np.float32, np.int16) and
            isinstance(cderi_sparse, cp.ndarray) and
            getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
            os.environ.get('GPU4PYSCF_K_SPLIT_TF32', '1') == '1'
        )
        _loop_entry = getattr(dfobj, '_loop_work_fp16_by_dev' if _use_bmo_sfp16 else '_loop_work_by_dev', None)
        if _loop_entry is not None and dev_id in _loop_entry and (_use_bmo_sfp16 or _loop_entry[dev_id][0].dtype == cderi_dt):
            blksize = _loop_entry[dev_id][0].shape[2]
        else:
            blksize = min(dfobj.get_blksize(mem_fraction=0.30), 64 if cderi_dt == np.float32 else 128)
        buf = cp.empty((nao, blksize, nocc), dtype=cderi_dt)
        b_mo = cp.empty((2, naux_slice, nocc, nocc), dtype=cderi_dt)
        p0 = 0
        if _use_bmo_sfp16:
            from gpu4pyscf.lib.dpnp_helper import (
                split_to_fp16_pair as _split_fp16,
                fp16_pow2_scale as _fp16_scale,
                cderi_fp16_scale as _cderi_fp16_scale,
            )
            s_c = _cderi_fp16_scale(dfobj, dev_id)
            fr_hi_lo = []
            for s in range(2):
                fr_s = cp.ascontiguousarray(fr[s], dtype=np.float32)
                s_fr = _fp16_scale(float(cp.max(cp.abs(fr_s))))
                fh = cp.empty(fr_s.shape, dtype=np.uint16)
                fl_s = cp.empty(fr_s.shape, dtype=np.uint16)
                _split_fp16(fr_s, fh, fl_s, pre_scale=s_fr)
                fr_hi_lo.append((fh, fl_s, s_fr))
            mkl = cp.cuda.cublas._onemkl()
            for (c_hi, c_lo), _ in dfobj.loop(blksize=blksize, unpack=True, unpack_fp16_pair=True, fp16_scale=s_c):
                nL = c_hi.shape[2]
                p1 = p0 + nL
                n_iL = nao * nL
                tmp = ndarray((nao, nL, nocc), dtype=np.float32, buffer=buf)
                c_hi_p = int(c_hi.data.ptr)
                c_lo_p = int(c_lo.data.ptr)
                t_p = int(tmp.data.ptr)
                for s in range(2):
                    fh, fl_s, s_fr = fr_hi_lo[s]
                    fh_p = int(fh.data.ptr)
                    fl_p = int(fl_s.data.ptr)
                    a0 = 1.0 / (s_c * s_fr)
                    a1 = a0 / 1024.0
                    mkl.onemkl_hgemm_f32(0, 1, nocc, n_iL, nao, a0, fh_p, nocc, c_hi_p, n_iL, 0.0, t_p, nocc)
                    mkl.onemkl_hgemm_f32(0, 1, nocc, n_iL, nao, a1, fl_p, nocc, c_hi_p, n_iL, 1.0, t_p, nocc)
                    mkl.onemkl_hgemm_f32(0, 1, nocc, n_iL, nao, a1, fh_p, nocc, c_lo_p, n_iL, 1.0, t_p, nocc)
                    contract('iLk,il->Lkl', tmp, fl[s], out=b_mo[s, p0:p1])
                p0 = p1
        elif _use_bmo_stf32:
            from gpu4pyscf.lib.dpnp_helper import split_to_tf32_pair as _split_tf32
            fr_hi_lo = []
            for s in range(2):
                fr_s = cp.ascontiguousarray(fr[s], dtype=np.float32)
                fh = cp.empty_like(fr_s)
                fl_s = cp.empty_like(fr_s)
                _split_tf32(fr_s, fh, fl_s)
                fr_hi_lo.append((fh, fl_s))
            mkl = cp.cuda.cublas._onemkl()
            for (c_hi, c_lo), _ in dfobj.loop(blksize=blksize, unpack=True, unpack_tf32_pair=True):
                nL = c_hi.shape[2]
                p1 = p0 + nL
                n_iL = nao * nL
                tmp = ndarray((nao, nL, nocc), dtype=np.float32, buffer=buf)
                c_hi_p = int(c_hi.data.ptr)
                c_lo_p = int(c_lo.data.ptr)
                t_p = int(tmp.data.ptr)
                for s in range(2):
                    fh, fl_s = fr_hi_lo[s]
                    fh_p = int(fh.data.ptr)
                    fl_p = int(fl_s.data.ptr)
                    mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fh_p, nocc, c_hi_p, n_iL, 0.0, t_p, nocc, 1)
                    mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fl_p, nocc, c_hi_p, n_iL, 1.0, t_p, nocc, 1)
                    mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fh_p, nocc, c_lo_p, n_iL, 1.0, t_p, nocc, 1)
                    contract('iLk,il->Lkl', tmp, fl[s], out=b_mo[s, p0:p1])
                p0 = p1
        else:
            for cderi, _ in dfobj.loop(blksize=blksize, unpack=True):
                nL = len(cderi)
                p1 = p0 + nL
                cderi_jiL = cderi.transpose(1, 2, 0)
                tmp = ndarray((nao, nL, nocc), dtype=cderi_dt, buffer=buf)
                for s in range(2):
                    contract('jiL,jk->iLk', cderi_jiL, fr[s], out=tmp)
                    contract('iLk,il->Lkl', tmp, fl[s], out=b_mo[s, p0:p1])
                p0 = p1
        return b_mo.get().astype(np.float64)

    try:
        b_mo_dev_parts = multi_gpu.run(proc, non_blocking=True)
    finally:
        dfobj.cderi_compute_dtype = orig_comp_dt
    b_mo_parts = []
    for d, part in enumerate(b_mo_dev_parts):
        if isinstance(part, np.ndarray):
            b_mo_parts.append(part)
        else:
            with cp.cuda.Device(d):
                b_mo_parts.append(part.get())
    b_mo_full = np.concatenate(b_mo_parts, axis=1)  # (2, naux_sph, nocc, nocc)
    # Record exact UHF/UKS exchange energy E_K = -0.5 * sum_s ||b_mo[s]||_F^2
    if dm_r is dm_l and not hasattr(dm, 'symmetrize'):
        dfobj._last_grad_ek = -0.5 * float(np.sum(b_mo_full * b_mo_full))

    df_sort = dfobj._aux_sorting
    aux_coef_df = dfobj._aux_coef_host
    if isinstance(df_sort, slice):
        aux_coef_unsorted = aux_coef_df
    else:
        aux_coef_unsorted = aux_coef_df[df_sort]
    naux_sorted = aux_coef_unsorted.shape[0]
    aux_coef_grad = np.empty_like(aux_coef_unsorted)
    aux_coef_grad[aux_sorting_grad] = aux_coef_unsorted
    aux_coef_gpu = cp.asarray(aux_coef_grad, order='C')

    dm_oo = cp.empty((2, naux_sorted, nocc, nocc), dtype=np.float64)
    for s in range(2):
        b_2d = cp.asarray(b_mo_full[s].reshape(b_mo_full.shape[1], nocc * nocc), order='C')
        aux_coef_gpu.dot(b_2d, out=dm_oo[s].reshape(naux_sorted, nocc * nocc))
    t0 = log.timer_debug1('uhf dm_oo from cached cderi', *t0)
    return dm_oo


def _gradient_blocks(available, naux, npair, nao, nocc, sycl):
    """Bound concurrent FP64 panels and keep space for both spin channels."""
    batch = max(1, min(naux, int(available * .5 / (npair * 8))))
    block = max(1, int(available * .4 / (nao * nao * 2 * 8)) // 8 * 8)
    if sycl:
        # USM allocations for the compressed tensor, dense matrix, spin
        # contractions and the gather overlap in time. Avoid growing any
        # single workspace to several GiB on a lightly loaded tile.
        batch = min(batch, max(1, (2**30 - 1) // (8 * npair)))
        cap = 2**29 // (8 * nao * max(nao, 2 * nocc))
        block = min(block, max(1, cap // 8 * 8))
    return batch, min(batch, block)


def _jk_energy_per_atom(int3c2e_opt, dm, j_factor=1, k_factor=1, hermi=0,
                        auxbasis_response=True, verbose=None,
                        omega=None, lr_factor=None, sr_factor=None,
                        dfobj_cache=None, dm_tol=None, dfobj_j=None):
    '''
    Computes the first-order derivatives of the energy contributions from
    J and K terms per atom.
    '''
    assert dm.ndim == 3
    if hermi == 2:
        j_factor = 0
    if k_factor == 0:
        from gpu4pyscf.df.grad.rhf import _j_energy_per_atom
        assert omega is None or omega == 0
        return _j_energy_per_atom(int3c2e_opt, dm[0]+dm[1], hermi,
                                  auxbasis_response, verbose, dfobj_j=dfobj_j) * j_factor

    if j_factor != 0 and (omega is not None and omega != 0):
        raise RuntimeError(
            'Cannot compute J contributions with range-separated Coulomb operator.')

    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    dm_factor_l, dm_factor_r = _factorize_dm(mol, dm, hermi)
    nao, nocc = dm_factor_l.shape[1:]
    log.debug1('dm_factor shape %s', dm_factor_l.shape)

    pair_addresses = int3c2e_opt.pair_and_diag_indices(
        cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    nao_pair = len(pair_addresses)
    naux = auxmol.nao

    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    mem_free = get_avail_mem(exclude_memory_pool=True)
    mem_avail = mem_free - 2*naux*nocc**2*8 - nao**2*8
    sycl = getattr(cp, '__gpu4pyscf_cupy_facade__', False)
    batch_size, blksize = _gradient_blocks(mem_avail, naux, nao_pair, nao, nocc, sycl)

    l_ctr_aux_offsets_pre = np.append(0, np.cumsum(auxmol.l_ctr_counts))
    l_ctr_aux_offsets_pre, uniq_l_ctr_aux_pre = _split_l_ctr_pattern(
        l_ctr_aux_offsets_pre, auxmol.uniq_l_ctr, batch_size)
    aux_sorting_pre = argsort_aux(l_ctr_aux_offsets_pre, uniq_l_ctr_aux_pre)

    can_reuse_cderi = (
        dfobj_cache is not None and
        getattr(dfobj_cache, '_cderi', None) is not None and
        getattr(dfobj_cache, '_aux_coef_host', None) is not None and
        dfobj_cache._aux_coef_host.shape[0] == naux
    )
    if can_reuse_cderi:
        dm_oo = _dm_oo_from_cderi_uhf(dfobj_cache, dm, hermi, aux_sorting_pre, verbose=log)
        aux_sorting = aux_sorting_pre
        if j_factor != 0:
            auxvec = dm_oo.trace(axis1=2, axis2=3).sum(axis=0)
        if get_avail_mem(exclude_memory_pool=True) < 16e9:
            dfobj_cache._cderi = None
            dfobj_cache._aux_coef_device = None
            cp.get_default_memory_pool().free_all_blocks()
    else:
        eval_j3c, aux_sorting, _, aux_offsets = int3c2e_opt.int3c2e_evaluator(
            aux_batch_size=batch_size, reorder_aux=True, cart=True,
            omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
        batch_size = min(batch_size, int((aux_offsets[1:]-aux_offsets[:-1]).max()))
        aux_batches = len(aux_offsets) - 1

        blksize = min(batch_size, blksize)
        log.debug1('%.3f GB free memory. nao_pair=%d naux=%d batch_size=%d blksize=%d',
                   mem_free*1e-9, nao_pair, naux, batch_size, blksize)

        aux0 = aux1 = 0
        j3c_full = cp.zeros((nao, nao, blksize))
        buf = cp.empty((batch_size, nao_pair))
        buf1 = cp.empty((blksize, nocc, nao))
        j3c_oo = cp.empty((2, naux, nocc, nocc))
        pair_addr_i32 = cp.asarray(pair_addresses, dtype=np.int32)
        for kbatch in range(aux_batches):
            compressed = eval_j3c(aux_batch_id=kbatch, out=buf)
            naux_in_batch = compressed.shape[1]
            for k0, k1 in lib.prange(0, naux_in_batch, blksize):
                dk = k1 - k0
                aux0, aux1 = aux1, aux1 + dk
                j3c = j3c_full[:,:,:dk]
                fill_symmetric(compressed, pair_addr_i32, nao, k0, k1, out=j3c)
                tmp = ndarray((nao, dk, nocc), buffer=buf1)
                contract('pqr,pi->qri', j3c, dm_factor_r[0], out=tmp)
                contract('qri,qj->rij', tmp, dm_factor_l[0], out=j3c_oo[0,aux0:aux1])
                contract('pqr,pi->qri', j3c, dm_factor_r[1], out=tmp)
                contract('qri,qj->rij', tmp, dm_factor_l[1], out=j3c_oo[1,aux0:aux1])
        j3c_full = buf = buf1 = eval_j3c = j3c = tmp = compressed = None
        t0 = log.timer_debug1('contract dm', *t0)

        aux_coeff = cp.asarray(auxmol.ctr_coeff)
        aux_coeff, tmp = cp.empty_like(aux_coeff), aux_coeff
        aux_coeff[aux_sorting] = tmp
        tmp = None

        j2c = int2c2e(auxmol, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
        if mol.omega <= 0 and not auxmol.mol.cart:
            metric_solve = _gen_metric_solver(j2c, 'CD')
        else:
            metric_solve = _gen_metric_solver(j2c, 'ED')
        j2c = None

        dm_oo = j3c_oo
        j3c_oo = j3c_oo.reshape(2, naux, nocc**2)
        pair_blksize = min(nocc**2, int(mem_avail*.4/(naux*4*8)))
        assert pair_blksize > 0
        buf = cp.empty((aux_coeff.shape[1], pair_blksize), order='F')
        for spin in range(2):
            for p0, p1 in lib.prange(0, nocc**2, pair_blksize):
                tmp = buf[:,:p1-p0]
                contract('uv,up->vp', aux_coeff, j3c_oo[spin,:,p0:p1], out=tmp)
                tmp = metric_solve(tmp, overwrite=True)
                contract('uv,vp->up', aux_coeff, tmp, out=j3c_oo[spin,:,p0:p1])
        metric_solve = j3c_oo = aux_coeff = buf = tmp = None
        if j_factor != 0:
            auxvec = dm_oo.trace(axis1=2, axis2=3).sum(axis=0)

    # contract the derivatives and the pseudo DM/rho
    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
        gout_width=54, deriv=(1,0,0))
    gout_stride = cp.asarray(gout_stride, dtype=np.int32)
    lmax = mol.uniq_l_ctr[:,0].max()
    laux = auxmol.uniq_l_ctr[:,0].max()
    shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()

    pair_batch_size = np.minimum(nsp_per_block[0]*4,
                                 np.maximum(nsp_per_block[0]//4, 16))
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
        int3c2e_opt.bas_ij_cache, pair_batch_size)
    ao_pair_loc = get_ao_pair_loc(mol.uniq_l_ctr[:,0], int3c2e_opt.bas_ij_cache)
    aux_loc = auxmol.ao_loc

    l_ctr_aux_offsets = np.append(0, np.cumsum(auxmol.l_ctr_counts))
    l_ctr_aux_offsets, uniq_l_ctr_aux = _split_l_ctr_pattern(
        l_ctr_aux_offsets, auxmol.uniq_l_ctr, batch_size)
    ksh_offsets_cpu = l_ctr_aux_offsets
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)
    aux_offsets = aux_loc[ksh_offsets_cpu]
    aux_batches = len(aux_offsets) - 1

    if j_factor != 0:
        dm = mol.apply_C_mat_CT(dm[0]+dm[1])

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    rys = _get_rys_table(lmax + (laux + 1) // 2 + 1, omega, lr_factor, sr_factor)
    kern = _exchange_gradient_kernel(dm_tol)
    aux0 = aux1 = 0
    # Combining spin and occupied axes into a contiguous contraction
    # dimension lets oneMKL accumulate into dm_tensor directly. Otherwise
    # einsum can allocate a second (nao,nao,dk) temporary on every block.
    packed_right = None
    if sycl:
        packed_right = cp.ascontiguousarray(dm_factor_r.transpose(1, 0, 2))
    buf = cp.empty((nao_pair*batch_size))
    buf1 = cp.empty((blksize, nao, nao))
    # Non-Hermitian densities also use this buffer for an AO-sized transpose.
    buf2 = cp.empty(blksize*nao*(2*nocc if hermi == 1 else max(2*nocc, nao)))
    ejk = cp.zeros((mol.natm, 3))
    ejk_aux = cp.zeros((mol.natm, 3))
    aux_splits = splits_by_blocksize(aux_offsets, batch_size)
    for kbatch, kend in zip(aux_splits[:-1], aux_splits[1:]):
        naux_in_batch = aux_offsets[kend] - aux_offsets[kbatch]
        aux_ao_offset = aux_loc[ksh_offsets_cpu[kbatch]]
        compressed = ndarray((nao_pair, naux_in_batch), buffer=buf)
        for k0, k1 in lib.prange(0, naux_in_batch, blksize):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            dm_tensor = ndarray((nao,nao,dk), buffer=buf1)
            tmp = ndarray((2,nocc,nao,dk), buffer=buf2)
            beta = 0
            if j_factor != 0:
                cp.multiply(dm[:,:,None], auxvec[aux0:aux1], out=dm_tensor)
                beta = j_factor
            contract('nrji,nqj->niqr', dm_oo[:,aux0:aux1], dm_factor_l, out=tmp)
            if packed_right is None:
                contract('niqr,npi->pqr', tmp, dm_factor_r, -k_factor, beta, out=dm_tensor)
            else:
                contract('pni,niqr->pqr', packed_right, tmp, -k_factor, beta, out=dm_tensor)
            if hermi == 1:
                cp.take(dm_tensor.reshape(-1,dk), pair_addresses, axis=0,
                        out=compressed[:,k0:k1])
            else:
                dm_tensor1 = ndarray((nao,nao,dk), buffer=buf2)
                dm_tensor1[:] = dm_tensor.transpose(1,0,2)
                dm_tensor1[:] += dm_tensor
                cp.take(dm_tensor1.reshape(-1,dk), pair_addresses, axis=0,
                        out=compressed[:,k0:k1])
        err = kern(
            ctypes.cast(ejk.data.ptr, ctypes.c_void_p),
            ctypes.cast(ejk_aux.data.ptr, ctypes.c_void_p),
            ctypes.cast(compressed.data.ptr, ctypes.c_void_p),
            lib.c_null_ptr(),
            ctypes.c_int(1),
            ctypes.byref(int3c2e_envs), ctypes.byref(rys),
            ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1),
            ctypes.c_int(kend-kbatch),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets_gpu[kbatch:].data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(aux_ao_offset),
            ctypes.c_int(nao), ctypes.c_int(nao_pair),
            ctypes.c_int(naux_in_batch), ctypes.c_int(mol.natm),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('int3c2e_ejk_ip1 failed')
    buf = buf1 = buf2 = compressed = dm_tensor = dm_tensor1 = tmp = None
    if hermi == 1:
        ejk *= 2
        ejk_aux *= 2
    t0 = log.timer_debug1('contract int3c2e_ejk_ip1', *t0)

    if auxbasis_response:
        # (d/dX P|Q) contributions — loop over spin channels with zero-copy
        # 2D GEMM instead of a 4D einsum transpose copy that OOMs at nao >= 4000.
        naux = dm_oo.shape[1]
        if j_factor == 0:
            dm_aux = cp.zeros((naux, naux), dtype=dm_oo.dtype)
        else:
            dm_aux = (auxvec[:, None] * auxvec) * j_factor
        for s in range(dm_oo.shape[0]):
            if dm_factor_l is dm_factor_r:
                m = dm_oo[s].reshape(naux, -1)
                dm_aux += (-k_factor) * (m @ m.T)
            else:
                ml = dm_oo[s].reshape(naux, -1)
                mr = dm_oo[s].transpose(0, 2, 1).reshape(naux, -1)
                dm_aux += (-k_factor) * (ml @ mr.T)
        dm_aux = dm_aux[aux_sorting[:,None], aux_sorting]
        ejk_aux -= cp.asarray(
            int2c2e_ip1_per_atom(auxmol, dm_aux, omega, lr_factor, sr_factor))
        t0 = log.timer_debug1('contract int2c2e_ip1', *t0)
        ejk += ejk_aux

    ejk = ejk.get()
    return ejk

class Gradients(uhf_grad.Gradients):
    '''Unrestricted density-fitting Hartree-Fock gradients'''

    _keys = {'with_df', 'auxbasis_response'}

    auxbasis_response = True

    def check_sanity(self):
        assert isinstance(self.base, df_jk._DFHF)

    def energy_ee(self, mol, dm):
        return self.jk_energy_per_atom(dm, hermi=1)

    def jk_energy_per_atom(self, dm=None, j_factor=1, k_factor=1, *,
                           omega=None, lr_factor=None, sr_factor=None,
                           hermi=0, verbose=None):
        '''
        Computes the first-order derivatives of the energy per atom for
        j_factor * J_derivatives - k_factor * K_derivatives
        '''
        mf = self.base
        if dm is None: dm = mf.make_rdm1()
        if getattr(mf, 'only_dfj', False) and k_factor != 0:
            # Exchange is exact in the SCF, so its gradient must be exact too.
            ejk = uhf_grad.Gradients.jk_energy_per_atom(
                self, dm, 0, k_factor, omega=omega, lr_factor=lr_factor,
                sr_factor=sr_factor, hermi=hermi, verbose=verbose)
            if j_factor != 0:
                ejk = ejk + self.jk_energy_per_atom(
                    dm, j_factor, 0, hermi=hermi, verbose=verbose)
            return ejk
        mol = mf.with_df.mol
        if j_factor != 0 and k_factor != 0 and getattr(mf.with_df, 'j_auxbasis', None) is not None:
            ej = self.jk_energy_per_atom(dm, j_factor, 0, hermi=hermi, verbose=verbose)
            ek = self.jk_energy_per_atom(
                dm, 0, k_factor, omega=omega, lr_factor=lr_factor,
                sr_factor=sr_factor, hermi=hermi, verbose=verbose)
            return ej + ek
        if k_factor == 0 and getattr(mf.with_df, 'j_auxbasis', None) is not None:
            auxmol = getattr(mf.with_df, '_j_auxmol', None)
            if auxmol is None:
                from pyscf.df import addons as df_addons
                auxmol = df_addons.make_auxmol(mol, mf.with_df.j_auxbasis)
            df_cache = None
        else:
            df_cache = None
            if k_factor != 0:
                if omega is None or omega == 0:
                    if getattr(mf.with_df, '_cderi', None) is not None:
                        df_cache = mf.with_df
                else:
                    om_n, lr_n, sr_n = _check_rsh_factors(mol, omega, lr_factor, sr_factor)
                    lr_s = "%.6f" % lr_n if lr_n is not None else "None"
                    sr_s = "%.6f" % sr_n if sr_n is not None else "None"
                    key = 'omega_%.6f_lr_factor_%s_sr_factor_%s' % (om_n, lr_s, sr_s)
                    cand = getattr(mf.with_df, '_rsh_df', {}).get(key)
                    if cand is not None and getattr(cand, '_cderi', None) is not None:
                        df_cache = cand
            auxmol = (df_cache.auxmol if df_cache is not None else mf.with_df.auxmol)
            if auxmol is None:
                from pyscf.df import addons as df_addons
                auxmol = df_addons.make_auxmol(mol, mf.with_df.auxbasis)
            if df_cache is None and k_factor != 0:
                mf.with_df.reset() # Release GPU memory only when no cache will be reused
        grad_cutoff = getattr(mf.with_df, 'int3c2e_cutoff', 1e-14)
        # The Coulomb gradient uses the spin sum. Share the full-Coulomb
        # pair list with the mixed exchange derivative as in restricted DF.
        fixed = getattr(mf.with_df, '_fixed_geometry', False)
        int3c2e_opt = None
        if fixed and (not omega or (lr_factor is not None and lr_factor > 0)):
            int3c2e_opt = mf.with_df._fixed_geometry_intopt(mol, auxmol, grad_cutoff)
        if int3c2e_opt is None:
            with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
                sorted_mol = SortedMole.from_mol(mol, decontract=True)
                int3c2e_opt = Int3c2eOpt(sorted_mol, auxmol).build(cutoff=grad_cutoff)
        return _jk_energy_per_atom(
            int3c2e_opt, dm, j_factor, k_factor, hermi=hermi,
            auxbasis_response=self.auxbasis_response, verbose=verbose,
            omega=omega, lr_factor=lr_factor, sr_factor=sr_factor,
            dfobj_j=mf.with_df if fixed and k_factor == 0 else None,
            dfobj_cache=df_cache, dm_tol=getattr(self, '_kgrad_dm_tol', None))

Grad = Gradients
