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

import ctypes
from functools import partial
import os
import numpy as np
import cupy as cp
from cupyx.scipy.linalg import solve_triangular
from pyscf import lib
from gpu4pyscf.lib.rys import _get_rys_table, _MIXED
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.utils import splits_by_blocksize
from gpu4pyscf.lib.cupy_helper import (
    contract, ndarray, cholesky, eigh, transpose_sum, get_avail_mem,
    fill_symmetric)
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.grad import rhf as rhf_grad
from gpu4pyscf.df.int3c2e_bdiv import (
    _split_l_ctr_pattern, argsort_aux, get_ao_pair_loc,
    int2c2e_ip1_per_atom, int3c2e_scheme,
    libvhf_rys, Int3c2eOpt, int2c2e)
from gpu4pyscf.df import df
from gpu4pyscf.df.df_jk import factorize_dm
from gpu4pyscf.gto.mole import SortedMole, _split_l_ctr_groups
from gpu4pyscf.scf.jk import _check_rsh_factors

__all__ = ['Gradients']

def _gen_metric_solver(int2c, decompose_j2c='CD', lindep=df.LINEAR_DEP_THR):
    ''' generate a solver to solve Ax = b, RHS must be in (n,....) '''
    if decompose_j2c.upper() == 'CD':
        try:
            j2c = cholesky(int2c)
            def j2c_solver(b, overwrite=False):
                b_ = b.reshape(j2c.shape[0], -1)
                y = solve_triangular(j2c, b_, lower=True, overwrite_b=overwrite)
                x = solve_triangular(j2c.conj().T, y, lower=False, overwrite_b=overwrite)
                return cp.asarray(x.reshape(b.shape), order='A')
            return j2c_solver
        except RuntimeError:
            pass

    w, v = eigh(int2c)
    mask = w > lindep
    inv_w = 1 / w[mask]
    v1 = v[:,mask]
    def j2c_solver(b, overwrite=False): # noqa: F811
        b_2d = b.reshape(int2c.shape[0],-1)
        x = v1.conj().T @ b_2d
        x *= inv_w[:,None]
        out = b_2d if overwrite else None
        x = cp.matmul(v1, x, out=out)
        return x.reshape(b.shape)
    return j2c_solver

def _b_mo_from_cderi(dfobj, dm, hermi, verbose=None, *, rotations=None):
    '''Compute b_mo_full[R, i, j] = (B_R . C_r . C_l) directly from the SCF-cached
    cderi tensor across all devices in FP32 (when cderi is float32/int16) or FP64.'''
    log = logger.new_logger(dfobj.mol, verbose)
    t0 = log.init_timer()
    dm_l, dm_r = factorize_dm(dm, hermi)
    if dm_r is None:
        dm_r = dm_l
    if hasattr(dm, 'symmetrize'):
        if dm.symmetrize == 1:
            dm_l, dm_r = cp.hstack([dm_l, dm_r]), cp.hstack([dm_r, dm_l])
        elif dm.symmetrize == 2:
            dm_l, dm_r = cp.hstack([dm_l, dm_r]), cp.hstack([dm_r, -dm_l])
    nao, nocc = dm_l.shape
    n_devs = multi_gpu.num_devices
    dm_l_h = dm_l.get() if n_devs > 1 else None
    dm_r_h = dm_r.get() if (n_devs > 1 and dm_r is not dm_l) else None

    # Drop dead SCF scratch caches so gradient has maximal HBM headroom.
    for _attr in ('_jk_buf_by_dev', '_stf32_lo_by_dev', '_sfp16_rhok_by_dev', '_occ_rik_buf_by_dev'):
        if hasattr(dfobj, _attr):
            setattr(dfobj, _attr, None)
    precise = (getattr(dfobj, '_full_precision_gradient', False) or
               getattr(dfobj, '_fp64_exchange_fit', False))
    saved = getattr(dfobj, '_occupied_fit', None)
    if saved is not None:
        dfobj._occupied_fit = None
        fit, factor = saved[:2]
        # A consumer must explicitly support the matched orbital rotation.
        # Other callers rebuild in the requested basis.
        compatible = (len(saved) == 2 or
                      (len(saved) == 3 and rotations is not None and
                       saved[2].shape == (dm_l.shape[1],) * 2 and
                       saved[2].dtype == dm_l.dtype == np.float64))
        if (compatible and (not precise or fit.dtype == np.float64) and
                n_devs == 1 and dm_l is dm_r and
                not hasattr(dm, 'symmetrize') and factor.shape == dm_l.shape and
                bool(cp.all(factor == dm_l)) and
                get_avail_mem(exclude_memory_pool=True) > 2*fit.nbytes + 1e9):
            if len(saved) == 3:
                rotations.append(saved[2])
            b_mo_full = fit if fit.dtype == np.float64 else fit.astype(np.float64)
            b = b_mo_full.ravel()
            dfobj._last_grad_ek = -0.25 * float(b.dot(b))
            log.timer_debug1('b_mo from final exchange build', *t0)
            return b_mo_full
        saved = fit = factor = None
    orig_comp_dt = getattr(dfobj, 'cderi_compute_dtype', None)
    _raw0 = dfobj._cderi[0].dtype
    if _raw0 in (np.float32, np.int16):
        dfobj.cderi_compute_dtype = np.float64 if precise else np.float32

    def proc():
        dev_id = cp.cuda.Device().id
        cderi_sparse = dfobj._cderi[dev_id]
        naux_slice = cderi_sparse.shape[0]
        if naux_slice == 0:
            return np.empty((0, nocc, nocc), dtype=np.float64)
        _raw_dt = cderi_sparse.dtype
        mixed = not precise and _raw_dt in (np.float32, np.int16)
        cderi_dt = np.dtype(np.float32 if mixed else np.float64)
        fl = cp.asarray(dm_l_h if dm_l_h is not None else dm_l, dtype=cderi_dt, order='C')
        fr = fl if dm_r is dm_l else cp.asarray(
            dm_r_h if dm_r_h is not None else dm_r, dtype=cderi_dt, order='C')
        _use_bmo_sbf16 = (
            mixed and
            isinstance(cderi_sparse, cp.ndarray) and
            getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
            os.environ.get('GPU4PYSCF_K_SPLIT_BF16', '0') == '1'
        )
        _use_bmo_sfp16 = (
            not _use_bmo_sbf16 and
            mixed and
            isinstance(cderi_sparse, cp.ndarray) and
            getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
            os.environ.get('GPU4PYSCF_K_SPLIT_FP16', '1') == '1'
        )
        _use_bmo_stf32 = (
            not _use_bmo_sbf16 and
            not _use_bmo_sfp16 and
            mixed and
            isinstance(cderi_sparse, cp.ndarray) and
            getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
            os.environ.get('GPU4PYSCF_K_SPLIT_TF32', '1') == '1'
        )
        _use_bmo_u16 = (_use_bmo_sbf16 or _use_bmo_sfp16)
        _loop_entry = getattr(dfobj, '_loop_work_fp16_by_dev' if _use_bmo_u16 else '_loop_work_by_dev', None)
        if _loop_entry is not None and dev_id in _loop_entry and (_use_bmo_u16 or _loop_entry[dev_id][0].dtype == cderi_dt):
            blksize = _loop_entry[dev_id][0].shape[2]
        else:
            blksize = min(dfobj.get_blksize(mem_fraction=0.30), 64 if cderi_dt == np.float32 else 128)
        buf = cp.empty((nao, blksize, nocc), dtype=cderi_dt)
        b_mo = cp.empty((naux_slice, nocc, nocc), dtype=cderi_dt)
        p0 = 0
        if _use_bmo_u16:
            if _use_bmo_sbf16:
                from gpu4pyscf.lib.dpnp_helper import split_to_bf16_pair as _split_u16
                _sc_c = 1.0
                _sc_fr = 1.0
                inv_lo = 1.0
            else:
                from gpu4pyscf.lib.dpnp_helper import (
                    split_to_fp16_pair as _split_u16,
                    fp16_pow2_scale as _fp16_pow2_scale,
                    cderi_fp16_scale as _cderi_fp16_scale,
                )
                _sc_c = _cderi_fp16_scale(dfobj, dev_id)
                _sc_fr = _fp16_pow2_scale(float(cp.max(cp.abs(fr))))
                inv_lo = 1.0 / 1024.0
            fr_hi = cp.empty(fr.shape, dtype=np.uint16)
            fr_lo = cp.empty(fr.shape, dtype=np.uint16)
            if _use_bmo_sbf16:
                _split_u16(fr, fr_hi, fr_lo)
            else:
                _split_u16(fr, fr_hi, fr_lo, pre_scale=_sc_fr)
            fr_hi_p = int(fr_hi.data.ptr)
            fr_lo_p = int(fr_lo.data.ptr)
            mkl = cp.cuda.cublas._onemkl()
            gemm_u16 = mkl.onemkl_bfgemm_f32 if _use_bmo_sbf16 else mkl.onemkl_hgemm_f32
            a1 = 1.0 / (_sc_c * _sc_fr)
            for (c_hi, c_lo), _ in dfobj.loop(blksize=blksize, unpack=True,
                                              unpack_fp16_pair=_use_bmo_sfp16,
                                              unpack_bf16_pair=_use_bmo_sbf16,
                                              fp16_scale=_sc_c):
                nL = c_hi.shape[2]
                p1 = p0 + nL
                n_iL = nao * nL
                tmp = ndarray((nao, nL, nocc), dtype=np.float32, buffer=buf)
                c_hi_p = int(c_hi.data.ptr)
                c_lo_p = int(c_lo.data.ptr)
                t_p = int(tmp.data.ptr)
                gemm_u16(0, 1, nocc, n_iL, nao, a1, fr_hi_p, nocc, c_hi_p, n_iL, 0.0, t_p, nocc)
                gemm_u16(0, 1, nocc, n_iL, nao, a1 * inv_lo, fr_lo_p, nocc, c_hi_p, n_iL, 1.0, t_p, nocc)
                gemm_u16(0, 1, nocc, n_iL, nao, a1 * inv_lo, fr_hi_p, nocc, c_lo_p, n_iL, 1.0, t_p, nocc)
                contract('iLk,il->Lkl', tmp, fl, out=b_mo[p0:p1])
                p0 = p1
        elif _use_bmo_stf32:
            from gpu4pyscf.lib.dpnp_helper import split_to_tf32_pair as _split_tf32
            fr_hi = cp.empty_like(fr)
            fr_lo = cp.empty_like(fr)
            _split_tf32(fr, fr_hi, fr_lo)
            fr_hi_p = int(fr_hi.data.ptr)
            fr_lo_p = int(fr_lo.data.ptr)
            mkl = cp.cuda.cublas._onemkl()
            for (c_hi, c_lo), _ in dfobj.loop(blksize=blksize, unpack=True, unpack_tf32_pair=True):
                nL = c_hi.shape[2]
                p1 = p0 + nL
                n_iL = nao * nL
                tmp = ndarray((nao, nL, nocc), dtype=np.float32, buffer=buf)
                c_hi_p = int(c_hi.data.ptr)
                c_lo_p = int(c_lo.data.ptr)
                t_p = int(tmp.data.ptr)
                mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fr_hi_p, nocc, c_hi_p, n_iL, 0.0, t_p, nocc, 1)
                mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fr_lo_p, nocc, c_hi_p, n_iL, 1.0, t_p, nocc, 1)
                mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fr_hi_p, nocc, c_lo_p, n_iL, 1.0, t_p, nocc, 1)
                contract('iLk,il->Lkl', tmp, fl, out=b_mo[p0:p1])
                p0 = p1
        else:
            for cderi, _ in dfobj.loop(blksize=blksize, unpack=True):
                nL = len(cderi)
                p1 = p0 + nL
                cderi_jiL = cderi.transpose(1, 2, 0)
                tmp = ndarray((nao, nL, nocc), dtype=cderi_dt, buffer=buf)
                # j,i,L @ j,k -> i,L,k (using fr), then i,L,k @ i,l -> L,k,l (using fl)
                contract('jiL,jk->iLk', cderi_jiL, fr, out=tmp)
                contract('iLk,il->Lkl', tmp, fl, out=b_mo[p0:p1])
                p0 = p1
        # A single tile needs neither the round trip through host memory
        # nor the CPU concatenation. Promote before evaluating the norm.
        if (n_devs == 1 and (_use_bmo_sfp16 or cderi_dt == np.float64) and dm_l is dm_r
                and getattr(dfobj, '_fixed_geometry', False)
                and get_avail_mem(exclude_memory_pool=True) > 2*b_mo.nbytes + 1e9):
            return b_mo if b_mo.dtype == np.float64 else b_mo.astype(np.float64)
        return b_mo.get().astype(np.float64)

    try:
        b_mo_dev_parts = multi_gpu.run(proc, non_blocking=True)
    finally:
        dfobj.cderi_compute_dtype = orig_comp_dt
    if n_devs == 1 and isinstance(b_mo_dev_parts[0], cp.ndarray):
        b_mo_full = b_mo_dev_parts[0]
        if dm_r is dm_l and not hasattr(dm, 'symmetrize'):
            b = b_mo_full.ravel()
            dfobj._last_grad_ek = -0.25 * float(b.dot(b))
        log.timer_debug1('b_mo from cached cderi', *t0)
        return b_mo_full
    b_mo_parts = []
    for d, part in enumerate(b_mo_dev_parts):
        if isinstance(part, np.ndarray):
            b_mo_parts.append(part)
        else:
            with cp.cuda.Device(d):
                b_mo_parts.append(part.get())
    b_mo_full = np.concatenate(b_mo_parts, axis=0)  # (naux_sph, nocc, nocc)
    # Record exact exchange energy E_K = -0.25 * ||b_mo||_F^2 (valid when dm_l is dm_r, RHF/RKS)
    if dm_r is dm_l and not hasattr(dm, 'symmetrize'):
        dfobj._last_grad_ek = -0.25 * float(np.sum(b_mo_full * b_mo_full))
    t0 = log.timer_debug1('b_mo from cached cderi', *t0)
    return b_mo_full


def _retained_exchange_room(dfobj, fit, naux, nocc, free):
    """A retained fit can also use the compact symmetric transform."""
    if (not getattr(cp, '__gpu4pyscf_cupy_facade__', False)
            or not getattr(dfobj, '_retain_cderi', False)):
        return False
    from gpu4pyscf.df._exchange_metric import ExchangeGradientMap
    transform = dfobj._aux_coef_device
    if (not isinstance(transform, ExchangeGradientMap)
            or naux != transform.shape[0] or not fit.flags.c_contiguous
            or fit.shape != (transform.shape[1], nocc, nocc)):
        return False
    layout = transform._triangle_storage(nocc)
    return layout is not None and free > layout[1]


def _gradient_transform(dfobj):
    device = getattr(dfobj, '_aux_coef_device', None)
    return device if device is not None else getattr(dfobj, '_aux_coef_host', None)


def _symmetric_exchange_fit(transform, fit, alpha):
    """Transform each distinct occupied pair once in FP64.

    For identical left and right factors the two occupied indices are
    interchangeable. Average the two contraction orders before packing.
    The three-center derivative needs the full matrix. The auxiliary
    derivative needs only its Gram matrix, with two copies of each
    off-diagonal entry accounted for by a factor of sqrt(2).
    """
    from gpu4pyscf.lib.dpnp_helper import pack_tril, unpack_tril

    nocc = fit.shape[1]
    pairs = pack_tril(.5 * (fit + fit.transpose(0, 2, 1)))
    packed = cp.empty((len(transform), pairs.shape[1]), dtype=np.float64)
    transform.dot(pairs, out=packed)
    pairs = None
    full = unpack_tril(packed)
    weights = np.full(packed.shape[1], np.sqrt(2.))
    i = np.arange(nocc)
    weights[i * (i + 3) // 2] = 1.
    packed *= cp.asarray(weights)
    return full, _auxiliary_gram(packed, alpha)


def _dm_oo_from_b_mo(dfobj, b_mo_full, aux_sorting_grad, verbose=None, *, gram_alpha=None):
    log = logger.new_logger(dfobj.mol, verbose)
    t0 = log.init_timer()
    nocc = b_mo_full.shape[1]
    b_mo_2d = cp.asarray(b_mo_full.reshape(b_mo_full.shape[0], nocc * nocc), order='C')

    # Map dfobj._aux_coef_host from df_aux_sorting -> unsorted auxmol -> aux_sorting_grad
    df_sort = dfobj._aux_sorting
    aux_coef_df = _gradient_transform(dfobj)
    factored = False
    if getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        from gpu4pyscf.df._exchange_metric import ExchangeGradientMap
        factored = isinstance(aux_coef_df, ExchangeGradientMap)
    if factored:
        m = aux_coef_df.shape[0]
        if not isinstance(df_sort, slice) or df_sort.indices(m) != (0, m, 1):
            raise ValueError('Factored exchange requires the original auxiliary order')
    if isinstance(df_sort, slice):
        aux_coef_unsorted = aux_coef_df
    else:
        aux_coef_unsorted = aux_coef_df[df_sort]
    naux_sorted = aux_coef_unsorted.shape[0]
    if factored or isinstance(aux_coef_unsorted, cp.ndarray):
        # Invert the small permutation once on the host. A general-purpose
        # device sort is much more expensive than this indexed assignment.
        order = cp.asnumpy(aux_sorting_grad)
        if factored and (order.shape != (naux_sorted,) or order.dtype.kind not in 'iu'
                         or not np.array_equal(np.sort(order), np.arange(naux_sorted))):
            raise ValueError('Invalid auxiliary ordering for the exchange gradient')
        indices = np.empty(naux_sorted, dtype=np.int32)
        indices[order] = np.arange(naux_sorted, dtype=np.int32)
        if factored:
            if gram_alpha is not None:
                result = aux_coef_unsorted.symmetric(b_mo_full, indices)
                if result is not None:
                    full, packed = result
                    return full, _auxiliary_gram(packed, gram_alpha)
            aux_coef_gpu = aux_coef_unsorted.dense(indices)
        else:
            aux_coef_gpu = cp.ascontiguousarray(aux_coef_unsorted[cp.asarray(indices)])
    else:
        aux_coef_grad = np.empty_like(aux_coef_unsorted)
        aux_coef_grad[aux_sorting_grad] = aux_coef_unsorted
        aux_coef_gpu = cp.asarray(aux_coef_grad, order='C')
    if gram_alpha is not None:
        return _symmetric_exchange_fit(aux_coef_gpu, b_mo_full, gram_alpha)
    dm_oo = cp.empty((naux_sorted, nocc * nocc), dtype=np.float64)
    aux_coef_gpu.dot(b_mo_2d, out=dm_oo)
    dm_oo = dm_oo.reshape(naux_sorted, nocc, nocc)
    t0 = log.timer_debug1('dm_oo from cached cderi', *t0)
    return dm_oo


def _dm_oo_from_cderi(dfobj, dm, hermi, aux_sorting_grad, verbose=None):
    b_mo_full = _b_mo_from_cderi(dfobj, dm, hermi, verbose=verbose)
    return _dm_oo_from_b_mo(dfobj, b_mo_full, aux_sorting_grad, verbose=verbose)


def _exchange_gradient_kernel(dm_tol):
    """Select a per-evaluation density screen without changing the process environment."""
    if dm_tol is not None and hasattr(libvhf_rys, 'sum_ejk_int3c2e_ip1_with_tol'):
        return partial(libvhf_rys.sum_ejk_int3c2e_ip1_with_tol, ctypes.c_double(dm_tol))
    return libvhf_rys.sum_ejk_int3c2e_ip1


def _exchange_gradient_stripes(nao, rys, dm_tol):
    """Use independent force accumulators for the direct mixed SYCL kernel."""
    if (nao >= 256 and rys.type == _MIXED and dm_tol is not None and dm_tol > 1e-12
            and getattr(cp, '__gpu4pyscf_cupy_facade__', False)
            and hasattr(libvhf_rys, 'sum_ejk_int3c2e_ip1_striped')):
        return 256
    return 1


def _contracted_gradient_available(mol, auxmol, env, omega, lr, sr, tol):
    # The ordinary Rys kernel also supports alternate operators, smaller
    # systems and caller-selected density screens. Keep it for those cases.
    if (not hasattr(libvhf_rys, 'exchange_gradient_partition')
            or not hasattr(libvhf_rys, 'exchange_gradient_contracted')
            or os.getenv('GPU4PYSCF_KGRAD_DM_TOL')
            or not (0. < abs(omega) < 100. and 0. < sr <= 4. and 0. < lr <= 4.
                    and .2*sr <= lr <= 7.*sr and 1.e-12 < tol <= .1)
            or not 0 < mol.natm <= 256 or not 0 < mol.nbas <= 32768
            or not 0 < auxmol.nao <= 16384 or auxmol.natm != mol.natm):
        return False
    bas, values, loc = env._env_ref_holder[1:]
    if (bas.dtype != np.int32 or values.dtype != np.float64 or loc.dtype != np.int32
            or not all(t.flags.c_contiguous for t in (bas, values, loc))
            or not 3 <= values.size <= 2**28 or int(env.nbas) != mol.nbas
            or mol.nbas + auxmol.nbas > 65536 or bas.size != 8*(mol.nbas+auxmol.nbas)
            or loc.size != mol.nbas + auxmol.nbas + 1):
        return False
    for shells in (mol._bas, auxmol._bas):
        if (not len(shells) or shells[:, 2].min() < 1 or shells[:, 2].max() > 16
                or (shells[:, 3] != 1).any()):
            return False
    return True


def _contracted_gradient_partition(plan, jobs):
    # At most 10 lower-triangular bra classes times 5 ket classes.
    runs = np.empty((50, 5), dtype=np.int32)
    if (plan.shape != (7, 4) or jobs.ndim != 2 or jobs.shape[1] != 4
            or any(a.dtype != np.int32 or not a.flags.c_contiguous for a in (plan, jobs))):
        raise ValueError('Invalid exchange gradient schedule')
    ptr = ctypes.c_void_p
    n = libvhf_rys.exchange_gradient_partition(
        ptr(plan.ctypes.data), plan.size, ptr(jobs.ctypes.data), jobs.size,
        ptr(runs.ctypes.data), runs.size)
    if not 0 <= n <= len(runs):
        raise RuntimeError('Invalid partition of exchange gradient jobs')
    return runs[:n]


def _contracted_gradient(runs, jobs, env, ij, loc, ksh, offset, density, out, aux, error,
                         omega, lr, sr, tol):
    bas, values, ao = env._env_ref_holder[1:]
    arrays = (bas, values, ao, ij, loc, ksh, jobs, density, out, aux, error)
    rows, cols = density.shape
    stripes, natm, xyz = out.shape
    if (xyz != 3 or aux.shape != out.shape or loc.size != ij.size+1
            or runs.ndim != 2 or runs.shape[1] != 5 or not runs.flags.c_contiguous
            or runs.dtype != np.int32 or jobs.ndim != 2 or jobs.shape[1] != 4
            or any(a.dtype != np.int32 for a in (bas, ao, loc, ksh, jobs, error))
            or ij.dtype != np.uint32 or any(a.dtype != np.float64 for a in (values, density, out, aux))
            or any(not a.flags.c_contiguous for a in arrays)):
        raise ValueError('Invalid contracted exchange derivative layout')
    cap = np.array([x.size for x in arrays], dtype=np.int64)
    ptr = ctypes.c_void_p
    rc = libvhf_rys.exchange_gradient_contracted(
        ptr(runs.ctypes.data), len(runs), *(ptr(x.data.ptr) for x in arrays),
        ptr(cap.ctypes.data), int(env.nbas), bas.size//8, values.size, len(ij),
        len(ksh)-1, len(jobs), rows, cols, int(offset), natm, stripes,
        *(ctypes.c_double(v) for v in (abs(omega), lr, sr, tol)))
    if rc:
        raise RuntimeError(f'Contracted exchange gradient failed ({rc})')


def _exchange_gradient_plan(nao, groups, angular, offsets, *, contracted=False):
    """Partition packed shell pairs without changing auxiliary row strides."""
    # Six direct launches plus the remaining general classes. Each row
    # specifies the job offset, job count, threads and auxiliary tile size.
    groups = np.ascontiguousarray(groups, dtype=np.int32)
    if groups.ndim != 2 or groups.shape[1] != 3 or len(offsets) != len(angular) + 1:
        return None
    plan = np.empty((7, 4), dtype=np.int32)
    aux = np.ascontiguousarray(np.column_stack((angular, np.diff(offsets))), dtype=np.int32)
    if aux.shape != (len(angular), 2):
        return None
    ptr = ctypes.c_void_p
    params = (int(nao), len(groups), ptr(groups.ctypes.data), len(aux),
              ptr(aux.ctypes.data), ptr(plan.ctypes.data))
    stream = ptr(cp.cuda.get_current_stream().ptr)
    build = libvhf_rys.plan_ejk_int3c2e_ip1
    count = build(*params, 0, None, stream)
    if count <= 0:
        return None
    jobs = np.empty((count, 4), dtype=np.int32)
    if build(*params, count, ptr(jobs.ctypes.data), stream) != count:
        raise RuntimeError('Inconsistent exchange gradient block count')
    if contracted:
        runs = _contracted_gradient_partition(plan, jobs)
        return plan, cp.asarray(jobs), runs
    return plan, cp.asarray(jobs)


def _auxiliary_gram(dm_oo, alpha):
    """FP64 exchange contribution to the auxiliary metric derivative."""
    from gpu4pyscf.lib.cupy_helper import hermi_triu

    # Each row holds the flattened occupied pair matrix for one auxiliary
    # function. SYRK sees the transpose in column-major order. Its upper
    # triangle is the lower triangle of the C-contiguous output.
    # Intel oneMKL PVC column_major::syrk silently corrupts outputs on large
    # operands (observed 0.354 error on 173a DHFR at n=11030, k=162409,
    # 14.3 GiB). Chunk along k with contiguous FP64 GEMM slices <= 512 MiB
    # whenever dm_oo exceeds 1 GiB or k > 65536.
    n = len(dm_oo)
    k = dm_oo.size // n
    result = cp.empty((n, n), dtype=np.float64)
    mkl = cp.cuda.cublas._onemkl()
    if dm_oo.nbytes >= (1 << 30) or k > 65536:
        a2 = dm_oo.reshape(n, k)
        blk = max(1, min(k, 65536, (64 << 20) // max(n, 1)))
        if blk == k:
            mkl.onemkl_dgemm(
                1, 0, n, n, k, float(alpha),
                int(a2.data.ptr), k, int(a2.data.ptr), k,
                0.0, int(result.data.ptr), n)
        else:
            for p0 in range(0, k, blk):
                p1 = min(p0 + blk, k)
                kb = p1 - p0
                sl = cp.ascontiguousarray(a2[:, p0:p1])
                mkl.onemkl_dgemm(
                    1, 0, n, n, kb, float(alpha),
                    int(sl.data.ptr), kb, int(sl.data.ptr), kb,
                    0.0 if p0 == 0 else 1.0, int(result.data.ptr), n)
        return hermi_triu(result, hermi=1, inplace=True)
    mkl.onemkl_dsyrk(
        0, 1, n, k, alpha, int(dm_oo.data.ptr), k, 0., int(result.data.ptr), n)
    return hermi_triu(result, hermi=1, inplace=True)


def _jk_energy_per_atom(int3c2e_opt, dm, j_factor=1, k_factor=1, hermi=0,
                        auxbasis_response=True, verbose=None,
                        omega=None, lr_factor=None, sr_factor=None,
                        dfobj_cache=None, dfobj_j=None, dm_tol=None):
    '''
    Computes the first-order derivatives of the energy contributions from
    J and K terms per atom.
    '''
    if hermi == 2:
        j_factor = 0
    if k_factor == 0:
        assert omega is None or omega == 0
        return _j_energy_per_atom(int3c2e_opt, dm, hermi, auxbasis_response,
                                  verbose, dfobj_j=dfobj_j) * j_factor

    if j_factor != 0 and (omega is not None and omega != 0):
        raise RuntimeError(
            'Cannot compute J contributions with range-separated Coulomb operator.')

    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    dm_factor_l, dm_factor_r = _factorize_dm(mol, dm, hermi)
    nao, nocc = dm_factor_l.shape
    log.debug1('dm_factor shape %s', dm_factor_l.shape)

    pair_addresses = int3c2e_opt.pair_and_diag_indices(
        cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    nao_pair = len(pair_addresses)
    naux = auxmol.nao

    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    can_reuse_cderi = (
        dfobj_cache is not None and
        getattr(dfobj_cache, '_cderi', None) is not None and
        _gradient_transform(dfobj_cache) is not None and
        _gradient_transform(dfobj_cache).shape[0] == naux
    )
    exchange_gram = None
    if can_reuse_cderi:
        rotations = [] if dm_factor_l is dm_factor_r and dm_factor_l.dtype == np.float64 else None
        b_mo_full = _b_mo_from_cderi(dfobj_cache, dm, hermi, verbose=log, rotations=rotations)
        if rotations:
            # The Cartesian transform acts on AO rows and commutes with
            # this orthogonal rotation on both occupied indices.
            dm_factor_l = dm_factor_r = cp.ascontiguousarray(dm_factor_l @ rotations[0])
        # A fixed-geometry batch can keep the integral tensor for the next
        # environment. Always leave room for dm_oo and the gradient buffers.
        if multi_gpu.num_devices == 1 or get_avail_mem(exclude_memory_pool=True) < 28e9:
            dfobj_cache._sparse_exchange = None
            dfobj_cache._loop_work_by_dev = None
            dfobj_cache._loop_work_lo_by_dev = None
            dfobj_cache._loop_work_fp16_by_dev = None
            cp.get_default_memory_pool().free_all_blocks()
            keep = (getattr(dfobj_cache, '_retain_cderi', False) and
                    multi_gpu.num_devices == 1 and
                    get_avail_mem(exclude_memory_pool=True) >
                    naux*nocc**2*16 + max(2e9, nao**2*80))
            if not keep:
                dfobj_cache._cderi = None
                dfobj_cache._cderi_scales = None
                cp.get_default_memory_pool().free_all_blocks()
        mem_free = get_avail_mem(exclude_memory_pool=True)
        mem_avail = mem_free - naux*nocc**2*8 - nao**2*8
        batch_size = max(1, min(naux, int(mem_avail*.5/(nao_pair*8))))
        # Workers sharing a PVC tile can all observe the same free memory.
        # Limit the packed-pair buffer and dense expansion independently.
        shared = (getattr(cp, '__gpu4pyscf_cupy_facade__', False)
                  and getattr(dfobj_cache, '_fixed_geometry', False)
                  and multi_gpu.num_devices == 1 and hermi == 1 and nao < 2048)
        if shared:
            batch_size = min(batch_size, 384)
        l_ctr_aux_offsets_pre = np.append(0, np.cumsum(auxmol.l_ctr_counts))
        l_ctr_aux_offsets_pre, uniq_l_ctr_aux_pre = _split_l_ctr_pattern(
            l_ctr_aux_offsets_pre, auxmol.uniq_l_ctr, batch_size)
        aux_sorting = argsort_aux(l_ctr_aux_offsets_pre, uniq_l_ctr_aux_pre)
        if (auxbasis_response and j_factor == 0 and dm_factor_l is dm_factor_r
                and getattr(dfobj_cache, '_aux_coef_device', None) is not None
                and multi_gpu.num_devices == 1 and isinstance(b_mo_full, cp.ndarray)
                and b_mo_full.dtype == np.float64 and nocc >= 200
                and naux * nocc**2 < 2**31
                and (mem_free > naux * nocc**2 * 32 + 5.e9
                     or _retained_exchange_room(dfobj_cache, b_mo_full, naux, nocc, mem_free))):
            dm_oo, exchange_gram = _dm_oo_from_b_mo(
                dfobj_cache, b_mo_full, aux_sorting, verbose=log, gram_alpha=-.5 * k_factor)
        else:
            dm_oo = _dm_oo_from_b_mo(dfobj_cache, b_mo_full, aux_sorting, verbose=log)
        b_mo_full = None
        if not getattr(dfobj_cache, '_retain_cderi', False) and get_avail_mem(exclude_memory_pool=True) < 16e9:
            dfobj_cache._aux_coef_device = None
        _blk_frac = .25 if nao > 4096 else .4
        blksize = max(1, min(batch_size, int(mem_avail*_blk_frac/(nao*nao*2*8))//8*8))
        if shared:
            blksize = min(blksize, 64)
        if j_factor != 0:
            auxvec = dm_oo.trace(axis1=1, axis2=2)
    else:
        mem_free = get_avail_mem(exclude_memory_pool=True)
        mem_avail = mem_free - naux*nocc**2*8 - nao**2*8
        batch_size = max(1, min(naux, int(mem_avail*.5/(nao_pair*8))))
        eval_j3c, aux_sorting, _, aux_offsets = int3c2e_opt.int3c2e_evaluator(
            aux_batch_size=batch_size, reorder_aux=True, cart=True,
            omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
        batch_size = min(batch_size, int((aux_offsets[1:]-aux_offsets[:-1]).max()))
        aux_batches = len(aux_offsets) - 1

        _blk_frac = .25 if nao > 4096 else .4
        blksize = max(1, min(batch_size, int(mem_avail*_blk_frac/(nao*nao*2*8))//8*8))
        log.debug1('%.3f GB free memory. nao_pair=%d naux=%d batch_size=%d blksize=%d',
                   mem_free*1e-9, nao_pair, naux, batch_size, blksize)

        aux0 = aux1 = 0
        j3c_full = cp.zeros((nao, nao, blksize))
        buf = cp.empty((batch_size, nao_pair))
        buf1 = cp.empty((blksize, nocc, nao))
        j3c_oo = cp.empty((naux, nocc, nocc))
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
                contract('pqr,pi->qri', j3c, dm_factor_r, out=tmp)
                contract('qri,qj->rij', tmp, dm_factor_l, out=j3c_oo[aux0:aux1])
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
        j3c_oo = j3c_oo.reshape(naux, nocc**2)
        pair_blksize = min(nocc**2, int(mem_avail*.4/(naux*4*8)))
        assert pair_blksize > 0
        buf = cp.empty((aux_coeff.shape[1], pair_blksize), order='F')
        for p0, p1 in lib.prange(0, nocc**2, pair_blksize):
            tmp = buf[:,:p1-p0]
            contract('uv,up->vp', aux_coeff, j3c_oo[:,p0:p1], out=tmp)
            tmp = metric_solve(tmp, overwrite=True)
            contract('uv,vp->up', aux_coeff, tmp, out=j3c_oo[:,p0:p1])
        metric_solve = j3c_oo = aux_coeff = buf = tmp = None
        if j_factor != 0:
            auxvec = dm_oo.trace(axis1=1, axis2=2)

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
    # assert cp.array_equal(aux_sorting, argsort_aux(l_ctr_aux_offsets, uniq_l_ctr_aux))
    ksh_offsets_cpu = l_ctr_aux_offsets
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)
    aux_offsets = aux_loc[ksh_offsets_cpu]
    aux_batches = len(aux_offsets) - 1

    if j_factor != 0:
        dm = dm_factor_l.dot(dm_factor_r.T)

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    rys = _get_rys_table(lmax + (laux + 1) // 2 + 1, omega, lr_factor, sr_factor)
    kern = _exchange_gradient_kernel(dm_tol)
    aux_splits = splits_by_blocksize(aux_offsets, batch_size)
    # Use smaller per-tile batch_size when sharding across multiple tiles so all tiles stay busy
    n_devs = multi_gpu.num_devices
    if n_devs > 1 and getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        tile_batch = max(1, min(batch_size, (naux + n_devs * 4 - 1) // (n_devs * 4)))
        aux_splits = splits_by_blocksize(aux_offsets, tile_batch)
        batch_size = max(int(aux_offsets[b1] - aux_offsets[b0])
                         for b0, b1 in zip(aux_splits[:-1], aux_splits[1:]))
        blksize = min(blksize, batch_size)

    _pack_sym = None
    for _mod in ('gpu4pyscf.lib.dpnp_helper', 'gpu4pyscf.lib.cupy_helper'):
        try:
            _pack_sym = getattr(__import__(_mod, fromlist=['pack_symmetric']), 'pack_symmetric')
            break
        except (ImportError, AttributeError):
            pass

    split_ranges = []
    _a0 = 0
    for kb, ke in zip(aux_splits[:-1], aux_splits[1:]):
        n_in = int(aux_offsets[ke] - aux_offsets[kb])
        split_ranges.append((int(kb), int(ke), _a0, _a0 + n_in))
        _a0 += n_in

    _use_kgrad_f32 = (
        j_factor == 0 and
        _pack_sym is not None and
        getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
        dfobj_cache is not None and
        not getattr(dfobj_cache, '_full_precision_gradient', False) and
        getattr(dfobj_cache, 'cderi_dtype', None) in (np.float32, np.int16) and
        os.environ.get('GPU4PYSCF_KGRAD_FP32', '1') == '1'
    )
    _use_kgrad_sbf16 = bool(
        _use_kgrad_f32 and
        os.environ.get('GPU4PYSCF_KGRAD_SPLIT_BF16', '1') == '1' and
        float(cp.max(cp.abs(dm_factor_l))) < 20.0 and
        (dm_factor_r is dm_factor_l or float(cp.max(cp.abs(dm_factor_r))) < 20.0)
    )
    _use_kgrad_sfp16 = bool(_use_kgrad_sbf16 or (_use_kgrad_f32 and os.environ.get('GPU4PYSCF_KGRAD_SPLIT_FP16', '0') == '1'))
    _use_kgrad_stf32 = bool(not _use_kgrad_sfp16 and _use_kgrad_f32 and os.environ.get('GPU4PYSCF_KGRAD_SPLIT_TF32', '1') == '1')
    _kgrad_smode = int(os.environ.get('GPU4PYSCF_KGRAD_SGEMM_MODE', '0'))
    _kgrad_dt = np.float32 if _use_kgrad_f32 else np.float64
    _split_fp16_k = None
    _split_tf32_k = None
    if _use_kgrad_sbf16:
        from gpu4pyscf.lib.dpnp_helper import split_to_bf16_pair as _split_fp16_k
    elif _use_kgrad_sfp16:
        from gpu4pyscf.lib.dpnp_helper import split_to_fp16_pair as _split_fp16_k
    elif _use_kgrad_stf32:
        from gpu4pyscf.lib.dpnp_helper import split_to_tf32_pair as _split_tf32_k

    if n_devs > 1 and len(split_ranges) > 1 and getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        # Multi-tile sharded sum_ejk_int3c2e_ip1 across all assigned PVC tiles.
        # Interleave splits round-robin across tiles so all tiles execute concurrently.
        # When dm_factor_l is dm_factor_r (RHF/RKS/UKS), dm_oo is already symmetric in
        # (i, j) so we skip the multi-GB CPU transpose and P2P-copy slices directly
        # over Xe-Link GPU-to-GPU memory.
        _dm_oo_sym = (dm_factor_l is dm_factor_r)
        dm_oo_src = (dm_oo.astype(_kgrad_dt, copy=False) if _use_kgrad_f32 else dm_oo) if _dm_oo_sym else None
        dm_oo_h = None if _dm_oo_sym else np.ascontiguousarray(dm_oo.get().transpose(0, 2, 1), dtype=_kgrad_dt)
        dfl_h = np.ascontiguousarray(dm_factor_l.get(), dtype=_kgrad_dt)
        dfr_h = dfl_h if dm_factor_r is dm_factor_l else np.ascontiguousarray(dm_factor_r.get(), dtype=_kgrad_dt)
        dm_h = dm.get() if j_factor != 0 else None
        auxvec_h = auxvec.get() if j_factor != 0 else None
        shl_pair_off_h = shl_pair_offsets.get()
        bas_ij_idx_h = bas_ij_idx.get()
        ksh_off_h = ksh_offsets_gpu.get()
        gout_h = gout_stride.get()
        ao_pair_loc_h = ao_pair_loc.get()
        pair_addr_h = pair_addresses.get().astype(np.int32)
        n_sp_blocks = len(shl_pair_off_h) - 1

        # Greedy LPT work-balanced bin packing of splits by sum((l_aux+1.5)*n_shells)
        from pyscf.gto.mole import ANG_OF
        l_aux_sh = auxmol._bas[:, ANG_OF]
        split_weights = []
        for kb, ke, s0, s1 in split_ranges:
            sh0, sh1 = int(ksh_offsets_cpu[kb]), int(ksh_offsets_cpu[ke])
            w = float(np.sum(l_aux_sh[sh0:sh1] + 1.5))
            split_weights.append(w)
        tile_bins = [[] for _ in range(n_devs)]
        tile_loads = [0.0] * n_devs
        for idx_s in np.argsort(split_weights)[::-1]:
            d_min = int(np.argmin(tile_loads))
            tile_bins[d_min].append(split_ranges[int(idx_s)])
            tile_loads[d_min] += split_weights[int(idx_s)]

        if _dm_oo_sym:
            cp.cuda.Device(dm_oo_src.device.id).synchronize()
        tile_states = []
        for d in range(n_devs):
            my_splits = tile_bins[d]
            if not my_splits:
                continue
            with cp.cuda.Device(d):
                envs_d = int3c2e_envs if d == int3c2e_envs.device.id else int3c2e_envs.copy()
                rys_d = _get_rys_table(lmax + (laux + 1) // 2 + 1, omega, lr_factor, sr_factor)
                dfl_d = cp.asarray(dfl_h, dtype=_kgrad_dt, order='C')
                dfr_d = dfl_d if dm_factor_r is dm_factor_l else cp.asarray(dfr_h, dtype=_kgrad_dt, order='C')
                if _use_kgrad_sfp16:
                    dfl_hi_d = cp.empty(dfl_d.shape, dtype=np.uint16)
                    dfl_lo_d = cp.empty(dfl_d.shape, dtype=np.uint16)
                    _split_fp16_k(dfl_d, dfl_hi_d, dfl_lo_d)
                    if dm_factor_r is dm_factor_l:
                        dfr_hi_d, dfr_lo_d = dfl_hi_d, dfl_lo_d
                    else:
                        dfr_hi_d = cp.empty(dfr_d.shape, dtype=np.uint16)
                        dfr_lo_d = cp.empty(dfr_d.shape, dtype=np.uint16)
                        _split_fp16_k(dfr_d, dfr_hi_d, dfr_lo_d)
                elif _use_kgrad_stf32:
                    dfl_hi_d = cp.empty_like(dfl_d)
                    dfl_lo_d = cp.empty_like(dfl_d)
                    _split_tf32_k(dfl_d, dfl_hi_d, dfl_lo_d)
                    if dm_factor_r is dm_factor_l:
                        dfr_hi_d, dfr_lo_d = dfl_hi_d, dfl_lo_d
                    else:
                        dfr_hi_d = cp.empty_like(dfr_d)
                        dfr_lo_d = cp.empty_like(dfr_d)
                        _split_tf32_k(dfr_d, dfr_hi_d, dfr_lo_d)
                else:
                    dfl_hi_d = dfl_lo_d = dfr_hi_d = dfr_lo_d = None
                dm_d = cp.asarray(dm_h) if j_factor != 0 else None
                auxvec_d = cp.asarray(auxvec_h) if j_factor != 0 else None
                sp_off_d = cp.asarray(shl_pair_off_h)
                bas_ij_d = cp.asarray(bas_ij_idx_h)
                ksh_off_d = cp.asarray(ksh_off_h)
                gout_d = cp.asarray(gout_h)
                ao_ploc_d = cp.asarray(ao_pair_loc_h)
                paddr_d = cp.asarray(pair_addr_h, dtype=np.int32)
                buf_d = cp.empty(nao_pair * batch_size, dtype=np.float64)
                buf1_d = cp.empty((blksize, nao, nao), dtype=_kgrad_dt)
                buf2_d = cp.empty((blksize, nocc if hermi == 1 else nao, nao), dtype=_kgrad_dt)
                buf3_d = cp.empty((blksize, nocc, nao), dtype=_kgrad_dt)
                _sp_dt = np.uint16 if _use_kgrad_sfp16 else np.float32
                dmoo_hi_buf_d = cp.empty((blksize, nocc, nocc), dtype=_sp_dt) if (_use_kgrad_sfp16 or _use_kgrad_stf32) else None
                dmoo_lo_buf_d = cp.empty((blksize, nocc, nocc), dtype=_sp_dt) if (_use_kgrad_sfp16 or _use_kgrad_stf32) else None
                t_hi_buf_d = cp.empty((blksize, nocc, nao), dtype=np.uint16) if _use_kgrad_sfp16 else None
                t_lo_buf_d = cp.empty((blksize, nocc, nao), dtype=np.uint16) if _use_kgrad_sfp16 else None
                ejk_d = cp.zeros((mol.natm, 3))
                ejk_aux_d = cp.zeros((mol.natm, 3))
                if _dm_oo_sym:
                    dm_oo_slices_d = []
                    for _kb, _ke, s0, s1 in my_splits:
                        sl_src = dm_oo_src[s0:s1]
                        if d == dm_oo_src.device.id:
                            dm_oo_slices_d.append(sl_src)
                        else:
                            sl_dst = cp.empty(sl_src.shape, dtype=_kgrad_dt)
                            cp.cuda.runtime.memcpy(
                                sl_dst.data.ptr, sl_src.data.ptr, sl_src.nbytes,
                                cp.cuda.runtime.memcpyDeviceToDevice)
                            dm_oo_slices_d.append(sl_dst)
                else:
                    dm_oo_slices_d = [
                        cp.asarray(dm_oo_h[s0:s1], dtype=_kgrad_dt) for _kb, _ke, s0, s1 in my_splits
                    ]
                tile_states.append({
                    'd': d, 'splits': my_splits, 'dm_oo_slices': dm_oo_slices_d,
                    'envs': envs_d, 'rys': rys_d, 'dfl': dfl_d, 'dfr': dfr_d,
                    'dfl_hi': dfl_hi_d, 'dfl_lo': dfl_lo_d, 'dfr_hi': dfr_hi_d, 'dfr_lo': dfr_lo_d,
                    'dmoo_hi': dmoo_hi_buf_d, 'dmoo_lo': dmoo_lo_buf_d,
                    't_hi': t_hi_buf_d, 't_lo': t_lo_buf_d,
                    'dm': dm_d, 'auxvec': auxvec_d, 'sp_off': sp_off_d,
                    'bas_ij': bas_ij_d, 'ksh_off': ksh_off_d, 'gout': gout_d,
                    'ao_ploc': ao_ploc_d, 'paddr': paddr_d,
                    'buf': buf_d, 'buf1': buf1_d, 'buf2': buf2_d, 'buf3': buf3_d,
                    'ejk': ejk_d, 'ejk_aux': ejk_aux_d,
                })
        max_rounds = max((len(st['splits']) for st in tile_states), default=0)
        mkl_k = cp.cuda.cublas._onemkl() if _use_kgrad_f32 else None
        for r_idx in range(max_rounds):
            for st in tile_states:
                if r_idx >= len(st['splits']):
                    continue
                kbatch, kend, s_aux0, s_aux1 = st['splits'][r_idx]
                dm_oo_slice = st['dm_oo_slices'][r_idx]
                with cp.cuda.Device(st['d']):
                    naux_in_batch = s_aux1 - s_aux0
                    aux_ao_offset = int(aux_loc[ksh_offsets_cpu[kbatch]])
                    compressed = ndarray((nao_pair, naux_in_batch), buffer=st['buf'])
                    for k0, k1 in lib.prange(0, naux_in_batch, blksize):
                        dk = k1 - k0
                        dm_tensor = ndarray((nao, nao, dk), dtype=_kgrad_dt, buffer=st['buf1'])
                        tmp = ndarray((nocc, nao, dk), dtype=_kgrad_dt, buffer=st['buf2'])
                        tmp_riq = ndarray((dk, nocc, nao), dtype=_kgrad_dt, buffer=st['buf3'])
                        if _use_kgrad_sfp16:
                            gemm_u16 = mkl_k.onemkl_bfgemm_f32 if _use_kgrad_sbf16 else mkl_k.onemkl_hgemm_f32
                            inv_s = 1.0 if _use_kgrad_sbf16 else (1.0 / 1024.0)
                            sl_k = dm_oo_slice[k0:k1]
                            s_hi = ndarray((dk, nocc, nocc), dtype=np.uint16, buffer=st['dmoo_hi'])
                            s_lo = ndarray((dk, nocc, nocc), dtype=np.uint16, buffer=st['dmoo_lo'])
                            _split_fp16_k(sl_k, s_hi, s_lo)
                            dfl_hi_p, dfl_lo_p = int(st['dfl_hi'].data.ptr), int(st['dfl_lo'].data.ptr)
                            s_hi_p, s_lo_p = int(s_hi.data.ptr), int(s_lo.data.ptr)
                            tr_p = int(tmp_riq.data.ptr)
                            gemm_u16(1, 0, nao, dk * nocc, nocc, 1.0, dfl_hi_p, nocc, s_hi_p, nocc, 0.0, tr_p, nao)
                            gemm_u16(1, 0, nao, dk * nocc, nocc, inv_s, dfl_lo_p, nocc, s_hi_p, nocc, 1.0, tr_p, nao)
                            gemm_u16(1, 0, nao, dk * nocc, nocc, inv_s, dfl_hi_p, nocc, s_lo_p, nocc, 1.0, tr_p, nao)
                            tmp[:] = tmp_riq.transpose(1, 2, 0)
                            t_hi = ndarray((nocc, nao, dk), dtype=np.uint16, buffer=st['t_hi'])
                            t_lo = ndarray((nocc, nao, dk), dtype=np.uint16, buffer=st['t_lo'])
                            _split_fp16_k(tmp, t_hi, t_lo)
                            t_hi_p, t_lo_p = int(t_hi.data.ptr), int(t_lo.data.ptr)
                            dfr_hi_p, dfr_lo_p = int(st['dfr_hi'].data.ptr), int(st['dfr_lo'].data.ptr)
                            dmt_p = int(dm_tensor.data.ptr)
                            alpha_k = float(-.5 * k_factor)
                            gemm_u16(0, 0, nao * dk, nao, nocc, alpha_k, t_hi_p, nao * dk, dfr_hi_p, nocc, 0.0, dmt_p, nao * dk)
                            gemm_u16(0, 0, nao * dk, nao, nocc, alpha_k * inv_s, t_lo_p, nao * dk, dfr_hi_p, nocc, 1.0, dmt_p, nao * dk)
                            gemm_u16(0, 0, nao * dk, nao, nocc, alpha_k * inv_s, t_hi_p, nao * dk, dfr_lo_p, nocc, 1.0, dmt_p, nao * dk)
                        elif _use_kgrad_stf32:
                            sl_k = dm_oo_slice[k0:k1]
                            s_hi = ndarray((dk, nocc, nocc), dtype=np.float32, buffer=st['dmoo_hi'])
                            s_lo = ndarray((dk, nocc, nocc), dtype=np.float32, buffer=st['dmoo_lo'])
                            _split_tf32_k(sl_k, s_hi, s_lo)
                            dfl_hi_p, dfl_lo_p = int(st['dfl_hi'].data.ptr), int(st['dfl_lo'].data.ptr)
                            s_hi_p, s_lo_p = int(s_hi.data.ptr), int(s_lo.data.ptr)
                            tr_p = int(tmp_riq.data.ptr)
                            mkl_k.onemkl_sgemm(1, 0, nao, dk * nocc, nocc, 1.0, dfl_hi_p, nocc, s_hi_p, nocc, 0.0, tr_p, nao, 1)
                            mkl_k.onemkl_sgemm(1, 0, nao, dk * nocc, nocc, 1.0, dfl_lo_p, nocc, s_hi_p, nocc, 1.0, tr_p, nao, 1)
                            mkl_k.onemkl_sgemm(1, 0, nao, dk * nocc, nocc, 1.0, dfl_hi_p, nocc, s_lo_p, nocc, 1.0, tr_p, nao, 1)
                            tmp[:] = tmp_riq.transpose(1, 2, 0)
                            t_lo = ndarray((nocc, nao, dk), dtype=np.float32, buffer=st['buf3'])
                            _split_tf32_k(tmp, tmp, t_lo)
                            t_hi_p, t_lo_p = int(tmp.data.ptr), int(t_lo.data.ptr)
                            dfr_hi_p, dfr_lo_p = int(st['dfr_hi'].data.ptr), int(st['dfr_lo'].data.ptr)
                            dmt_p = int(dm_tensor.data.ptr)
                            alpha_k = float(-.5 * k_factor)
                            mkl_k.onemkl_sgemm(0, 0, nao * dk, nao, nocc, alpha_k, t_hi_p, nao * dk, dfr_hi_p, nocc, 0.0, dmt_p, nao * dk, 1)
                            mkl_k.onemkl_sgemm(0, 0, nao * dk, nao, nocc, alpha_k, t_lo_p, nao * dk, dfr_hi_p, nocc, 1.0, dmt_p, nao * dk, 1)
                            mkl_k.onemkl_sgemm(0, 0, nao * dk, nao, nocc, alpha_k, t_hi_p, nao * dk, dfr_lo_p, nocc, 1.0, dmt_p, nao * dk, 1)
                        elif _use_kgrad_f32:
                            sl_k = dm_oo_slice[k0:k1]
                            mkl_k.onemkl_sgemm(
                                1, 0, nao, dk * nocc, nocc, 1.0,
                                int(st['dfl'].data.ptr), nocc,
                                int(sl_k.data.ptr), nocc,
                                0.0, int(tmp_riq.data.ptr), nao, _kgrad_smode)
                            tmp[:] = tmp_riq.transpose(1, 2, 0)
                            mkl_k.onemkl_sgemm(
                                0, 0, nao * dk, nao, nocc, float(-.5 * k_factor),
                                int(tmp.data.ptr), nao * dk,
                                int(st['dfr'].data.ptr), nocc,
                                0.0, int(dm_tensor.data.ptr), nao * dk, _kgrad_smode)
                        else:
                            beta = 0
                            if j_factor != 0:
                                cp.multiply(st['dm'][:,:,None], st['auxvec'][s_aux0+k0:s_aux0+k1], out=dm_tensor)
                                beta = j_factor
                            contract('rij,qj->riq', dm_oo_slice[k0:k1], st['dfl'], out=tmp_riq)
                            tmp[:] = tmp_riq.transpose(1, 2, 0)
                            contract('iqr,pi->pqr', tmp, st['dfr'], -.5*k_factor, beta, out=dm_tensor)
                        if _pack_sym is not None:
                            _pack_sym(dm_tensor, st['paddr'], nao, sym_add=(hermi != 1),
                                      out=compressed[:, k0:k1])
                        elif hermi == 1:
                            cp.take(dm_tensor.reshape(-1, dk), st['paddr'], axis=0,
                                    out=compressed[:, k0:k1])
                        else:
                            dm_tensor1 = ndarray((nao, nao, dk), buffer=st['buf2'])
                            dm_tensor1[:] = dm_tensor.transpose(1, 0, 2)
                            dm_tensor1[:] += dm_tensor
                            cp.take(dm_tensor1.reshape(-1, dk), st['paddr'], axis=0,
                                    out=compressed[:, k0:k1])
                    err = kern(
                        ctypes.cast(st['ejk'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(st['ejk_aux'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(compressed.data.ptr, ctypes.c_void_p),
                        lib.c_null_ptr(),
                        ctypes.c_int(1),
                        ctypes.byref(st['envs']), ctypes.byref(st['rys']),
                        ctypes.c_int(shm_size_max),
                        ctypes.c_int(n_sp_blocks),
                        ctypes.c_int(kend - kbatch),
                        ctypes.cast(st['sp_off'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(st['bas_ij'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(st['ksh_off'][kbatch:].data.ptr, ctypes.c_void_p),
                        ctypes.cast(st['gout'].data.ptr, ctypes.c_void_p),
                        ctypes.cast(st['ao_ploc'].data.ptr, ctypes.c_void_p),
                        ctypes.c_int(aux_ao_offset),
                        ctypes.c_int(nao), ctypes.c_int(nao_pair),
                        ctypes.c_int(naux_in_batch), ctypes.c_int(mol.natm),
                        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
                    if err != 0:
                        raise RuntimeError('int3c2e_ejk_ip1 failed')
        ejk_sum = np.zeros((mol.natm, 3), dtype=np.float64)
        ejk_aux_sum = np.zeros((mol.natm, 3), dtype=np.float64)
        for st in tile_states:
            with cp.cuda.Device(st['d']):
                ejk_sum += st['ejk'].get()
                ejk_aux_sum += st['ejk_aux'].get()
        ejk = cp.asarray(ejk_sum)
        ejk_aux = cp.asarray(ejk_aux_sum)
    else:
        aux0 = aux1 = 0
        buf = cp.empty((nao_pair*batch_size), dtype=np.float64)
        sparse = None
        # Retaining DF factors across MM environments can reduce the dense
        # block below 64. The packed contraction needs no (64,nao,nao)
        # tensor. Reserve space for its padded occupied panels, transformed
        # coefficients and pair map, in addition to the compressed buffer.
        padded = (nocc + 15) // 16 * 16
        sparse_bytes = 64 * (12 * nao * padded + 8 * padded**2) + 4 * nao**2
        if (_use_kgrad_sbf16 and hermi == 1 and n_devs == 1 and nao >= 768
                and (blksize >= 64 or (blksize >= 16 and sparse_bytes < mem_avail * .20))
                and getattr(dfobj_cache, '_fixed_geometry', False)):
            from gpu4pyscf.df._sparse_exchange import ExchangeGradient
            sparse = ExchangeGradient.plan(
                pair_addresses, dm_factor_r, direct=(_use_kgrad_f32 and batch_size <= 32768
                                                    and dm_factor_l is dm_factor_r))
        if sparse is not None:
            blksize = 64
        elif (can_reuse_cderi and shared and not _use_kgrad_f32 and j_factor == 0
              and dm_factor_l is dm_factor_r and dm_oo.flags.c_contiguous
              and dm_oo.dtype == np.float64):
            # Keep the FP64 contraction on occupied indices. Its output
            # is a complete auxiliary batch in the existing Rys ordering.
            from gpu4pyscf.df._sparse_exchange import PackedDoubleGradient
            sparse = PackedDoubleGradient.plan(pair_addresses, dm_factor_r, batch_size, blksize)
            if sparse is not None:
                blksize = batch_size
        if sparse is not None:
            buf1 = buf2 = None
        else:
            buf1 = cp.empty((blksize, nao, nao), dtype=_kgrad_dt)
            # Non-Hermitian densities reuse this buffer for an AO-sized transpose.
            buf2 = cp.empty((blksize, nocc if hermi == 1 else nao, nao), dtype=_kgrad_dt)
        direct = (sparse is not None and dm_factor_l is dm_factor_r
                  and (not _use_kgrad_f32 or sparse.prepare_projection()))
        if not direct:
            buf3 = cp.empty((blksize, nocc, nao), dtype=_kgrad_dt)
        if _use_kgrad_f32:
            dm_oo_rij = cp.ascontiguousarray(dm_oo if (dm_factor_l is dm_factor_r) else dm_oo.transpose(0, 2, 1), dtype=np.float32)
        if _use_kgrad_f32 and not direct:
            dfl_k = cp.ascontiguousarray(dm_factor_l, dtype=np.float32)
            dfr_k = dfl_k if (dm_factor_l is dm_factor_r) else cp.ascontiguousarray(dm_factor_r, dtype=np.float32)
            mkl_k = cp.cuda.cublas._onemkl()
            if _use_kgrad_sfp16:
                dfl_hi = cp.empty(dfl_k.shape, dtype=np.uint16)
                dfl_lo = cp.empty(dfl_k.shape, dtype=np.uint16)
                _split_fp16_k(dfl_k, dfl_hi, dfl_lo)
                if dm_factor_l is dm_factor_r:
                    dfr_hi, dfr_lo = dfl_hi, dfl_lo
                else:
                    dfr_hi = cp.empty(dfr_k.shape, dtype=np.uint16)
                    dfr_lo = cp.empty(dfr_k.shape, dtype=np.uint16)
                    _split_fp16_k(dfr_k, dfr_hi, dfr_lo)
                dmoo_hi_buf = cp.empty((blksize, nocc, nocc), dtype=np.uint16)
                dmoo_lo_buf = cp.empty((blksize, nocc, nocc), dtype=np.uint16)
                if sparse is None:
                    t_hi_buf = cp.empty((blksize, nocc, nao), dtype=np.uint16)
                    t_lo_buf = cp.empty((blksize, nocc, nao), dtype=np.uint16)
            elif _use_kgrad_stf32:
                dfl_hi = cp.empty_like(dfl_k)
                dfl_lo = cp.empty_like(dfl_k)
                _split_tf32_k(dfl_k, dfl_hi, dfl_lo)
                if dm_factor_l is dm_factor_r:
                    dfr_hi, dfr_lo = dfl_hi, dfl_lo
                else:
                    dfr_hi = cp.empty_like(dfr_k)
                    dfr_lo = cp.empty_like(dfr_k)
                    _split_tf32_k(dfr_k, dfr_hi, dfr_lo)
                dmoo_hi_buf = cp.empty((blksize, nocc, nocc), dtype=np.float32)
                dmoo_lo_buf = cp.empty((blksize, nocc, nocc), dtype=np.float32)
        elif not _use_kgrad_f32:
            dfl_k = dm_factor_l
            dfr_k = dm_factor_r
            dm_oo_rij = dm_oo if (dm_factor_l is dm_factor_r) else cp.ascontiguousarray(dm_oo.transpose(0, 2, 1))
            mkl_k = None
        stripes = _exchange_gradient_stripes(nao, rys, dm_tol)
        shape = (mol.natm, 3)
        groups = None
        if stripes > 1:
            striped_args = (ctypes.c_int(stripes), ctypes.c_double(dm_tol))
            kern = partial(libvhf_rys.sum_ejk_int3c2e_ip1_striped, *striped_args)
            shape = (stripes, mol.natm, 3)
            if (lmax <= 3 and laux <= 4 and len(bas_ij_idx) < 2**31
                    and hasattr(libvhf_rys, 'plan_ejk_int3c2e_ip1')
                    and hasattr(libvhf_rys, 'sum_ejk_int3c2e_ip1_scheduled')):
                # Same insertion order as aggregate_shl_pairs and ao_pair_loc.
                ls = mol.uniq_l_ctr[:, 0].tolist()
                groups = np.array([(ls[i], ls[j], len(pairs))
                                   for (i, j), pairs in int3c2e_opt.bas_ij_cache.items()],
                                  dtype=np.int32)
        ejk = cp.zeros(shape)
        ejk_aux = cp.zeros(shape)
        # Reuse scheduled buffers and screening, including the bounded
        # shared-worker batches. Density generation and its precision
        # precede this dispatch and remain independent of the schedule.
        contracted = (groups is not None
                      and (2048 <= nao <= 8192 or (
                          can_reuse_cderi and shared and 256 <= nao < 2048))
                      and j_factor == 0 and dm_factor_l is dm_factor_r
                      and getattr(dfobj_cache, '_fixed_geometry', False)
                      and _contracted_gradient_available(
                          mol, auxmol, int3c2e_envs, omega, lr_factor, sr_factor, dm_tol))
        status = cp.zeros(1, dtype=np.int32) if contracted else None
        pair_addr_i32 = cp.asarray(pair_addresses, dtype=np.int32)
        for kbatch, kend in zip(aux_splits[:-1], aux_splits[1:]):
            naux_in_batch = aux_offsets[kend] - aux_offsets[kbatch]
            aux_ao_offset = aux_loc[ksh_offsets_cpu[kbatch]]
            compressed = ndarray((nao_pair, naux_in_batch), buffer=buf)
            for k0, k1 in lib.prange(0, naux_in_batch, blksize):
                dk = k1 - k0
                aux0, aux1 = aux1, aux1 + dk
                if direct:
                    sparse.project(dm_oo_rij[aux0:aux1], -.5 * k_factor, compressed[:, k0:k1])
                    continue
                if sparse is None:
                    dm_tensor = ndarray((nao,nao,dk), dtype=_kgrad_dt, buffer=buf1)
                    tmp = ndarray((nocc,nao,dk), dtype=_kgrad_dt, buffer=buf2)
                tmp_riq = ndarray((dk, nocc, nao), dtype=_kgrad_dt, buffer=buf3)
                if _use_kgrad_sfp16:
                    gemm_u16 = mkl_k.onemkl_bfgemm_f32 if _use_kgrad_sbf16 else mkl_k.onemkl_hgemm_f32
                    inv_s = 1.0 if _use_kgrad_sbf16 else (1.0 / 1024.0)
                    sl_k = dm_oo_rij[aux0:aux1]
                    s_hi = ndarray((dk, nocc, nocc), dtype=np.uint16, buffer=dmoo_hi_buf)
                    s_lo = ndarray((dk, nocc, nocc), dtype=np.uint16, buffer=dmoo_lo_buf)
                    _split_fp16_k(sl_k, s_hi, s_lo)
                    dfl_hi_p, dfl_lo_p = int(dfl_hi.data.ptr), int(dfl_lo.data.ptr)
                    s_hi_p, s_lo_p = int(s_hi.data.ptr), int(s_lo.data.ptr)
                    tr_p = int(tmp_riq.data.ptr)
                    gemm_u16(1, 0, nao, dk * nocc, nocc, 1.0, dfl_hi_p, nocc, s_hi_p, nocc, 0.0, tr_p, nao)
                    gemm_u16(1, 0, nao, dk * nocc, nocc, inv_s, dfl_lo_p, nocc, s_hi_p, nocc, 1.0, tr_p, nao)
                    gemm_u16(1, 0, nao, dk * nocc, nocc, inv_s, dfl_hi_p, nocc, s_lo_p, nocc, 1.0, tr_p, nao)
                    if sparse is not None:
                        sparse.contract(tmp_riq, -.5 * k_factor, compressed[:, k0:k1])
                        continue
                    tmp[:] = tmp_riq.transpose(1, 2, 0)
                    t_hi = ndarray((nocc, nao, dk), dtype=np.uint16, buffer=t_hi_buf)
                    t_lo = ndarray((nocc, nao, dk), dtype=np.uint16, buffer=t_lo_buf)
                    _split_fp16_k(tmp, t_hi, t_lo)
                    t_hi_p, t_lo_p = int(t_hi.data.ptr), int(t_lo.data.ptr)
                    dfr_hi_p, dfr_lo_p = int(dfr_hi.data.ptr), int(dfr_lo.data.ptr)
                    dmt_p = int(dm_tensor.data.ptr)
                    alpha_k = float(-.5 * k_factor)
                    gemm_u16(0, 0, nao * dk, nao, nocc, alpha_k, t_hi_p, nao * dk, dfr_hi_p, nocc, 0.0, dmt_p, nao * dk)
                    gemm_u16(0, 0, nao * dk, nao, nocc, alpha_k * inv_s, t_lo_p, nao * dk, dfr_hi_p, nocc, 1.0, dmt_p, nao * dk)
                    gemm_u16(0, 0, nao * dk, nao, nocc, alpha_k * inv_s, t_hi_p, nao * dk, dfr_lo_p, nocc, 1.0, dmt_p, nao * dk)
                elif _use_kgrad_stf32:
                    sl_k = dm_oo_rij[aux0:aux1]
                    s_hi = ndarray((dk, nocc, nocc), dtype=np.float32, buffer=dmoo_hi_buf)
                    s_lo = ndarray((dk, nocc, nocc), dtype=np.float32, buffer=dmoo_lo_buf)
                    _split_tf32_k(sl_k, s_hi, s_lo)
                    dfl_hi_p, dfl_lo_p = int(dfl_hi.data.ptr), int(dfl_lo.data.ptr)
                    s_hi_p, s_lo_p = int(s_hi.data.ptr), int(s_lo.data.ptr)
                    tr_p = int(tmp_riq.data.ptr)
                    mkl_k.onemkl_sgemm(1, 0, nao, dk * nocc, nocc, 1.0, dfl_hi_p, nocc, s_hi_p, nocc, 0.0, tr_p, nao, 1)
                    mkl_k.onemkl_sgemm(1, 0, nao, dk * nocc, nocc, 1.0, dfl_lo_p, nocc, s_hi_p, nocc, 1.0, tr_p, nao, 1)
                    mkl_k.onemkl_sgemm(1, 0, nao, dk * nocc, nocc, 1.0, dfl_hi_p, nocc, s_lo_p, nocc, 1.0, tr_p, nao, 1)
                    tmp[:] = tmp_riq.transpose(1, 2, 0)
                    t_lo = ndarray((nocc, nao, dk), dtype=np.float32, buffer=buf3)
                    _split_tf32_k(tmp, tmp, t_lo)
                    t_hi_p, t_lo_p = int(tmp.data.ptr), int(t_lo.data.ptr)
                    dfr_hi_p, dfr_lo_p = int(dfr_hi.data.ptr), int(dfr_lo.data.ptr)
                    dmt_p = int(dm_tensor.data.ptr)
                    alpha_k = float(-.5 * k_factor)
                    mkl_k.onemkl_sgemm(0, 0, nao * dk, nao, nocc, alpha_k, t_hi_p, nao * dk, dfr_hi_p, nocc, 0.0, dmt_p, nao * dk, 1)
                    mkl_k.onemkl_sgemm(0, 0, nao * dk, nao, nocc, alpha_k, t_lo_p, nao * dk, dfr_hi_p, nocc, 1.0, dmt_p, nao * dk, 1)
                    mkl_k.onemkl_sgemm(0, 0, nao * dk, nao, nocc, alpha_k, t_hi_p, nao * dk, dfr_lo_p, nocc, 1.0, dmt_p, nao * dk, 1)
                elif _use_kgrad_f32:
                    sl_k = dm_oo_rij[aux0:aux1]
                    mkl_k.onemkl_sgemm(
                        1, 0, nao, dk * nocc, nocc, 1.0,
                        int(dfl_k.data.ptr), nocc,
                        int(sl_k.data.ptr), nocc,
                        0.0, int(tmp_riq.data.ptr), nao, _kgrad_smode)
                    tmp[:] = tmp_riq.transpose(1, 2, 0)
                    mkl_k.onemkl_sgemm(
                        0, 0, nao * dk, nao, nocc, float(-.5 * k_factor),
                        int(tmp.data.ptr), nao * dk,
                        int(dfr_k.data.ptr), nocc,
                        0.0, int(dm_tensor.data.ptr), nao * dk, _kgrad_smode)
                else:
                    beta = 0
                    if j_factor != 0:
                        cp.multiply(dm[:,:,None], auxvec[aux0:aux1], out=dm_tensor)
                        beta = j_factor
                    contract('rij,qj->riq', dm_oo_rij[aux0:aux1], dfl_k, out=tmp_riq)
                    tmp[:] = tmp_riq.transpose(1, 2, 0)
                    contract('iqr,pi->pqr', tmp, dfr_k, -.5*k_factor, beta, out=dm_tensor)
                if _pack_sym is not None:
                    _pack_sym(dm_tensor, pair_addr_i32, nao, sym_add=(hermi != 1),
                              out=compressed[:,k0:k1])
                elif hermi == 1:
                    cp.take(dm_tensor.reshape(-1,dk), pair_addresses, axis=0,
                            out=compressed[:,k0:k1])
                else:
                    dm_tensor1 = ndarray((nao,nao,dk), buffer=buf2)
                    dm_tensor1[:] = dm_tensor.transpose(1,0,2)
                    dm_tensor1[:] += dm_tensor
                    cp.take(dm_tensor1.reshape(-1,dk), pair_addresses, axis=0,
                            out=compressed[:,k0:k1])
            invoke = kern
            if groups is not None:
                schedule = _exchange_gradient_plan(
                    nao, groups, uniq_l_ctr_aux[kbatch:kend, 0], ksh_offsets_cpu[kbatch:kend+1],
                    contracted=contracted)
                if schedule is not None:
                    plan, jobs = schedule[:2]
                    if contracted and len(schedule[2]):
                        _contracted_gradient(
                            schedule[2], jobs, int3c2e_envs, bas_ij_idx, ao_pair_loc,
                            ksh_offsets_gpu[kbatch:kend+1], aux_ao_offset,
                            compressed, ejk, ejk_aux, status, omega, lr_factor, sr_factor, dm_tol)
                        if not plan[:, 1].any():
                            continue
                    invoke = partial(libvhf_rys.sum_ejk_int3c2e_ip1_scheduled,
                                     ctypes.c_void_p(plan.ctypes.data),
                                     ctypes.c_void_p(jobs.data.ptr), *striped_args)
            err = invoke(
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
        if direct and _use_kgrad_f32:
            sparse.check_projection()
        if status is not None and int(status.get()[0]):
            raise RuntimeError('Invalid shell data in contracted exchange gradient')
        buf = buf1 = buf2 = compressed = dm_tensor = tmp = None
        if stripes > 1:
            ejk = ejk.sum(axis=0)
            ejk_aux = ejk_aux.sum(axis=0)
    if hermi == 1:
        ejk *= 2
        ejk_aux *= 2
    t0 = log.timer_debug1('contract int3c2e_ejk_ip1', *t0)

    if auxbasis_response:
        # (d/dX P|Q) contributions
        if j_factor == 0:
            dm_aux = None
        else:
            dm_aux = auxvec[:,None] * auxvec
        if exchange_gram is not None:
            dm_aux = exchange_gram
        elif (j_factor == 0 and dm_factor_l is dm_factor_r and n_devs == 1
                and getattr(dfobj_cache, '_fixed_geometry', False) and naux >= 2048
                and getattr(cp, '__gpu4pyscf_cupy_facade__', False)
                and dm_oo.dtype == np.float64 and dm_oo.flags.c_contiguous):
            dm_aux = _auxiliary_gram(dm_oo, -.5*k_factor)
        elif dm_factor_l is dm_factor_r:
            dm_aux = contract('rij,sij->rs', dm_oo, dm_oo,
                              alpha=-.5*k_factor, beta=j_factor, out=dm_aux)
        else:
            dm_aux = contract('rij,sji->rs', dm_oo, dm_oo,
                              alpha=-.5*k_factor, beta=j_factor, out=dm_aux)
        # Read the symmetric Gram directly, skipping a dense permutation.
        # Large inputs require SYRK and an explicit triangle copy above.
        # Smaller generic contractions are checked for exact symmetry.
        response = None
        if (j_factor == 0 and hermi == 1 and dm_factor_l is dm_factor_r
                and n_devs == 1 and can_reuse_cderi and naux >= 256
                and getattr(dfobj_cache, '_fixed_geometry', False)
                and getattr(cp, '__gpu4pyscf_cupy_facade__', False)
                and (exchange_gram is not None or naux < 2048
                     or (dm_oo.dtype == np.float64 and dm_oo.flags.c_contiguous))):
            from gpu4pyscf.df.grad._auxiliary import molecular_auxiliary
            response = molecular_auxiliary(libvhf_rys, auxmol, dm_aux, aux_sorting,
                                           omega, lr_factor, sr_factor)
        if response is None:
            dm_aux = dm_aux[aux_sorting[:,None], aux_sorting]
            response = int2c2e_ip1_per_atom(auxmol, dm_aux, omega, lr_factor, sr_factor)
        ejk_aux -= cp.asarray(response)
        t0 = log.timer_debug1('contract int2c2e_ip1', *t0)
        ejk += ejk_aux

    ejk = ejk.get()
    return ejk


def _coulomb_auxiliary(mol, auxmol, auxvec, hermi, dfobj):
    """Differentiate the molecular auxiliary metric at a rank-one J fit."""
    if (hermi == 1 and getattr(cp, '__gpu4pyscf_cupy_facade__', False)
            and getattr(dfobj, '_fixed_geometry', False) and multi_gpu.num_devices == 1
            and auxmol.nao >= 256 and mol.mol.omega == 0 and auxmol.omega == 0):
        from gpu4pyscf.df.grad._auxiliary import molecular_auxiliary
        response = molecular_auxiliary(libvhf_rys, auxmol, auxvec, None, 0., 1., 1.)
        if response is not None:
            return response
    dm_aux = auxvec[:, None] * auxvec
    return cp.asarray(int2c2e_ip1_per_atom(auxmol, dm_aux))


def _j_energy_per_atom(int3c2e_opt, dm, hermi=0, auxbasis_response=True, verbose=None, dfobj_j=None):
    '''
    Computes the first-order derivatives of the Coulomb energy
    '''
    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    dm_orig = dm
    dm = mol.apply_C_mat_CT(dm)
    if hermi != 1:
        dm = transpose_sum(dm, inplace=True)
        dm[:] *= .5
    # Reuse SCF's fast multi-tile MD j_engine + cached j2c solver when available
    # (~0.5s vs ~10.3s for single-tile Rys contract_dm + int2c2e + cholesky).
    _j_eng = None
    _cd_entry = None
    if dfobj_j is not None:
        if getattr(dfobj_j, 'j_auxbasis', None) is not None:
            _j_eng = getattr(dfobj_j, '_j_engine_j', None)
            _cd_entry = getattr(dfobj_j, '_cd_j2c_j', None)
        else:
            _j_eng = getattr(dfobj_j, 'j_engine', None)
            _cd_entry = getattr(dfobj_j, '_cd_j2c', None)
    if (_j_eng is not None and _cd_entry is not None and
            _j_eng.auxmol.mol.nao == auxmol.mol.nao and
            getattr(_j_eng.mol.mol, 'omega', 0) == getattr(mol.mol, 'omega', 0)):
        dm_je = _j_eng.mol.apply_C_mat_CT(dm_orig)
        if hermi != 1:
            dm_je = transpose_sum(dm_je, inplace=True)
            dm_je[:] *= .5
        cached = getattr(dfobj_j, '_inc_j_cache', None)
        # The incremental fit accumulates screened changes to the density.
        # Near convergence the resulting energy depends on the SCF history.
        # A single direct contraction at the final density gives both the
        # gradient fit and E_J = b.T @ M^-1 @ b / 2.
        refine = hermi == 1 and getattr(dfobj_j, '_refine_coulomb', False)
        if (not refine and hermi == 1 and cached is not None and cached[1] is _j_eng
                and cached[5] is not None and cached[2].shape == dm_orig.shape
                and bool(cp.all(dm_orig == cached[2]))):
            rhoj = cached[5]
        else:
            rhoj = _j_eng.contract_dm(dm_je, hermi=1)
            rhoj = _j_eng.auxmol.apply_CT_dot(rhoj, axis=-1)
            direct = rhoj
            j2c_cd, tag = _cd_entry
            if tag == 'cd':
                rhoj = solve_triangular(j2c_cd, rhoj, lower=True)
                rhoj = solve_triangular(j2c_cd.T, rhoj, lower=False)
            else:
                rhoj = rhoj.dot(j2c_cd).dot(j2c_cd.T)
            if refine:
                dfobj_j._last_grad_ej = .5 * float(rhoj.ravel().dot(direct.ravel()))
        auxvec = auxmol.C_dot_mat(rhoj)
        naux = len(auxvec)
        t0 = log.timer_debug1('contract dm (fast j_engine)', *t0)
        _md_lmax = int(_j_eng.mol.uniq_l_ctr[:, 0].max())
        if (_md_lmax * 2 + 1 <= 8 and
                getattr(mol.mol, 'omega', 0) == 0 and
                os.environ.get('GPU4PYSCF_JGRAD_MD', '1') == '1'):
            auxvec_je = _j_eng.auxmol.apply_C_dot(rhoj, axis=-1)
            ej_gpu, ej_aux = _j_eng.ej_ip1(dm_je, auxvec_je, auxbasis_response=auxbasis_response)
            ej = (ej_gpu * 2).get()
            t0 = log.timer_debug1('contract md ej_int3c2e_ip1', *t0)
            if auxbasis_response:
                ej_aux *= 2
                ej_aux -= _coulomb_auxiliary(mol, auxmol, auxvec, hermi, dfobj_j)
                ej += ej_aux.get()
            t0 = log.timer_debug1('contract int2c2e_ip1', *t0)
            return ej
    else:
        auxvec = int3c2e_opt.contract_dm(dm, hermi=1)
        naux = len(auxvec)
        t0 = log.timer_debug1('contract dm', *t0)
        j2c = int2c2e(auxmol)

        auxvec = auxmol.CT_dot_mat(auxvec)
        if mol.omega <= 0 and not auxmol.mol.cart:
            auxvec = _gen_metric_solver(j2c, 'CD')(auxvec)
        else:
            auxvec = _gen_metric_solver(j2c, 'ED')(auxvec)
        auxvec = auxmol.C_dot_mat(auxvec)
        j2c = None

    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
        gout_width=54, deriv=(1,0,0))
    lmax = mol.uniq_l_ctr[:,0].max()
    laux = auxmol.uniq_l_ctr[:,0].max()
    shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
        int3c2e_opt.bas_ij_cache, nsp_per_block[0]*16)
    # Larger ksh batches on 1 tile cut atomicAdd contention; smaller on multi-tile for balance
    n_devs = multi_gpu.num_devices
    _k_grp = 128 if (n_devs == 1 and getattr(cp, '__gpu4pyscf_cupy_facade__', False)) else 16
    _, aux_counts = _split_l_ctr_groups(
        auxmol.uniq_l_ctr, auxmol.l_ctr_counts, [_k_grp]*(laux+1))
    ksh_offsets_cpu = np.append(0, np.cumsum(aux_counts))
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    rys = _get_rys_table()
    kern = libvhf_rys.sum_ejk_int3c2e_ip1
    n_ksh_blocks = len(ksh_offsets_cpu) - 1
    if n_devs > 1 and n_ksh_blocks >= n_devs and getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        # Shard J-gradient sum_ejk_int3c2e_ip1 across all PVC tiles using
        # angular-momentum-weighted ksh splits so high-L aux shells balance cleanly.
        from pyscf.gto.mole import ANG_OF
        l_aux_sh = auxmol._bas[:, ANG_OF]
        k_weights = np.array([
            float(np.sum(l_aux_sh[k0:k1] + 1.5))
            for k0, k1 in zip(ksh_offsets_cpu[:-1], ksh_offsets_cpu[1:])
        ], dtype=np.float64)
        k_cdf = np.cumsum(k_weights)
        tot_kw = float(k_cdf[-1]) if len(k_cdf) > 0 else 0.0
        if tot_kw > 0:
            k_splits = [0] + [int(np.searchsorted(k_cdf, tot_kw * i / n_devs)) for i in range(1, n_devs)] + [n_ksh_blocks]
        else:
            k_splits = list(np.linspace(0, n_ksh_blocks, n_devs + 1, dtype=int))
        dm_h = dm.get()
        auxvec_h = auxvec.get()
        sp_off_h = shl_pair_offsets.get()
        bas_ij_h = bas_ij_idx.get()
        ksh_off_h = ksh_offsets_gpu.get()
        gout_h = gout_stride.get()
        n_sp_blocks = len(sp_off_h) - 1
        tile_handles = []
        for d in range(n_devs):
            kb0, kb1 = int(k_splits[d]), int(k_splits[d + 1])
            if kb1 <= kb0:
                continue
            with cp.cuda.Device(d):
                envs_d = int3c2e_envs if d == int3c2e_envs.device.id else int3c2e_envs.copy()
                rys_d = _get_rys_table()
                dm_d = cp.asarray(dm_h)
                auxvec_d = cp.asarray(auxvec_h)
                sp_off_d = cp.asarray(sp_off_h)
                bas_ij_d = cp.asarray(bas_ij_h)
                ksh_off_d = cp.asarray(ksh_off_h[kb0:kb1 + 1], dtype=np.int32)
                gout_d = cp.asarray(gout_h)
                ej_d = cp.zeros((mol.natm, 3))
                if auxbasis_response:
                    ej_aux_d = cp.zeros_like(ej_d)
                    ej_aux_ptr_d = ctypes.cast(ej_aux_d.data.ptr, ctypes.c_void_p)
                else:
                    ej_aux_d = None
                    ej_aux_ptr_d = lib.c_null_ptr()
                err = kern(
                    ctypes.cast(ej_d.data.ptr, ctypes.c_void_p), ej_aux_ptr_d,
                    ctypes.cast(dm_d.data.ptr, ctypes.c_void_p),
                    ctypes.cast(auxvec_d.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(1),
                    ctypes.byref(envs_d), ctypes.byref(rys_d),
                    ctypes.c_int(shm_size_max),
                    ctypes.c_int(n_sp_blocks),
                    ctypes.c_int(kb1 - kb0),
                    ctypes.cast(sp_off_d.data.ptr, ctypes.c_void_p),
                    ctypes.cast(bas_ij_d.data.ptr, ctypes.c_void_p),
                    ctypes.cast(ksh_off_d.data.ptr, ctypes.c_void_p),
                    ctypes.cast(gout_d.data.ptr, ctypes.c_void_p),
                    lib.c_null_ptr(),
                    ctypes.c_int(0),
                    ctypes.c_int(0), ctypes.c_int(0),
                    ctypes.c_int(naux), ctypes.c_int(mol.natm),
                    ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
                if err != 0:
                    raise RuntimeError('int3c2e_ejk_ip1 failed')
                tile_handles.append((d, ej_d, ej_aux_d, dm_d, auxvec_d, sp_off_d,
                                     bas_ij_d, ksh_off_d, gout_d, envs_d, rys_d))
        ej_sum = np.zeros((mol.natm, 3), dtype=np.float64)
        ej_aux_sum = np.zeros((mol.natm, 3), dtype=np.float64)
        for d, ej_d, ej_aux_d, *_rest in tile_handles:
            with cp.cuda.Device(d):
                ej_sum += ej_d.get()
                if ej_aux_d is not None:
                    ej_aux_sum += ej_aux_d.get()
        ej = ej_sum * 2
        if auxbasis_response:
            ej_aux = cp.asarray(ej_aux_sum)
    else:
        ej = cp.zeros((mol.natm, 3))
        if auxbasis_response:
            ej_aux = cp.zeros_like(ej)
            ej_aux_ptr = ctypes.cast(ej_aux.data.ptr, ctypes.c_void_p)
        else:
            ej_aux_ptr = lib.c_null_ptr()

        err = kern(
            ctypes.cast(ej.data.ptr, ctypes.c_void_p), ej_aux_ptr,
            ctypes.cast(dm.data.ptr, ctypes.c_void_p),
            ctypes.cast(auxvec.data.ptr, ctypes.c_void_p),
            ctypes.c_int(1),
            ctypes.byref(int3c2e_envs), ctypes.byref(rys),
            ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1),
            ctypes.c_int(len(ksh_offsets_cpu) - 1),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets_gpu.data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            lib.c_null_ptr(),
            ctypes.c_int(0),
            ctypes.c_int(0), ctypes.c_int(0),
            ctypes.c_int(naux), ctypes.c_int(mol.natm),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('int3c2e_ejk_ip1 failed')
        ej *= 2
        ej = ej.get()
    t0 = log.timer_debug1('contract int3c2e_ejk_ip1', *t0)

    # (d/dX P|Q) contributions
    if auxbasis_response:
        ej_aux *= 2
        #ej_aux += .5*contract_h1e_dm(auxmol, auxmol.intor('int2c2e_ip1'), dm_aux)
        ej_aux -= _coulomb_auxiliary(mol, auxmol, auxvec, hermi, dfobj_j)
        ej += ej_aux.get()
    t0 = log.timer_debug1('contract int2c2e_ip1', *t0)
    return ej

def _factorize_dm(mol, dm, hermi):
    dm_factor_l, dm_factor_r = factorize_dm(dm, hermi)
    axis = dm_factor_l.ndim - 2
    dm_factor_l = mol.apply_C_dot(dm_factor_l, axis=axis)
    if dm_factor_r is None:
        dm_factor_r = dm_factor_l
    else:
        dm_factor_r = mol.apply_C_dot(dm_factor_r, axis=axis)
    if hasattr(dm, 'symmetrize'):
        # See the convention in _make_factorized_dm provided by df_jk.py
        if dm.symmetrize == 1:
            dm_factor_l, dm_factor_r = (cp.hstack([dm_factor_l, dm_factor_r]),
                                        cp.hstack([dm_factor_r, dm_factor_l]))
        elif dm.symmetrize == 2:
            dm_factor_l, dm_factor_r = (cp.hstack([dm_factor_l, dm_factor_r]),
                                        cp.hstack([dm_factor_r,-dm_factor_l]))
    return dm_factor_l, dm_factor_r

class Gradients(rhf_grad.Gradients):

    _keys = {'with_df', 'auxbasis_response'}

    auxbasis_response = True

    def check_sanity(self):
        assert isinstance(self.base, df.df_jk._DFHF)

    def energy_ee(self, mol, dm):
        return self.jk_energy_per_atom(dm, hermi=1)

    def jk_energy_per_atom(self, dm=None, j_factor=1, k_factor=1, *,
                           omega=None, lr_factor=None, sr_factor=None,
                           hermi=0, verbose=None):
        r'''Compute the first-order derivatives of the Coulomb and exchange
        energies with respect to atomic positions.

            j_factor * dE_J / dR - k_factor * dE_K / dR

        Parameters
        ----------
        dm : ndarray or sequence of ndarray, optional
            Density matrix or (for UKS) a sequence of density matrices.
        j_factor : float, optional
            Scaling factor applied to the Coulomb (J) contribution.
        k_factor : float, optional
            Scaling factor applied to the exchange (K) contribution.
        omega : float, optional
            Range-separation parameter. Together with ``lr_factor`` and
            ``sr_factor``, defines the range-separated Coulomb operator used in
            exchange (K) matrix evaluation:
                lr_factor * erf(omega * r) / r + sr_factor * erfc(omega * r) / r.
        lr_factor : float, optional
            Scaling factor for the long-range interaction,
        sr_factor : float, optional
            Scaling factor for the short-range interaction,
        hermi : int, optional
            Symmetry of the density matrix:
            - ``0``: no symmetry
            - ``1``: Hermitian
            - ``2``: anti-Hermitian

        Notes
        -----
        When omega, lr_factor, and sr_factor parameters are specified, the K
        contribution is evaluated using the attenuated Coulomb operator.

        Returns
        -------
        Array of shape ``(natm, 3)`` containing the derivative of the weighted
        Coulomb and exchange energy with respect to the Cartesian coordinates of
        each atom.
        '''
        mf = self.base
        if dm is None: dm = mf.make_rdm1()
        if getattr(mf, 'only_dfj', False) and k_factor != 0:
            # Exchange is exact in the SCF, so its gradient must be exact too.
            ejk = rhf_grad.Gradients.jk_energy_per_atom(
                self, dm, 0, k_factor, omega=omega, lr_factor=lr_factor,
                sr_factor=sr_factor, hermi=hermi, verbose=verbose)
            if j_factor != 0:
                ejk = ejk + self.jk_energy_per_atom(
                    dm, j_factor, 0, hermi=hermi, verbose=verbose)
            return ejk
        mol = mf.with_df.mol
        if j_factor != 0 and k_factor != 0 and getattr(mf.with_df, 'j_auxbasis', None) is not None:
            # Separate J and K gradients when a distinct j_auxbasis is configured.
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
            # Check if SCF cached a matching cderi tensor we can reuse for dm_oo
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
        plan = mf.with_df
        if (df_cache is not None and k_factor and not j_factor
                and getattr(mf.with_df, '_exchange_cutoff', None) is not None):
            plan = df_cache
        grad_cutoff = getattr(plan, 'int3c2e_cutoff', 1e-14)
        # Cache Int3c2eOpt across J-grad (omega=0) and RSH K-grad (lr_factor>0)
        # when mol/auxmol/cutoff match, avoiding a redundant ~3.5s pair-list rebuild.
        _opt_cache = getattr(self, '_int3c2e_opt_cache', None)
        _opt_key = (id(mol), id(auxmol), grad_cutoff, 0.0 if (omega is None or omega == 0 or (lr_factor is not None and lr_factor > 0)) else float(omega))
        int3c2e_opt = None
        if _opt_key[3] == 0 and getattr(mf.with_df, '_fixed_geometry', False):
            int3c2e_opt = plan._fixed_geometry_intopt(mol, auxmol, grad_cutoff)
        if int3c2e_opt is None and _opt_cache is not None and _opt_cache[0] == _opt_key:
            int3c2e_opt = _opt_cache[1]
        if int3c2e_opt is None:
            _om_build = None if _opt_key[3] == 0.0 else omega
            with mol.with_range_coulomb(_om_build), auxmol.with_range_coulomb(_om_build):
                sorted_mol = SortedMole.from_mol(mol, decontract=True)
                int3c2e_opt = Int3c2eOpt(sorted_mol, auxmol).build(cutoff=grad_cutoff)
            self._int3c2e_opt_cache = (_opt_key, int3c2e_opt)
        return _jk_energy_per_atom(
            int3c2e_opt, dm, j_factor, k_factor, hermi=hermi,
            auxbasis_response=self.auxbasis_response, verbose=verbose,
            omega=omega, lr_factor=lr_factor, sr_factor=sr_factor,
            dfobj_cache=df_cache, dfobj_j=(mf.with_df if k_factor == 0 else None),
            dm_tol=getattr(self, '_kgrad_dm_tol', None))

Grad = Gradients
