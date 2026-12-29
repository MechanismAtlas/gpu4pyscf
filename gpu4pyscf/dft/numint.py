# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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
import os
import itertools
import contextlib
import warnings
from enum import Enum
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cupy
from pyscf import gto, lib
from pyscf.dft import libxc as libxc_cpu
from pyscf.dft import numint
from pyscf.gto.eval_gto import NBINS, CUTOFF
from gpu4pyscf.gto.mole import basis_seg_contraction
from gpu4pyscf.lib.cupy_helper import (
    contract, get_avail_mem, load_library, add_sparse, release_gpu_stack, transpose_sum,
    grouped_dot, grouped_gemm, reduce_to_device, take_last2d, ndarray,
    batched_vec_norm2, batched_vec_dot, MEMPOOL_THRESHOLD)
from gpu4pyscf.dft import xc_deriv, libxc
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.multi_gpu import lru_cache
from gpu4pyscf import __config__
from gpu4pyscf.__config__ import num_devices

LMAX_ON_GPU = 8
BAS_ALIGNED = 1
MIN_BLK_SIZE = getattr(__config__, 'min_grid_blksize', 4096)
ALIGNED = getattr(__config__, 'grid_aligned', 16*16)
AO_ALIGNMENT = getattr(__config__, 'ao_aligned', 16)
AO_THRESHOLD = 1e-10
GB = 1024*1024*1024
NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD = 1e-10

# Should we release the cupy cache?
FREE_CUPY_CACHE = False

libgdft = load_library('libgdft')
libgdft.GDFTeval_gto.restype = ctypes.c_int
libgdft.GDFTcontract_rho.restype = ctypes.c_int
libgdft.GDFTscale_ao.restype = ctypes.c_int
libgdft.GDFTdot_ao_dm_sparse.restype = ctypes.c_int
libgdft.GDFTdot_ao_ao_sparse.restype = ctypes.c_int
libgdft.GDFTdot_aow_ao_sparse.restype = ctypes.c_int

class VV10EmulationMode(Enum):
    FULL_DOUBLE = 0
    FFLOAT_CONSERVATIVE = 1 # SCF energy (per step) error down to 1e-10 guaranteed

def eval_ao(mol, coords, deriv=0, shls_slice=None, nao_slice=None, ao_loc_slice=None,
            non0tab=None, out=None, verbose=None, ctr_offsets_slice=None, gdftopt=None,
            transpose=True, screening_info=None):
    '''Evaluate AO values on the given coordinates.

    Args:
        mol: regular mol object or gdftopt._sorted_mol.

    Kwargs:
        shls_slice: Not supported.
        nao_slice, ao_loc_slice, ctr_offsets_slice:
            Unused legacy arguments
        screening_info: Internal grid-screening metadata.

    Returns:
        ao (out): comp x nao_slice x ngrids, ao is in C-contiguous.
            comp x ngrids x nao_slice if tranpose, be compatiable with PySCF.
            The order of AO values is the AO direction is consistent with mol.
    '''
    if shls_slice is not None:
        raise NotImplementedError('shls_slice is not supported by GPU eval_ao')

    if gdftopt is None:
        gdftopt = _GDFTOpt.from_mol(mol)

    opt = gdftopt
    if mol not in [opt.mol, opt._sorted_mol]:
        raise RuntimeError("mol object is not compatible with gdftopt.")

    _sorted_mol = opt._sorted_mol

    if screening_info is None:
        shls_idx = cupy.arange(_sorted_mol.nbas, dtype=np.int32)
        ctr_offsets = opt.l_ctr_offsets
        ctr_offsets_slice = opt.l_ctr_offsets
        ao_loc_slice = cupy.asarray(_sorted_mol.ao_loc_nr())
        nao_slice = _sorted_mol.nao
    else:
        assert mol is gdftopt._sorted_mol
        nao_slice, shls_idx, ao_loc_slice, ctr_offsets_slice = screening_info
        ctr_offsets = opt.l_ctr_offsets

    nctr = ctr_offsets.size - 1
    ngrids = coords.shape[0]
    coords = cupy.asarray(coords, order='F')
    comp = (deriv+1)*(deriv+2)*(deriv+3)//6
    stream = cupy.cuda.get_current_stream()

    out = ndarray((comp, nao_slice, ngrids), buffer=out)

    err = libgdft.GDFTeval_gto(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.c_int(deriv), ctypes.c_int(_sorted_mol.cart),
        ctypes.cast(coords.data.ptr, ctypes.c_void_p), ctypes.c_int(ngrids),
        ctypes.cast(shls_idx.data.ptr, ctypes.c_void_p),
        ctypes.cast(ao_loc_slice.data.ptr, ctypes.c_void_p),
        ctypes.c_int(nao_slice),
        ctr_offsets.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(nctr),
        ctr_offsets_slice.ctypes.data_as(ctypes.c_void_p),
        _sorted_mol._bas.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(opt.envs_cache),
        ctypes.cast(stream.ptr, ctypes.c_void_p))

    if err != 0:
        raise RuntimeError('CUDA Error in evaluating AO')

    if mol is not _sorted_mol:
        # mol is identical _sorted_mol if eval_ao is evaluated within the
        # NumInt.block_loop. AO sorting will be executed either on the density
        # matrix or the final output of the Vxc matrix only.
        # To allow eval_ao working with a general case, AOs are sorted for
        # general mol objects.
        coeff = cupy.asarray(opt.coeff)
        out = contract('nig,ij->njg', out, coeff)

    if transpose:
        out = out.transpose(0,2,1)

    if deriv == 0:
        out = out[0]
    return out

def eval_rho(mol, ao, dm, non0tab=None, xctype='LDA', hermi=0,
             with_lapl=False, verbose=None, buf=None):
    xctype = xctype.upper()
    if xctype in ('LDA', 'HF'):
        nao, ngrids = ao.shape
    else:
        nao, ngrids = ao[0].shape

    dm = cupy.asarray(dm)
    if buf is not None:
        buf = cupy.ndarray((nao,ngrids), dtype=dm.dtype, memptr=buf.data)
    if xctype in ('LDA', 'HF'):
        c0 = dm.dot(ao, out=buf)
        rho = _contract_rho(c0, ao)
    elif xctype in ('GGA', 'NLC'):
        rho = cupy.empty((4,ngrids))
        c0 = dm.dot(ao[0], out=buf)
        rho[0] = _contract_rho(c0, ao[0])
        for i in range(1, 4):
            _contract_rho(c0, ao[i], rho=rho[i])
        if hermi:
            rho[1:4] *= 2  # *2 for + einsum('pi,ij,pj->p', ao[i], dm, ao[0])
        else:
            c0 = dm.T.dot(ao[0], out=c0)
            for i in range(1, 4):
                rho[i] += _contract_rho(ao[i], c0)
    else:  # meta-GGA
        assert not with_lapl
        rho = cupy.empty((5,ngrids))
        tau_idx = 4
        c0 = dm.dot(ao[0], out=buf)
        rho[0] = _contract_rho(c0, ao[0])

        rho[tau_idx] = 0
        for i in range(1, 4):
            _contract_rho(c0, ao[i], rho=rho[i])
        for i in range(1, 4):
            c1 = dm.dot(ao[i], out=c0)
            rho[tau_idx] += _contract_rho(c1, ao[i])
            if hermi:
                rho[i] *= 2
            else:
                rho[i] += _contract_rho(c1, ao[0])
        rho[tau_idx] *= .5  # tau = 1/2 (\nabla f)^2

    return rho

def eval_rho1(mol, ao, mo_coeff, mo_occ, non0tab=None, xctype='LDA',
              with_lapl=False, verbose=None):
    raise NotImplementedError

def _eval_rho2(ao, cpos, xctype, with_lapl=False, buf=None, rho=None):
    if xctype == 'LDA' or xctype == 'HF':
        _, ngrids = ao.shape
        nvar = 1
    elif xctype in ('GGA', 'NLC'):
        _, ngrids = ao[0].shape
        nvar = 2
    else:
        _, ngrids = ao[0].shape
        nvar = 4 if (not with_lapl and getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and
                     cpos.flags.c_contiguous and ao.flags.c_contiguous and
                     (rho is None or rho.flags.c_contiguous) and
                     cpos.dtype == np.float64 and ao.dtype == np.float64 and
                     buf is not None and buf.size >= 4 * cpos.shape[1] * ngrids) else 2

    nmo = cpos.shape[1]
    buf = ndarray((nvar,nmo,ngrids), dtype=cpos.dtype, buffer=buf)
    if rho is None:
        if xctype == 'LDA' or xctype == 'HF':
            rho = cupy.empty((ngrids))
        elif xctype in ('GGA', 'NLC'):
            rho = cupy.empty((4,ngrids))
        else:   ## meta-GGA
            rho = cupy.empty((5,ngrids))

    if xctype == 'LDA' or xctype == 'HF':
        c0 = cupy.dot(cpos.T, ao, out=buf[0])
        _contract_rho(c0, c0, rho=rho)
    elif xctype in ('GGA', 'NLC'):
        c0 = cupy.dot(cpos.T, ao[0], out=buf[0])
        _contract_rho(c0, c0, rho=rho[0])
        for i in range(1, 4):
            c1 = cupy.dot(cpos.T, ao[i], out=buf[1])
            _contract_rho(c0, c1, rho=rho[i])
        rho[1:] *= 2
    elif nvar == 4:
        # Fast SYCL path: 4 direct onemkl_dgemm calls + 1 fused GDFTcontract_rho_mgga
        # avoids 17 per-block dpnp Python wrapper calls (~5x lower CPU dispatch overhead).
        nao_sub = cpos.shape[0]
        mkl = cupy.cuda.cublas._onemkl()
        cpos_ptr = int(cpos.data.ptr)
        ao_base = int(ao.data.ptr)
        buf_base = int(buf.data.ptr)
        ao_step = nao_sub * ngrids * 8
        buf_step = nmo * ngrids * 8
        for i in range(4):
            mkl.onemkl_dgemm(
                0, 1, ngrids, nmo, nao_sub,
                1.0, ao_base + i * ao_step, ngrids,
                cpos_ptr, nmo,
                0.0, buf_base + i * buf_step, ngrids)
        _contract_rho_mgga(buf, buf, rho=rho)
    else: # meta-GGA
        assert not with_lapl
        tau_idx = 4
        c0 = cupy.dot(cpos.T, ao[0], out=buf[0])
        _contract_rho(c0, c0, rho=rho[0])
        rho[tau_idx] = 0
        for i in range(1, 4):
            c1 = cupy.dot(cpos.T, ao[i], out=buf[1])
            rho[i] = _contract_rho(c0, c1)
            rho[tau_idx] += _contract_rho(c1, c1)

        rho[1:4] *= 2
        rho[tau_idx] *= .5
    return rho

def eval_rho2(mol, ao, mo_coeff, mo_occ, non0tab=None, xctype='LDA',
              with_lapl=False, verbose=None, buf=None, out=None):
    xctype = xctype.upper()
    if getattr(cupy, '__gpu4pyscf_cupy_facade__', False):
        from gpu4pyscf.lib.dpnp_helper import _occupied_factors
        cpos = _occupied_factors(mo_coeff, mo_occ)
    else:
        cpos = mo_coeff[:,mo_occ>0]
        cpos *= mo_occ[mo_occ>0]**.5
    return _eval_rho2(ao, cpos, xctype, with_lapl, buf=buf, rho=out)

def eval_rho3(mol, ao, c0, mo1, non0tab=None, xctype='LDA',
              with_lapl=False, verbose=None):  # pragma: no cover
    warnings.warn(
        'eval_rho3 is deprecated. Use '
        'eval_rho4(mol, ao, mo0, mo1[None], xctype=xctype, hermi=1)[0].',
        DeprecationWarning, stacklevel=2)
    xctype = xctype.upper()
    if xctype == 'LDA' or xctype == 'HF':
        _, ngrids = ao.shape
    else:
        _, ngrids = ao[0].shape
    shls_slice = (0, mol.nbas)
    ao_loc = None #mol.ao_loc_nr()

    cpos1= mo1
    if xctype == 'LDA' or xctype == 'HF':
        c_0 = _dot_ao_dm(mol, ao, cpos1, non0tab, shls_slice, ao_loc)
        rho = _contract_rho(c0, c_0)
        rho *= 2.0
    elif xctype in ('GGA', 'NLC'):
        rho = cupy.empty((4,ngrids))
        c_0 = contract('nig,io->nog', ao, cpos1)
        _contract_rho(c0[0], c_0[0], rho=rho[0])
        for i in range(1, 4):
            _contract_rho(c_0[0], c0[i], rho=rho[i])
            rho[i] += _contract_rho(c0[0], c_0[i])
        rho *= 2.0
    else: # meta-GGA
        assert not with_lapl
        rho = cupy.empty((5,ngrids))
        tau_idx = 4
        c_0 = contract('nig,io->nog', ao, cpos1)
        #:rho[0] = numpy.einsum('pi,pi->p', c0, c0)
        rho[0] = _contract_rho(c0[0], c_0[0])
        rho[tau_idx] = 0
        for i in range(1, 4):
            #:rho[i] = numpy.einsum('pi,pi->p', c0, c1) * 2 # *2 for +c.c.
            #:rho[5] += numpy.einsum('pi,pi->p', c1, c1)
            rho[i] = _contract_rho(c_0[0], c0[i])
            rho[i]+= _contract_rho(c0[0], c_0[i])
            rho[tau_idx] += _contract_rho(c_0[i], c0[i])
        rho *= 2.0
        rho[tau_idx] *= .5
    return rho

def eval_rho4(mol, ao, mo0, mo1, non0tab=None, xctype='LDA', hermi=0,
              with_lapl=False, verbose=None, out=None):
    '''Evaluate density using first order orbitals. This density is typically
    derived from the non-symmetric density matrix (hermi=0) in TDDFT
    dm[i] = mo0.dot(mo1[i].T) and symmetric density matrix (hermi=1) in CPHF
    dm[i] = mo0.dot(mo1[i].T) + mo1[i].dot(mo0.T)

    ao: nd x nao x ng
    mo0: nao x nocc
    mo1: na x nao x nocc
    '''
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    xctype = xctype.upper()
    nocc = mo0.shape[1]
    na = mo1.shape[0]
    if xctype == 'LDA' or xctype == 'HF':
        _, ngrids = ao.shape
    else:
        _, ngrids = ao[0].shape
    if xctype == 'LDA':
        ncomp = 1
    elif xctype == 'GGA':
        ncomp = 4
    else:
        ncomp = 5

    rho = ndarray([na, ncomp, ngrids], buffer=out)

    if xctype == 'LDA' or xctype == 'HF':
        c0_buf = cupy.empty((nocc,ngrids))
        c_0_buf = cupy.empty((nocc,ngrids))
        c0 = cupy.dot(mo0.T, ao, out=c0_buf)
        for i in range(na):
            c_0 = contract('io,ig->og', mo1[i], ao, out=c_0_buf)
            _contract_rho(c0, c_0, rho=rho[i][0])
    elif xctype in ('GGA', 'NLC'):
        c0_buf = cupy.empty((ao.shape[0],nocc,ngrids))
        c_0_buf = cupy.empty((ao.shape[0],nocc,ngrids))
        c0 = contract('nig,io->nog', ao, mo0, out=c0_buf)
        for i in range(na):
            c_0 = contract('nig,io->nog', ao, mo1[i], out=c_0_buf)
            _contract_rho_gga(c0, c_0, rho=rho[i])
    else: # meta-GGA
        c0_buf = cupy.empty((ao.shape[0],nocc,ngrids))
        c_0_buf = cupy.empty((ao.shape[0],nocc,ngrids))
        assert not with_lapl
        c0 = contract('nig,io->nog', ao, mo0, out=c0_buf)
        for i in range(na):
            c_0 = contract('nig,io->nog', ao, mo1[i], out=c_0_buf)
            _contract_rho_mgga(c0, c_0, rho=rho[i])
    if hermi:
        # corresponding to the density of ao * mo1[i].dot(mo0.T) * ao
        rho *= 2.
    t0 = log.timer_debug2('contract rho', *t0)
    return rho

def _vv10_pairs(u, w, e, coords, rho_weight, omega, kappa, budget):
    """Evaluate symmetric VV10 interactions if a stripe fits the budget."""
    workspace = getattr(libgdft, 'VXC_vv10_pair_workspace', None)
    if workspace is None:
        return False
    n = len(coords)
    workspace.restype = ctypes.c_size_t
    row = workspace(ctypes.c_int(n))
    stripe = min(128, int(budget) // row)
    if stripe < 16:
        return False
    try:
        scratch = cupy.empty(row * stripe, dtype=np.uint8)
    except cupy.cuda.memory.OutOfMemoryError:
        # No output has been touched. Use the ordinary ordered FP64 sum.
        return False
    err = libgdft.VXC_vv10_pairs(
        *(ctypes.c_void_p(x.data.ptr) for x in (u, w, e, coords, rho_weight, omega, kappa)),
        ctypes.c_int(n), ctypes.c_void_p(scratch.data.ptr), ctypes.c_int(stripe),
        ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    if err:
        raise RuntimeError('SYCL VV10 pair evaluation failed')
    return True


def _vv10_fixed(rho, coords, weights, prefactor, coeff, beta, budget, scalar_energy=False):
    """Use one stable index for the fixed-grid pair kernel and its response."""
    n = len(weights)
    scan = getattr(libgdft, 'VXC_vv10_index', None)
    gather = getattr(libgdft, 'VXC_vv10_gather', None)
    scatter = getattr(libgdft, 'VXC_vv10_scatter', None)
    if (scan is None or gather is None or scatter is None or num_devices != 1
            or not 65536 <= n <= 2000000 or rho.shape != (4, n) or coords.shape != (n, 3)
            or weights.shape != (n,) or not np.isfinite([prefactor, coeff, beta]).all()
            or min(prefactor, coeff) <= 0. or (budget is not None and budget <= 0)):
        return None
    arrays = (rho, coords, weights)
    for a in arrays:
        if (a.dtype != np.float64 or not a.data.ptr or a.data.ptr % 8
                or any(s <= 0 or s % 8 or s // 8 >= 2**31 for s in a.strides)
                or sum((int(d) - 1) * (int(s) // 8) for d, s in zip(a.shape, a.strides)) >= 2**31):
            return None
    rs, ps, xs, ax, ws = (int(s) // 8 for a in arrays for s in a.strides)
    if max(ps, xs, ws) * n >= 2**31:
        return None
    if get_avail_mem(exclude_memory_pool=True) <= 1500000000 + 192 * n:
        return None

    ptr, size, real = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double
    r, x, w = (ptr(a.data.ptr) for a in arrays)
    q = ptr(cupy.cuda.get_current_stream().ptr)
    try:
        # One ordinal per point, one prefix per 128-point group, and a count.
        index = cupy.empty(n + (n + 127) // 128 + 1, dtype=np.int32)
        ix, slots = ptr(index.data.ptr), size(index.size)
        active = ctypes.c_int()
        rc = scan(n, r, ps, w, ws, real(NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD), ix, slots,
                  ctypes.byref(active), q)
        if rc == 1:
            return None
        if rc:
            raise RuntimeError('SYCL VV10 index failed')
        m = int(active.value)
        # The existing filtered FP64 path holds at least 15 doubles and
        # an integer index per live point. Retain that memory envelope.
        if not 65536 <= m <= n or index.nbytes > 16 * m:
            return None
        buf = cupy.empty((13, m), dtype=np.float64)
        data, words = ptr(buf.data.ptr), size(buf.size)
        rc = gather(n, m, ix, slots, r, x, w, rs, ps, xs, ax, ws,
                    real(prefactor), real(coeff), data, words, q)
        if rc == 1:
            return None
        if rc:
            raise RuntimeError('SYCL VV10 gather failed')
        # Use the same memory cap as the regular path. Allocate outputs
        # only after the pair workspace has been released.
        limit = min(2 << 30, get_avail_mem(exclude_memory_pool=True) // 16,
                    (2 << 30) if budget is None else budget)
        scalar = getattr(libgdft, 'VXC_vv10_scalar', None)
        if scalar_energy and scalar is not None:
            # Reuse the same stripe count. Two fields per stripe leave room
            # for all three output arrays even at the minimum active density.
            row = m + 64 * ((m + 1023) // 1024)
            stripe = min(128, int(limit) // (24 * row))
            if stripe >= 16:
                work = cupy.empty(2 * stripe * row, dtype=np.float64)
                out = cupy.empty((3, n), dtype=np.float64)
                rc = scalar(n, m, ix, slots, data, words, real(beta), ptr(work.data.ptr),
                            size(work.nbytes), stripe, ptr(out.data.ptr), size(out.size), q)
                if rc == 0:
                    return out[0], out[1:]
                if rc != 1:
                    raise RuntimeError('SYCL VV10 scalar response failed')
                del work, out
        if not _vv10_pairs(buf[10], buf[11], buf[12], buf[:3].reshape(m, 3),
                           buf[3], buf[4], buf[5], limit):
            return None
        out = cupy.empty((3, n), dtype=np.float64)
        rc = scatter(n, m, ix, slots, data, words, real(beta), ptr(out.data.ptr), size(out.size), q)
        if rc == 1:
            return None
        if rc:
            raise RuntimeError('SYCL VV10 scatter failed')
        return out[0], out[1:]
    except cupy.cuda.memory.OutOfMemoryError:
        return None


def _vv10nlc(rho_drho, coords, weights, nlc_pars,
             vv10_emulation_mode=VV10EmulationMode.FULL_DOUBLE, *, symmetric=False, motion=None,
             pair_budget=None, scalar_energy=False):
    """Return energy and the two pointwise potential components.

    With scalar_energy enabled, integrate the first result against rho * weights.
    The integrand can differ from the pointwise energy density. Grid response
    and callers using local values retain the original energy density.
    """
    assert isinstance(vv10_emulation_mode, VV10EmulationMode)

    kappa_prefactor = nlc_pars[0] * 1.5 * np.pi * (9 * np.pi)**(-1.0/6.0)
    C_in_omega = nlc_pars[1]
    beta = 0.03125 * (3.0 / nlc_pars[0]**2)**0.75

    ngrids_full = coords.shape[0]
    assert rho_drho.shape == (4, ngrids_full)
    assert coords.shape == (ngrids_full, 3)
    assert weights.shape == (ngrids_full,)

    if symmetric and motion is None and vv10_emulation_mode == VV10EmulationMode.FULL_DOUBLE:
        fixed = _vv10_fixed(rho_drho, coords, weights, kappa_prefactor, C_in_omega, beta,
                            pair_budget, scalar_energy)
        if fixed is not None:
            return fixed

    rho_i = rho_drho[0]

    rho_nonzero_mask = cupy.where(cupy.logical_and(
        rho_i >= NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD,
        cupy.abs(weights) > 1e-14,
    ))[0]

    rho_i = rho_i[rho_nonzero_mask]
    coords = cupy.ascontiguousarray(coords[rho_nonzero_mask])
    weights = weights[rho_nonzero_mask]
    ngrids = coords.shape[0]
    assert ngrids > 0

    nabla_rho_i = rho_drho[1:4, rho_nonzero_mask]
    gamma_i = batched_vec_norm2(nabla_rho_i.T)
    del nabla_rho_i

    omega_i         = cupy.empty(ngrids)
    domega_drho_i   = cupy.empty(ngrids)
    domega_dgamma_i = cupy.empty(ngrids)
    stream = cupy.cuda.get_current_stream()
    err = libgdft.VXC_vv10nlc_fock_eval_omega_derivative(
        ctypes.cast(omega_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(domega_drho_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(domega_dgamma_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(rho_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(gamma_i.data.ptr, ctypes.c_void_p),
        ctypes.c_double(C_in_omega),
        ctypes.c_int(ngrids),
        ctypes.cast(stream.ptr, ctypes.c_void_p),
    )
    if err != 0:
        raise RuntimeError('CUDA Error in vv10 Fock kernel')
    kappa_i = kappa_prefactor * rho_i**(1.0/6.0)
    dkappa_drho_i = kappa_prefactor * (1.0/6.0) * rho_i**(-5.0/6.0)

    rho_weight_i = rho_i * weights

    U_i = cupy.empty(ngrids)
    W_i = cupy.empty(ngrids)
    E_i = cupy.empty(ngrids)
    if vv10_emulation_mode == VV10EmulationMode.FULL_DOUBLE:
        if num_devices > 1 and ngrids >= 4096:
            # Distribute VV10 O(N^2) i-blocks across all available GPU tiles.
            chunk = (ngrids + num_devices - 1) // num_devices
            stream.synchronize()
            coords_h = coords.get()
            rw_h = rho_weight_i.get()
            om_h = omega_i.get()
            kp_h = kappa_i.get()

            # Launch asynchronously across all tiles from the main thread so
            # every tile executes in parallel in hardware without spawning a
            # ThreadPoolExecutor (avoids SYCL Scheduler rwlock / GIL deadlock).
            tile_handles = []
            for dev_id in range(num_devices):
                i0 = min(dev_id * chunk, ngrids)
                i1 = min(i0 + chunk, ngrids)
                cnt = i1 - i0
                if cnt <= 0:
                    continue
                with cupy.cuda.Device(dev_id):
                    st = cupy.cuda.get_current_stream()
                    if dev_id == 0:
                        c_d, rw_d, om_d, kp_d = coords, rho_weight_i, omega_i, kappa_i
                        u_d = U_i[i0:i1]
                        w_d = W_i[i0:i1]
                        e_d = E_i[i0:i1]
                    else:
                        c_d = cupy.asarray(coords_h)
                        rw_d = cupy.asarray(rw_h)
                        om_d = cupy.asarray(om_h)
                        kp_d = cupy.asarray(kp_h)
                        u_d = cupy.empty(cnt)
                        w_d = cupy.empty(cnt)
                        e_d = cupy.empty(cnt)
                    err_d = libgdft.VXC_vv10nlc_fock_eval_UWE_range(
                        ctypes.cast(u_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(w_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(e_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(c_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(rw_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(om_d.data.ptr, ctypes.c_void_p),
                        ctypes.cast(kp_d.data.ptr, ctypes.c_void_p),
                        ctypes.c_int(ngrids),
                        ctypes.c_int(i0),
                        ctypes.c_int(cnt),
                        ctypes.cast(st.ptr, ctypes.c_void_p),
                    )
                    if err_d != 0:
                        raise RuntimeError(f'VV10 Fock kernel failed on device {dev_id}')
                    tile_handles.append((dev_id, i0, i1, c_d, rw_d, om_d, kp_d, u_d, w_d, e_d))

            for dev_id, i0, i1, _c, _rw, _om, _kp, u_d, w_d, e_d in tile_handles:
                with cupy.cuda.Device(dev_id):
                    cupy.cuda.get_current_stream().synchronize()
                    if dev_id != 0:
                        u_h, w_h, e_h = u_d.get(), w_d.get(), e_d.get()
                    else:
                        u_h = w_h = e_h = None
                if u_h is not None:
                    U_i[i0:i1] = cupy.asarray(u_h)
                    W_i[i0:i1] = cupy.asarray(w_h)
                    E_i[i0:i1] = cupy.asarray(e_h)
            err = 0
        elif motion is not None:
            err = motion.vv10(U_i, W_i, E_i, coords, rho_weight_i, omega_i, kappa_i,
                              rho_i, rho_nonzero_mask, beta)
        elif (symmetric and ngrids >= 65536 and
              _vv10_pairs(U_i, W_i, E_i, coords, rho_weight_i, omega_i, kappa_i,
                          min(2 << 30, get_avail_mem(exclude_memory_pool=True) // 16,
                              (2 << 30) if pair_budget is None else pair_budget))):
            err = 0
        else:
            err = libgdft.VXC_vv10nlc_fock_eval_UWE(
                ctypes.cast(U_i.data.ptr, ctypes.c_void_p),
                ctypes.cast(W_i.data.ptr, ctypes.c_void_p),
                ctypes.cast(E_i.data.ptr, ctypes.c_void_p),
                ctypes.cast(coords.data.ptr, ctypes.c_void_p),
                ctypes.cast(rho_weight_i.data.ptr, ctypes.c_void_p),
                ctypes.cast(omega_i.data.ptr, ctypes.c_void_p),
                ctypes.cast(kappa_i.data.ptr, ctypes.c_void_p),
                ctypes.c_int(ngrids),
                ctypes.cast(stream.ptr, ctypes.c_void_p),
            )
    elif vv10_emulation_mode == VV10EmulationMode.FFLOAT_CONSERVATIVE:
        libgdft.VXC_vv10nlc_fock_eval_UWE_emulated_workspace_bytes.restype = ctypes.c_size_t
        workspace_nbytes = libgdft.VXC_vv10nlc_fock_eval_UWE_emulated_workspace_bytes(
            ctypes.c_int(ngrids)
        )
        workspace = cupy.empty(workspace_nbytes, dtype=cupy.uint8)
        err = libgdft.VXC_vv10nlc_fock_eval_UWE_emulated(
            ctypes.cast(U_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(W_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(E_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(coords.data.ptr, ctypes.c_void_p),
            ctypes.cast(rho_weight_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(omega_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(kappa_i.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids),
            ctypes.cast(stream.ptr, ctypes.c_void_p),
            ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
            ctypes.c_size_t(workspace_nbytes),
        )
    else:
        raise ValueError(f"Unknown vv10_emulation_mode = {vv10_emulation_mode}")
    if err != 0:
        raise RuntimeError('CUDA Error in vv10 Fock kernel')

    #output
    exc = cupy.zeros(ngrids_full)
    vxc = cupy.zeros([2, ngrids_full])

    # exc is multiplied by rho later
    exc[rho_nonzero_mask] = beta + 0.5 * E_i
    vxc[0, rho_nonzero_mask] = beta + E_i + rho_i * (dkappa_drho_i * U_i + domega_drho_i * W_i)
    vxc[1, rho_nonzero_mask] = rho_i * domega_dgamma_i * W_i
    return exc, vxc

def gen_grid_range(ngrids, device_id, blksize=MIN_BLK_SIZE):
    '''
    Calculate the range of grids assigned the given device
    '''
    ngrids_per_device = (ngrids + num_devices - 1) // num_devices
    ngrids_per_device = (ngrids_per_device + blksize - 1) // blksize * blksize
    grid_start = device_id * ngrids_per_device
    if grid_start < ngrids:
        grid_end = min(grid_start + ngrids_per_device, ngrids)
    else:
        grid_end = grid_start
    return grid_start, grid_end

def _device_wb97mv(ni, xc_code, omega):
    if (getattr(ni, '_device_wb97mv', False) and omega in (None, 0., .3)
            and isinstance(xc_code, str) and xc_code.lower() == 'wb97m-v'):
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        return getattr(libdpnp_helper, 'sycl_wb97mv', None)
    return None


def _eval_wb97mv(kernel, rho, exc, vxc, weight=None, den=None):
    """FP64 restricted MGGA. With weights, write the AO contraction inputs."""
    rho = cupy.ascontiguousarray(rho, dtype=np.float64)
    n = rho.shape[1]
    assert rho.shape == vxc.shape == (5, n)
    assert exc.shape == (n,) and exc.dtype == vxc.dtype == np.float64
    assert exc.flags.c_contiguous and vxc.flags.c_contiguous
    ptr = ctypes.c_void_p
    wptr = dptr = None
    if weight is not None:
        weight = cupy.ascontiguousarray(weight, dtype=np.float64)
        assert den.shape == weight.shape == (n,)
        assert den.dtype == np.float64 and den.flags.c_contiguous
        wptr, dptr = ptr(weight.data.ptr), ptr(den.data.ptr)
    err = kernel(ptr(vxc.data.ptr), ptr(exc.data.ptr), dptr, ptr(rho.data.ptr),
                 wptr, ctypes.c_int(n), ptr(cupy.cuda.get_current_stream().ptr))
    if err:
        raise RuntimeError('SYCL wB97M-V evaluation failed')


def _spin_wb97mv_kernels(ni, xc_code, omega):
    if (getattr(ni, '_spin_wb97mv', False) and omega in (None, 0., .3)
            and isinstance(xc_code, str) and xc_code.lower() == 'wb97m-v'):
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        xc = getattr(libdpnp_helper, 'sycl_wb97mv_uks', None)
        transfer = getattr(libdpnp_helper, 'sycl_wb97mv_sparse', None)
        if xc is not None and transfer is not None:
            return xc, transfer
    return None


def _eval_wb97mv_spin(ni, kernels, rho, xc_code, omega):
    """FP64 UKS. Let Libxc handle points with near-zero minority density."""
    kernel, transfer = kernels
    rho = cupy.ascontiguousarray(rho, dtype=np.float64)
    n = rho.shape[2]
    assert rho.shape == (2, 5, n)
    exc = cupy.empty(n, dtype=np.float64)
    vxc = cupy.empty_like(rho)
    # The first int counts points. The rest store unique column indices
    # in device completion order, shared by the gather and both scatters.
    tail = cupy.zeros(n + 1, dtype=np.int32)
    ptr = ctypes.c_void_p
    stream = ptr(cupy.cuda.get_current_stream().ptr)
    if kernel(ptr(vxc.data.ptr), ptr(exc.data.ptr), ptr(rho.data.ptr),
              ptr(tail.data.ptr), ctypes.c_int(n), stream):
        raise RuntimeError('SYCL spin wB97M-V evaluation failed')
    count = int(tail[0])
    if count:
        def columns(full, subset, rows, scatter):
            assert subset.size == rows * count and subset.dtype == np.float64
            err = transfer(ptr(full.data.ptr), ptr(subset.data.ptr), ptr(tail.data.ptr),
                           n, count, rows, int(scatter), stream)
            if err:
                raise RuntimeError('SYCL spin wB97M-V column transfer failed')

        buf = cupy.empty((2, 5, count), dtype=np.float64)
        columns(rho, buf, 10, False)
        e, v = ni.to_cpu().eval_xc_eff(xc_code, buf.get(), deriv=1, omega=omega,
                                       xctype='MGGA', spin=1)[:2]
        columns(exc, cupy.asarray(np.ascontiguousarray(e)), 1, True)
        columns(vxc, cupy.asarray(np.ascontiguousarray(v)), 10, True)
    return exc, vxc, None, None


def _occupied_rows(kernel, dst, src, idx, scatter=False):
    """Gather active AO rows or accumulate them into the full projection."""
    ptr = ctypes.c_void_p
    err = kernel(ptr(dst.data.ptr), ptr(src.data.ptr), ptr(idx.data.ptr),
                 len(idx), dst.shape[1], int(scatter),
                 ptr(cupy.cuda.get_current_stream().ptr))
    if err:
        raise RuntimeError('SYCL occupied orbital row transfer failed')


def _mgga_occupied_weights(orbitals, wv, out):
    """Value and derivative weights for applying Vxc to occupied orbitals."""
    from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
    _, nocc, ng = orbitals.shape
    wv = cupy.ascontiguousarray(wv)
    err = libdpnp_helper.mgga_occupied_weights(
        ctypes.c_void_p(out.data.ptr), ctypes.c_void_p(orbitals.data.ptr),
        ctypes.c_void_p(wv.data.ptr), ctypes.c_int(nocc), ctypes.c_int(ng),
        ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    if err:
        raise RuntimeError('mgga_occupied_weights failed')


class _SubpanelGrid(ctypes.Structure):
    # Borrowed host arrays. The native planner copies all persistent data
    # before returning. Only the sorted grid, shell layout and basis matter.
    _fields_ = [('shape', ctypes.c_int * 8), ('ptr', ctypes.c_void_p * 8),
                ('words', ctypes.c_size_t * 8), ('cutoff', ctypes.c_double)]


class _Subpanels:
    """Owned by a single private SCF grid. No density survives a call."""

    def __init__(self):
        self.centered = False
        self._owners = ()
        self._key = None
        self._token = ctypes.c_void_p()
        self._slot = ctypes.byref(self._token)
        self._release = getattr(libgdft, 'GDFT_release_subpanels', None)
        self._run = getattr(libgdft, 'GDFT_rks_subpanels', None) if self._release is not None else None

    def close(self):
        self._run = None
        if self._token.value:
            self._release(self._slot)
        self._owners = ()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _bind(self, opt, grids, rows, buffers, gradient):
        mol = opt._sorted_mol
        n, occ = map(int, buffers[2].shape)
        size = int(grids.size)
        shells = int(mol.nbas)
        if (num_devices != 1 or grids.level != 3 or AO_THRESHOLD != 1.e-10
                or getattr(grids, '_centered_block', None) != 16384
                or not 768 <= n <= 1600 or not 0 < occ <= 160
                or not 16384 < size <= 2**22 or size % 256
                or len(rows) != (size + 16383) // 16384
                or any(x is not None for x in buffers[12:])
                or buffers[8].ndim != 1 or buffers[8].size != n * 16384
                or buffers[8].data.ptr % 64 or buffers[10].size != 7 * shells
                or (gradient is not None and gradient[0] is not buffers[11])):
            return None
        fields = (*buffers[:12], *((None, None) if gradient is None else gradient[1:]))
        if (len(fields) != 14 or any(a is None for a in fields[:12])
                or any(a is not None and (a.dtype != np.float64 or not (
                    a.flags.c_contiguous or i == 0 and a.flags.f_contiguous))
                       for i, a in enumerate(fields))
                or (gradient is not None and fields[13].shape != (n, 3))):
            return None
        device = cupy.cuda.Device().id
        stream = cupy.cuda.get_current_stream().ptr
        env = opt.envs_cache
        cache = opt._envs_cache[device]
        names = ('bas_atom', 'bas_exp', 'bas_coeff', 'atom_coordx', 'env')
        sizes = (shells, shells, shells, 3 * mol.natm, mol._env.size)
        if (len(cache) != 6 or cache[0] is not env or any(
                a.size != length or a.data.ptr != getattr(env, name)
                or a.dtype != (np.int32 if i < 3 else np.float64)
                or not (a.flags.f_contiguous if i == 3 else a.flags.c_contiguous)
                for i, (name, length, a) in enumerate(zip(names, sizes, cache[1:])))):
            return None
        # The original AO indices can be views of one owner. All spans
        # must be distinct from the scratch, output and environment arrays.
        indices = [a for _, idx, sh, _, loc in rows for a in (idx, sh, loc)]
        spans = sorted((int(a.data.ptr), int(a.data.ptr) + int(a.nbytes))
                       for a in (*fields, *indices, *cache[1:]) if a is not None)
        if (any(lo <= 0 or hi <= lo or hi >= 2**64 for lo, hi in spans)
                or any(x[1] > y[0] for x, y in zip(spans, spans[1:]))):
            return None
        frame = np.array([[a.data.ptr if a is not None else 0 for a in fields],
                          [a.size if a is not None else 0 for a in fields]], dtype=np.uintp)
        key = (device, stream, size, n, occ, grids.coords.strides)
        owners = (opt, mol, env, *cache[1:], grids.coords, grids.weights, rows,
                  grids._non0ao_idx, mol._bas, mol._env, opt.l_ctr_offsets)
        config = host = None
        if self._token.value:
            if self._key != key or any(a is not b for a, b in zip(self._owners, owners)):
                return None
        else:
            _, (sh, split), _, _ = grids._non0ao_idx
            cuts = np.r_[0, split, len(sh)].astype(np.int64)
            if (len(cuts) != len(rows) + 1 or len(sh) >= 2**31
                    or not np.array_equal(np.diff(cuts), [len(row[2]) for row in rows])):
                return None
            host = tuple(np.ascontiguousarray(x) for x in (
                mol._bas, mol._atm, opt.l_ctr_offsets, mol.ao_loc_nr(),
                cuts.astype(np.int32), sh, mol._env, mol.atom_coords()))
            if any(a.dtype != (np.int32 if i < 6 else np.float64) for i, a in enumerate(host)):
                return None
            step, axis = (int(x) // 8 for x in grids.coords.strides)
            config = _SubpanelGrid((size, n, occ, shells, mol.natm, len(host[2]) - 1, step, axis),
                                   tuple(a.ctypes.data for a in host),
                                   tuple(a.size for a in host), np.log(AO_THRESHOLD))
            self._key, self._owners = key, owners
        return stream, env, frame, config, host

    def submit(self, opt, grids, rows, buffers, gradient):
        if self._run is None or not self.centered:
            return False
        try:
            bound = self._bind(opt, grids, rows, buffers, gradient)
        except cupy.cuda.memory.OutOfMemoryError:
            bound = None
        if bound is None:
            self.close()
            return False
        stream, env, frame, config, host = bound
        rc = self._run(ctypes.c_void_p(stream), ctypes.byref(env),
                       None if config is None else ctypes.byref(config),
                       ctypes.c_void_p(frame.ctypes.data), self._slot)
        if rc == 1:
            self.close()
            return False
        if rc or not self._token.value:
            raise RuntimeError(f'SYCL occupied subpanel integration failed ({rc})')
        return True


class _FieldPotential:
    """Reference for a single fixed-geometry series, in sorted AO order.

    Save the final semilocal matrix and its five signed grid coefficients
    on the host. Every subsequent field computes a fresh density, energy
    and force. Only the difference between two sets of coefficients is
    applied to the current occupied orbitals.
    """

    def __init__(self, grids, overlap):
        self.grids = grids
        self.overlap = overlap
        self.reference = None

    def submit(self, kernel, args, opt, grids, desc, buffers, gradient, tmp, sx, ax):
        if grids is not self.grids or tmp is None or len(buffers) != 17:
            return False
        n, occ = buffers[2].shape
        size = buffers[4].size
        s = self.overlap
        if (not 3072 <= n <= 4096 or not 200 <= occ <= 352 or occ % 32
                or s is None or s.shape != (n, n) or s.dtype != np.float64
                or not (s.flags.c_contiguous or s.flags.f_contiguous)
                or tmp.size != n*n or size <= 0 or not len(desc)
                or size*5 + n*occ + n + 1 > n*n
                or size*5 > (n - int(desc['width'].max())) * 4096):
            return False
        arrays = (*buffers, *(gradient or (None,) * 3), tmp)
        if len(arrays) != 21:
            return False
        for i, a in enumerate(arrays):
            if a is None:
                continue
            dtype = np.float32 if i == 16 else np.uint16 if 12 <= i <= 15 else np.float64
            if a.dtype != dtype or not (a.flags.c_contiguous or (i == 0 and a.flags.f_contiguous)):
                return False

        # The workspace owns the immutable quadrature and its screened rows.
        # Hold actual owners in addition to checking addresses and panel order.
        capture = self.reference is None
        try:
            owners = (opt, buffers[0], buffers[1], s)
            layout = (args[0].value, n, occ, sx, ax, desc.tobytes(),
                      tuple((int(a.data.ptr), a.shape, a.strides) for a in owners[1:]))
            order = np.asarray(opt._ao_idx)
            if (order.shape != (n,) or order.dtype.kind not in 'iu' or
                    order.min() < 0 or order.max() >= n):
                return False
            if capture:
                idx = np.array(order, dtype=np.int32, order='C', copy=True)
                v = np.empty((n, n))
                weights = np.empty(5*size)
            else:
                held, signature, idx, v, weights = self.reference
                if (any(x is not y for x, y in zip(owners, held)) or signature != layout
                        or not np.array_equal(order, idx)):
                    return False
            # Match field::Buffers and field::Reference. The native call is
            # synchronous, including all transfers and exceptional exits.
            arena = np.array([[a.data.ptr if a is not None else 0 for a in arrays],
                              [a.size if a is not None else 0 for a in arrays]], dtype=np.uintp)
            ref = np.array([v.ctypes.data, weights.ctypes.data, idx.ctypes.data, s.data.ptr,
                            v.size, weights.size, idx.size, s.size], dtype=np.uintp)
        except MemoryError:
            return False
        ptr = ctypes.c_void_p
        rc = kernel(*args, ptr(arena.ctypes.data), sx, ax, ptr(ref.ctypes.data), int(capture))
        if rc == 1:
            return False
        if rc:
            raise RuntimeError('SYCL field grid integration failed')
        if capture:
            # The ordinary integration returns one side of V + V.T.
            try:
                v += v.T
                if np.isfinite(v).all() and np.isfinite(weights).all():
                    self.reference = owners, layout, idx, v, weights
            except MemoryError:
                # The full integration succeeded. Only the host cache is optional.
                self.reference = None
        return True



def _mgga_panels(opt, grids, block_size, coeff, potential, density, energy,
                 coeff_work, orbital_work, xc_work, action, matrix, gradient=None,
                 atomic_work=None, field=None, field_tmp=None):
    """Submit the fixed-grid FP64 density and restricted potential as one loop.

    The working arrays belong to this integration. The AO values and projections
    of each block can be overwritten as soon as its contribution has been
    scattered on the same in-order queue. All indices use the sorted AO basis.
    """
    mol = opt._sorted_mol
    # An older library writes all six AO Hessian planes in a gradient build.
    directional = (getattr(libgdft, 'GDFT_rks_directional', None)
                   if gradient is not None else None)
    kernel = directional if directional is not None else getattr(libgdft, 'GDFT_rks_integrate', None)
    extended = kernel is not None
    if not extended:
        if gradient is not None:
            return False
        kernel = getattr(libgdft, 'GDFT_rks_panels', None)
    if (kernel is None or num_devices != 1 or mol.cart or not density.size or block_size <= 0
            or coeff.size >= 2**31 - 256 or coeff.dtype != np.float64
            or not coeff.flags.c_contiguous or potential.dtype != np.float64
            or not potential.flags.c_contiguous or not grids.weights.flags.c_contiguous
            or grids.coords.dtype != np.float64 or grids.weights.dtype != np.float64
            or grids.coords.shape != (density.size, 3) or grids.weights.shape != density.shape
            or any(s <= 0 or s >= 2**31 or s % 8 for s in grids.coords.strides)
            or mol._bas[:, 1].max(initial=0) > 3 or not mol._bas.flags.c_contiguous
            or mol._bas.shape[1] != 8 or mol._bas.dtype != np.int32):
        return False
    rows = grids.get_non0ao_idx(opt)
    runs = len(opt.l_ctr_offsets) - 1
    n, nocc = coeff.shape
    size = density.size
    if not (0 < runs <= 32 and len(rows) == (size + block_size - 1) // block_size
            and opt.l_ctr_offsets.dtype == np.int32 and opt.l_ctr_offsets.flags.c_contiguous
            and potential.shape == (n, nocc if action is not None else n)
            and n == mol.nao and energy.size == size):
        return False
    # Panel and work pointer layouts match those in gdft/rks_panels.cuh.
    if atomic_work is not None:
        atomic = getattr(libgdft, 'GDFT_rks_atomic', None)
        if (atomic is None or action is not None or gradient is not None or matrix is not None
                or not 0 < nocc <= n <= 4096 or block_size > 4096
                or atomic_work.dtype != np.float64 or not atomic_work.flags.c_contiguous
                or not xc_work.flags.c_contiguous or xc_work.size < 10 * block_size
                or len(mol._bas) * 7 > 5 * block_size or grids.coords.ndim != 2
                or not (grids.coords.flags.c_contiguous or grids.coords.flags.f_contiguous)
                or min(x.size for x in (coeff_work, orbital_work, atomic_work)) == 0):
            return False
    elif len(matrix) != 5:
        return False
    elif action is None:
        limit = n * block_size
        if any(x is None or not x.flags.c_contiguous or x.size < required or x.dtype != dt
               for x, required, dt in zip(matrix, (4 * limit, 4 * limit, 4 * limit, limit, n * n),
                                      (np.uint16,) * 4 + (np.float32,))):
            return False
    elif (not action.flags.c_contiguous or action.size < 4 * nocc * block_size
          or action.dtype != np.float64):
        return False
    if any(a.dtype != np.float64 or not a.flags.c_contiguous or a.size < needed
           for a, needed in ((coeff_work, n * nocc), (orbital_work, 4 * nocc * block_size),
                             (xc_work, 5 * block_size), (density, size), (energy, size))):
        return False
    desc = np.empty(len(rows), dtype=np.dtype([('points', np.int32), ('width', np.int32),
                    ('idx', np.uintp), ('shell', np.uintp), ('loc', np.uintp),
                    ('offsets', np.uintp)], align=True))
    ao_size = 0
    for i, (pad, idx, sh, offsets, loc) in enumerate(rows):
        points = min(block_size, size - i * block_size)
        if (pad or not 0 < len(idx) <= n or len(sh) == 0 or len(loc) != len(sh) + 1
                or len(offsets) != runs+1 or offsets[-1] != len(sh) or offsets[0] != 0
                or any(x.dtype != np.int32 or not x.flags.c_contiguous
                       for x in (idx, sh, loc, offsets))):
            return False
        desc[i] = (points, len(idx), idx.data.ptr, sh.data.ptr, loc.data.ptr,
                   offsets.ctypes.data)
        terms = 4 * points
        if directional is not None:
            # Three sums per 16 grid points, including a partial subgroup.
            terms += 3 * ((points + 15) // 16)
        elif gradient is not None:
            terms = 10 * points
        ao_size = max(ao_size, terms * len(idx))
    if gradient is not None:
        # Match the three caller-owned workspaces of the projected
        # derivative in the block loop. The weighted orbitals may use
        # the action buffer, which is overwritten after the force sum.
        width = max(len(x[1]) for x in rows)
        required = (4 * nocc * block_size, 4 * width * block_size, 3 * n)
        if len(gradient) != 3 or any(
                a.dtype != np.float64 or not a.flags.c_contiguous or a.size < count
                for a, count in zip(gradient, required)):
            return False
    if ao_size >= 2**31 or 4 * nocc * block_size >= 2**31:
        return False
    if atomic_work is not None:
        # Same AO extent as the ordinary block loop or smaller. The shell
        # table occupies the unused second half of the XC workspace.
        width = (int(desc['width'].max()) + 31) // 32 * 32
        if (atomic_work.size < width * width or orbital_work.size < 32 * width
                or coeff_work.size < 97 * nocc
                or (orbital_work.data.ptr | atomic_work.data.ptr) % 64):
            return False
        try:
            ao = cupy.empty(ao_size, dtype=np.float64)
        except cupy.cuda.memory.OutOfMemoryError:
            return False
        w = xc_work.reshape(-1)
        arrays = (grids.coords, grids.weights, coeff, potential, density, energy,
                  ao, coeff_work, orbital_work, w[:5 * block_size], w[5 * block_size:],
                  atomic_work)
        pointers = np.array([a.data.ptr for a in arrays], dtype=np.uintp)
        sizes = np.array([a.size for a in arrays], dtype=np.uintp)
        ptr = ctypes.c_void_p
        stride, axis = (int(s) // 8 for s in grids.coords.strides)
        rc = atomic(ptr(cupy.cuda.get_current_stream().ptr), ctypes.byref(opt.envs_cache),
                    ptr(mol._bas.ctypes.data), ptr(opt.l_ctr_offsets.ctypes.data),
                    runs, n, nocc, len(rows), ptr(desc.ctypes.data), ptr(pointers.ctypes.data),
                    stride, axis, ptr(sizes.ctypes.data), ctypes.c_size_t(len(sizes)))
        if rc == 1:
            return False
        if rc:
            raise RuntimeError('SYCL initial RKS integration failed')
        return True
    ao = cupy.empty(ao_size, dtype=np.float64)
    # The PVC density kernel uses registers instead of rho. Fit a fresh
    # sorted shell table into that budget. Keep the old entry points and
    # their original scratch for other libraries and very narrow blocks.
    shells = None
    shell_size = 7 * len(mol._bas)
    if (extended and (gradient is None or directional is not None)
            and 0 < shell_size <= 5 * block_size and block_size <= 65536
            and 0 < nocc <= n <= 65536 and size < 2**31):
        shells = getattr(libgdft, 'GDFT_rks_shells', None)
    rho = cupy.empty(shell_size if shells is not None else (5, block_size), dtype=np.float64)
    buffers = (grids.coords, grids.weights, coeff, potential, density, energy, ao,
               coeff_work, orbital_work, xc_work, rho, action, *matrix)
    pointers = np.asarray([v.data.ptr if v is not None else 0 for v in buffers], dtype=np.uintp)
    stride, axis = (int(s) // 8 for s in grids.coords.strides)
    ptr = ctypes.c_void_p
    extra = ()
    if extended:
        weights = 0 if action is None else action.size
        fields = [a.data.ptr for a in gradient] if gradient is not None else [0, 0, 0]
        if gradient is not None:
            # All workspaces must be disjoint, except for the alias above.
            arrays = [x for x in buffers if x is not None]
            arrays.extend(a for a in gradient if a is not action)
            if gradient[1] is action or gradient[2] is action:
                return False
            spans = sorted((a.data.ptr, a.data.ptr + a.nbytes) for a in arrays)
            if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
                return False
        projection = np.asarray([*fields, orbital_work.size, weights], dtype=np.uintp)
        extra = (ptr(projection.ctypes.data),)
        if shells is not None:
            kernel = shells
            extra += (ctypes.c_size_t(ao.size), ctypes.c_size_t(rho.size))
        elif directional is not None:
            extra += (ctypes.c_size_t(ao.size),)
    if action is not None and shells is not None and block_size == 16384:
        plan = getattr(grids, '_rks_subpanels', None)
        if plan is not None and plan.submit(opt, grids, rows, buffers, gradient):
            return True
    args = (ptr(cupy.cuda.get_current_stream().ptr), ctypes.byref(opt.envs_cache),
            ptr(mol._bas.ctypes.data), ptr(opt.l_ctr_offsets.ctypes.data),
            runs, n, nocc, len(rows), ptr(desc.ctypes.data))
    if field is not None and action is None and shells is not None and block_size == 4096:
        apply = getattr(libgdft, 'GDFT_rks_field', None)
        if apply is not None and field.submit(apply, args, opt, grids, desc, buffers,
                                              gradient, field_tmp, stride, axis):
            return True
    err = kernel(*args, ptr(pointers.ctypes.data), stride, axis, *extra)
    if err:
        raise RuntimeError('SYCL restricted grid integration failed')
    return True


def _nr_rks_task(ni, mol, grids, xc_code, dm, mo_coeff, mo_occ,
                 verbose=None, with_lapl=False, device_id=0, hermi=1):
    ''' nr_rks task on given device
    '''
    block_size = getattr(grids, '_rks_block_size', MIN_BLK_SIZE)
    with cupy.cuda.Device(device_id):
        shell_occ = getattr(dm, '_closed_shell', None)
        if dm is not None and mo_coeff is None:
            dm = cupy.asarray(dm)
            assert dm.ndim == 2
        if mo_coeff is not None: mo_coeff = cupy.asarray(mo_coeff)
        if mo_occ is not None: mo_occ = cupy.asarray(mo_occ)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        t0 = log.init_timer()
        xctype = ni._xc_type(xc_code)
        opt = ni.gdftopt
        _sorted_mol = opt._sorted_mol
        nao = _sorted_mol.nao
        if xctype in ['LDA', 'HF']:
            ao_deriv = 0
        else:
            ao_deriv = 1

        ngrids_glob = grids.coords.shape[0]
        grid_start, grid_end = gen_grid_range(ngrids_glob, device_id)
        ngrids_local = grid_end - grid_start
        log.debug1(f"{ngrids_local} grids on Device {device_id}")
        if ngrids_local <= 0:
            return cupy.zeros((nao, nao)), 0, 0

        if mo_coeff is None:
            buf = cupy.empty(block_size * max(nao, 10))
            dm_mask_buf = cupy.empty(nao*nao)
        else:
            if num_devices == 1 and shell_occ == mo_occ.size:
                mo_coeff = mo_coeff * np.sqrt(2.)
            elif getattr(cupy, '__gpu4pyscf_cupy_facade__', False):
                from gpu4pyscf.lib.dpnp_helper import _occupied_factors
                mo_coeff = _occupied_factors(mo_coeff, mo_occ)
            else:
                mo_coeff = cupy.asarray(mo_coeff[:,mo_occ>0], order='C')
                mo_coeff *= mo_occ[mo_occ>0]**.5
            nocc = mo_coeff.shape[1]
            mo_buf = cupy.empty(nao*nocc)
            buf = cupy.empty(block_size * max(4*nocc, nao, 10))

        xc_work = cupy.empty((10, block_size))
        nelec = cupy.zeros((), dtype=np.float64)
        excsum = cupy.zeros((), dtype=np.float64)
        wb97mv = None if with_lapl else _device_wb97mv(ni, xc_code, ni.omega)
        if wb97mv is not None:
            # Accumulate over the actual grid blocks (empty blocks can be
            # skipped) with two reductions per device instead of per block.
            density = cupy.empty(ngrids_local)
            energy = cupy.empty(ngrids_local)
            pos = 0
        _use_vxc_sbf16 = (
            xctype == 'MGGA' and
            getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and
            (os.environ.get('GPU4PYSCF_VXC_SPLIT_BF16', '0') == '1' or
             getattr(ni, '_prefer_sbf16_vxc', False))
        )
        _use_vxc_sfp16 = (
            not _use_vxc_sbf16 and
            xctype == 'MGGA' and
            getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and
            os.environ.get('GPU4PYSCF_VXC_SPLIT_FP16', '0') == '1'
        )
        _use_vxc_u16 = (_use_vxc_sbf16 or _use_vxc_sfp16)
        _vxc_sc_c = 1.0
        # Mixed precision applies only to the potential contraction.
        # Keep the density, hence the XC energy and its derivatives, in FP64.
        _exact_rho = _use_vxc_sbf16 and getattr(ni, '_fp64_mgga_density', False)
        subspace = getattr(ni, '_occupied_vxc', None)
        action = (subspace is not None and subspace.enabled and subspace.reference is not None
                  and num_devices == 1 and wb97mv is not None and mo_coeff is not None
                  and hermi == 1 and nocc > 0
                  and (shell_occ == mo_occ.size or bool(cupy.all((mo_occ == 0) | (mo_occ == 2)))))
        if action:
            _use_vxc_u16 = False
            _exact_rho = True
            _mkl_vxc = cupy.cuda.cublas._onemkl()
            vx = cupy.zeros((nao, nocc), dtype=np.float64)
            # The PVC projection packs the weights in groups of 16.
            padded = (nocc + 15) // 16 * 16 if nocc <= 160 else nocc
            weight_buf = cupy.empty(4 * padded * block_size, dtype=np.float64)
        else:
            vtmp_buf = cupy.empty(nao*nao)
            vmat = cupy.zeros((nao, nao))
        _fused_weights = None
        if _use_vxc_u16:
            if _use_vxc_sbf16:
                from gpu4pyscf.lib.dpnp_helper import split_to_bf16_pair as _split_u16_vxc
                _vxc_inv_lo = 1.0
                if _exact_rho and not with_lapl:
                    from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
                    _fused_weights = getattr(libdpnp_helper, 'mgga_bf16_pair', None)
            else:
                from gpu4pyscf.lib.dpnp_helper import (
                    split_to_fp16_pair as _split_u16_vxc,
                    fp16_pow2_scale as _fp16_scale_vxc,
                )
                _vxc_inv_lo = 1.0 / 1024.0
                if mo_coeff is not None:
                    _vxc_sc_c = _fp16_scale_vxc(float(cupy.max(cupy.abs(mo_coeff))))
            _mkl_vxc = cupy.cuda.cublas._onemkl()
            _gemm_u16_vxc = _mkl_vxc.onemkl_bfgemm_f32 if _use_vxc_sbf16 else _mkl_vxc.onemkl_hgemm_f32
            vtmp_f32_buf = cupy.empty(nao * nao, dtype=np.float32)
            a_hi_buf = cupy.empty(4 * nao * block_size, dtype=np.uint16)
            a_lo_buf = cupy.empty(4 * nao * block_size, dtype=np.uint16)
            weight_size = (4 if _fused_weights else 1) * nao * block_size
            b_hi_buf = cupy.empty(weight_size, dtype=np.uint16)
            b_lo_buf = cupy.empty(nao * block_size, dtype=np.uint16)
            if mo_coeff is not None and not _exact_rho:
                c_hi_buf = cupy.empty(nao * nocc, dtype=np.uint16)
                c_lo_buf = cupy.empty(nao * nocc, dtype=np.uint16)
                rho_f32_buf = cupy.empty(4 * nocc * block_size, dtype=np.float32)
            else:
                c_hi_buf = c_lo_buf = rho_f32_buf = None

        rows_kernel = None
        if (wb97mv is not None and mo_coeff is not None and mo_coeff.dtype == np.float64
                and mo_coeff.flags.c_contiguous and mo_coeff.size < 2**31 - 256):
            from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
            rows_kernel = getattr(libdpnp_helper, 'sycl_occupied_rows', None)

        # On a likely final build both the semilocal potential and its
        # derivative need the same four FP64 orbital arrays and XC weights.
        # Keep the ten-plane estimate for the block loop and older libraries.
        gradient = (getattr(ni, '_capture_xc_gradient', None) is grids
                    and _exact_rho and wb97mv is not None and rows_kernel is not None
                    and not with_lapl and xctype == 'MGGA'
                    and num_devices == 1 and hermi == 1 and nocc > 0
                    and hasattr(libdpnp_helper, 'sycl_projected_xc_gradient')
                    and hasattr(libdpnp_helper, 'mgga_occupied_weights'))
        if gradient:
            from gpu4pyscf.lib.cupy_helper import get_avail_mem
            width = max(len(x[1]) for x in grids.get_non0ao_idx(opt))
            needed = (14 * width + 4 * nocc) * block_size * 8 + mo_coeff.nbytes
            gradient = width > 0 and needed < get_avail_mem(exclude_memory_pool=True) // 4
        if gradient:
            from gpu4pyscf.grad.rks import _projected_xc_gradient
            ao_deriv = 2
            grad_work = (weight_buf if action else
                         cupy.empty((4, nocc, block_size), dtype=np.float64))
            projected = cupy.empty((4, width, block_size), dtype=np.float64)
            grad_block = cupy.empty((width, 3), dtype=np.float64)
            grad_ao = cupy.zeros((nao, 3), dtype=np.float64)

        # Single-pass fused block loop: evaluate AO once per block instead of twice.
        submitted = False
        if (rows_kernel is not None and _exact_rho and
                (action or (_use_vxc_sbf16 and _fused_weights is not None))):
            # Share the panel integration with the projected derivative.
            matrix = ((None,) * 5 if action else
                      (a_hi_buf, a_lo_buf, b_hi_buf, b_lo_buf, vtmp_f32_buf))
            submitted = _mgga_panels(
                opt, grids, block_size, mo_coeff, vx if action else vmat, density,
                energy, mo_buf, buf, xc_work, weight_buf if action else None, matrix,
                (grad_work, projected, grad_ao) if gradient else None,
                field=getattr(ni, '_field_potential', None),
                field_tmp=None if action else vtmp_buf)
            if submitted:
                pos = ngrids_local
        elif (not action and not gradient and not _use_vxc_u16 and hermi == 1
              and rows_kernel is not None and wb97mv is not None and xctype == 'MGGA'
              and getattr(ni, '_atomic_vxc_grid', None) is grids):
            submitted = _mgga_panels(
                opt, grids, block_size, mo_coeff, vmat, density, energy,
                mo_buf, buf, xc_work, None, None, atomic_work=vtmp_buf)
            if submitted:
                pos = ngrids_local
        panels = () if submitted else ni.block_loop(
                _sorted_mol, grids, nao, ao_deriv, max_memory=None,
                grid_range=(grid_start, grid_end))
        for ao_mask, idx, weight, _ in panels:
            nao_sub = len(idx)
            if nao_sub == 0:
                continue
            if ao_deriv == 2:
                full_ao = ao_mask
                ao_mask = full_ao[:4]
                if not full_ao.flags.c_contiguous:
                    gradient = False
            _blk_ao_split = False
            _blk_s_ao = 1.0
            if mo_coeff is None:
                dm_mask = dm_mask_buf[:nao_sub**2].reshape(nao_sub,nao_sub)
                dm_mask = take_last2d(dm, idx, out=dm_mask)
                rho = eval_rho(_sorted_mol, ao_mask, dm_mask,
                               xctype=xctype, hermi=hermi,
                               with_lapl=with_lapl, buf=buf)
            else:
                assert hermi == 1
                cpos = mo_buf[:nao_sub*nocc].reshape(nao_sub,nocc)
                row_transfer = (rows_kernel is not None and idx.dtype == np.int32
                                and isinstance(idx, cupy.ndarray) and idx.flags.c_contiguous)
                if row_transfer:
                    _occupied_rows(rows_kernel, cpos, mo_coeff, idx)
                else:
                    cpos = cupy.take(mo_coeff, idx, axis=0, out=cpos)
                if action:
                    ao_mask = cupy.ascontiguousarray(ao_mask)
                if _exact_rho and not with_lapl and ao_mask.flags.c_contiguous:
                    ng_b = ao_mask.shape[2]
                    rbuf64 = ndarray((4, nocc, ng_b), dtype=np.float64, buffer=buf)
                    for k in range(4):
                        _mkl_vxc.onemkl_dgemm(
                            0, 1, ng_b, nocc, nao_sub, 1.0,
                            int(ao_mask.data.ptr) + k*ng_b*nao_sub*8, ng_b,
                            int(cpos.data.ptr), nocc, 0.0,
                            int(rbuf64.data.ptr) + k*ng_b*nocc*8, ng_b)
                    rho = cupy.empty((5, ng_b), dtype=np.float64)
                    _contract_rho_mgga(rbuf64, rbuf64, rho=rho)
                elif _use_vxc_u16 and not with_lapl and ao_mask.flags.c_contiguous:
                    ng_b = ao_mask.shape[2]
                    c_hi = ndarray((nao_sub, nocc), dtype=np.uint16, buffer=c_hi_buf)
                    c_lo = ndarray((nao_sub, nocc), dtype=np.uint16, buffer=c_lo_buf)
                    if _use_vxc_sbf16:
                        _split_u16_vxc(cpos, c_hi, c_lo)
                        _blk_s_ao = 1.0
                    else:
                        _split_u16_vxc(cpos, c_hi, c_lo, pre_scale=_vxc_sc_c)
                        _blk_s_ao = _fp16_scale_vxc(float(cupy.max(cupy.abs(ao_mask))))
                    c_hi_p, c_lo_p = int(c_hi.data.ptr), int(c_lo.data.ptr)
                    a4_hi = ndarray((4, nao_sub, ng_b), dtype=np.uint16, buffer=a_hi_buf)
                    a4_lo = ndarray((4, nao_sub, ng_b), dtype=np.uint16, buffer=a_lo_buf)
                    if _use_vxc_sbf16:
                        _split_u16_vxc(ao_mask, a4_hi, a4_lo)
                    else:
                        _split_u16_vxc(ao_mask, a4_hi, a4_lo, pre_scale=_blk_s_ao)
                    _blk_ao_split = True
                    a4_hi_base = int(a4_hi.data.ptr)
                    a4_lo_base = int(a4_lo.data.ptr)
                    a4_step = nao_sub * ng_b * 2
                    rf32 = ndarray((4, nocc, ng_b), dtype=np.float32, buffer=rho_f32_buf)
                    rf32_base = int(rf32.data.ptr)
                    rf32_step = nocc * ng_b * 4
                    _a0_r = 1.0 / (_blk_s_ao * _vxc_sc_c)
                    _a1_r = _a0_r * _vxc_inv_lo
                    for _k in range(4):
                        ak_hi_p = a4_hi_base + _k * a4_step
                        ak_lo_p = a4_lo_base + _k * a4_step
                        dst_p = rf32_base + _k * rf32_step
                        _gemm_u16_vxc(0, 1, ng_b, nocc, nao_sub, _a0_r, ak_hi_p, ng_b, c_hi_p, nocc, 0.0, dst_p, ng_b)
                        _gemm_u16_vxc(0, 1, ng_b, nocc, nao_sub, _a1_r, ak_lo_p, ng_b, c_hi_p, nocc, 1.0, dst_p, ng_b)
                        _gemm_u16_vxc(0, 1, ng_b, nocc, nao_sub, _a1_r, ak_hi_p, ng_b, c_lo_p, nocc, 1.0, dst_p, ng_b)
                    rbuf64 = ndarray((4, nocc, ng_b), dtype=np.float64, buffer=buf)
                    rbuf64[:] = rf32.astype(np.float64)
                    rho = cupy.empty((5, ng_b), dtype=np.float64)
                    _contract_rho_mgga(rbuf64, rbuf64, rho=rho)
                else:
                    rho = _eval_rho2(ao_mask, cpos, xctype, with_lapl, buf=buf)

            if wb97mv is not None:
                end = pos + len(weight)
                wv = ndarray((5, len(weight)), dtype=np.float64, buffer=xc_work)
                _eval_wb97mv(wb97mv, rho, energy[pos:end], wv, weight, density[pos:end])
                pos = end
            else:
                den = (rho if rho.ndim == 1 else rho[0]) * weight
                nelec += den.sum()
                if xctype == 'HF':
                    continue
                exc, vxc = ni.eval_xc_eff(xc_code, rho, deriv=1, xctype=xctype,
                                          spin=0, work=xc_work)[:2]
                excsum += cupy.dot(den, exc)
                wv = vxc
                wv *= weight
                if xctype == 'GGA':
                    wv[0] *= .5
                elif xctype == 'MGGA':
                    wv[0] *= .5
                    wv[4] *= .5

            if gradient:
                grad_ao[idx] += _projected_xc_gradient(
                    full_ao, cpos, rbuf64, wv, grad_work, projected, grad_block, _mkl_vxc)
            if action:
                # Four smaller products share the occupied values already
                # computed for rho. cpos is scratch once rho is available.
                weights = ndarray((4, nocc, ng_b), dtype=np.float64, buffer=weight_buf)
                if not gradient:
                    _mgga_occupied_weights(rbuf64, wv, weights)
                for k in range(4):
                    _mkl_vxc.onemkl_dgemm(
                        1, 0, nocc, nao_sub, ng_b, 1.,
                        int(weights.data.ptr) + k*nocc*ng_b*8, ng_b,
                        int(ao_mask.data.ptr) + k*nao_sub*ng_b*8, ng_b,
                        0. if k == 0 else 1., int(cpos.data.ptr), nocc)
                if row_transfer:
                    _occupied_rows(rows_kernel, vx, cpos, idx, scatter=True)
                else:
                    vx[idx] += cpos
                continue
            vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)
            if xctype == 'LDA':
                aow = _scale_ao(ao_mask, wv[0], out=buf)
                add_sparse(vmat, ao_mask.dot(aow.T, out=vtmp), idx)
            elif xctype == 'GGA':
                aow = _scale_ao(ao_mask, wv, out=buf)
                add_sparse(vmat, ao_mask[0].dot(aow.T, out=vtmp), idx)
            elif xctype == 'NLC':
                raise NotImplementedError('NLC')
            elif xctype == 'MGGA':
                if _use_vxc_u16 and ao_mask.flags.c_contiguous:
                    ng_b = ao_mask.shape[2]
                    vt32 = ndarray((nao_sub, nao_sub), dtype=np.float32, buffer=vtmp_f32_buf)
                    vt32_p = int(vt32.data.ptr)
                    a4_hi = ndarray((4, nao_sub, ng_b), dtype=np.uint16, buffer=a_hi_buf)
                    a4_lo = ndarray((4, nao_sub, ng_b), dtype=np.uint16, buffer=a_lo_buf)
                    fused = (_fused_weights is not None and wv.shape == (5, ng_b)
                             and wv.dtype == np.float64 and ao_mask.dtype == np.float64)
                    if fused:
                        _blk_s_ao = 1.0
                    elif not _blk_ao_split:
                        if _use_vxc_sbf16:
                            _split_u16_vxc(ao_mask, a4_hi, a4_lo)
                            _blk_s_ao = 1.0
                        else:
                            _blk_s_ao = _fp16_scale_vxc(float(cupy.max(cupy.abs(ao_mask))))
                            _split_u16_vxc(ao_mask, a4_hi, a4_lo, pre_scale=_blk_s_ao)
                    a4_hi_base = int(a4_hi.data.ptr)
                    a4_lo_base = int(a4_lo.data.ptr)
                    a4_step = nao_sub * ng_b * 2
                    b_hi_p = int(b_hi_buf.data.ptr)
                    b_lo_p = int(b_lo_buf.data.ptr)
                    if fused:
                        wv = cupy.ascontiguousarray(wv)
                        err = _fused_weights(
                            ctypes.c_void_p(b_hi_p), ctypes.c_void_p(b_lo_p),
                            ctypes.c_void_p(a4_hi_base), ctypes.c_void_p(a4_lo_base),
                            ctypes.c_void_p(ao_mask.data.ptr), ctypes.c_void_p(wv.data.ptr),
                            ctypes.c_int(nao_sub), ctypes.c_int(ng_b),
                            ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
                        if err:
                            raise RuntimeError('Failed to form MGGA quadrature weights')
                    else:
                        b_hi = ndarray((nao_sub, ng_b), dtype=np.uint16, buffer=b_hi_buf)
                        b_lo = ndarray((nao_sub, ng_b), dtype=np.uint16, buffer=b_lo_buf)
                    # Three tau terms and one weighted AO contraction.
                    for _k in (1, 2, 3, 0):
                        _s_b = 1.0
                        if not fused:
                            if _k:
                                aow = _scale_ao(ao_mask[_k], wv[4], out=buf)
                            else:
                                aow = _scale_ao(ao_mask, wv[:4], out=buf)
                            if _use_vxc_sbf16:
                                _split_u16_vxc(aow, b_hi, b_lo)
                            else:
                                _s_b = _fp16_scale_vxc(float(cupy.max(cupy.abs(aow))))
                                _split_u16_vxc(aow, b_hi, b_lo, pre_scale=_s_b)
                        _b0 = 0.0 if _k == 1 else 1.0
                        _a0_v = (0.5 if _k else 1.0) / (_blk_s_ao * _s_b)
                        _a1_v = _a0_v * _vxc_inv_lo
                        ak_hi_p = a4_hi_base + _k * a4_step
                        ak_lo_p = a4_lo_base + _k * a4_step
                        offset = _k * a4_step if fused else 0
                        if _k and fused:
                            # For tau, B = A sign(w) on the grid axis.
                            # The two cross terms are transposes. Form one
                            # here and recover the other in transpose_sum.
                            terms = ((.5, ak_hi_p, b_hi_p), (1., ak_lo_p, b_hi_p))
                        else:
                            terms = ((_a0_v, ak_hi_p, b_hi_p),
                                     (_a1_v, ak_hi_p, b_lo_p),
                                     (_a1_v, ak_lo_p, b_hi_p))
                        for alpha, ap, bp in terms:
                            _gemm_u16_vxc(1, 0, nao_sub, nao_sub, ng_b, alpha,
                                          bp + offset, ng_b, ap, ng_b, _b0, vt32_p, nao_sub)
                            _b0 = 1.0
                    vtmp[:] = vt32.astype(np.float64)
                    add_sparse(vmat, vtmp, idx)
                else:
                    vtmp = _tau_dot(ao_mask, ao_mask, wv[4], buf=buf, out=vtmp)
                    aow = _scale_ao(ao_mask, wv[:4], out=buf)
                    vtmp = contract('ig,jg->ij', ao_mask[0], aow, beta=1., out=vtmp)
                    add_sparse(vmat, vtmp, idx)
            else:
                raise NotImplementedError(f'numint.nr_rks for functional {xc_code}')
        if wb97mv is not None:
            if gradient:
                ni._occupied_gradient = (opt, grids.coords, grids.weights, xc_code,
                                         mo_coeff.copy(), grad_ao)
            nelec = density[:pos].sum()
            excsum = energy[:pos].sum()
        if action:
            x = opt.unsort_orbitals(mo_coeff, axis=[0])
            vx = opt.unsort_orbitals(vx, axis=[0])
            # The reference and completed action already use the original
            # orbital order. Avoid a permutation to sorted AOs and back.
            vmat = subspace.half_matrix(x, vx)
        elif num_devices == 1:
            vmat = opt.unsort_orbitals(vmat, axis=[0, 1])
        dm_mask_buf = mo_buf = mo_coeff = xc_work = None
        t0 = log.timer_debug1(f'eval integration on {device_id}', *t0)
    return vmat, nelec, excsum


def nr_rks(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None):
    block_size = getattr(grids, '_rks_block_size', MIN_BLK_SIZE)
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    mo_coeff = getattr(dms, 'mo_coeff', None)
    mo_occ = getattr(dms,'mo_occ', None)

    if mo_coeff is not None:
        # Restrict the AO permutation to known doubly occupied columns.
        nocc = getattr(dms, '_closed_shell', None)
        if num_devices == 1 and nocc is not None:
            mo_coeff = cupy.ascontiguousarray(mo_coeff[:, :nocc])
            mo_occ = mo_occ[:nocc]
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
    else:
        assert dms.ndim == 2
        dms = cupy.asarray(dms)
        dms = opt.sort_orbitals(dms, axis=[0,1])

    release_gpu_stack()
    # All inputs and native contractions of the single-tile evaluator
    # use one in-order queue. No cross-device transfer requires a wait.
    if (num_devices != 1 or not getattr(ni, '_device_wb97mv', False)
            or not getattr(cupy, '__gpu4pyscf_cupy_facade__', False)):
        cupy.cuda.get_current_stream().synchronize()
    if getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and num_devices > 1:
        mo_pos_h = None
        dms_h = None
        if mo_coeff is not None:
            mo_c_h = mo_coeff.get() if hasattr(mo_coeff, 'get') else np.asarray(mo_coeff)
            mo_o_h = mo_occ.get() if hasattr(mo_occ, 'get') else np.asarray(mo_occ)
            pos = mo_o_h > 0
            mo_pos_h = np.ascontiguousarray(mo_c_h[:, pos] * np.sqrt(mo_o_h[pos]))
        else:
            dms_h = dms.get() if hasattr(dms, 'get') else np.asarray(dms)
        if getattr(grids, '_coords_host_ref', None) is not grids.coords:
            grids._coords_host = grids.coords.get() if hasattr(grids.coords, 'get') else np.asarray(grids.coords)
            grids._coords_host_ref = grids.coords
        if getattr(grids, '_weights_host_ref', None) is not grids.weights:
            grids._weights_host = grids.weights.get() if hasattr(grids.weights, 'get') else np.asarray(grids.weights)
            grids._weights_host_ref = grids.weights

        _sorted_mol = opt._sorted_mol
        nao = _sorted_mol.nao
        ao_deriv = 0 if xctype in ['LDA', 'HF'] else 1
        ngrids_glob = grids.coords.shape[0]
        nocc = mo_pos_h.shape[1] if mo_pos_h is not None else 0
        # Interleave 1 grid block per tile round-robin from the main thread so
        # all PVC tiles execute concurrently while keeping libsycl single-threaded.
        states = []
        for device_id in range(num_devices):
            grid_start, grid_end = gen_grid_range(ngrids_glob, device_id)
            with cupy.cuda.Device(device_id):
                vmat_d = cupy.zeros((nao, nao))
                nelec_d = cupy.zeros((), dtype=np.float64)
                excsum_d = cupy.zeros((), dtype=np.float64)
                if grid_end <= grid_start:
                    states.append({'dev': device_id, 'vmat': vmat_d, 'nelec': nelec_d, 'excsum': excsum_d, 'iter': None})
                    continue
                if mo_pos_h is not None:
                    mo_d = cupy.asarray(mo_pos_h)
                    dm_d = dm_mask_buf = None
                    mo_buf = cupy.empty(nao * nocc)
                    buf = cupy.empty(block_size * max(4 * nocc, nao, 10))
                else:
                    mo_d = mo_buf = None
                    dm_d = cupy.asarray(dms_h)
                    dm_mask_buf = cupy.empty(nao * nao)
                    buf = cupy.empty(block_size * max(nao, 10))
                vtmp_buf = cupy.empty(nao * nao)
                xc_work = cupy.empty((10, block_size))
                blk_iter = iter(ni.block_loop(
                    _sorted_mol, grids, nao, ao_deriv, max_memory=None,
                    grid_range=(grid_start, grid_end)))
                states.append({
                    'dev': device_id, 'vmat': vmat_d, 'nelec': nelec_d, 'excsum': excsum_d,
                    'iter': blk_iter, 'mo_d': mo_d, 'dm_d': dm_d,
                    'mo_buf': mo_buf, 'dm_mask_buf': dm_mask_buf,
                    'buf': buf, 'vtmp_buf': vtmp_buf, 'xc_work': xc_work,
                })
        active = [st for st in states if st['iter'] is not None]
        while active:
            next_active = []
            for st in active:
                with cupy.cuda.Device(st['dev']):
                    blk = next(st['iter'], None)
                    if blk is None:
                        continue
                    next_active.append(st)
                    ao_mask, idx, weight, _ = blk
                    nao_sub = len(idx)
                    if nao_sub == 0:
                        continue
                    if st['mo_d'] is None:
                        dm_mask = st['dm_mask_buf'][:nao_sub**2].reshape(nao_sub, nao_sub)
                        dm_mask = take_last2d(st['dm_d'], idx, out=dm_mask)
                        rho = eval_rho(_sorted_mol, ao_mask, dm_mask,
                                       xctype=xctype, hermi=hermi,
                                       with_lapl=False, buf=st['buf'])
                    else:
                        cpos = st['mo_buf'][:nao_sub * nocc].reshape(nao_sub, nocc)
                        cpos = cupy.take(st['mo_d'], idx, axis=0, out=cpos)
                        rho = _eval_rho2(ao_mask, cpos, xctype, False, buf=st['buf'])
                    den = (rho if rho.ndim == 1 else rho[0]) * weight
                    st['nelec'] += den.sum()
                    if xctype == 'HF':
                        continue
                    exc, vxc = ni.eval_xc_eff(xc_code, rho, deriv=1, xctype=xctype,
                                              spin=0, work=st['xc_work'])[:2]
                    st['excsum'] += cupy.dot(den, exc)
                    wv = vxc
                    wv *= weight
                    if xctype == 'GGA':
                        wv[0] *= .5
                    elif xctype == 'MGGA':
                        wv[0] *= .5
                        wv[4] *= .5
                    vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=st['vtmp_buf'].data)
                    if xctype == 'LDA':
                        aow = _scale_ao(ao_mask, wv[0], out=st['buf'])
                        add_sparse(st['vmat'], ao_mask.dot(aow.T, out=vtmp), idx)
                    elif xctype == 'GGA':
                        aow = _scale_ao(ao_mask, wv, out=st['buf'])
                        add_sparse(st['vmat'], ao_mask[0].dot(aow.T, out=vtmp), idx)
                    elif xctype == 'NLC':
                        raise NotImplementedError('NLC')
                    elif xctype == 'MGGA':
                        vtmp = _tau_dot(ao_mask, ao_mask, wv[4], buf=st['buf'], out=vtmp)
                        aow = _scale_ao(ao_mask, wv[:4], out=st['buf'])
                        vtmp = contract('ig,jg->ij', ao_mask[0], aow, beta=1., out=vtmp)
                        add_sparse(st['vmat'], vtmp, idx)
                    else:
                        raise NotImplementedError(f'numint.nr_rks for functional {xc_code}')
            active = next_active
        results = [(st['vmat'], st['nelec'], st['excsum']) for st in states]
    elif num_devices == 1:
        results = [
            _nr_rks_task(
                ni, mol, grids, xc_code, dms, mo_coeff, mo_occ,
                verbose=log.verbose, device_id=0, hermi=hermi)
        ]
    else:
        futures = []
        with ThreadPoolExecutor(max_workers=num_devices) as executor:
            for device_id in range(num_devices):
                future = executor.submit(
                    _nr_rks_task,
                    ni, mol, grids, xc_code, dms, mo_coeff, mo_occ,
                    verbose=log.verbose, device_id=device_id, hermi=hermi)
                futures.append(future)
        results = [future.result() for future in futures]
    dms = mo_coeff = mo_occ = None
    vmat_dist = []
    nelec_dist = []
    excsum_dist = []
    for v, n, e in results:
        vmat_dist.append(v)
        nelec_dist.append(float(n.get()) if hasattr(n, 'get') else float(n))
        excsum_dist.append(float(e.get()) if hasattr(e, 'get') else float(e))
    vmat = reduce_to_device(vmat_dist, inplace=True)
    vmat_dist = None
    if num_devices != 1:
        vmat = opt.unsort_orbitals(vmat, axis=[0, 1])
    nelec = sum(nelec_dist)
    excsum = sum(excsum_dist)

    if xctype != 'LDA':
        transpose_sum(vmat)

    if FREE_CUPY_CACHE:
        cupy.get_default_memory_pool().free_all_blocks()

    subspace = getattr(ni, '_occupied_vxc', None)
    if subspace is not None and (not subspace.enabled or subspace.reference is None):
        subspace.reference = vmat.copy()
    t0 = log.timer_debug1('nr_rks', *t0)
    return nelec, excsum, vmat

def eval_rho_group(mol, ao_group, mo_coeff_group, mo_occ,
                   non0tab=None, xctype='LDA',
                   with_lapl=False, verbose=None, out=None):
    groups = len(ao_group)
    xctype = xctype.upper()
    if xctype == 'LDA' or xctype == 'HF':
        ngrids_group = []
        for ao in ao_group:
            _, ngrids = ao.shape
            ngrids_group.append(ngrids)
    else:
        ngrids_group = []
        for ao in ao_group:
            _, ngrids = ao[0].shape
            ngrids_group.append(ngrids)

    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()

    cpos_group = []
    for groups_idx in range(groups):
        cpos = (mo_coeff_group[groups_idx] * mo_occ**0.5)[:,mo_occ>0]
        cpos_group.append(cpos)
    if xctype == 'LDA' or xctype == 'HF':
        c0_group = grouped_gemm(cpos_group, ao_group)
        rho_group = []
        for c0 in c0_group:
            rho = _contract_rho(c0, c0)
            rho_group.append(rho)
    elif xctype in ('GGA', 'NLC'):
        c0_group = []
        cpos_group4 = []
        ao_group4 = []
        for ao, cpos in zip(ao_group, cpos_group):
            for i in range(4):
                cpos_group4.append(cpos)
                ao_group4.append(ao[i])
        c0_group = grouped_gemm(cpos_group4, ao_group4)

        rho_group = []
        for groups_idx in range(groups):
            rho = cupy.empty((4, ngrids_group[groups_idx]))
            c0 = c0_group[4*groups_idx:4*(groups_idx+1)]
            _contract_rho(c0[0], c0[0], rho=rho[0])
            for i in range(1, 4):
                _contract_rho(c0[0], c0[i], rho=rho[i])
            rho[1:] *= 2
            rho_group.append(rho)
    else: # meta-GGA
        assert not with_lapl
        c0_group = []
        cpos_group4 = []
        ao_group4 = []
        for ao, cpos in zip(ao_group, cpos_group):
            for i in range(4):
                cpos_group4.append(cpos)
                ao_group4.append(ao[i])
        c0_group = grouped_gemm(cpos_group4, ao_group4)

        rho_group = []
        for groups_idx in range(groups):
            ngrids = ngrids_group[groups_idx]
            c0 = c0_group[4*groups_idx:4*(groups_idx+1)]
            if with_lapl:
                rho = cupy.empty((6, ngrids))
                tau_idx = 5
            else:
                rho = cupy.empty((5, ngrids))
                tau_idx = 4
            _contract_rho(c0[0], c0[0], rho=rho[0])
            rho[tau_idx] = 0
            for i in range(1, 4):
                _contract_rho(c0[0], c0[i], rho[i])
                rho[tau_idx] += _contract_rho(c0[i], c0[i])

            if with_lapl:
                ao = ao_group[groups_idx]
                if ao.shape[0] > 4:
                    XX, YY, ZZ = 4, 7, 9
                    ao2 = ao[XX] + ao[YY] + ao[ZZ]
                    c1 = _dot_ao_dm(mol, ao2, cpos, non0tab, shls_slice, ao_loc)
                    rho[4] = _contract_rho(c0[0], c1)
                    rho[4] += rho[5]
                    rho[4] *= 2
                else:
                    rho[4] = 0
            rho[1:4] *= 2
            rho[tau_idx] *= .5
            rho_group.append(rho)
    return rho_group

def nr_rks_group(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None):
    '''LDA/GGA/MGGA RKS quadrature using grouped matrix products.

    Accept a single DM (optionally tagged with MO metadata), or an untagged DM batch.
    '''
    log = logger.new_logger(mol, verbose)
    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mo_coeff = getattr(dms, 'mo_coeff', None)
    mo_occ = getattr(dms,'mo_occ', None)

    _sorted_mol = opt._sorted_mol
    mol = None

    if mo_coeff is not None:
        nao = nao0 = mo_coeff.shape[0]
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
        dm_shape = dms.shape
        nset = 1
    else:
        nao = nao0 = dms.shape[-1]
        dms = cupy.asarray(dms)
        dm_shape = dms.shape
        dms = opt.sort_orbitals(dms.reshape(-1,nao0,nao0), axis=[1,2])
        nset = len(dms)

    nelec = cupy.zeros(nset)
    excsum = cupy.zeros(nset)
    vmat = cupy.zeros((nset, nao, nao))

    release_gpu_stack()
    if xctype == 'LDA':
        ao_deriv = 0
    else:
        ao_deriv = 1
    ngrids = grids.weights.size
    if xctype == 'LDA':
        rho_tot = cupy.empty([nset,1,ngrids])
    elif xctype == 'GGA':
        rho_tot = cupy.empty([nset,4,ngrids])
    else:
        rho_tot = cupy.empty([nset,5,ngrids])
    p0 = p1 = 0
    t1 = t0 = log.init_timer()
    for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                 max_memory=max_memory):
        p1 = p0 + weight.size
        for i in range(nset):
            if mo_coeff is None:
                rho_tot[i,:,p0:p1] = eval_rho(
                    _sorted_mol, ao_mask, dms[i][idx[:,None],idx],
                    xctype=xctype, hermi=hermi)
            else:
                assert hermi == 1
                mo_coeff_mask = mo_coeff[idx,:]
                rho_tot[i,:,p0:p1] = eval_rho2(_sorted_mol, ao_mask, mo_coeff_mask,
                                               mo_occ, None, xctype)
        p0 = p1
        t1 = log.timer_debug2('eval rho slice', *t1)
    t0 = log.timer_debug1('eval rho', *t0)

    wv = []
    for i in range(nset):
        exc, vxc = ni.eval_xc_eff(xc_code, rho_tot[i], deriv=1, xctype=xctype, spin=0)[:2]
        vxc = cupy.asarray(vxc, order='C')
        exc = cupy.asarray(exc, order='C')
        den = rho_tot[i][0] * grids.weights
        nelec[i] = den.sum()
        excsum[i] = cupy.sum(den * exc)
        wv.append(vxc * grids.weights)
        if xctype == 'GGA':
            wv[i][0] *= .5
        if xctype == 'MGGA':
            wv[i][[0,4]] *= .5
    t0 = log.timer_debug1('eval vxc', *t0)

    t1 = t0
    p0 = p1 = 0
    for ao_mask_group, idx_group, weight_group, _ in _grouped_block_loop(
            ni, _sorted_mol, grids, nao, ao_deriv):
        p0_raw = p0
        for i in range(nset):
            p0 = p0_raw
            if xctype == 'LDA':
                aow_group = []
                for weight, ao_mask in zip(weight_group, ao_mask_group):
                    p1 = p0 + weight.size
                    aow = _scale_ao(ao_mask, wv[i][0,p0:p1])
                    p0 = p1
                    aow_group.append(aow)
                dot_res_group = grouped_dot(ao_mask_group, aow_group)
                for dot_res, idx in zip(dot_res_group, idx_group):
                    add_sparse(vmat[i], dot_res, idx)
            elif xctype == 'GGA':
                aow_group = []
                ao0_mask_group = []
                for weight, ao_mask in zip(weight_group, ao_mask_group):
                    p1 = p0 + weight.size
                    aow = _scale_ao(ao_mask, wv[i][:,p0:p1])
                    p0 = p1
                    aow_group.append(aow)
                    ao0_mask_group.append(ao_mask[0])
                vmat_group = grouped_dot(ao0_mask_group, aow_group)
                for vmat_tmp, idx in zip(vmat_group, idx_group):
                    add_sparse(vmat[i], vmat_tmp, idx)
            elif xctype == 'NLC':
                raise NotImplementedError('NLC')
            elif xctype == 'MGGA':
                aow_group = []
                ao0_mask_group = []
                p0_tmp = p0
                for weight, ao_mask in zip(weight_group, ao_mask_group):
                    p1 = p0 + weight.size
                    aow = _scale_ao(ao_mask, wv[i][:4,p0:p1])
                    p0 = p1
                    aow_group.append(aow)
                    ao0_mask_group.append(ao_mask[0])
                vmat_group = grouped_dot(ao0_mask_group, aow_group)
                p0 = p0_tmp
                for weight, vmat_tmp, ao_mask, idx in zip(weight_group, vmat_group, ao_mask_group, idx_group):
                    p1 = p0 + weight.size
                    vmat_tmp += _tau_dot(ao_mask, ao_mask, wv[i][4,p0:p1])
                    add_sparse(vmat[i], vmat_tmp, idx)
                    p0 = p1
            elif xctype == 'HF':
                pass
            else:
                raise NotImplementedError(f'numint.nr_rks for functional {xc_code}')
        t1 = log.timer_debug2('integration', *t1)
    t0 = log.timer_debug1('vxc integration', *t0)
    vmat = opt.unsort_orbitals(vmat, axis=[1,2])

    if xctype != 'LDA':
        transpose_sum(vmat)

    if FREE_CUPY_CACHE:
        dms = None
        cupy.get_default_memory_pool().free_all_blocks()

    if len(dm_shape) == 2:
        nelec = nelec[0]
        excsum = excsum[0]
        vmat = vmat[0]

    return nelec, excsum, vmat

def _sum_grid_rows(values):
    """Sum the final grid dimension without a long multi-row reduction."""
    # On PVC with dpnp 0.21.0dev3, a contiguous reduction with more than
    # 2**22 entries per row can mix different rows. The scalar reduction
    # remains accurate. This path normally has just two spin rows.
    if (values.shape[-1] > 1 << 22 and values.size > values.shape[-1]
            and getattr(cupy, '__gpu4pyscf_cupy_facade__', False)):
        rows = values.reshape(-1, values.shape[-1])
        return cupy.stack([cupy.sum(row) for row in rows]).reshape(values.shape[:-1])
    return cupy.sum(values, axis=-1)


def _spin_panel(ao, block, first, phi, rho, lib):
    """Evaluate occupied values and derivatives of both spins on a common grid."""
    n, count = block.shape
    ng = ao.shape[-1]
    mkl = cupy.cuda.cublas._onemkl()
    for k in range(4):
        mkl.onemkl_dgemm(0, 1, ng, count, n, 1., int(ao.data.ptr) + k*n*ng*8, ng,
                         int(block.data.ptr), count, 0., int(phi.data.ptr) + k*count*ng*8, ng)
    ptr = ctypes.c_void_p
    if lib.spin_occ_rho(ptr(rho.data.ptr), ptr(phi.data.ptr), first, count-first, ng,
                        ptr(cupy.cuda.get_current_stream().ptr)):
        raise RuntimeError('SYCL occupied spin densities failed')


def _spin_back(ao, block, first, phi, wv, weights, lib):
    """Back-project the spin-dependent weights through the same AO panels."""
    n, count = block.shape
    ng = ao.shape[-1]
    wv = cupy.ascontiguousarray(wv)
    ptr = ctypes.c_void_p
    if lib.spin_occ_weight(ptr(weights.data.ptr), ptr(phi.data.ptr), ptr(wv.data.ptr),
                           first, count-first, ng, ptr(cupy.cuda.get_current_stream().ptr)):
        raise RuntimeError('SYCL occupied spin weights failed')
    mkl = cupy.cuda.cublas._onemkl()
    for k in range(4):
        mkl.onemkl_dgemm(1, 0, count, n, ng, 1., int(weights.data.ptr) + k*count*ng*8, ng,
                         int(ao.data.ptr) + k*n*ng*8, ng, float(k != 0), int(block.data.ptr), count)



def _spin_mgga_action(ni, grids, xc_code, orbitals, rows, subspace, ngrids):
    """Integrate both spin potentials on occupied orbitals in one pass."""
    opt = ni.gdftopt
    smol = opt._sorted_mol
    nao = smol.nao
    from gpu4pyscf.lib.dpnp_helper import libdpnp_helper

    mat = cupy.ascontiguousarray(cupy.concatenate(orbitals, axis=1))
    alpha = orbitals[0].shape[1]
    count = mat.shape[1]
    mo_buf = cupy.empty(nao * count)
    rho_buf = cupy.empty(10 * MIN_BLK_SIZE)
    phi = cupy.empty(4 * count * MIN_BLK_SIZE)
    weights = cupy.empty_like(phi)
    vx = cupy.zeros_like(mat)
    values = cupy.zeros((3, ngrids))
    start = 0
    for ao, idx, wt, _ in ni.block_loop(smol, grids, nao, 1, max_memory=None,
                                        grid_range=(0, ngrids)):
        n, ng = len(idx), len(wt)
        first, start = start, start + ng
        if not n:
            continue
        ao = cupy.ascontiguousarray(ao)
        idx = cupy.ascontiguousarray(idx, dtype=np.int32)
        rho = rho_buf[:10*ng].reshape(2, 5, ng)
        block = mo_buf[:n*count].reshape(n, count)
        _occupied_rows(rows, block, mat, idx)
        _spin_panel(ao, block, alpha, phi, rho, libdpnp_helper)
        exc, vxc = ni.eval_xc_eff(xc_code, rho, deriv=1, xctype='MGGA', spin=1)[:2]
        wv = vxc * wt
        wv[:, 0] *= .5
        wv[:, 4] *= .5
        values[:2, first:start] = rho[:, 0] * wt
        values[2, first:start] = (rho[0, 0] + rho[1, 0]) * (wt * exc.reshape(ng))
        _spin_back(ao, block, alpha, phi, wv, weights, libdpnp_helper)
        _occupied_rows(rows, vx, block, idx, scatter=True)
    assert start == ngrids
    # The SCF reference is in the original AO basis. nr_uks adds
    # the transpose after reducing the contributions from its tasks.
    matrices = []
    for spin, mo in enumerate(orbitals):
        x = opt.unsort_orbitals(mo, axis=[0])
        part = vx[:, :alpha] if spin == 0 else vx[:, alpha:]
        action = opt.unsort_orbitals(cupy.ascontiguousarray(part), axis=[0])
        half = subspace.half_matrix(x, action, spin)
        matrices.append(opt.sort_orbitals(half, axis=[0, 1])[None])
    totals = _sum_grid_rows(values)
    return totals[:2, None], totals[2:], matrices


def _symmetric_mgga(ao, wv, weights, tmp, width=384):
    """Assemble half the symmetric MGGA potential in FP64.

    In each grid block W0 = 2*w0*A0 + sum_i wi*Ai, Wi = wi*A0 + wt*Ai.
    The caller has already halved the density and tau weights. The sum of
    A @ W.T is symmetric, so compute only rectangles covering its lower
    triangle. The integrator adds the transpose after the grid loop.
    """
    from gpu4pyscf.lib.cupy_helper import hermi_triu

    _, n, ng = ao.shape
    assert ao.flags.c_contiguous and ao.dtype == np.float64
    assert weights.size >= ao.size and tmp.shape == (n, n)
    _mgga_occupied_weights(ao, wv, weights)
    gemm = cupy.cuda.cublas._onemkl().onemkl_dgemm
    a, b, t = int(ao.data.ptr), int(weights.data.ptr), int(tmp.data.ptr)
    for end in range(n, 0, -width):
        start = max(0, end-width)
        # oneMKL views the row-major arrays as transposed. Write the
        # (n-start) by (end-start) rectangle at the diagonal offset.
        pos = t + 8*start*(n+1)
        for j in range(4):
            offset = 8 * (j*n + start) * ng
            gemm(1, 0, end-start, n-start, ng, .5, b+offset, ng,
                 a+offset, ng, float(j != 0), pos, n)
    if n > width:
        hermi_triu(tmp, hermi=1, inplace=True)
    return tmp


def _nr_uks_task(ni, mol, grids, xc_code, dms, mo_coeff, mo_occ,
                verbose=None, with_lapl=False, device_id=0, hermi=1):
    ''' nr_uks task on one device
    '''
    with cupy.cuda.Device(device_id):
        if dms is not None:
            dma, dmb = dms
            dma = cupy.asarray(dma)
            dmb = cupy.asarray(dmb)
        if mo_coeff is not None: mo_coeff = cupy.asarray(mo_coeff)
        if mo_occ is not None: mo_occ = cupy.asarray(mo_occ)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        t0 = log.init_timer()
        xctype = ni._xc_type(xc_code)
        opt = ni.gdftopt
        _sorted_mol = opt._sorted_mol
        nao = _sorted_mol.nao

        nset = dma.shape[0]
        if xctype in ['LDA', 'HF']:
            ao_deriv = 0
        else:
            ao_deriv = 1

        ngrids_glob = grids.coords.shape[0]
        grid_start, grid_end = gen_grid_range(ngrids_glob, device_id)
        ngrids_local = grid_end - grid_start

        log.debug(f"{ngrids_local} grids on Device {device_id}")
        if ngrids_local <= 0:
            return np.zeros((2,1)), np.zeros(1), cupy.zeros((2, nset, nao, nao))

        weights = cupy.empty([ngrids_local])
        if xctype == 'LDA':
            rho_tot = cupy.empty([2, nset, 1, ngrids_local])
        elif xctype == 'GGA':
            rho_tot = cupy.empty([2, nset, 4, ngrids_local])
        else:
            rho_tot = cupy.empty([2, nset, 5, ngrids_local])

        spin_density = False
        if mo_coeff is None:
            buf = cupy.empty(MIN_BLK_SIZE * nao)
            dm_mask_buf = cupy.empty(nao*nao)
        else:
            if getattr(cupy, '__gpu4pyscf_cupy_facade__', False):
                from gpu4pyscf.lib.dpnp_helper import _occupied_factors
                mo_coeff_alpha = _occupied_factors(mo_coeff[0], mo_occ[0])
                mo_coeff_beta = _occupied_factors(mo_coeff[1], mo_occ[1])
            else:
                mo_coeff_alpha = cupy.asarray(mo_coeff[0][:, mo_occ[0]>0], order='C')
                mo_coeff_beta = cupy.asarray(mo_coeff[1][:, mo_occ[1]>0], order='C')
                mo_coeff_alpha *= mo_occ[0, mo_occ[0]>0]**.5
                mo_coeff_beta *= mo_occ[1, mo_occ[1]>0]**.5
            nocc_alpha = mo_coeff_alpha.shape[1]
            nocc_beta = mo_coeff_beta.shape[1]
            mo_buf = cupy.empty(nao*max(nocc_alpha, nocc_beta))
            spin_density = (getattr(ni, '_spin_density', False) and
                            xctype == 'MGGA' and not with_lapl and hermi == 1 and
                            nset == 1 and mo_coeff.dtype == np.float64 and
                            min(nocc_alpha, nocc_beta) > 0)
            nvar = 4 if spin_density else 2
            buf = cupy.empty(MIN_BLK_SIZE * max(nvar*nocc_alpha, nvar*nocc_beta, nao))
            if spin_density:
                from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
                rows = getattr(libdpnp_helper, 'sycl_occupied_rows', None)
                subspace = getattr(ni, '_occupied_vxc', None)
                # In the occupied subspace, both spin channels can
                # share each AO panel in both directions.
                if (subspace is not None and subspace.enabled and subspace.reference is not None
                        and num_devices == 1 and rows is not None
                        and hasattr(libdpnp_helper, 'spin_occ_rho')
                        and hasattr(libdpnp_helper, 'spin_occ_weight')
                        and 64*(nocc_alpha+nocc_beta)*MIN_BLK_SIZE
                        < get_avail_mem(exclude_memory_pool=True)//5):
                    weights = rho_tot = buf = mo_buf = None
                    return _spin_mgga_action(ni, grids, xc_code, (mo_coeff_alpha, mo_coeff_beta),
                                             rows, subspace, ngrids_local)
                rho_tmp = cupy.empty(5 * MIN_BLK_SIZE)

        p0 = p1 = 0
        for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                     max_memory=None,
                                                     grid_range=(grid_start, grid_end)):
            p0, p1 = p1, p1 + weight.size
            nao_sub = len(idx)
            for i in range(nset):
                t0 = log.init_timer()
                if mo_coeff is None:
                    dm_mask = dm_mask_buf[:nao_sub**2].reshape(nao_sub,nao_sub)
                    dm_mask = take_last2d(dma[i], idx, out=dm_mask)
                    rho_tot[0, i, :, p0:p1] = eval_rho(_sorted_mol, ao_mask, dm_mask,
                                     xctype=xctype, hermi=hermi,
                                     with_lapl=with_lapl, buf=buf)
                    dm_mask = take_last2d(dmb[i], idx, out=dm_mask)
                    rho_tot[1, i, :, p0:p1] = eval_rho(_sorted_mol, ao_mask, dm_mask,
                                     xctype=xctype, hermi=hermi,
                                     with_lapl=with_lapl, buf=buf)
                elif spin_density:
                    # A slice of the full density array is strided. Form
                    # each spin block contiguously so _eval_rho2 can fuse
                    # the FP64 density, gradient and kinetic energy sums.
                    ng = p1 - p0
                    rho = rho_tmp[:5*ng].reshape(5, ng)
                    for s, mo in enumerate((mo_coeff_alpha, mo_coeff_beta)):
                        n = mo.shape[1]
                        cpos = mo_buf[:nao_sub*n].reshape(nao_sub, n)
                        if (rows is not None and isinstance(idx, cupy.ndarray)
                                and idx.dtype == np.int32 and idx.flags.c_contiguous):
                            _occupied_rows(rows, cpos, mo, idx)
                        else:
                            cpos = cupy.take(mo, idx, axis=0, out=cpos)
                        _eval_rho2(ao_mask, cpos, xctype, buf=buf, rho=rho)
                        rho_tot[s, i, :, p0:p1] = rho
                else:
                    assert hermi == 1
                    cpos_alpha = cupy.ndarray((nao_sub, nocc_alpha) , memptr=mo_buf.data)
                    cpos_alpha = cupy.take(mo_coeff_alpha, idx, axis=0, out=cpos_alpha)
                    _eval_rho2(ao_mask, cpos_alpha, xctype, with_lapl, buf=buf, rho=rho_tot[0, i, :, p0:p1])
                    cpos_beta = cupy.ndarray((nao_sub, nocc_beta) , memptr=mo_buf.data)
                    cpos_beta = cupy.take(mo_coeff_beta, idx, axis=0, out=cpos_beta)
                    _eval_rho2(ao_mask, cpos_beta, xctype, with_lapl, buf=buf, rho=rho_tot[1, i, :, p0:p1])
        t0 = log.timer_debug1(f'eval rho on Device {device_id}', *t0)
        dm_mask_buf = mo_buf = mo_coeff = None
        weights_src = grids.weights
        if device_id != 0 and getattr(cupy, '__gpu4pyscf_cupy_facade__', False):
            if getattr(grids, '_weights_host_ref', None) is not weights_src:
                grids._weights_host = weights_src.get() if hasattr(weights_src, 'get') else np.asarray(weights_src)
                grids._weights_host_ref = weights_src
            weights_src = grids._weights_host
        weights = cupy.asarray(weights_src[grid_start:grid_end])
        if spin_density:
            # Reduce on the device. A strided einsum can dispatch a
            # blocking oneMKL dot before earlier SYCL events complete.
            density = rho_tot[:, :, 0]
            nelec = _sum_grid_rows(density * weights)
        else:
            nelec = rho_tot[:, :, 0].dot(weights)
        exc = cupy.empty((nset, ngrids_local))
        if xctype == 'LDA':
            vxc = cupy.zeros((nset, 2, 1,  ngrids_local))
        elif xctype == 'GGA':
            vxc = cupy.zeros((nset, 2, 4, ngrids_local))
        else:
            vxc = cupy.zeros((nset, 2, 5, ngrids_local))
        if xctype != 'HF':
            for i in range(nset):
                exc[i], vxc[i] = ni.eval_xc_eff(xc_code, rho_tot[:,i,:,:],
                                                deriv=1, xctype=xctype, spin=1)[:2]
            if spin_density:
                excsum = _sum_grid_rows((density[0] + density[1]) * (weights * exc))
                density = None
            else:
                excsum = cupy.einsum('ijg,g,jg->j', rho_tot[:,:,0], weights, exc)
            wv = vxc * weights
            if xctype == 'GGA':
                wv[:,:,0] *= .5
            if xctype == 'MGGA':
                wv[:,:,0] *= .5
                wv[:,:,4] *= .5
        else:
            excsum = np.zeros(nset)
        exc = vxc = rho_tot = weights = None
        t0 = log.timer_debug1(f'eval vxc on Device {device_id}', *t0)
        tau_buf = buf if spin_density else None
        symmetric = (spin_density and num_devices == 1 and
                     getattr(libdpnp_helper, 'mgga_occupied_weights', None) is not None and
                     32 * nao * MIN_BLK_SIZE < get_avail_mem(exclude_memory_pool=True) // 8)
        if symmetric:
            # Reuse the density workspace when it is large enough.
            size = 4 * nao * MIN_BLK_SIZE
            if tau_buf.size < size:
                tau_buf = cupy.empty(size, dtype=np.float64)
        vmata = cupy.zeros((nset, nao, nao))
        vmatb = cupy.zeros((nset, nao, nao))
        vtmp_buf = cupy.empty(nao*nao)
        p0 = p1 = 0
        for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                     max_memory=None,
                                                     grid_range=(grid_start, grid_end)):
            p0, p1 = p1, p1 + weight.size
            nao_sub = len(idx)
            vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)
            for i in range(nset):
                if xctype == 'LDA':
                    aow_alpha = _scale_ao(ao_mask, wv[i,0,0,p0:p1], out=buf)
                    add_sparse(vmata[i], ao_mask.dot(aow_alpha.T, out=vtmp), idx)
                    aow_beta = _scale_ao(ao_mask, wv[i,1,0,p0:p1], out=buf)
                    add_sparse(vmatb[i], ao_mask.dot(aow_beta.T, out=vtmp), idx)
                elif xctype == 'GGA':
                    aow_alpha = _scale_ao(ao_mask, wv[i,0,:,p0:p1], out=buf)
                    add_sparse(vmata[i], ao_mask[0].dot(aow_alpha.T, out=vtmp), idx)
                    aow_beta = _scale_ao(ao_mask, wv[i,1,:,p0:p1], out=buf)
                    add_sparse(vmatb[i], ao_mask[0].dot(aow_beta.T, out=vtmp), idx)
                elif xctype == 'NLC':
                    raise NotImplementedError('NLC')
                elif xctype == 'MGGA':
                    if symmetric and nao_sub and ao_mask.flags.c_contiguous:
                        for spin, target in enumerate((vmata[i], vmatb[i])):
                            _symmetric_mgga(ao_mask, wv[i, spin, :, p0:p1], tau_buf, vtmp)
                            add_sparse(target, vtmp, idx)
                        continue
                    va = _tau_dot(ao_mask, ao_mask, wv[i,0,4, p0:p1], buf=tau_buf, out=vtmp)
                    aow_alpha = _scale_ao(ao_mask[:4], wv[i,0,:4,p0:p1], out=buf)
                    va = contract('ig,jg->ij', ao_mask[0],aow_alpha, beta=1, out=va)
                    add_sparse(vmata[i], va, idx)
                    vb = _tau_dot(ao_mask, ao_mask, wv[i,1,4, p0:p1], buf=tau_buf, out=vtmp)
                    aow_beta = _scale_ao(ao_mask[:4], wv[i,1,:4,p0:p1], out=buf)
                    vb = contract('ig,jg->ij', ao_mask[0],aow_beta, beta=1, out=vb)
                    add_sparse(vmatb[i], vb, idx)
                elif xctype == 'HF':
                    pass
                else:
                    raise NotImplementedError(f'numint.nr_uks for functional {xc_code}')
        t0 = log.timer_debug1(f'eval integration on {device_id}', *t0)
    return nelec, excsum, (vmata, vmatb)


def nr_uks(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None):
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mo_coeff = getattr(dms, 'mo_coeff', None)
    mo_occ = getattr(dms,'mo_occ', None)
    dma, dmb = dms
    dm_shape = dma.shape
    nao = dm_shape[-1]
    dma = cupy.asarray(dma).reshape(-1,nao,nao)
    dmb = cupy.asarray(dmb).reshape(-1,nao,nao)
    dma = opt.sort_orbitals(dma, axis=[1,2])
    dmb = opt.sort_orbitals(dmb, axis=[1,2])
    nset = len(dma)

    if mo_coeff is not None:
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])

    release_gpu_stack()
    cupy.cuda.get_current_stream().synchronize()
    if getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and num_devices > 1:
        dma_h = dma.get() if hasattr(dma, 'get') else np.asarray(dma)
        dmb_h = dmb.get() if hasattr(dmb, 'get') else np.asarray(dmb)
        mo_c_h = mo_coeff.get() if (mo_coeff is not None and hasattr(mo_coeff, 'get')) else mo_coeff
        mo_o_h = mo_occ.get() if (mo_occ is not None and hasattr(mo_occ, 'get')) else mo_occ
        if getattr(grids, '_coords_host_ref', None) is not grids.coords:
            grids._coords_host = grids.coords.get() if hasattr(grids.coords, 'get') else np.asarray(grids.coords)
            grids._coords_host_ref = grids.coords
        if getattr(grids, '_weights_host_ref', None) is not grids.weights:
            grids._weights_host = grids.weights.get() if hasattr(grids.weights, 'get') else np.asarray(grids.weights)
            grids._weights_host_ref = grids.weights
        results = [
            _nr_uks_task(
                ni, mol, grids, xc_code, (dma_h, dmb_h), mo_c_h, mo_o_h,
                verbose=log.verbose, device_id=device_id, hermi=hermi)
            for device_id in range(num_devices)
        ]
    elif num_devices == 1:
        results = [
            _nr_uks_task(
                ni, mol, grids, xc_code, (dma,dmb), mo_coeff, mo_occ,
                verbose=log.verbose, device_id=0, hermi=hermi)
        ]
    else:
        futures = []
        with ThreadPoolExecutor(max_workers=num_devices) as executor:
            for device_id in range(num_devices):
                future = executor.submit(
                    _nr_uks_task,
                    ni, mol, grids, xc_code, (dma,dmb), mo_coeff, mo_occ,
                    verbose=log.verbose, device_id=device_id, hermi=hermi)
                futures.append(future)
        results = [future.result() for future in futures]

    dma = dmb = mo_coeff = mo_occ = None
    vmata_dist = []
    vmatb_dist = []
    nelec_dist = []
    excsum_dist = []
    for n, e, v in results:
        vmata_dist.append(v[0])
        vmatb_dist.append(v[1])
        nelec_dist.append(n.get() if hasattr(n, 'get') else n)
        excsum_dist.append(e.get() if hasattr(e, 'get') else e)

    vmata = reduce_to_device(vmata_dist, inplace=True)
    vmatb = reduce_to_device(vmatb_dist, inplace=True)
    vmata = opt.unsort_orbitals(vmata, axis=[1,2])
    vmatb = opt.unsort_orbitals(vmatb, axis=[1,2])
    vmata_dist = vmatb_dist = None

    nelec = np.sum(nelec_dist, axis=0)
    excsum = np.sum(excsum_dist, axis=0)

    if xctype != 'LDA':
        for i in range(nset):
            vmata[i] = vmata[i] + vmata[i].T
            vmatb[i] = vmatb[i] + vmatb[i].T

    if FREE_CUPY_CACHE:
        cupy.get_default_memory_pool().free_all_blocks()

    if len(dm_shape) == 2:
        nelec = nelec.reshape(2)
        excsum = excsum[0]
        vmata = vmata[0]
        vmatb = vmatb[0]
    vmat = cupy.asarray([vmata, vmatb])
    subspace = getattr(ni, '_occupied_vxc', None)
    if subspace is not None and (subspace.reference is None or not subspace.enabled):
        subspace.reference = vmat.copy()
    t0 = log.timer_debug1('nr_uks', *t0)
    return nelec, excsum, vmat


def get_rho(ni, mol, dm, grids, max_memory=2000, verbose=None):
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    mol = None
    _sorted_mol = opt._sorted_mol
    log = logger.new_logger(opt.mol, verbose)

    mo_coeff = getattr(dm, 'mo_coeff', None)
    mo_occ = getattr(dm,'mo_occ', None)

    nao = _sorted_mol.nao
    assert dm.shape[-2:] == (nao, nao)
    if mo_coeff is not None:
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
    else:
        assert dm.ndim == 2
        dm = cupy.asarray(dm)
        dm = opt.sort_orbitals(dm, axis=[0,1])

    ao_deriv = 0
    ngrids = grids.weights.size
    rho = cupy.zeros(ngrids)

    t1 = t0 = log.init_timer()
    p0 = p1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv):
        p0, p1 = p1, p1 + weight.size
        if mo_coeff is None:
            dm_mask = dm[idx[:,None],idx]
            rho[p0:p1] = eval_rho(_sorted_mol, ao, dm_mask, xctype='LDA', hermi=1)
        else:
            mo_coeff_mask = mo_coeff[idx,:]
            rho[p0:p1] = eval_rho2(_sorted_mol, ao, mo_coeff_mask, mo_occ, None, 'LDA')
        t1 = log.timer_debug2('eval rho slice', *t1)
    assert p1 == ngrids
    t0 = log.timer_debug1('eval rho', *t0)

    if FREE_CUPY_CACHE:
        dm = mo_coeff = None
        cupy.get_default_memory_pool().free_all_blocks()
    return rho

def get_rho_naive(mol, dm, grids):
    # No cache, no sparsity, no reordering, no gpu acceleration, just use the most naive way, to get a correct rho result
    import pyscf
    ni = pyscf.dft.numint.NumInt()

    if dm.ndim == 2:
        dm = dm[None, :, :]
    nset = dm.shape[0]
    assert nset in (1, 2)
    assert dm.shape == (nset, mol.nao, mol.nao)
    if isinstance(dm, cupy.ndarray):
        dm = dm.get()
    dm = dm.copy() # Remove all attached fields like mo_coeff

    grids_coords = grids.coords
    assert grids_coords is not None
    ngrids = grids_coords.shape[0]
    if isinstance(grids_coords, cupy.ndarray):
        grids_coords = grids_coords.get()

    rho_tot = np.zeros([nset, ngrids])

    ngrids_per_batch = 4096
    for g0 in range(0, ngrids, ngrids_per_batch):
        g1 = min(g0 + ngrids_per_batch, ngrids)
        ao = ni.eval_ao(mol, grids_coords[g0:g1, :], deriv = 0)
        for i_dm in range(nset):
            rho_tot[i_dm, g0:g1] = np.einsum("gi,gj,ij->g", ao, ao, dm[i_dm])
    assert g1 == ngrids

    rho_tot = np.sum(rho_tot, axis = 0)
    return rho_tot

def get_rho_with_derivatives(ni, mol, dm, grids, xc = "r2scan", max_memory=2000, verbose=None):
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    mol = None
    _sorted_mol = opt._sorted_mol
    log = logger.new_logger(opt.mol, verbose)

    mo_coeff = getattr(dm, 'mo_coeff', None)
    mo_occ = getattr(dm,'mo_occ', None)

    nao = _sorted_mol.nao
    assert dm.shape[-2:] == (nao, nao)
    if mo_coeff is not None:
        if mo_coeff.ndim == 2:
            mo_coeff = mo_coeff[None, :, :]
            mo_occ = mo_occ[None, :]
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])
        nset = mo_coeff.shape[0]
    else:
        if dm.ndim == 2:
            dm = dm[None, :, :]
        dm = cupy.asarray(dm)
        dm = opt.sort_orbitals(dm, axis=[1,2])
        nset = dm.shape[0]

    xctype = ni._xc_type(xc)
    assert xctype in ['LDA', 'GGA', 'MGGA']

    if xctype == 'LDA':
        ao_deriv = 0
    else:
        ao_deriv = 1

    if xctype == 'LDA':
        rho_dim = 1
    elif xctype == 'GGA':
        rho_dim = 4
    else:
        rho_dim = 5

    ngrids = grids.coords.shape[0]
    rho_tot = cupy.zeros([nset, rho_dim, ngrids])

    t1 = t0 = log.init_timer()
    p0 = p1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv):
        p0, p1 = p1, p1 + weight.size
        for i_dm in range(nset):
            if mo_coeff is None:
                dm_mask = dm[i_dm][idx[:,None],idx]
                rho_tot[i_dm, :, p0:p1] = eval_rho(_sorted_mol, ao, dm_mask, xctype=xctype, hermi=1)
            else:
                mo_coeff_mask = mo_coeff[i_dm][idx,:]
                rho_tot[i_dm, :, p0:p1] = eval_rho2(_sorted_mol, ao, mo_coeff_mask, mo_occ[i_dm], None, xctype)

        t1 = log.timer_debug2('eval rho slice', *t1)
    assert p1 == ngrids
    t0 = log.timer_debug1('eval rho', *t0)

    if FREE_CUPY_CACHE:
        dm = mo_coeff = None
        cupy.get_default_memory_pool().free_all_blocks()
    return rho_tot

def get_rho_with_derivatives_naive(mol, dm, grids, xc = "r2scan"):
    # No cache, no sparsity, no reordering, no gpu acceleration, just use the most naive way, to get a correct rho result
    import pyscf
    ni = pyscf.dft.numint.NumInt()
    xctype = ni._xc_type(xc)
    assert xctype in ['LDA', 'GGA', 'MGGA']

    if dm.ndim == 2:
        dm = dm[None, :, :]
    nset = dm.shape[0]
    assert nset in (1, 2)
    if isinstance(dm, cupy.ndarray):
        dm = dm.get()
    dm = dm.copy() # Remove all attached fields like mo_coeff

    grids_coords = grids.coords
    assert grids_coords is not None
    ngrids = grids_coords.shape[0]
    if isinstance(grids_coords, cupy.ndarray):
        grids_coords = grids_coords.get()

    if xctype == 'LDA':
        ao_deriv = 0
    else:
        ao_deriv = 1

    if xctype == 'LDA':
        rho_dim = 1
    elif xctype == 'GGA':
        rho_dim = 4
    else:
        rho_dim = 5
    rho_tot = np.zeros([nset, rho_dim, ngrids])

    ngrids_per_batch = 4096
    for g0 in range(0, ngrids, ngrids_per_batch):
        g1 = min(g0 + ngrids_per_batch, ngrids)
        ao = ni.eval_ao(mol, grids_coords[g0:g1, :], deriv = ao_deriv)
        for i_dm in range(nset):
            rho = ni.eval_rho(mol, ao, dm[i_dm], xctype = xctype, hermi = 1, with_lapl = False)
            rho_tot[i_dm, :, g0:g1] = rho
    assert g1 == ngrids

    return rho_tot

def _nr_rks_fxc_task(ni, mol, grids, xc_code, fxc, dms, mo1, occ_coeff,
                     verbose=None, hermi=1, device_id=0):
    with cupy.cuda.Device(device_id):
        if dms is not None: dms = cupy.asarray(dms)
        if mo1 is not None: mo1 = cupy.asarray(mo1)
        if occ_coeff is not None: occ_coeff = cupy.asarray(occ_coeff)
        if fxc is not None: fxc = cupy.asarray(fxc)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        xctype = ni._xc_type(xc_code)
        opt = getattr(ni, 'gdftopt', None)

        _sorted_mol = opt.mol
        nao = dms.shape[-1]
        dms = cupy.asarray(dms)
        if occ_coeff is None:
            nset = len(dms)
        else:
            nset = mo1.shape[0]
        vmat = cupy.zeros((nset, nao, nao))

        if xctype == 'LDA':
            ao_deriv = 0
        else:
            ao_deriv = 1

        ngrids_glob = grids.coords.shape[0]
        ngrids_per_device = (ngrids_glob + num_devices - 1) // num_devices
        ngrids_per_device = (ngrids_per_device + MIN_BLK_SIZE - 1) // MIN_BLK_SIZE * MIN_BLK_SIZE
        grid_start = min(device_id * ngrids_per_device, ngrids_glob)
        grid_end = min((device_id + 1) * ngrids_per_device, ngrids_glob)
        ngrids_local = grid_end - grid_start
        log.debug(f"{ngrids_local} on Device {device_id}")
        if ngrids_local <= 0:
            return cupy.zeros((nset, nao, nao))
        if xctype == 'LDA':
            ncomp = 1
        elif xctype == 'GGA':
            ncomp = 4
        else:
            ncomp = 5
        rho1_buf = cupy.empty(nset*ncomp*MIN_BLK_SIZE)
        buf = cupy.empty(MIN_BLK_SIZE * nao)
        if occ_coeff is None:
            dm_mask_buf = cupy.empty(nao*nao)

        fxc_w_buf = cupy.empty(ncomp*ncomp*MIN_BLK_SIZE)
        vtmp_buf = cupy.empty(nao*nao)

        p0 = p1 = grid_start
        t1 = t0 = log.init_timer()
        for ao, mask, weights, coords in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                       max_memory=None, blksize=None,
                                                       grid_range=(grid_start, grid_end)):
            blk_size = len(weights)
            p0, p1 = p1, p1+blk_size
            nao_sub = len(mask)

            rho1 = cupy.ndarray((nset, ncomp, blk_size), memptr=rho1_buf.data)
            fxc_w = cupy.ndarray((ncomp, ncomp, blk_size), memptr=fxc_w_buf.data)
            vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)

            # precompute molecular orbitals
            if occ_coeff is not None:
                occ_coeff_mask = occ_coeff[mask]
                rho1 = eval_rho4(_sorted_mol, ao, occ_coeff_mask, mo1[:,mask],
                                 xctype=xctype, hermi=hermi,out=rho1)
            else:
                # slow version
                for i in range(nset):
                    dm_mask = dm_mask_buf[:nao_sub*nao_sub].reshape(nao_sub,nao_sub)
                    dm_mask = take_last2d(dms[i], mask, out=dm_mask)
                    rho1[i] = eval_rho(_sorted_mol, ao, dm_mask,
                                    xctype=xctype, hermi=hermi, buf=buf)

            t1 = log.timer_debug2('eval rho1', *t1)

            fxc_w = cupy.multiply(fxc[:,:,p0:p1], weights, out=fxc_w)
            wvs = _contract_rho1_fxc(rho1, fxc_w)

            for i in range(nset):
                wv = wvs[i]
                if xctype == 'LDA':
                    aow = _scale_ao(ao, wv[0], out=buf)
                    add_sparse(vmat[i], ao.dot(aow.T, out=vtmp), mask)
                elif xctype == 'GGA':
                    wv[0] *= .5
                    aow = _scale_ao(ao, wv, out=buf)
                    add_sparse(vmat[i], ao[0].dot(aow.T, out=vtmp), mask)
                elif xctype == 'NLC':
                    raise NotImplementedError('NLC')
                else:
                    wv[0] *= .5
                    wv[4] *= .5
                    vtmp = _tau_dot(ao, ao, wv[4], buf=buf, out=vtmp)
                    aow = _scale_ao(ao[:4], wv[:4], out=buf)
                    vtmp = contract('ig, jg->ij', ao[0], aow, beta=1, out=vtmp)
                    add_sparse(vmat[i], vtmp, mask)
            t1 = log.timer_debug2('integration', *t1)
        t0 = log.timer_debug1('vxc', *t0)
    return vmat

def nr_rks_fxc(ni, mol, grids, xc_code, dm0=None, dms=None, relativity=0, hermi=0,
               rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    if fxc is None:
        raise RuntimeError('fxc was not initialized')
    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None or mol not in [opt.mol, opt._sorted_mol]:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    with_mocc = hasattr(dms, 'mo1')
    mo1 = occ_coeff = None
    if with_mocc:
        mo1 = opt.sort_orbitals(dms.mo1, axis=[1])
        occ_coeff = opt.sort_orbitals(dms.occ_coeff, axis=[0]) * 2.0

    dms = cupy.asarray(dms)
    dm_shape = dms.shape
    nao = dm_shape[-1]
    # AO basis -> gdftopt AO basis
    dms = opt.sort_orbitals(dms.reshape(-1,nao,nao), axis=[1,2])

    cupy.cuda.get_current_stream().synchronize()
    if getattr(cupy, '__gpu4pyscf_cupy_facade__', False) or num_devices == 1:
        vmat_dist = [
            _nr_rks_fxc_task(
                ni, mol, grids, xc_code, fxc, dms, mo1, occ_coeff,
                verbose=log.verbose, hermi=hermi, device_id=device_id)
            for device_id in range(num_devices)
        ]
    else:
        futures = []
        with ThreadPoolExecutor(max_workers=num_devices) as executor:
            for device_id in range(num_devices):
                future = executor.submit(
                    _nr_rks_fxc_task,
                    ni, mol, grids, xc_code, fxc, dms, mo1, occ_coeff,
                    verbose=log.verbose, hermi=hermi, device_id=device_id)
                futures.append(future)
        vmat_dist = [future.result() for future in futures]
    vmat = reduce_to_device(vmat_dist, inplace=True)
    vmat = opt.unsort_orbitals(vmat, axis=[1,2])
    if xctype != 'LDA':
        transpose_sum(vmat)

    if FREE_CUPY_CACHE:
        dms = None
        cupy.get_default_memory_pool().free_all_blocks()

    if len(dm_shape) == 2 and not with_mocc:
        vmat = vmat[0]
    t0 = log.timer_debug1('nr_rks_fxc', *t0)
    return cupy.asarray(vmat)

def nr_rks_fxc_st(ni, mol, grids, xc_code, dm0=None, dms_alpha=None,
                  relativity=0, singlet=True, rho0=None, vxc=None, fxc=None,
                  max_memory=2000, verbose=None):
    if fxc is None:
        raise RuntimeError('fxc was not initialized')
    if singlet:
        fxc = fxc[0,:,0] + fxc[0,:,1]
    else:
        fxc = fxc[0,:,0] - fxc[0,:,1]
    return nr_rks_fxc(ni, mol, grids, xc_code, dm0, dms_alpha, hermi=0, fxc=fxc,
                      max_memory=max_memory, verbose=verbose)

def _nr_uks_fxc_task(ni, mol, grids, xc_code, fxc, dms, mo1, occ_coeff,
                     verbose=None, hermi=1, device_id=0):
    with cupy.cuda.Device(device_id):
        if dms is not None:
            dma, dmb = dms
            dma = cupy.asarray(dma)
            dmb = cupy.asarray(dmb)
        if mo1 is not None:
            mo1a, mo1b = mo1
            mo1a = cupy.asarray(mo1a)
            mo1b = cupy.asarray(mo1b)

        if occ_coeff is not None:
            occ_coeff_a, occ_coeff_b = occ_coeff
            occ_coeff_a = cupy.asarray(occ_coeff_a)
            occ_coeff_b = cupy.asarray(occ_coeff_b)

        if fxc is not None: fxc = cupy.asarray(fxc)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        xctype = ni._xc_type(xc_code)
        opt = getattr(ni, 'gdftopt', None)

        _sorted_mol = opt.mol
        nao = _sorted_mol.nao
        if occ_coeff is None:
            nset = len(dma)
        else:
            nset = mo1a.shape[0]

        nspin = 2
        vmata = cupy.zeros((nset, nao, nao))
        vmatb = cupy.zeros((nset, nao, nao))

        if xctype == 'LDA':
            ao_deriv = 0
        else:
            ao_deriv = 1

        ngrids_glob = grids.coords.shape[0]
        ngrids_per_device = (ngrids_glob + num_devices - 1) // num_devices
        ngrids_per_device = (ngrids_per_device + MIN_BLK_SIZE - 1) // MIN_BLK_SIZE * MIN_BLK_SIZE
        grid_start = min(device_id * ngrids_per_device, ngrids_glob)
        grid_end = min((device_id + 1) * ngrids_per_device, ngrids_glob)
        ngrids_local = grid_end - grid_start
        log.debug(f"{ngrids_local} on Device {device_id}")
        if ngrids_local <= 0:
            return vmata, vmatb
        if xctype == 'LDA':
            ncomp = 1
        elif xctype == 'GGA':
            ncomp = 4
        else:
            ncomp = 5
        rho1_buf = cupy.empty(2*nset*ncomp*MIN_BLK_SIZE)
        buf = cupy.empty(MIN_BLK_SIZE * nao)
        if occ_coeff is None:
            dm_mask_buf = cupy.empty(nao*nao)

        fxc_w_buf = cupy.empty(nspin*ncomp*nspin*ncomp*MIN_BLK_SIZE)
        vtmp_buf = cupy.empty(nao*nao)
        p0 = p1 = grid_start
        t1 = t0 = log.init_timer()
        for ao, mask, weights, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                  max_memory=None,
                                                  grid_range=(grid_start, grid_end)):
            if xctype == 'HF':
                continue
            t0 = log.init_timer()
            blk_size = len(weights)
            p0, p1 = p1, p1+len(weights)
            nao_sub = len(mask)
            rho1 = ndarray((2, nset, ncomp, blk_size), buffer=rho1_buf)
            rho1a, rho1b = rho1
            # precompute molecular orbitals
            if occ_coeff is not None:
                occ_coeff_a_mask = occ_coeff_a[mask]
                occ_coeff_b_mask = occ_coeff_b[mask]
                rho1a = eval_rho4(_sorted_mol, ao, occ_coeff_a_mask, mo1a[:,mask],
                                xctype=xctype, hermi=hermi, out=rho1a)   # .reshape(nset,-1,p1-p0)
                rho1b = eval_rho4(_sorted_mol, ao, occ_coeff_b_mask, mo1b[:,mask],
                                xctype=xctype, hermi=hermi, out=rho1b)   # .reshape(nset,-1,p1-p0)
            else: # slow version
                for i in range(nset):
                    dm_mask = dm_mask_buf[:nao_sub*nao_sub].reshape(nao_sub,nao_sub)
                    dma_mask = take_last2d(dma[i], mask, out=dm_mask)

                    rho1a[i] = eval_rho(_sorted_mol, ao, dma_mask,
                                    xctype=xctype, hermi=hermi, buf=buf)
                    dmb_mask = take_last2d(dmb[i], mask, out=dm_mask)

                    rho1b[i] = eval_rho(_sorted_mol, ao, dmb_mask,
                                    xctype=xctype, hermi=hermi, buf=buf)

            t0 = log.timer_debug1('rho', *t0)
            # precompute fxc_w
            fxc_w = cupy.ndarray((nspin, ncomp, nspin, ncomp, blk_size), memptr=fxc_w_buf.data)
            fxc_w = cupy.multiply(fxc[:, :, :, :, p0:p1], weights, out=fxc_w)

            vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)

            for i in range(nset):
                wv_a, wv_b = _contract_rho1_fxc(rho1[:,i], fxc_w)
                if xctype == 'LDA':
                    aow_a = _scale_ao(ao, wv_a[0], out=buf)
                    add_sparse(vmata[i], ao.dot(aow_a.T, out=vtmp), mask)
                    aow_b = _scale_ao(ao, wv_b[0], out=buf)
                    add_sparse(vmatb[i], ao.dot(aow_b.T, out=vtmp), mask)
                elif xctype == 'GGA':
                    wv_a[0] *= .5 # for transpose_sum at the end
                    wv_b[0] *= .5
                    aow_a = _scale_ao(ao, wv_a, out=buf)
                    add_sparse(vmata[i], ao[0].dot(aow_a.T, out=vtmp), mask)
                    aow_b = _scale_ao(ao, wv_b, out=buf)
                    add_sparse(vmatb[i], ao[0].dot(aow_b.T, out=vtmp), mask)
                elif xctype == 'NLC':
                    raise NotImplementedError('NLC')
                else:
                    wv_a[[0,4]] *= .5
                    wv_b[[0,4]] *= .5
                    vtmp_a = _tau_dot(ao, ao, wv_a[4], buf=buf, out=vtmp)
                    aow_a = _scale_ao(ao[:4], wv_a[:4], out=buf)
                    vtmp_a = contract('ig, jg->ij', ao[0], aow_a, beta=1, out=vtmp)
                    add_sparse(vmata[i], vtmp_a, mask)
                    vtmp_b = _tau_dot(ao, ao, wv_b[4], buf=buf, out=vtmp)
                    aow_b = _scale_ao(ao[:4], wv_b[:4], out=buf)
                    vtmp_b = contract('ig, jg->ij', ao[0], aow_b, beta=1, out=vtmp)
                    add_sparse(vmatb[i], vtmp_b, mask)

            t1 = log.timer_debug2('integration', *t1)
        t0 = log.timer_debug1('vxc', *t0)
    return vmata, vmatb

def nr_uks_fxc(ni, mol, grids, xc_code, dm0=None, dms=None, relativity=0, hermi=0,
               rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
    if fxc is None:
        raise RuntimeError('fxc was not initialized')
    log = logger.new_logger(mol, verbose)
    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None or mol not in [opt.mol, opt._sorted_mol]:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    dma, dmb = dms
    dm_shape = dma.shape
    nao = dm_shape[-1]
    with_mocc = hasattr(dms, 'mo1')
    mo1 = occ_coeff = None
    if with_mocc:
        mo1a, mo1b = dms.mo1
        occ_coeffa, occ_coeffb = dms.occ_coeff
        mo1a = opt.sort_orbitals(mo1a, axis=[1])
        mo1b = opt.sort_orbitals(mo1b, axis=[1])
        occ_coeff_a = opt.sort_orbitals(occ_coeffa, axis=[0])
        occ_coeff_b = opt.sort_orbitals(occ_coeffb, axis=[0])
        occ_coeff = (occ_coeff_a, occ_coeff_b)
        mo1 = (mo1a, mo1b)
    dma = cupy.asarray(dma).reshape(-1,nao,nao)
    dmb = cupy.asarray(dmb).reshape(-1,nao,nao)
    dma = opt.sort_orbitals(dma, axis=[1,2])
    dmb = opt.sort_orbitals(dmb, axis=[1,2])

    cupy.cuda.get_current_stream().synchronize()
    if getattr(cupy, '__gpu4pyscf_cupy_facade__', False) or num_devices == 1:
        results = [
            _nr_uks_fxc_task(
                ni, mol, grids, xc_code, fxc, (dma, dmb), mo1, occ_coeff,
                verbose=log.verbose, hermi=hermi, device_id=device_id)
            for device_id in range(num_devices)
        ]
    else:
        futures = []
        with ThreadPoolExecutor(max_workers=num_devices) as executor:
            for device_id in range(num_devices):
                future = executor.submit(
                    _nr_uks_fxc_task,
                    ni, mol, grids, xc_code, fxc, (dma, dmb), mo1, occ_coeff,
                    verbose=log.verbose, hermi=hermi, device_id=device_id)
                futures.append(future)
        results = [future.result() for future in futures]
    vmata_dist = []
    vmatb_dist = []
    for vmata, vmatb in results:
        vmata_dist.append(vmata)
        vmatb_dist.append(vmatb)

    vmata = reduce_to_device(vmata_dist, inplace=True)
    vmatb = reduce_to_device(vmatb_dist, inplace=True)

    vmata = opt.unsort_orbitals(vmata, axis=[1,2])
    vmatb = opt.unsort_orbitals(vmatb, axis=[1,2])
    if xctype != 'LDA':
        # For real orbitals, K_{ia,bj} = K_{ia,jb}. It simplifies real fxc_jb
        # [(\nabla mu) nu + mu (\nabla nu)] * fxc_jb = ((\nabla mu) nu f_jb) + h.c.
        transpose_sum(vmata)
        transpose_sum(vmatb)

    if FREE_CUPY_CACHE:
        dma = dmb = None
        cupy.get_default_memory_pool().free_all_blocks()

    if len(dm_shape) == 2:
        vmata = vmata[0]
        vmatb = vmatb[0]
    vmat = cupy.asarray([vmata, vmatb])
    return vmat

def _contract_rho1_fxc(rho1, fxc):
    '''
    contract('nxg,yxg->nyg', nrho1, fxc) for RKS
    contract('nsxg,tysxg->ntyg', rho1, fxc) for UKS
    '''
    # The cutensor contract or einsum has high overhead for small tensors
    nvar, ngrids = fxc.shape[-2:]
    output_shape = rho1.shape
    if fxc.ndim == 3: # RKS
        rho1 = rho1.reshape(-1,1,nvar,ngrids)
    else:
        nv2 = nvar * 2
        rho1 = rho1.reshape(-1,1,nv2,ngrids)
        fxc = fxc.reshape(nv2,nv2,ngrids)
    out = (rho1 * fxc).sum(axis=2)
    return out.reshape(output_shape)

class _NLCCompact:
    """Two real planes per occupied orbital for one fixed-grid GGA gradient."""
    __slots__ = ('values', 'pair_budget')

    @staticmethod
    def can_retain(grids, n, o, length, step, free):
        # Fixed-geometry reference only. Require enough space for the old
        # four planes and reserve additional room for the full AO matrix,
        # its temporary permutations and the grid fields.
        if not (2048 <= n and n*n < 2**31 and 108 < o <= n
                and step == 4096 and step < length < 2**31
                and getattr(grids, '_centered_block', None) == step
                and getattr(grids, 'level', None) == 1):
            return False
        amount = 32 * o * length
        extra = max(1_500_000_000, 24*n*n + 192*length)
        return amount < 5_000_000_000 and free > 20_000_000_000 + amount + extra

    @staticmethod
    def budget(n, o, m, length, step, free):
        # All current multi-worker RKS packs have <= 108 occupied orbitals.
        # The ordinary four-plane path gets first choice outside this helper.
        if not (108 < o <= n and 0 < m <= n and 0 < step <= length < 2**31
                and 4 * max(m, o) * step < 2**31):
            return 0
        cost = 16 * o * length
        # Count the screened AO block, occupied panels, coefficients and
        # density. Their peak and the pair reduction occur in separate passes.
        high = min(3_900_000_000, int(free) // 5)
        panels = 8 * ((4*m + 6*o)*step + 2*n*o + 12*length) + (32 << 20)
        if cost >= min(5_000_000_000, int(free) - 20_000_000_000, high - panels):
            return 0
        scratch = high - cost - (256*length + (128 << 20))
        # Allow for at least 16 stripes, even before zero-density filtering.
        minimum = 16 * 24 * (length + 64*((length + 1023)//1024))
        return scratch if scratch >= minimum else 0

    def __init__(self, o, length, budget):
        self.values = cupy.empty(2 * o * length)
        self.pair_budget = budget

    def store(self, start, phi, rho):
        # V_sigma is still unknown. Factor it out of the spatial weights
        # so the four projected orbital planes can be released.
        # Both retained planes use the exact density pass for this gradient.
        _, o, g = phi.shape
        pair = self.values[2*o*start:2*o*(start+g)].reshape(2, o, g)
        pair[0] = phi[0]
        # Preserve the destination's subarray offset, including the last block.
        ptr = ctypes.c_void_p
        if libgdft.GDFTscale_ao(
                ptr(pair[1].data.ptr), ptr(phi[1:].data.ptr), ptr(rho[1:].data.ptr),
                ctypes.c_int(g), ctypes.c_int(o), ctypes.c_int(3), ctypes.c_int(1),
                ptr(cupy.cuda.get_current_stream().ptr)):
            raise RuntimeError('SYCL NLC projection of orbital derivatives failed')


def _nlc_projection(ni, mol, grids, coeff, occ, max_memory, keep=False, *, compact=False):
    """FP64 occupied-orbital NLC density on a single tile."""
    if (num_devices != 1 or not getattr(ni, '_device_wb97mv', False)
            or coeff is None or coeff.ndim != 2 or coeff.dtype != np.float64
            or occ is None or occ.ndim != 1 or occ.dtype != np.float64
            or not getattr(cupy, '__gpu4pyscf_cupy_facade__', False)
            or not grids.coords.size):
        return None
    from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
    rows = getattr(libdpnp_helper, 'sycl_occupied_rows', None)
    if rows is None:
        return None
    from gpu4pyscf.lib.dpnp_helper import _occupied_factors
    c = _occupied_factors(coeff, occ)
    n, o = c.shape
    if not o or n*o >= 2**31 - 256:
        return None
    blocks = grids.get_non0ao_idx(ni.gdftopt)
    if any(i.dtype != np.int32 or not i.flags.c_contiguous for _, i, *_ in blocks):
        return None
    length = len(grids.coords)
    step = min(getattr(grids, '_rks_block_size', MIN_BLK_SIZE), length)
    if not 0 < step <= length < 2**31 or 4*o*step >= 2**31:
        return None
    project = getattr(libgdft, 'GDFTnlc_density', None)
    if keep and not compact:
        project = None
    store = 0
    cache = None
    if keep:
        # Reserve a margin before the Hessian pass. Never retain orbital
        # samples outside the two passes of this one gradient.
        budget = 0
        amount = 32 * o * length
        free = get_avail_mem(exclude_memory_pool=True)
        eligible = (compact and hasattr(libgdft, 'GDFTnlc_panel') and not mol.cart
                    and (not getattr(ni, '_return_nlc_matrix', False) or
                         _NLCCompact.can_retain(grids, n, o, length, step, free))
                    and mol._bas[:, 1].max(initial=0) <= 3
                    and len(blocks) == (length + step - 1) // step
                    and all(not b[0] for b in blocks))
        if amount < min(5.e9, free - 20.e9):
            if eligible and project is not None:
                # Two retained planes plus two temporary planes for one
                # block cannot exceed the old four-plane allocation.
                budget = 2 << 30
            else:
                store = length
        elif eligible:
            width = max(len(b[1]) for b in blocks)
            budget = _NLCCompact.budget(n, o, width, length,
                                        int(getattr(grids, '_rks_block_size', MIN_BLK_SIZE)), free)
        if budget:
            try:
                cache = _NLCCompact(o, length, budget)
            except cupy.cuda.memory.OutOfMemoryError:
                # Free memory can change between workers. Reproject at assembly.
                pass
    direct = project is not None and cache is not None
    if store > step:
        try:
            orbitals = cupy.empty(4 * o * store)
        except cupy.cuda.memory.OutOfMemoryError:
            store = 0
    if store <= step:
        # Mandatory block storage and any kernel failures must remain visible.
        orbitals = cupy.empty((2 if direct else 4) * o * step)
    block = cupy.empty_like(c)
    mkl = cupy.cuda.cublas._onemkl()
    if project is not None:
        ptr = ctypes.c_void_p
        stream = ptr(cupy.cuda.get_current_stream().ptr)
        rho = cupy.zeros((4, length))
    else:
        parts = []
    start = 0
    for ao, idx, weight, _ in ni.block_loop(mol, grids, n, 1, max_memory=max_memory):
        g, width = weight.size, len(idx)
        if not 0 < g <= step or start + g > length or width > n:
            raise RuntimeError('Invalid NLC orbital panel')
        if not width:
            if project is None:
                parts.append(cupy.zeros((4, g)))
            start += g
            continue
        ao = cupy.ascontiguousarray(ao)
        _occupied_rows(rows, block[:width], c, idx)
        p = start*4*o if store else 0
        # Project into phi, d_x phi, d_y phi, d_z phi. In the compact
        # case the first two destinations are inside the cache.
        px = int(cache.values.data.ptr) + 16*o*start if direct else int(orbitals.data.ptr) + 8*p
        yz = int(orbitals.data.ptr) if direct else px + 16*o*g
        for k in range(4):
            mkl.onemkl_dgemm(0, 1, g, o, width, 1.,
                               int(ao.data.ptr) + k*width*g*8, g,
                               int(block.data.ptr), o, 0.,
                               (px if k < 2 else yz) + 8*(k % 2)*o*g, g)
        if project is not None:
            if project(int(direct), ptr(int(rho.data.ptr) + 8*start), length,
                       ptr(px), ptr(yz), o, g, stream):
                raise RuntimeError('SYCL NLC density failed')
        else:
            phi = orbitals[p:p+4*o*g].reshape(4, o, g)
            parts.append(_contract_rho_gga(phi, phi))
            if cache is not None:
                cache.store(start, phi, parts[-1])
        start += g
    assert start == length
    if project is None:
        rho = cupy.hstack(parts)
    return rho, c, orbitals if store else cache


def _nlc_assembly(ni, grids, vv, ready=None, saved=None, *, compact=None, vsigma=None):
    """Assemble a fixed-grid restricted NLC potential or projected gradient.

    Inputs are the original GGA weights and the occupied factors used to
    evaluate this density. Reuse only samples retained by _nlc_projection
    during this same gradient. Return None for the ordinary integration.
    """
    if ready is None or not getattr(ni, '_return_nlc_matrix', False):
        return _nlc_panel_pass(ni, grids, vv, ready, saved, compact=compact, vsigma=vsigma)
    if not isinstance(compact, _NLCCompact) or saved is not None:
        return None

    # Use the same density and signed weights for both passes. Release
    # the gradient scratch before forming V and publish only a complete
    # matrix. On decline the ordinary gradient builds both from scratch.
    ni._native_nlc_matrix = None
    try:
        grad = _nlc_panel_pass(ni, grids, vv, ready, compact=compact, vsigma=vsigma)
        if grad is None:
            return None
        matrix = _nlc_panel_pass(ni, grids, vv)
        if matrix is None:
            return None
        transpose_sum(matrix)
        ni._native_nlc_matrix = ni.gdftopt.unsort_orbitals(matrix, axis=[0, 1])
        return grad
    except cupy.cuda.memory.OutOfMemoryError:
        return None


def _nlc_panel_pass(ni, grids, vv, ready=None, saved=None, *, compact=None, vsigma=None):
    if (num_devices != 1 or not getattr(ni, '_device_wb97mv', False)
            or not getattr(cupy, '__gpu4pyscf_cupy_facade__', False)):
        return None
    kernel = getattr(libgdft, 'GDFTnlc_panel', None)
    opt = ni.gdftopt
    mol = opt._sorted_mol
    off = opt.l_ctr_offsets
    bas = mol._bas
    nao = mol.nao
    grad = ready is not None
    if compact is not None and (not grad or saved is not None
                                or not isinstance(compact, _NLCCompact)):
        return None
    length = len(grids.coords)
    step = min(int(getattr(grids, '_rks_block_size', MIN_BLK_SIZE)), length)
    if (kernel is None or mol.cart or not 0 < step <= length < 2**31
            or not 1 < len(off) <= 33 or not off.flags.c_contiguous
            or off.dtype != np.int32 or bas.shape[1] != 8 or bas.dtype != np.int32
            or not bas.flags.c_contiguous or bas[:, 1].max(initial=0) > 3
            or grids.coords.shape != (length, 3) or grids.weights.shape != (length,)
            or grids.coords.dtype != np.float64 or grids.weights.dtype != np.float64
            or any(s <= 0 or s >= 2**31 or s % 8 for s in grids.coords.strides)
            or vv.shape != (4, length) or vv.dtype != np.float64):
        return None
    rows = grids.get_non0ao_idx(opt)
    if len(rows) != (length + step - 1) // step:
        return None
    largest = 0
    for pad, idx, sh, local, loc in rows:
        if (pad or len(idx) > nao or len(loc) != len(sh) + 1
                or len(local) != len(off) or local[-1] != len(sh) or local[0]
                or any(x.dtype != np.int32 or not x.flags.c_contiguous
                       for x in (idx, sh, local, loc))):
            return None
        largest = max(largest, len(idx))
    if not 0 < 4 * largest * step < 2**31:
        return None

    if grad:
        if (ready.ndim != 2 or ready.shape[0] != nao or ready.dtype != np.float64
                or not ready.flags.c_contiguous or not 0 < 4 * ready.shape[1] * step < 2**31):
            return None
        nocc = ready.shape[1]
        if compact is not None and (vsigma is None or vsigma.shape != (length,)
                                    or vsigma.dtype != np.float64
                                    or compact.values.shape != (2 * nocc * length,)
                                    or compact.values.dtype != np.float64
                                    or not compact.values.flags.c_contiguous):
            return None
        if saved is not None and (saved.dtype != np.float64 or not saved.flags.c_contiguous
                                  or saved.shape != (4 * nocc * length,)):
            return None
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        mkl = cupy.cuda.cublas._onemkl()
        out = cupy.zeros((nao, 3))
        coeff = cupy.empty((largest, nocc))
        reduced = cupy.empty((largest, 3))
        work = cupy.empty((nocc, step))
        # A pair of occupied projections followed by one triple per subgroup.
        size = 2 * largest * step + 3 * largest * ((step + 15) // 16)
        if saved is None and compact is None:
            tmp = cupy.empty(4 * nocc * step)
            # Recycle the AO storage once its four DGEMMs have been
            # enqueued. All submissions use the same in-order SYCL queue.
            size = max(size, 4 * largest * step)
    else:
        out = cupy.zeros((nao, nao))
        size = 2 * largest * step
    scale = getattr(libgdft, 'GDFTnlc_weights', None)
    if (not vv.flags.c_contiguous or not grids.weights.flags.c_contiguous
            or grad and (compact is None or not vsigma.flags.c_contiguous)):
        scale = None
    if scale is not None:
        wv = cupy.empty(4 * step)
    buf = cupy.empty(size)
    ptr = ctypes.c_void_p
    stream = ptr(cupy.cuda.get_current_stream().ptr)
    for ib, (_, idx, sh, local, loc) in enumerate(rows):
        width = len(idx)
        if not width:
            continue
        start = ib * step
        end = min(length, start + step)
        g = end - start
        coords = grids.coords[start:end]
        if scale is not None:
            phi_ptr = ptr(int(compact.values.data.ptr) + 16*nocc*start) if grad else None
            if scale(ptr(wv.data.ptr), ptr(work.data.ptr) if grad else None, phi_ptr,
                     ptr(int(vv.data.ptr) + 8*start),
                     ptr(int(vsigma.data.ptr) + 8*start) if grad else None,
                     ptr(int(grids.weights.data.ptr) + 8*start), nocc if grad else 0,
                     g, length, stream):
                raise RuntimeError('SYCL NLC weights failed')
        else:
            wv = cupy.ascontiguousarray(vv[:, start:end] * grids.weights[start:end])
            wv[0] *= .5
        args = (ptr(coords.data.ptr), g, int(coords.strides[0] // 8), int(coords.strides[1] // 8),
                ptr(sh.data.ptr), ptr(loc.data.ptr), width, ptr(off.ctypes.data), len(off) - 1,
                ptr(local.ctypes.data), ptr(bas.ctypes.data), ctypes.byref(opt.envs_cache),
                ptr(wv.data.ptr))
        plane = width * g
        if not grad:
            ao = buf[:2 * plane].reshape(2, width, g)
            if kernel(0, ptr(ao.data.ptr), *args, None, None, stream):
                raise RuntimeError('SYCL NLC potential panel failed')
            add_sparse(out, ao[0].dot(ao[1].T), idx)
            continue
        c = coeff[:width]
        _occupied_rows(libdpnp_helper.sycl_occupied_rows, c, ready, idx)
        if compact is not None:
            phi = compact.values[2*nocc*start:2*nocc*end].reshape(2, nocc, g)
        elif saved is not None:
            phi = saved[4*nocc*start:4*nocc*end].reshape(4, nocc, g)
        else:
            ao = eval_ao(mol, coords, 1, screening_info=(width, sh, loc, local),
                         gdftopt=opt, transpose=False, out=buf[:4*plane].reshape(4, width, g))
            phi = tmp[:4*nocc*g].reshape(4, nocc, g)
            for k in range(4):
                mkl.onemkl_dgemm(0, 1, g, nocc, width, 1., int(ao.data.ptr) + 8*k*plane, g,
                                 int(c.data.ptr), nocc, 0., int(phi.data.ptr) + 8*k*nocc*g, g)
        if scale is not None:
            w0 = work
        elif compact is not None:
            # w.grad(phi) = 2 * weight * V_sigma * grad(rho).grad(phi).
            # wv retains all four weights for the Hessian pass.
            combined = cupy.empty((2, g))
            combined[0] = wv[0]
            combined[1] = vsigma[start:end] * grids.weights[start:end] * 2.
            w0 = _scale_ao(phi, combined, out=work)
        else:
            w0 = _scale_ao(phi, wv, out=work)
        for k, src in enumerate((w0, phi)):
            mkl.onemkl_dgemm(0, 0, g, width, nocc, 1., int(src.data.ptr), g,
                             int(c.data.ptr), nocc, 0., int(buf.data.ptr) + 8*k*plane, g)
        if kernel(1, ptr(reduced.data.ptr), *args, ptr(buf.data.ptr),
                  ptr(int(buf.data.ptr) + 16 * plane), stream):
            raise RuntimeError('SYCL NLC gradient panel failed')
        # The mask lists each active AO once. Read only len(idx)
        # rows of the reusable buffer, including the last partial panel.
        _occupied_rows(libdpnp_helper.sycl_occupied_rows, out, reduced, idx, scatter=True)
    return out


def nr_nlc_vxc(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
               max_memory=2000, verbose=None, vv10_emulation_mode=None):
    '''Calculate NLC functional and potential matrix on given grids

    Args:
        ni : an instance of :class:`NumInt`

        mol : an instance of :class:`Mole`

        grids : an instance of :class:`Grids`
            grids.coords and grids.weights are needed for coordinates and weights of meshgrids.
        xc_code : str
            XC functional description.
            See :func:`parse_xc` of pyscf/dft/libxc.py for more details.
        dm : 2D array
            Density matrix or multiple density matrices

    Kwargs:
        hermi : int
            Input density matrices symmetric or not. It also indicates whether
            the potential matrices in return are symmetric or not.
        max_memory : int or float
            The maximum size of cache to use (in MB).

        vv10_emulation_mode : VV10EmulationMode, optional
            Override ni.mixed_precision for this call.

    Returns:
        nelec, excsum, vmat.
        nelec is the number of electrons generated by numerical integration.
        excsum is the XC functional value.  vmat is the XC potential matrix in
        2D array of shape (nao,nao) where nao is the number of AO functions.
    '''
    block_size = getattr(grids, '_rks_block_size', MIN_BLK_SIZE)
    if vv10_emulation_mode is None:
        vv10_emulation_mode = VV10EmulationMode.FULL_DOUBLE
        if (ni.mixed_precision and __config__.BACKEND in ('cuda', 'sycl') and
                hasattr(libgdft, 'VXC_vv10nlc_fock_eval_UWE_emulated_workspace_bytes')):
            vv10_emulation_mode = VV10EmulationMode.FFLOAT_CONSERVATIVE

    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    opt = getattr(ni, 'gdftopt', None)
    if opt is None or mol not in [opt.mol, opt._sorted_mol]:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mo_coeff = getattr(dms, 'mo_coeff', None)
    mo_occ = getattr(dms,'mo_occ', None)

    mol = None
    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao

    if mo_coeff is None:
        if dms.ndim == 3:
            dms = dms[0] + dms[1]
        dms = opt.sort_orbitals(dms, axis=[0,1])
    elif mo_coeff.ndim == 2:
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
    else:
        assert mo_coeff.ndim == 3
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])

    ao_deriv = 1
    if num_devices > 1 and getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and grids.coords.shape[0] >= block_size * 2:
        ngrids_nlc = grids.coords.shape[0]
        if getattr(grids, '_coords_host_ref', None) is not grids.coords:
            grids._coords_host = grids.coords.get() if hasattr(grids.coords, 'get') else np.asarray(grids.coords)
            grids._coords_host_ref = grids.coords
        if getattr(grids, '_weights_host_ref', None) is not grids.weights:
            grids._weights_host = grids.weights.get() if hasattr(grids.weights, 'get') else np.asarray(grids.weights)
            grids._weights_host_ref = grids.weights
        mo_c_h = mo_coeff.get() if (mo_coeff is not None and hasattr(mo_coeff, 'get')) else mo_coeff
        mo_o_h = mo_occ.get() if (mo_occ is not None and hasattr(mo_occ, 'get')) else mo_occ
        dms_h = dms.get() if (mo_coeff is None and hasattr(dms, 'get')) else dms
        # Pass 1: evaluate rho across all PVC tiles in round-robin
        p1_states = []
        for dev_id in range(num_devices):
            gs, ge = gen_grid_range(ngrids_nlc, dev_id)
            if ge <= gs:
                p1_states.append({'dev': dev_id, 'rho_list': [], 'iter': None})
                continue
            with cupy.cuda.Device(dev_id):
                mc_d = cupy.asarray(mo_c_h) if mo_c_h is not None else None
                mo_d = cupy.asarray(mo_o_h) if mo_o_h is not None else None
                dm_d = cupy.asarray(dms_h) if mo_c_h is None else None
                it = iter(ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory=max_memory, grid_range=(gs, ge)))
                p1_states.append({'dev': dev_id, 'rho_list': [], 'iter': it, 'mc': mc_d, 'mo': mo_d, 'dm': dm_d})
        active = [st for st in p1_states if st['iter'] is not None]
        while active:
            nxt = []
            for st in active:
                with cupy.cuda.Device(st['dev']):
                    blk = next(st['iter'], None)
                    if blk is None:
                        continue
                    nxt.append(st)
                    ao, idx, weight, coords = blk
                    if st['mc'] is None:
                        rho_b = eval_rho(_sorted_mol, ao, st['dm'][idx[:,None], idx], xctype='GGA', hermi=1)
                    elif st['mc'].ndim == 2:
                        rho_b = eval_rho2(_sorted_mol, ao, st['mc'][idx,:], st['mo'], None, 'GGA')
                    else:
                        rho_b = eval_rho2(_sorted_mol, ao, st['mc'][0,idx,:], st['mo'][0], None, 'GGA')
                        rho_b += eval_rho2(_sorted_mol, ao, st['mc'][1,idx,:], st['mo'][1], None, 'GGA')
                    st['rho_list'].append(rho_b)
            active = nxt
        rho_parts_h = []
        for st in p1_states:
            if not st['rho_list']:
                continue
            with cupy.cuda.Device(st['dev']):
                rho_parts_h.append(cupy.hstack(st['rho_list']).get())
        rho = cupy.asarray(np.hstack(rho_parts_h))
        p1_states = rho_parts_h = None
    elif (projected := _nlc_projection(ni, _sorted_mol, grids, mo_coeff, mo_occ, max_memory)) is not None:
        rho = projected[0]
        del projected
    else:
        vvrho = []
        for ao, idx, weight, coords \
                in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory=max_memory):
            if mo_coeff is None:
                rho = eval_rho(_sorted_mol, ao, dms[idx[:,None],idx], xctype='GGA', hermi=1)
            elif mo_coeff.ndim == 2:
                rho = eval_rho2(_sorted_mol, ao, mo_coeff[idx,:], mo_occ, None, 'GGA')
            else:
                rho  = eval_rho2(_sorted_mol, ao, mo_coeff[0,idx,:], mo_occ[0], None, 'GGA')
                rho += eval_rho2(_sorted_mol, ao, mo_coeff[1,idx,:], mo_occ[1], None, 'GGA')
            vvrho.append(rho)
        rho = cupy.hstack(vvrho)
    t1 = log.timer_debug1('eval rho', *t0)
    exc = 0
    vxc = 0
    nlc_coefs = ni.nlc_coeff(xc_code)
    for nlc_pars, fac in nlc_coefs:
        e, v = _vv10nlc(rho, grids.coords, grids.weights, nlc_pars, vv10_emulation_mode,
                        symmetric=(getattr(ni, '_device_wb97mv', False) or
                                   getattr(ni, '_spin_density', False)),
                        scalar_energy=(getattr(ni, '_device_wb97mv', False)
                                       and not getattr(ni, '_spin_density', False)))
        exc += e * fac
        vxc += v * fac
    t1 = log.timer_debug1('eval vv on grids', *t1)

    den = rho[0] * grids.weights
    nelec = den.sum()
    excsum = float(cupy.dot(den, exc).get())
    vv_vxc = xc_deriv.transform_vxc(rho, vxc, 'GGA', spin=0)
    t1 = log.timer_debug1('transform vxc', *t1)

    if num_devices > 1 and getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and grids.coords.shape[0] >= block_size * 2:
        ngrids_nlc = grids.coords.shape[0]
        vv_vxc_h = vv_vxc.get()
        p2_states = []
        for dev_id in range(num_devices):
            gs, ge = gen_grid_range(ngrids_nlc, dev_id)
            with cupy.cuda.Device(dev_id):
                vmat_d = cupy.zeros((nao, nao))
                if ge <= gs:
                    p2_states.append({'dev': dev_id, 'vmat': vmat_d, 'iter': None})
                    continue
                vv_d = cupy.asarray(vv_vxc_h[:, gs:ge])
                it = iter(ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory=max_memory, grid_range=(gs, ge)))
                p2_states.append({'dev': dev_id, 'vmat': vmat_d, 'vv': vv_d, 'p0': 0, 'iter': it})
        active = [st for st in p2_states if st['iter'] is not None]
        while active:
            nxt = []
            for st in active:
                with cupy.cuda.Device(st['dev']):
                    blk = next(st['iter'], None)
                    if blk is None:
                        continue
                    nxt.append(st)
                    ao, mask, weight, coords = blk
                    p0 = st['p0']
                    p1 = p0 + weight.size
                    st['p0'] = p1
                    wv = st['vv'][:, p0:p1] * weight
                    wv[0] *= .5
                    aow = _scale_ao(ao, wv)
                    add_sparse(st['vmat'], ao[0].dot(aow.T), mask)
            active = nxt
        vmat = reduce_to_device([st['vmat'] for st in p2_states], inplace=True)
        p2_states = None
    elif (vmat := _nlc_assembly(ni, grids, vv_vxc)) is None:
        vmat = cupy.zeros((nao,nao))
        p1 = 0
        for ao, mask, weight, coords \
                in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory=max_memory):
            p0, p1 = p1, p1 + weight.size
            wv = vv_vxc[:,p0:p1] * weight
            wv[0] *= .5
            aow = _scale_ao(ao, wv)
            add_sparse(vmat, ao[0].dot(aow.T), mask)
    t1 = log.timer_debug1('integration', *t1)

    transpose_sum(vmat)
    vmat = opt.unsort_orbitals(vmat, axis=[0,1])
    log.timer_debug1('eval vv10', *t0)
    return nelec, excsum, vmat

def cache_xc_kernel(ni, mol, grids, xc_code, mo_coeff, mo_occ, spin=0,
                    max_memory=2000):
    '''Compute the 0th order density, Vxc and fxc. They can be used in TDDFT, DFT hessian module etc.'''
    log = logger.new_logger(mol, mol.verbose)
    xctype = ni._xc_type(xc_code)
    if xctype == 'GGA':
        ao_deriv = 1
    elif xctype == 'MGGA':
        ao_deriv = 1
    elif xctype == 'NLC':
        raise NotImplementedError('NLC')
    else:
        ao_deriv = 0
    opt = getattr(ni, 'gdftopt', None)
    if opt is None or mol not in [opt.mol, opt._sorted_mol]:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mol = None
    _sorted_mol = opt._sorted_mol
    mo_coeff = cupy.asarray(mo_coeff)
    nao = _sorted_mol.nao
    if mo_coeff.ndim == 2: # spin restricted
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
        rho = []
        t1 = t0 = log.init_timer()
        for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                     max_memory=max_memory):
            mo_coeff_mask = mo_coeff[idx,:]
            rho_slice = eval_rho2(_sorted_mol, ao_mask, mo_coeff_mask, mo_occ, None, xctype)
            rho.append(rho_slice)
            t1 = log.timer_debug2('eval rho slice', *t1)
        rho = cupy.hstack(rho)
        if spin == 1: # RKS with nr_rks_fxc_st
            rho *= .5
            rho = cupy.repeat(rho[None], 2, axis=0)
        t0 = log.timer_debug1('eval rho in fxc', *t0)
    else:
        assert spin == 1
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])
        rhoa = []
        rhob = []
        t1 = t0 = log.init_timer()
        for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                     max_memory=max_memory):
            mo_coeff_mask = mo_coeff[:,idx,:]
            rhoa_slice = eval_rho2(_sorted_mol, ao_mask, mo_coeff_mask[0], mo_occ[0], None, xctype)
            rhob_slice = eval_rho2(_sorted_mol, ao_mask, mo_coeff_mask[1], mo_occ[1], None, xctype)
            rhoa.append(rhoa_slice)
            rhob.append(rhob_slice)
            t1 = log.timer_debug2('eval rho in fxc', *t1)
        #rho = (cupy.hstack(rhoa), cupy.hstack(rhob))
        rho = cupy.stack([cupy.hstack(rhoa), cupy.hstack(rhob)], axis=0)
        t0 = log.timer_debug1('eval rho in fxc', *t0)
    if xctype != 'HF':
        vxc, fxc = ni.eval_xc_eff(xc_code, rho, deriv=2, xctype=xctype, spin=spin)[1:3]
    else:
        vxc = 0
        fxc = 0
    t0 = log.timer_debug1('eval fxc', *t0)
    return rho, vxc, fxc

@cupy.fuse()
def batch_square(a):
    return a[0]**2 + a[1]**2 + a[2]**2

def eval_xc_eff(ni, xc_code, rho, deriv=1, omega=None, xctype=None,
                verbose=None, spin=None, work=None):
    '''
    Different from PySCF, this function employ cuda version libxc
    '''
    if omega is None: omega = ni.omega
    if xctype is None: xctype = ni._xc_type(xc_code)

    if spin is None:
        spin_polarized = rho.ndim >= 2 and rho.shape[0] == 2
        if spin_polarized:
            spin = 1
        else:
            spin = 0
    if (spin == 1 and deriv == 1 and xctype == 'MGGA' and rho.ndim == 3
            and rho.shape[:2] == (2, 5) and rho.dtype == np.float64):
        kernels = _spin_wb97mv_kernels(ni, xc_code, omega)
        if kernels is not None:
            return _eval_wb97mv_spin(ni, kernels, rho, xc_code, omega)
    if (spin == 0 and deriv == 1 and xctype == 'MGGA' and rho.ndim == 2
            and rho.shape[0] == 5 and rho.dtype == np.float64):
        wb97mv = _device_wb97mv(ni, xc_code, omega)
        if wb97mv is not None:
            exc = cupy.empty(rho.shape[1])
            vxc = cupy.empty(rho.shape)
            _eval_wb97mv(wb97mv, rho, exc, vxc)
            return exc, vxc, None, None
    xcfuns = ni._init_xcfuns(xc_code, spin, omega)

    if len(xcfuns) == 0: # HF
        ngrids = rho.shape[-1]
        out = [None] * 4
        for m in range(deriv+1):
            if spin == 0: # RKS
                out[m] = cupy.zeros([1]*m + [ngrids])
            else: # UKS
                out[m] = cupy.zeros([2,1]*m + [ngrids])
        return out

    # Fall back to the libxc library provided by PySCF, evaluate xc on CPUs.
    # Either the functional has no device implementation, or the requested
    # derivative order is beyond what the device library supports (the SYCL
    # ExchCXX shim stops at fxc; CUDA libxc reports no limit).
    max_deriv = libxc.MAX_DERIV_ORDER
    if (not all(x.on_gpu for x, w in xcfuns)
            or (max_deriv is not None and deriv > max_deriv)):
        ni_cpu = ni.to_cpu()
        ret = ni_cpu.eval_xc_eff(xc_code, rho.get(), deriv, omega=omega, xctype=xctype)
        for i in range(deriv+1):
            ret[i] = cupy.asarray(ret[i])
        return ret

    buf = work
    inp = {}
    if spin == 0:
        assert rho.dtype == np.float64
        ngrids = rho.shape[-1]
        if xctype == 'LDA' or xctype == 'HF':
            inp['rho'] = rho.ravel()
        elif xctype in ['GGA', 'MGGA']:
            inp['rho'] = rho[0]
            inp['sigma'] = batched_vec_norm2(rho[1:4].T, out=buf)
            if xctype == 'MGGA':
                inp['tau'] = rho[-1]     # can be 4 (without laplacian) or 5 (with laplacian)
    else:
        assert rho.dtype == np.float64
        ngrids = rho.shape[-1]
        if xctype == 'LDA' or xctype == 'HF':
            inp['rho'] = rho2 = ndarray((ngrids, 2), buffer=buf)
            rho2[:] = rho.reshape(2, ngrids).T
        elif xctype == 'GGA':
            buf = ndarray((5, ngrids), buffer=buf)
            inp['rho'] = rho2 = ndarray((ngrids, 2), buffer=buf[:2])
            inp['sigma'] = sigma3 = ndarray((ngrids, 3), buffer=buf[2:])
            sigma3[:, 0] = batched_vec_norm2(rho[0, 1:4].T, out=buf)
            sigma3[:, 1] = batched_vec_dot(rho[0,1:4].T, rho[1,1:4].T, out=buf)
            sigma3[:, 2] = batched_vec_norm2(rho[1, 1:4].T, out=buf)
            rho2[:] = rho[:,0].T
        else: # MGGA
            buf = ndarray((7, ngrids), buffer=buf)
            inp['rho'] = rho2 = ndarray((ngrids, 2), buffer=buf[:2])
            inp['sigma'] = sigma3 = ndarray((ngrids, 3), buffer=buf[2:5])
            inp['tau'] = tau2 = ndarray((ngrids, 2), buffer=buf[5:])
            sigma3[:, 0] = batched_vec_norm2(rho[0, 1:4].T, out=buf)
            sigma3[:, 1] = batched_vec_dot(rho[0,1:4].T, rho[1,1:4].T, out=buf)
            sigma3[:, 2] = batched_vec_norm2(rho[1, 1:4].T, out=buf)
            rho2[:] = rho[:,0].T
            tau2[:] = rho[:,-1].T
    do_vxc = True
    do_fxc = deriv > 1
    do_kxc = deriv > 2

    vxc_labels = ["vrho", "vsigma", "vlapl", "vtau"]
    fxc_labels = ["v2rho2", "v2rhosigma", "v2sigma2", "v2lapl2", "v2tau2",
            "v2rholapl", "v2rhotau", "v2lapltau", "v2sigmalapl", "v2sigmatau"]
    kxc_labels = ["v3rho3", "v3rho2sigma", "v3rhosigma2", "v3sigma3",
           "v3rho2lapl", "v3rho2tau",
           "v3rhosigmalapl", "v3rhosigmatau",
           "v3rholapl2", "v3rholapltau","v3rhotau2",
           "v3sigma2lapl", "v3sigma2tau",
           "v3sigmalapl2", "v3sigmalapltau", "v3sigmatau2",
           "v3lapl3", "v3lapl2tau", "v3lapltau2", "v3tau3"]
    if len(xcfuns) == 1:
        xcfun, _ = xcfuns[0]
        xc_res = xcfun.compute(inp, do_exc=True, do_vxc=do_vxc, do_fxc=do_fxc, do_kxc=do_kxc)
        ret_full = xc_res
    else:
        ret_full = {}
        for xcfun, w in xcfuns:
            xc_res = xcfun.compute(inp, do_exc=True, do_vxc=do_vxc, do_fxc=do_fxc, do_kxc=do_kxc)
            for label, val in xc_res.items():
                val *= w
                if label in ret_full:
                    ret_full[label] += val
                else:
                    ret_full[label] = val
            val = None

    vxc = None
    fxc = None
    kxc = None

    exc = ret_full["zk"].ravel()
    vxc = [ret_full[label] for label in vxc_labels if label in ret_full]
    if do_fxc:
        fxc = [ret_full[label] for label in fxc_labels if label in ret_full]
    if do_kxc:
        kxc = [ret_full[label] for label in kxc_labels if label in ret_full]
    if do_kxc:
        kxc = xc_deriv.transform_kxc(rho, fxc, kxc, xctype, spin)
    if do_fxc:
        fxc = xc_deriv.transform_fxc(rho, vxc, fxc, xctype, spin, work)
    if deriv > 0:
        vxc = xc_deriv.transform_vxc(rho, vxc, xctype, spin, work)
    return exc, vxc, fxc, kxc

@lru_cache(10)
def _init_xcfuns(xc_code, spin, omega=None):
    xc_upper = xc_code.upper()
    # Note: libxc_cpu.parse_xc relies on pyscf.scf.dispersion.parse_dft. It does NOT use gpu4pyscf.scf.dispersion.parse_dft.
    hyb, xc_ids = libxc_cpu.parse_xc(xc_upper)
    # As in pyscf.dft.libxc.XCFunctionalCache: an explicit omega overrides the
    # one declared in xc_code, and zero leaves libxc's default in place.
    if omega is None:
        omega = hyb[2]
    if spin:
        spin_polarized = 'polarized'
    else:
        spin_polarized = 'unpolarized'
    xcfuns = []
    for xc, w in xc_ids:
        xcfun = libxc.XCfun(xc, spin_polarized, omega)
        xcfuns.append((xcfun,w))
        if libxc_cpu.needs_laplacian(xcfun.func_id):
            raise NotImplementedError()
    return xcfuns

def _sparse_index(mol, coords, l_ctr_offsets, ao_loc, opt=None):
    '''
    determine sparse AO indices
    '''
    if opt is None:
        opt = _GDFTOpt.from_mol(mol)
    assert mol is opt._sorted_mol

    log = logger.new_logger(mol, mol.verbose)
    t1 = log.init_timer()
    stream = cupy.cuda.get_current_stream()
    cutoff = AO_THRESHOLD
    ng = coords.shape[0]
    nctr = len(l_ctr_offsets) - 1
    nao = ao_loc[-1]
    nbas = len(ao_loc) - 1
    non0shl_mask = cupy.zeros(nbas, dtype=np.int32)
    coords = cupy.asarray(coords, order='F')

    libgdft.GDFTscreen_index_legacy(
        ctypes.cast(non0shl_mask.data.ptr, ctypes.c_void_p),
        ctypes.c_double(cutoff),
        ctypes.cast(coords.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ng),
        l_ctr_offsets.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(nctr),
        mol._bas.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(opt.envs_cache),
        ctypes.cast(stream.ptr, ctypes.c_void_p))
    non0shl_mask = non0shl_mask.get()

    # offset of contraction pattern, used in eval_ao
    cumsum = np.cumsum(non0shl_mask, dtype=np.int32)
    glob_ctr_offsets = l_ctr_offsets
    ctr_offsets_slice = cumsum[glob_ctr_offsets-1]
    ctr_offsets_slice[0] = 0

    non0shl_mask = non0shl_mask == 1
    non0shl_idx = np.where(non0shl_mask)[0]
    non0shl_idx = non0shl_idx.astype(np.int32)
    if len(non0shl_idx) == nbas:
        pad = 0
        idx = np.arange(nao, dtype=np.int32)
        ao_loc_slice = ao_loc
    elif len(non0shl_idx) > 0:
        ao_seg_idx = np.split(np.arange(nao, dtype=np.int32), ao_loc[1:-1])
        idx = np.hstack([ao_seg_idx[x] for x in non0shl_idx])
        zero_idx = np.hstack(list(itertools.compress(ao_seg_idx, ~non0shl_mask)))
        pad = 0#(len(idx) + AO_ALIGNMENT - 1) // AO_ALIGNMENT * AO_ALIGNMENT - len(idx)
        idx = np.hstack([idx, zero_idx[:pad]])
        pad = min(pad, len(zero_idx))
        ao_dims = ao_loc[1:] - ao_loc[:-1]
        ao_loc_slice = np.append(np.int32(0), ao_dims[non0shl_idx].cumsum(dtype=np.int32))
    else:
        pad = 0
        idx = np.zeros(0, dtype=np.int32)
        ao_loc_slice = np.zeros(1, dtype=np.int32)

    p0 = idx.size
    p1 = p0 + non0shl_idx.size
    p2 = p1 + ao_loc_slice.size
    buf = cupy.empty(p2, dtype=np.int32)
    buf[:p0].set(idx)
    buf[p0:p1].set(non0shl_idx)
    buf[p1:].set(ao_loc_slice)
    idx = buf[:p0]
    non0shl_idx = buf[p0:p1]
    ao_loc_slice = buf[p1:]
    t1 = log.timer_debug2('init ao sparsity', *t1)
    return pad, idx, non0shl_idx, ctr_offsets_slice, ao_loc_slice

def _block_loop(ni, mol, grids, nao=None, deriv=0, max_memory=2000,
                non0tab=None, blksize=None, buf=None, extra=0, grid_range=None,
                strict_grid_order=True):
    '''
    Generator loops over grids block-by-block.
    Kwargs:
        mol: regular pyscf mol or sorted mol.
            It has to be compatiable with ni.gdftopt if built
        non0tab: dummy argument for compatibility with PySCF
        blksize: if not given, it will be estimated with avail GPU memory.
        buf: dummy argument for compatibility with PySCF
        grid_range: loop over [grid_start, grid_end), starting at a block boundary.
        strict_grid_order: retained for callers such as Skala; grid order is
            now always preserved, including blocks with no active AOs.
    '''
    block_size = getattr(grids, '_rks_block_size', MIN_BLK_SIZE)
    log = logger.new_logger(mol)
    if grids.coords is None:
        grids.build(with_non0tab=False, sort_grids=True)
    if nao is None:
        nao = mol.nao
    if blksize is not None:
        assert blksize == block_size

    ngrids = grids.size
    if grid_range is None:
        grid_start, grid_end = 0, ngrids
    else:
        grid_start, grid_end = grid_range
    if grid_start >= grid_end:
        return

    assert grid_start % block_size == 0
    block_start = grid_start // block_size
    block_end = (grid_end + block_size - 1) // block_size

    device_id = cupy.cuda.Device().id
    log.debug1(f'{grid_start} - {grid_end} grids are calculated on Device {device_id}.')

    comp = (deriv+1)*(deriv+2)*(deriv+3)//6
    # a memory space of [comp,nao,blksize] is required
    if log.verbose >= logger.DEBUG1:
        mem_avail = log.print_mem_info()
        log.debug1(f'{mem_avail/1e6} MB memory is available on Device {device_id}, block_size {blksize}')

    opt = getattr(ni, 'gdftopt', None)
    if (opt is not None) and (mol not in [opt.mol, opt._sorted_mol]):
        raise RuntimeError("mol object is incompatiable with ni.gdftopt")

    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    _sorted_mol = opt._sorted_mol

    non0ao_idx = grids.get_non0ao_idx(opt)
    nao_max = max(len(x[1]) for x in non0ao_idx[block_start:block_end])
    buf = cupy.empty((comp, nao_max, block_size), order='C')
    coords_src = grids.coords
    weights_src = grids.weights
    if device_id != 0 and getattr(cupy, '__gpu4pyscf_cupy_facade__', False):
        # Cache host copies once so Tile d > 0 never syncs against Device 0's queue.
        if getattr(grids, '_coords_host_ref', None) is not coords_src:
            grids._coords_host = coords_src.get() if hasattr(coords_src, 'get') else np.asarray(coords_src)
            grids._coords_host_ref = coords_src
        if getattr(grids, '_weights_host_ref', None) is not weights_src:
            grids._weights_host = weights_src.get() if hasattr(weights_src, 'get') else np.asarray(weights_src)
            grids._weights_host_ref = weights_src
        coords_src = grids._coords_host
        weights_src = grids._weights_host
    coords_local = cupy.asarray(coords_src[grid_start:grid_end])
    weights_local = cupy.asarray(weights_src[grid_start:grid_end])
    local_len = grid_end - grid_start

    for block_id in range(block_start, block_end):
        pad, idx, non0shl_idx, ctr_offsets_slice, ao_loc_slice = non0ao_idx[block_id]
        nao_sub = len(idx)

        ip0 = block_id * block_size - grid_start
        ip1 = min(ip0 + block_size, local_len)
        coords = coords_local[ip0:ip1]
        weight = weights_local[ip0:ip1]

        # Note: do NOT skip when nao_sub == 0, it'll mess up the grid order!

        ao_mask = eval_ao(
            _sorted_mol, coords, deriv,
            screening_info=(nao_sub, non0shl_idx, ao_loc_slice, ctr_offsets_slice),
            gdftopt=opt,
            transpose=False,
            out=cupy.ndarray((comp,nao_sub,ip1-ip0), memptr=buf.data))

        if pad > 0:
            if deriv == 0:
                ao_mask[-pad:,:] = 0.0
            else:
                ao_mask[:,-pad:,:] = 0.0
        yield ao_mask, idx, weight, coords

def _grouped_block_loop(ni, mol, grids, nao=None, deriv=0, max_memory=2000,
                non0tab=None, blksize=None, buf=None, extra=0):
    '''
    Define this macro to loop over grids by blocks.
    Sparsity is not implemented yet
    sorted_ao: by default ao_value is sorted for GPU
    '''
    if grids.coords is None:
        grids.build(with_non0tab=False, sort_grids=True)
    if nao is None:
        nao = mol.nao
    if blksize is not None:
        assert blksize == MIN_BLK_SIZE
    ngrids = grids.coords.shape[0]
    log = logger.new_logger(mol)

    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    ao_mask_group = []
    idx_group = []
    weight_group = []
    coords_group = []
    total_used_bytes = 0
    mem_limit = get_avail_mem()

    non0ao_idx = grids.get_non0ao_idx(opt)
    _sorted_mol = opt._sorted_mol

    block_id = 0
    t1 = log.init_timer()
    for block_id, ip0 in enumerate(range(0, ngrids, MIN_BLK_SIZE)):
        ip1 = min(ip0 + MIN_BLK_SIZE, ngrids)
        coords = cupy.asarray(grids.coords[ip0:ip1])
        weight = cupy.asarray(grids.weights[ip0:ip1])
        pad, idx, non0shl_idx, ctr_offsets_slice, ao_loc_slice = non0ao_idx[block_id]

        ao_mask = eval_ao(
            _sorted_mol, coords, deriv,
            screening_info=(len(idx), non0shl_idx, ao_loc_slice, ctr_offsets_slice),
            gdftopt=opt,
            transpose=False
        )

        if pad > 0:
            if deriv == 0:
                ao_mask[-pad:,:] = 0.0
            else:
                ao_mask[:,-pad:,:] = 0.0
        total_used_bytes += ao_mask.nbytes
        ao_mask_group.append(ao_mask)
        idx_group.append(idx)
        weight_group.append(weight)
        coords_group.append(coords)
        if total_used_bytes > 0.2 * mem_limit:
            t1 = log.timer_debug2('evaluate ao slice', *t1)
            yield ao_mask_group, idx_group, weight_group, coords_group
            ao_mask_group = []
            idx_group = []
            weight_group = []
            coords_group = []
            total_used_bytes = 0
    if ao_mask_group:
        t1 = log.timer_debug2('evaluate ao slice', *t1)
        yield ao_mask_group, idx_group, weight_group, coords_group

class LibXCMixin:
    libxc = libxc
    omega = None
    to_cpu = NotImplemented
    eval_xc      = NotImplemented
    eval_xc_eff  = NotImplemented

    def hybrid_coeff(self, xc_code, spin=0):
        return libxc_cpu.hybrid_coeff(xc_code, spin)

    def nlc_coeff(self, xc_code):
        return libxc_cpu.nlc_coeff(xc_code)

    def rsh_coeff(sef, xc_code):
        return libxc_cpu.rsh_coeff(xc_code)

    def is_hybrid_xc(self, xc_code):
        if xc_code is None:
            return False
        if self.rsh_coeff(xc_code) != (0, 0, 0):
            return True
        if self.hybrid_coeff(xc_code) != 0:
            return True
        return False

    def is_nlc(self, xc_code):
        return self.libxc.is_nlc(xc_code)

    def _xc_type(self, xc_code):
        return libxc_cpu.xc_type(xc_code)

    rsh_and_hybrid_coeff = numint.LibXCMixin.rsh_and_hybrid_coeff

_NumIntMixin = LibXCMixin
from gpu4pyscf.lib import utils
class NumInt(lib.StreamObject, LibXCMixin):
    from gpu4pyscf.lib.utils import to_gpu, device

    _keys = {'screen_index', 'xcfuns', 'gdftopt', 'pair_mask', 'grid_blksize', 'non0ao_idx',
             'mixed_precision'}
    gdftopt      = None
    pair_mask    = None
    screen_index = None
    xcfuns       = None        # can be multiple xc functionals

    __getstate__, __setstate__ = lib.generate_pickle_methods(
        excludes=('gdftopt',))

    def __init__(self):
        self.mixed_precision = __config__.mixed_precision

    def build(self, mol, coords):
        self.gdftopt = _GDFTOpt.from_mol(mol)
        self.grid_blksize = None
        self.non0ao_idx = {}
        return self

    get_rho = get_rho
    get_rho_with_derivatives = get_rho_with_derivatives
    nr_rks = nr_rks
    nr_uks = nr_uks
    nr_nlc_vxc = nr_nlc_vxc
    nr_rks_fxc = nr_rks_fxc
    nr_uks_fxc = nr_uks_fxc
    nr_rks_fxc_st = nr_rks_fxc_st
    cache_xc_kernel = cache_xc_kernel

    # cannot patch this function
    block_loop = _block_loop
    eval_ao = staticmethod(eval_ao)
    eval_rho = staticmethod(eval_rho)
    eval_rho2 = staticmethod(eval_rho2)

    def to_cpu(self):
        ni = numint.NumInt()
        ni.omega = self.omega
        return ni

    def _init_xcfuns(self, xc_code, spin=0, omega=None):
        if omega is None:
            omega = self.omega
        return _init_xcfuns(xc_code, spin, omega)

    def reset(self):
        self.gdftopt      = None
        self.pair_mask    = None
        self.screen_index = None
        self.xcfuns       = None
        self.grid_blksize = None
        self.non0ao_idx = {}
        return self

    def eval_xc_eff(self, xc_code, rho, deriv=1, *, omega=None, xctype=None,
                    spin=None, work=None, inplace=False):
        if spin is None:
            if rho.ndim >= 2 and rho.shape[0] == 2:
                spin = 1
            else:
                spin = 0

        if xctype is None:
            xctype = self._xc_type(xc_code)

        if spin == 0:
            nvar = 1
        else:
            if xctype == 'LDA' or xctype == 'HF':
                nvar = 2
            elif xctype == 'GGA':
                nvar = 5
            else:
                nvar = 7
        if deriv == 3:
            nvar = 216
        elif deriv == 2:
            if spin == 1 and 'GGA' in xctype:
                nvar = 36
        elif deriv == 1:
            if spin == 1 and 'GGA' in xctype:
                nvar = 10

        ngrids = rho.shape[-1]
        if work is not None:
            blksize = int(work.nbytes / 8 / nvar)
            blksize = min(ngrids, blksize // 64 * 64)
            if blksize == 0:
                work = None # The input workspace is too small
        if work is None:
            blksize = int(MEMPOOL_THRESHOLD // 8 // nvar)
            blksize = min(ngrids, blksize // 64 * 64)
            work = cupy.empty((nvar, blksize))

        if xctype == 'LDA' or xctype == 'HF':
            nvar = 1
        elif xctype == 'GGA':
            nvar = 4
        else:
            nvar = 5

        out = [None] * 4
        for i in range(deriv+1):
            if i == 1 and inplace:
                out[i] = rho
            elif spin == 0:
                out[i] = cupy.empty([nvar] * i + [ngrids])
            else:
                out[i] = cupy.empty([2, nvar] * i + [ngrids])

        for p0, p1 in lib.prange(0, ngrids, blksize):
            rho_sub = cupy.asarray(rho[...,p0:p1], order='C')
            res = eval_xc_eff(self, xc_code, rho_sub, deriv=deriv, omega=omega,
                              xctype=xctype, spin=spin, work=work)
            for i in range(deriv+1):
                out[i][...,p0:p1] = res[i]
        return out

def _contract_rho(bra, ket, rho=None):
    nao, ngrids = bra.shape
    rho = ndarray((ngrids,), buffer=rho)
    if bra.flags.c_contiguous and ket.flags.c_contiguous:
        assert bra.shape == ket.shape
        stream = cupy.cuda.get_current_stream()
        err = libgdft.GDFTcontract_rho(
            ctypes.cast(rho.data.ptr, ctypes.c_void_p),
            ctypes.cast(bra.data.ptr, ctypes.c_void_p),
            ctypes.cast(ket.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(nao),
            ctypes.cast(stream.ptr, ctypes.c_void_p))
        if err != 0:
            raise RuntimeError('CUDA Error')
    else:
        contract('ig,ig->g', bra, ket, out=rho)
    return rho

def _contract_rho1(bra, ket, rho=None):
    ''' xip,ip->xp
    '''
    if bra.ndim == 2:
        bra = cupy.expand_dims(bra, axis=0)
    nvar, nao, ngrids = bra.shape
    rho = ndarray([nvar, ngrids], buffer=rho)

    if not (bra.flags.c_contiguous and ket.flags.c_contiguous):
        return contract('xig,ig->xg', bra, ket, out=rho)

    for i in range(nvar):
        stream = cupy.cuda.get_current_stream()
        err = libgdft.GDFTcontract_rho(
            ctypes.cast(rho[i].data.ptr, ctypes.c_void_p),
            ctypes.cast(bra[i].data.ptr, ctypes.c_void_p),
            ctypes.cast(ket.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(nao),
            ctypes.cast(stream.ptr, ctypes.c_void_p))
        if err != 0:
            raise RuntimeError('CUDA Error')
    return rho

def _contract_rho_gga(bra, ket, rho=None):
    ''' ig,nig->ng
    '''
    n, nao, ngrids = bra.shape
    assert n == 4
    rho = ndarray([4,ngrids], buffer=rho)
    stream = cupy.cuda.get_current_stream()
    err = libgdft.GDFTcontract_rho_gga(
        ctypes.cast(rho.data.ptr, ctypes.c_void_p),
        ctypes.cast(bra.data.ptr, ctypes.c_void_p),
        ctypes.cast(ket.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ngrids), ctypes.c_int(nao),
        ctypes.cast(stream.ptr, ctypes.c_void_p))
    if err != 0:
        raise RuntimeError('CUDA Error')
    return rho

def _contract_rho_mgga(bra, ket, rho=None):
    ''' nig,nig->ng
    '''
    n, nao, ngrids = bra.shape
    assert n == 4
    rho = ndarray([5,ngrids], buffer=rho)
    stream = cupy.cuda.get_current_stream()
    err = libgdft.GDFTcontract_rho_mgga(
        ctypes.cast(rho.data.ptr, ctypes.c_void_p),
        ctypes.cast(bra.data.ptr, ctypes.c_void_p),
        ctypes.cast(ket.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ngrids), ctypes.c_int(nao),
        ctypes.cast(stream.ptr, ctypes.c_void_p))
    if err != 0:
        raise RuntimeError('CUDA Error')
    return rho

def _dot_ao_dm(mol, ao, dm, non0tab, shls_slice, ao_loc, out=None):
    return cupy.dot(dm.T, ao)

def _dot_ao_ao(mol, ao1, ao2, non0tab, shls_slice, ao_loc, hermi=0):
    return cupy.dot(ao1, ao2.T)


def _dot_ao_dm_sparse(ao, dm, nbins, screen_index, pair_mask, ao_loc,
                      l_bas_offsets):  # pragma: no cover
    assert ao.flags.f_contiguous
    assert ao.dtype == dm.dtype == np.double
    ngrids, nao = ao.shape
    nbas = ao_loc.size - 1
    nsegs = l_bas_offsets.size - 1
    out = cupy.empty((nao, ngrids)).T
    err = libgdft.GDFTdot_ao_dm_sparse(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.cast(ao.data.ptr, ctypes.c_void_p),
        ctypes.cast(dm.data.ptr, ctypes.c_void_p),
        ctypes.c_int(dm.flags.f_contiguous),
        ctypes.c_int(ngrids), ctypes.c_int(nbas),
        ctypes.c_int(nbins), ctypes.c_int(nsegs),
        l_bas_offsets.ctypes.data_as(ctypes.c_void_p),
        screen_index.ctypes.data_as(ctypes.c_void_p),
        pair_mask.ctypes.data_as(ctypes.c_void_p),
        ao_loc.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('CUDA Error')
    return out

def _dot_ao_ao_sparse(bra, ket, wv, nbins, screen_index, ao_loc,
                      bas_pair2shls, bas_pairs_locs, out):  # pragma: no cover
    assert bra.flags.c_contiguous
    assert ket.flags.c_contiguous
    assert bra.dtype == ket.dtype == np.double
    nao, ngrids = bra.shape
    nbas = ao_loc.size - 1
    npair_segs = bas_pairs_locs.size - 1
    if wv is None:
        err = libgdft.GDFTdot_ao_ao_sparse(
            ctypes.cast(out.data.ptr, ctypes.c_void_p),
            ctypes.cast(bra.data.ptr, ctypes.c_void_p),
            ctypes.cast(ket.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(nbas),
            ctypes.c_int(nbins), ctypes.c_int(npair_segs),
            bas_pairs_locs.ctypes.data_as(ctypes.c_void_p),
            bas_pair2shls.ctypes.data_as(ctypes.c_void_p),
            screen_index.ctypes.data_as(ctypes.c_void_p),
            ao_loc.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    else:
        err = libgdft.GDFTdot_aow_ao_sparse(
            ctypes.cast(out.data.ptr, ctypes.c_void_p),
            ctypes.cast(bra.data.ptr, ctypes.c_void_p),
            ctypes.cast(ket.data.ptr, ctypes.c_void_p),
            ctypes.cast(wv.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(nbas),
            ctypes.c_int(nbins), ctypes.c_int(npair_segs),
            bas_pairs_locs.ctypes.data_as(ctypes.c_void_p),
            bas_pair2shls.ctypes.data_as(ctypes.c_void_p),
            screen_index.ctypes.data_as(ctypes.c_void_p),
            ao_loc.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))

    if err != 0:
        raise RuntimeError('CUDA Error')
    return out

def _tau_dot_sparse(bra, ket, wv, nbins, screen_index, ao_loc,
                    bas_pair2shls, bas_pairs_locs, out):  # pragma: no cover
    '''1/2 <nabla i| v | nabla j>'''
    wv = .5 * wv
    _dot_ao_ao_sparse(bra[1], ket[1], wv, nbins, screen_index,
                      ao_loc, bas_pair2shls, bas_pairs_locs, out)
    _dot_ao_ao_sparse(bra[2], ket[2], wv, nbins, screen_index,
                      ao_loc, bas_pair2shls, bas_pairs_locs, out)
    _dot_ao_ao_sparse(bra[3], ket[3], wv, nbins, screen_index,
                      ao_loc, bas_pair2shls, bas_pairs_locs, out)
    return out

def _scale_ao(ao, wv, out=None):
    if wv.ndim == 1:
        nao, ngrids = ao.shape
        assert wv.size == ngrids
        out = ndarray((nao, ngrids), dtype=ao.dtype, buffer=out)
        return cupy.multiply(ao, wv, out=out)

    nvar, nao, ngrids = ao.shape
    assert wv.shape == (nvar, ngrids)
    out = ndarray((nao, ngrids), dtype=ao.dtype, buffer=out)
    if ao.size == 0:
        return out
    if not ao.flags.c_contiguous:
        return contract('nip,np->ip', ao, wv, out=out)

    is_real = ao.dtype == np.float64
    wv = cupy.asarray(wv, dtype=ao.dtype, order='C')

    err = libgdft.GDFTscale_ao(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.cast(ao.data.ptr, ctypes.c_void_p),
        ctypes.cast(wv.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ngrids), ctypes.c_int(nao), ctypes.c_int(nvar),
        ctypes.c_int(is_real),
        ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('GDFTscale_ao failed')
    return out

def _tau_dot(bra, ket, wv, buf=None, out=None):
    '''1/2 <nabla i| v | nabla j>'''
    # einsum('g,xig,xjg->ij', .5*wv, bra[1:4], ket[1:4])
    if (getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and
            bra.flags.c_contiguous and ket.flags.c_contiguous and
            bra.dtype == np.float64 and ket.dtype == np.float64 and
            out is not None and out.flags.c_contiguous and out.dtype == np.float64):
        nao_b, ngrids = bra[1].shape
        nao_k = ket[1].shape[0]
        mkl = cupy.cuda.cublas._onemkl()
        out_ptr = int(out.data.ptr)
        for k in (1, 2, 3):
            aow = _scale_ao(ket[k], wv, out=buf)
            mkl.onemkl_dgemm(
                1, 0, nao_k, nao_b, ngrids,
                0.5, int(aow.data.ptr), ngrids,
                int(bra[k].data.ptr), ngrids,
                0.0 if k == 1 else 1.0, out_ptr, nao_k)
        return out
    wv = cupy.asarray(.5 * wv)
    out = contract('ig,jg->ij', bra[1], _scale_ao(ket[1], wv, out=buf), out=out)
    out = contract('ig,jg->ij', bra[2], _scale_ao(ket[2], wv, out=buf), beta=1., out=out)
    out = contract('ig,jg->ij', bra[3], _scale_ao(ket[3], wv, out=buf), beta=1., out=out)
    return out

class _GDFTOpt:
    def __init__(self, mol):
        self._envs_cache = {}
        self._sorted_mol = None       # sorted mol object based on contraction pattern
        self.mol = mol

    def build(self, mol=None):
        if mol is None:
            mol = self.mol
        else:
            self.mol = mol
        if hasattr(mol, '_decontracted') and mol._decontracted:
            raise RuntimeError('mol object is already decontracted')

        pmol, _ = basis_seg_contraction(mol, allow_replica=True, sparse_coeff=True)
        pmol.cart = mol.cart

        # Sort basis according to angular momentum and contraction patterns so
        # as to group the basis functions to blocks in GPU kernel.
        l_ctrs = pmol._bas[:,[gto.ANG_OF, gto.NPRIM_OF]]
        uniq_l_ctr, uniq_bas_idx, inv_idx, l_ctr_counts = np.unique(
            l_ctrs, return_index=True, return_inverse=True, return_counts=True, axis=0)

        if mol.verbose >= logger.DEBUG:
            logger.debug1(mol, 'Number of shells for each [l, nctr] group')
            for l_ctr, n in zip(uniq_l_ctr, l_ctr_counts):
                logger.debug(mol, '    %s : %s', l_ctr, n)

        if uniq_l_ctr[:,0].max() > LMAX_ON_GPU:
            raise ValueError(f'High angular basis (L>{LMAX_ON_GPU}) not supported')

        # Paddings to make basis aligned in each angular momentum group
        inv_idx_padding = []
        l_counts = []
        bas_to_pad = []
        for l in range(LMAX_ON_GPU+1):
            l_count = l_ctr_counts[uniq_l_ctr[:,0] == l].sum()
            if l_count == 0:
                continue
            padding_len = (-l_count) % BAS_ALIGNED
            if padding_len > 0:
                logger.debug(mol, 'Padding %d basis for l=%d', padding_len, l)
                l_ctr_type = np.where(uniq_l_ctr[:,0] == l)[0][-1]
                l_ctr_counts[l_ctr_type] += padding_len
                bas_idx_dup = np.where(inv_idx == l_ctr_type)[0][-1]
                bas_to_pad.extend([bas_idx_dup] * padding_len)
                inv_idx_padding.extend([l_ctr_type] * padding_len)

            l_counts.append(l_count + padding_len)

        # Padding inv_idx, pmol._bas
        if inv_idx_padding:
            inv_idx = np.append(inv_idx, inv_idx_padding)
            pmol._bas = np.vstack([pmol._bas, pmol._bas[bas_to_pad]])

        ao_loc = pmol.ao_loc_nr()
        nao = ao_loc[-1]
        sorted_idx = np.argsort(inv_idx.ravel())
        pmol._bas = np.asarray(pmol._bas[sorted_idx], dtype=np.int32)
        ao_idx = np.array_split(np.arange(nao), ao_loc[1:-1])
        ao_idx = np.hstack([ao_idx[i] for i in sorted_idx])
        assert pmol.nbas % BAS_ALIGNED == 0

        pmol._decontracted = True
        self._sorted_mol = pmol
        self._ao_idx = np.asarray(ao_idx, dtype=np.int32)
        self._ao_permutations = None

        self.l_ctr_offsets = np.append(0, np.cumsum(l_ctr_counts)).astype(np.int32)
        self.l_bas_offsets = np.append(0, np.cumsum(l_counts)).astype(np.int32)
        logger.debug2(mol, 'l_ctr_offsets = %s', self.l_ctr_offsets)
        logger.debug2(mol, 'l_bas_offsets = %s', self.l_bas_offsets)
        return self

    @property
    def coeff(self):
        nao = self.mol.nao
        coeff = cupy.eye(nao)      # without cart2sph transformation
        # Padding zeros to transformation coefficients
        if nao > coeff.shape[0]:
            paddings = nao - coeff.shape[0]
            coeff = cupy.vstack([coeff, cupy.zeros((paddings, coeff.shape[1]))])
        coeff = coeff[self._ao_idx]
        return coeff

    @classmethod
    def from_mol(cls, mol):
        return cls(mol).build()

    @property
    def envs_cache(self):
        device_id = cupy.cuda.Device().id
        if device_id not in self._envs_cache:
            _sorted_mol = self._sorted_mol

            bas_atom = cupy.asarray(_sorted_mol._bas[:,[gto.ATOM_OF]], dtype=np.int32)
            bas_exp = cupy.asarray(_sorted_mol._bas[:,[gto.PTR_EXP]], dtype=np.int32)
            bas_coeff = cupy.asarray(_sorted_mol._bas[:,[gto.PTR_COEFF]], dtype=np.int32)
            atom_coords = cupy.asarray(_sorted_mol.atom_coords(), dtype=np.double, order='F')
            env = cupy.asarray(_sorted_mol._env, dtype=np.double, order='C')
            data_holder = [bas_atom, bas_exp, bas_coeff, atom_coords, env]

            envs_cache = GTOValEnvVars(
                _sorted_mol.natm,
                _sorted_mol.nbas,
                bas_atom.data.ptr,
                bas_exp.data.ptr,
                bas_coeff.data.ptr,
                env.data.ptr,
                atom_coords.data.ptr,)

            self._envs_cache[device_id] = [envs_cache] + data_holder
        return self._envs_cache[device_id][0]

    def _permute_ao(self, mat, axis, inverse):
        """Use native row or square gathers on the single in-order SYCL queue."""
        if (num_devices != 1 or not getattr(cupy, '__gpu4pyscf_cupy_facade__', False)
                or mat.ndim not in (2, 3) or mat.dtype != np.float64
                or not mat.size or mat.size >= 2**31 - 256 or not mat.flags.c_contiguous
                or not hasattr(mat, 'sycl_queue')):
            return
        axes = tuple(axis)
        rows = mat.ndim == 2 and axes == (0,)
        square = axes == (mat.ndim - 2, mat.ndim - 1)
        if not (rows or square) or any(mat.shape[i] != len(self._ao_idx) for i in axes):
            return
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        if getattr(self, '_ao_permutations', None) is None:
            idx = self._ao_idx
            undo = np.empty_like(idx)
            undo[idx] = np.arange(len(idx), dtype=idx.dtype)
            self._ao_permutations = cupy.asarray(idx), cupy.asarray(undo)
        order = self._ao_permutations[int(inverse)]
        if order.sycl_queue != mat.sycl_queue:
            return
        if rows:
            out = cupy.empty_like(mat)
            _occupied_rows(libdpnp_helper.sycl_occupied_rows, out, mat, order)
            return out
        from gpu4pyscf.lib.dpnp_helper import take_last2d
        return take_last2d(mat, order)

    def sort_orbitals(self, mat, axis=[]):
        ''' Transform given axis of a matrix into sorted AO
        '''
        assert all([dim >= 0 for dim in axis])
        result = self._permute_ao(mat, axis, False)
        if result is not None:
            return result
        idx = self._ao_idx
        shape_ones = (1,) * mat.ndim
        fancy_index = []
        for dim, n in enumerate(mat.shape):
            if dim in axis:
                assert n == len(idx)
                indices = idx
            else:
                indices = cupy.arange(n)
            idx_shape = shape_ones[:dim] + (-1,) + shape_ones[dim+1:]
            fancy_index.append(indices.reshape(idx_shape))
        return mat[tuple(fancy_index)]

    def unsort_orbitals(self, sorted_mat, axis=[], out=None):
        ''' Transform given axis of a matrix into original AO
        '''
        assert all([dim >= 0 for dim in axis])
        if out is None:
            result = self._permute_ao(sorted_mat, axis, True)
            if result is not None:
                return result
        idx = self._ao_idx
        shape_ones = (1,) * sorted_mat.ndim
        fancy_index = []
        for dim, n in enumerate(sorted_mat.shape):
            if dim in axis:
                assert n == len(idx)
                indices = idx
            else:
                indices = cupy.arange(n)
            idx_shape = shape_ones[:dim] + (-1,) + shape_ones[dim+1:]
            fancy_index.append(indices.reshape(idx_shape))
        if out is None:
            out = cupy.empty_like(sorted_mat)
        out[tuple(fancy_index)] = sorted_mat
        return out
    

class GTOValEnvVars(ctypes.Structure):
    _fields_ = [
        ("natm", ctypes.c_int),
        ("nbas", ctypes.c_int),
        ("bas_atom", ctypes.c_void_p),
        ("bas_exp", ctypes.c_void_p),
        ("bas_coeff", ctypes.c_void_p),
        ("env", ctypes.c_void_p),
        ("atom_coordx", ctypes.c_void_p),
    ]
