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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
# Modified by Xiaojie Wu <wxj6000@gmail.com>

'''Non-relativistic RKS analytical nuclear gradients'''
from concurrent.futures import ThreadPoolExecutor
import warnings
import ctypes
import numpy
import cupy
from pyscf import lib, gto
from pyscf.grad import rks as rks_grad
from gpu4pyscf.grad import rhf as rhf_grad
from gpu4pyscf.dft import numint, xc_deriv
from gpu4pyscf.dft import radi
from gpu4pyscf.dft import gen_grid
from gpu4pyscf.lib.cupy_helper import (
    contract, get_avail_mem, add_sparse, tag_array, sandwich_dot,
    reduce_to_device, take_last2d, ndarray, batched_vec_norm2)
from gpu4pyscf.lib import logger
from gpu4pyscf.__config__ import num_devices
from gpu4pyscf.dft.numint import NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD
from gpu4pyscf.gto.mole import groupby, ATOM_OF

from gpu4pyscf import __config__
MIN_BLK_SIZE = getattr(__config__, 'min_grid_blksize', 4096)
ALIGNED = getattr(__config__, 'grid_aligned', 16*16)

libgdft = numint.libgdft
libgdft.GDFT_make_dR_dao_w.restype = ctypes.c_int

def energy_ee(ks_grad, mol=None, dm=None, verbose=None):
    '''
    Computes the first-order derivatives of the two-electron energy
    contributions per atom

    Args:
        ks_grad : grad.rhf.Gradients or grad.rks.Gradients object
    '''
    if mol is None: mol = ks_grad.mol
    if dm is None: dm = ks_grad.base.make_rdm1()
    if not hasattr(dm, "mo_coeff"): dm = tag_array(dm, mo_coeff = ks_grad.base.mo_coeff)
    if not hasattr(dm, "mo_occ"):   dm = tag_array(dm,   mo_occ = ks_grad.base.mo_occ)
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    mf = ks_grad.base
    ni = mf._numint
    if ks_grad.grids is not None:
        grids = ks_grad.grids
    else:
        grids = mf.grids

    if grids.coords is None:
        grids.build(sort_grids=True)

    if ks_grad.grid_response:
        exc, exc1 = get_exc_full_response(ni, mol, grids, mf.xc, dm, verbose=log)
        exc1 *= 2
        exc1 += exc
    else:
        exc, exc1 = get_exc(ni, mol, grids, mf.xc, dm, verbose=log)
        exc1 *= 2
    t0 = logger.timer(ks_grad, 'vxc', *t0)

    if mf.do_nlc():
        enlc1_per_atom, enlc1_grid = _get_denlc(ks_grad, mol, dm)
        exc1 += enlc1_per_atom * 2
        if ks_grad.grid_response:
            exc1 += enlc1_grid

    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    with_k = ni.libxc.is_hybrid_xc(mf.xc)
    range_separated_mode = getattr(mf, 'range_separated_mode', 'mix_outside_kernel')
    if (with_k and omega != 0 and alpha != 0 and hyb != 0 and
            range_separated_mode == 'mix_inside_kernel' and
            hasattr(mf, 'with_df') and mf.with_df is not None and
            not getattr(mf, 'only_dfj', False)):
        # Evaluate J once and combined RSH-K once so DF-grad reuses the SCF
        # mix_inside_kernel cderi cache and halves sum_ejk_int3c2e_ip1 work.
        exc1 += ks_grad.jk_energy_per_atom(dm, 1., 0., verbose=log)
        exc1 += ks_grad.jk_energy_per_atom(
            dm, 0., 1., omega=omega, lr_factor=alpha, sr_factor=hyb, verbose=log)
        return exc1

    j_factor = 1.
    k_factor = 0.
    if with_k:
        if omega == 0:
            k_factor = hyb
        elif alpha == 0: # LR=0, only SR exchange
            pass
        elif hyb == 0: # SR=0, only LR exchange
            k_factor = alpha
        else: # SR and LR exchange with different ratios
            k_factor = alpha
    exc1 += ks_grad.jk_energy_per_atom(dm, j_factor, k_factor, verbose=log)

    if with_k and omega != 0:
        j_factor = 0.
        omega = -omega # Prefer computing the SR part
        if alpha == 0: # LR=0, only SR exchange
            k_factor = hyb
        elif hyb == 0: # SR=0, only LR exchange
            # full range exchange was computed in the previous step
            k_factor = -alpha
        else: # SR and LR exchange with different ratios
            k_factor = hyb - alpha # =beta
        exc1 += ks_grad.jk_energy_per_atom(
            dm, j_factor, k_factor, omega=omega, verbose=log)
    return exc1

def _get_denlc(ks_grad, mol, dm):
    mf = ks_grad.base
    ni = mf._numint
    assert mf.do_nlc()

    if ks_grad.nlcgrids is not None:
        nlcgrids = ks_grad.nlcgrids
    else:
        nlcgrids = mf.nlcgrids
    if nlcgrids.coords is None:
        nlcgrids.build(sort_grids=True)

    if ni.libxc.is_nlc(mf.xc):
        xc = mf.xc
    else:
        xc = mf.nlc

    if ks_grad.grid_response:
        enlc, enlc1_per_atom = get_nlc_exc_full_response(
            ni, mol, nlcgrids, xc, dm, verbose=ks_grad.verbose)
    else:
        enlc, enlc1_per_atom = get_nlc_exc(
            ni, mol, nlcgrids, xc, dm, verbose=ks_grad.verbose)
    return enlc1_per_atom, enlc

def _projected_xc_gradient(ao, coeff, orbitals, wv, work, projected, out, mkl, motion=None, first=None):
    """Contract the occupied index before summing the grid derivatives.

    W0 = 2*w0*phi + w_grad.dphi and Wy = wy*phi + w_tau*dphi_y.
    First form C @ W, then sum the products with the first and second AO
    derivatives on the grid. This takes four products for MGGA. For GGA,
    w_tau vanishes and C @ phi serves all three derivative terms.
    """
    from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
    nao, nocc = coeff.shape
    ng = ao.shape[2]
    if wv.shape[0] == 5:
        numint._mgga_occupied_weights(orbitals, wv, work)
        sources = [int(work.data.ptr) + k*nocc*ng*8 for k in range(4)]
        extra = None
    else:
        wv = cupy.ascontiguousarray(wv)
        # The kernel adds the second w0*phi contribution using C @ phi.
        w0 = numint._scale_ao(orbitals, wv, out=work)
        sources = (int(w0.data.ptr), int(orbitals.data.ptr))
        extra = ctypes.c_void_p(wv.data.ptr)
    assert projected.size >= len(sources)*nao*ng
    for k, src in enumerate(sources):
        mkl.onemkl_dgemm(0, 0, ng, nao, nocc, 1., src, ng,
                         int(coeff.data.ptr), nocc, 0.,
                         int(projected.data.ptr) + k*nao*ng*8, ng)
    result = ndarray((nao, 3), dtype=numpy.float64, buffer=out)
    if motion is not None:
        if motion.reduce(ao, projected, extra, result, first):
            raise RuntimeError('SYCL grid gradient failed')
        return result
    err = libdpnp_helper.sycl_projected_xc_gradient(
        ctypes.c_void_p(ao.data.ptr), ctypes.c_void_p(projected.data.ptr),
        extra, ctypes.c_void_p(result.data.ptr), ctypes.c_int(nao), ctypes.c_int(ng),
        ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    if err:
        raise RuntimeError('SYCL XC gradient reduction failed')
    return result


def _mgga_occupied_gradient(ao, orbitals, wv, work, out, mkl):
    """Form the orbital contributions to all three gradient components.

    Collect coefficients of the AO derivatives before contracting. For
    direction x the first derivative multiplies 2*w0*phi + w_grad.dphi.
    Each mixed derivative xy multiplies w_y*phi + w_tau*dphi_y. Adjacent
    derivatives in the packed AO Hessian can share one matrix multiply.
    """
    _, nocc, ng = orbitals.shape
    n = ao.shape[1]
    numint._mgga_occupied_weights(orbitals, wv, work)
    # (weight, output component, AO derivative, contiguous component count).
    # Derivatives are ordered x, y, z, xx, xy, xz, yy, yz, zz.
    for y, x, a, count in ((0, 0, 1, 3), (1, 0, 4, 3),
                           (2, 0, 5, 1), (2, 1, 7, 2),
                           (3, 0, 6, 1), (3, 1, 8, 2)):
        mkl.onemkl_dgemm(1, 0, nocc, count*n, ng, 1.,
                         int(work.data.ptr) + y*nocc*ng*8, ng,
                         int(ao.data.ptr) + a*n*ng*8, ng, float(y != 0),
                         int(out.data.ptr) + x*n*nocc*8, nocc)
    return out


def _get_exc_task(ni, mol, grids, xc_code, dms, mo_coeff, mo_occ,
                  verbose=None, with_lapl=False, device_id=0, motion=None):
    ''' Calculate the gradient of vxc on given device
    '''
    block_size = getattr(grids, '_rks_block_size', MIN_BLK_SIZE)
    with cupy.cuda.Device(device_id):
        if dms is not None: dms = cupy.asarray(dms)
        if mo_coeff is not None: mo_coeff = cupy.asarray(mo_coeff)
        if mo_occ is not None: mo_occ = cupy.asarray(mo_occ)
        dm = dms[0]

        log = logger.new_logger(mol, verbose)
        t0 = log.init_timer()
        xctype = ni._xc_type(xc_code)
        nao = mol.nao
        opt = ni.gdftopt
        _sorted_mol = opt._sorted_mol
        projected = (xctype in ('GGA', 'MGGA')
                     and getattr(cupy, '__gpu4pyscf_cupy_facade__', False))
        if projected:
            from gpu4pyscf.lib.dpnp_helper import _occupied_factors
            cpos_d = _occupied_factors(mo_coeff, mo_occ)
            nocc = cpos_d.shape[1]
        else:
            nocc = int(cupy.count_nonzero(mo_occ>0))

        ngrids_glob = grids.coords.shape[0]
        grid_start, grid_end = numint.gen_grid_range(ngrids_glob, device_id)
        ngrids_local = grid_end - grid_start
        log.debug(f"{ngrids_local} grids on Device {device_id}")

        exc1_ao = cupy.zeros((nao,3))
        vtmp_buf = cupy.empty((3*nao*nao))
        mo_buf = cupy.empty_like(mo_coeff)
        dm_mask_buf = cupy.empty(nao*nao)
        if xctype == 'LDA':
            ao_deriv = 1
            aow_buf = cupy.empty(block_size * max(nao, 1*nocc))
            for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, None,
                                                         grid_range=(grid_start, grid_end)):
                mo_coeff_mask = cupy.take(mo_coeff, idx, axis=0, out=mo_buf[:len(idx)])
                rho = numint.eval_rho2(_sorted_mol, ao_mask[0], mo_coeff_mask,
                                       mo_occ, None, xctype, buf=aow_buf)
                vxc = ni.eval_xc_eff(xc_code, rho, 1, xctype=xctype, spin=0)[1][0]
                wv = cupy.multiply(weight, vxc, out=vxc)
                aow = numint._scale_ao(ao_mask[0], wv, out=aow_buf)
                vtmp = _d1_dot_(ao_mask[1:4], aow.T, out=vtmp_buf)
                dm_mask = take_last2d(dm, idx, out=dm_mask_buf)
                exc1_ao[idx] += cupy.einsum('nij,ij->ni', vtmp, dm_mask).T
        elif projected:
            # Exact low-rank MO-factored XC gradient on 1 tile: O(nao_sub * nocc * ng)
            # via direct oneMKL DGEMMs (~5x fewer FLOPs than O(nao_sub^2 * ng)).
            ao_deriv = 2
            cpos_buf = cupy.empty((nao, nocc), dtype=numpy.float64)
            c_mo_buf = cupy.empty((4, nocc, block_size), dtype=numpy.float64)
            w_mo_buf = cupy.empty((4, nocc, block_size), dtype=numpy.float64)
            g_mo_buf = cupy.empty((3, nao, nocc), dtype=numpy.float64)
            rho_buf = cupy.empty((5 if xctype == 'MGGA' else 4, block_size), dtype=numpy.float64)
            mkl = cupy.cuda.cublas._onemkl()
            use_occupied = xctype == 'MGGA' and getattr(ni, '_device_wb97mv', False)
            project = False
            if use_occupied:
                from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
                use_occupied = hasattr(libdpnp_helper, 'mgga_occupied_weights')
                project = (use_occupied and num_devices == 1
                           and hasattr(libdpnp_helper, 'sycl_projected_xc_gradient'))
            if motion is not None and not project:
                raise RuntimeError('Moving grids require the projected MGGA gradient')
            start = grid_start
            components = 4 if project else 3
            aow_buf = cupy.empty(block_size * max(nao * components, 4 * nocc, 5))
            _tau_map = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
            for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, None,
                                                         grid_range=(grid_start, grid_end)):
                nao_sub = len(idx)
                p0 = start
                end = start = p0 + weight.size
                if nao_sub == 0:
                    continue
                if motion is not None and not ao_mask.flags.c_contiguous:
                    raise ValueError('Expected contiguous AO blocks for grid response')
                ng = weight.size
                cpos_mask = cupy.take(cpos_d, idx, axis=0, out=cpos_buf[:nao_sub])
                c_mo = ndarray((4, nocc, ng), dtype=numpy.float64, buffer=c_mo_buf)
                cpos_ptr = int(cpos_mask.data.ptr)
                ao_base = int(ao_mask.data.ptr)
                ao_step = nao_sub * ng * 8
                c_base = int(c_mo.data.ptr)
                c_step = nocc * ng * 8
                for i in range(4):
                    mkl.onemkl_dgemm(0, 1, ng, nocc, nao_sub, 1.0,
                                     ao_base + i * ao_step, ng, cpos_ptr, nocc,
                                     0.0, c_base + i * c_step, ng)
                if xctype == 'GGA':
                    rho = ndarray((4, ng), dtype=numpy.float64, buffer=rho_buf)
                    numint._contract_rho_gga(c_mo, c_mo, rho=rho)
                else:
                    rho = ndarray((5, ng), dtype=numpy.float64, buffer=rho_buf)
                    numint._contract_rho_mgga(c_mo, c_mo, rho=rho)
                exc, vxc = ni.eval_xc_eff(xc_code, rho, 1, xctype=xctype, spin=0, work=aow_buf)[:2]
                if motion is not None:
                    motion.weight[p0:end] = exc.reshape(ng) * rho[0]
                wv = cupy.multiply(weight, vxc, out=vxc)
                wv[0] *= .5
                if xctype == 'MGGA':
                    wv[4] *= .5
                if use_occupied and ao_mask.flags.c_contiguous:
                    if project:
                        exc1_ao[idx] += _projected_xc_gradient(
                            ao_mask, cpos_mask, c_mo, wv, w_mo_buf, aow_buf,
                            g_mo_buf, mkl, motion, p0)
                        continue
                    g_mo = ndarray((3, nao_sub, nocc), dtype=numpy.float64, buffer=g_mo_buf)
                    _mgga_occupied_gradient(ao_mask, c_mo, wv, w_mo_buf, g_mo, mkl)
                    exc1_ao[idx] += (g_mo * cpos_mask[None, :, :]).sum(axis=2).T
                    continue
                w0 = numint._scale_ao(c_mo, wv[:4], out=w_mo_buf[0])
                w0_ptr = int(w0.data.ptr)
                g_mo = ndarray((3, nao_sub, nocc), dtype=numpy.float64, buffer=g_mo_buf)
                g_base = int(g_mo.data.ptr)
                g_step = nao_sub * nocc * 8
                for x in range(3):
                    mkl.onemkl_dgemm(1, 0, nocc, nao_sub, ng, 1.0, w0_ptr, ng,
                                     ao_base + (1 + x) * ao_step, ng,
                                     0.0, g_base + x * g_step, nocc)
                aow3 = _make_dR_dao_w(ao_mask, wv[:4], out=aow_buf)
                aow3_base = int(aow3.data.ptr)
                for x in range(3):
                    mkl.onemkl_dgemm(1, 0, nocc, nao_sub, ng, 1.0, c_base, ng,
                                     aow3_base + x * ao_step, ng,
                                     1.0, g_base + x * g_step, nocc)
                if xctype == 'MGGA':
                    w_tau_ptrs = []
                    for y in range(1, 4):
                        wy = numint._scale_ao(c_mo[y], wv[4], out=w_mo_buf[y])
                        w_tau_ptrs.append(int(wy.data.ptr))
                    for x in range(3):
                        g_ptr_x = g_base + x * g_step
                        for y, a_i in enumerate(_tau_map[x]):
                            mkl.onemkl_dgemm(1, 0, nocc, nao_sub, ng, 1.0, w_tau_ptrs[y], ng,
                                             ao_base + a_i * ao_step, ng,
                                             1.0, g_ptr_x, nocc)
                exc1_ao[idx] += (g_mo * cpos_mask[None, :, :]).sum(axis=2).T
        elif xctype == 'GGA':

            ao_deriv = 2
            aow_buf = cupy.empty(block_size * max(nao * 3, 2*nocc, 4))
            for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, None,
                                                         grid_range=(grid_start, grid_end)):
                mo_coeff_mask = cupy.take(mo_coeff, idx, axis=0, out=mo_buf[:len(idx)])
                rho = numint.eval_rho2(_sorted_mol, ao_mask[:4], mo_coeff_mask,
                                       mo_occ, None, xctype, buf=aow_buf)
                vxc = ni.eval_xc_eff(xc_code, rho, 1, xctype=xctype, spin=0, work=aow_buf)[1]
                wv = cupy.multiply(weight, vxc, out=vxc)
                wv[0] *= .5
                vtmp = _gga_grad_sum_(ao_mask, wv, buf=aow_buf, out=vtmp_buf)
                dm_mask = take_last2d(dm, idx, out=dm_mask_buf)
                exc1_ao[idx] += cupy.einsum('nij,ij->ni', vtmp, dm_mask).T

        elif xctype == 'NLC':
            raise NotImplementedError('NLC')

        elif xctype == 'MGGA':
            ao_deriv = 2
            aow_buf = cupy.empty(block_size * max(nao * 3, 2*nocc, 5))
            for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, None,
                                                         grid_range=(grid_start, grid_end)):
                mo_coeff_mask = cupy.take(mo_coeff, idx, axis=0, out=mo_buf[:len(idx)])
                rho = numint.eval_rho2(_sorted_mol, ao_mask[:4], mo_coeff_mask,
                                       mo_occ, None, xctype, with_lapl=False, buf=aow_buf)
                vxc = ni.eval_xc_eff(xc_code, rho, 1, xctype=xctype, spin=0, work=aow_buf)[1]
                wv = cupy.multiply(weight, vxc, out=vxc)
                wv[0] *= .5
                wv[4] *= .5  # for the factor 1/2 in tau
                vtmp = _gga_grad_sum_(ao_mask, wv, buf=aow_buf, out=vtmp_buf)
                vtmp = _tau_grad_dot_(ao_mask, wv[4], accumulate=True, buf=aow_buf, out=vtmp)
                dm_mask = take_last2d(dm, idx, out=dm_mask_buf)
                exc1_ao[idx] += cupy.einsum('nij,ij->ni', vtmp, dm_mask).T

        log.timer_debug1('gradient of vxc', *t0)
    return exc1_ao

def _take_occupied_gradient(ni, opt, grids, xc, coeff, occ):
    """Consume the gradient once, for the identical grid and occupied orbitals."""
    saved = vars(ni).pop('_occupied_gradient', None)
    if saved is None:
        return None
    plan, coords, weights, code, orbitals, grad = saved
    if (plan is not opt or coords is not grids.coords or weights is not grids.weights
            or code != xc):
        return None
    # Use a single index list for the columns and their occupations.
    values = cupy.asnumpy(occ)
    selected = numpy.flatnonzero(values > 0)
    if len(selected) != orbitals.shape[1] or coeff.shape[0] != len(orbitals):
        return None
    if len(selected) and selected[-1] == len(selected) - 1:
        x = coeff[:, :len(selected)]
    else:
        x = cupy.take(coeff, cupy.asarray(selected), axis=1)
    x = x * cupy.asarray(numpy.sqrt(values[selected]))
    if bool(cupy.all(x == orbitals)):
        return grad
    return None


def get_exc(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
            max_memory=2000, verbose=None, motion=None):
    block_size = getattr(grids, '_rks_block_size', MIN_BLK_SIZE)
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mo_occ = cupy.asarray(dms.mo_occ)
    mo_coeff = cupy.asarray(dms.mo_coeff)
    nao = mol.nao
    dms = cupy.asarray(dms).reshape(-1,nao,nao)
    nset = dms.shape[0]
    assert nset == 1
    dms = opt.sort_orbitals(dms, axis=[1,2])
    mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])

    if num_devices == 1 and hermi == 1 and motion is None:
        saved = _take_occupied_gradient(ni, opt, grids, xc_code, mo_coeff, mo_occ)
        if saved is not None:
            return None, -_reduce_to_atom(opt._sorted_mol, saved)

    cupy.cuda.get_current_stream().synchronize()
    if getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and num_devices > 1:
        dms_h = dms.get() if hasattr(dms, 'get') else dms
        mo_coeff_h = mo_coeff.get() if hasattr(mo_coeff, 'get') else mo_coeff
        mo_occ_h = mo_occ.get() if hasattr(mo_occ, 'get') else mo_occ
        xctype = ni._xc_type(xc_code)
        _sorted_mol = opt._sorted_mol
        ngrids_glob = grids.coords.shape[0]
        nocc = int(numpy.count_nonzero(mo_occ_h > 0))
        ao_deriv = 1 if xctype == 'LDA' else 2
        if xctype == 'NLC':
            raise NotImplementedError('NLC')
        # Pre-populate host copies of grids before per-device loops
        if getattr(grids, '_coords_host_ref', None) is not grids.coords:
            grids._coords_host = grids.coords.get() if hasattr(grids.coords, 'get') else numpy.asarray(grids.coords)
            grids._coords_host_ref = grids.coords
        if getattr(grids, '_weights_host_ref', None) is not grids.weights:
            grids._weights_host = grids.weights.get() if hasattr(grids.weights, 'get') else numpy.asarray(grids.weights)
            grids._weights_host_ref = grids.weights
        # Interleave 1 grid block per tile round-robin from the main thread so
        # all PVC tiles execute concurrently without multithreaded libsycl calls.
        states = []
        for device_id in range(num_devices):
            grid_start, grid_end = numint.gen_grid_range(ngrids_glob, device_id)
            with cupy.cuda.Device(device_id):
                exc1_ao = cupy.zeros((nao, 3))
                if grid_end <= grid_start:
                    states.append({'dev': device_id, 'exc1_ao': exc1_ao, 'iter': None})
                    continue
                dms_d = cupy.asarray(dms_h)
                dm_d = dms_d[0]
                mo_c_d = cupy.asarray(mo_coeff_h)
                mo_o_d = cupy.asarray(mo_occ_h)
                _occ_m = mo_o_d > 0
                cpos_d = cupy.ascontiguousarray(mo_c_d[:, _occ_m] * cupy.sqrt(mo_o_d[_occ_m]))
                cpos_buf = cupy.empty((nao, nocc), dtype=numpy.float64)
                c_mo_buf = cupy.empty((4, nocc, block_size), dtype=numpy.float64)
                w_mo_buf = cupy.empty((4, nocc, block_size), dtype=numpy.float64)
                g_mo_buf = cupy.empty((3, nao, nocc), dtype=numpy.float64)
                rho_buf = cupy.empty((5 if xctype == 'MGGA' else 4, block_size), dtype=numpy.float64)
                vtmp_buf = cupy.empty(3 * nao * nao) if xctype == 'LDA' else None
                mo_buf = cupy.empty_like(mo_c_d) if xctype == 'LDA' else None
                dm_mask_buf = cupy.empty(nao * nao) if xctype == 'LDA' else None
                if xctype == 'LDA':
                    aow_buf = cupy.empty(block_size * max(nao, nocc))
                elif xctype == 'GGA':
                    aow_buf = cupy.empty(block_size * max(nao * 3, 4 * nocc, 4))
                else:
                    aow_buf = cupy.empty(block_size * max(nao * 3, 4 * nocc, 5))
                blk_iter = iter(ni.block_loop(
                    _sorted_mol, grids, nao, ao_deriv, None,
                    grid_range=(grid_start, grid_end)))
                states.append({
                    'dev': device_id, 'exc1_ao': exc1_ao, 'iter': blk_iter,
                    'dms_d': dms_d, 'dm_d': dm_d, 'mo_c_d': mo_c_d, 'mo_o_d': mo_o_d,
                    'cpos_d': cpos_d, 'cpos_buf': cpos_buf, 'c_mo_buf': c_mo_buf,
                    'w_mo_buf': w_mo_buf, 'g_mo_buf': g_mo_buf, 'rho_buf': rho_buf,
                    'vtmp_buf': vtmp_buf, 'mo_buf': mo_buf,
                    'dm_mask_buf': dm_mask_buf, 'aow_buf': aow_buf,
                })
        _tau_map = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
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
                    ng = weight.size
                    if xctype == 'LDA':
                        mo_coeff_mask = cupy.take(st['mo_c_d'], idx, axis=0, out=st['mo_buf'][:nao_sub])
                        rho = numint.eval_rho2(_sorted_mol, ao_mask[0], mo_coeff_mask,
                                               st['mo_o_d'], None, xctype, buf=st['aow_buf'])
                        vxc = ni.eval_xc_eff(xc_code, rho, 1, xctype=xctype, spin=0)[1][0]
                        wv = cupy.multiply(weight, vxc, out=vxc)
                        aow = numint._scale_ao(ao_mask[0], wv, out=st['aow_buf'])
                        vtmp = _d1_dot_(ao_mask[1:4], aow.T, out=st['vtmp_buf'])
                        dm_mask = take_last2d(st['dm_d'], idx, out=st['dm_mask_buf'])
                        st['exc1_ao'][idx] += cupy.einsum('nij,ij->ni', vtmp, dm_mask).T
                    else:
                        # Low-rank MO-factored XC gradient: replaces O(nao_sub^2 * ng)
                        # vtmp GEMMs with exact O(nao_sub * nocc * ng) direct oneMKL GEMMs (~5x fewer FLOPs).
                        cpos_mask = cupy.take(st['cpos_d'], idx, axis=0, out=st['cpos_buf'][:nao_sub])
                        c_mo = ndarray((4, nocc, ng), dtype=numpy.float64, buffer=st['c_mo_buf'])
                        mkl = cupy.cuda.cublas._onemkl()
                        cpos_ptr = int(cpos_mask.data.ptr)
                        ao_base = int(ao_mask.data.ptr)
                        ao_step = nao_sub * ng * 8
                        c_base = int(c_mo.data.ptr)
                        c_step = nocc * ng * 8
                        for i in range(4):
                            mkl.onemkl_dgemm(
                                0, 1, ng, nocc, nao_sub,
                                1.0, ao_base + i * ao_step, ng,
                                cpos_ptr, nocc,
                                0.0, c_base + i * c_step, ng)
                        if xctype == 'GGA':
                            rho = ndarray((4, ng), dtype=numpy.float64, buffer=st['rho_buf'])
                            numint._contract_rho_gga(c_mo, c_mo, rho=rho)
                        else:
                            rho = ndarray((5, ng), dtype=numpy.float64, buffer=st['rho_buf'])
                            numint._contract_rho_mgga(c_mo, c_mo, rho=rho)
                        vxc = ni.eval_xc_eff(xc_code, rho, 1, xctype=xctype, spin=0, work=st['aow_buf'])[1]
                        wv = cupy.multiply(weight, vxc, out=vxc)
                        wv[0] *= .5
                        if xctype == 'MGGA':
                            wv[4] *= .5
                        w0 = numint._scale_ao(c_mo, wv[:4], out=st['w_mo_buf'][0])
                        w0_ptr = int(w0.data.ptr)
                        g_mo = ndarray((3, nao_sub, nocc), dtype=numpy.float64, buffer=st['g_mo_buf'])
                        g_base = int(g_mo.data.ptr)
                        g_step = nao_sub * nocc * 8
                        for x in range(3):
                            mkl.onemkl_dgemm(
                                1, 0, nocc, nao_sub, ng,
                                1.0, w0_ptr, ng,
                                ao_base + (1 + x) * ao_step, ng,
                                0.0, g_base + x * g_step, nocc)
                        aow3 = _make_dR_dao_w(ao_mask, wv[:4], out=st['aow_buf'])
                        aow3_base = int(aow3.data.ptr)
                        for x in range(3):
                            mkl.onemkl_dgemm(
                                1, 0, nocc, nao_sub, ng,
                                1.0, c_base, ng,
                                aow3_base + x * ao_step, ng,
                                1.0, g_base + x * g_step, nocc)
                        if xctype == 'MGGA':
                            w_tau_ptrs = []
                            for y in range(1, 4):
                                wy = numint._scale_ao(c_mo[y], wv[4], out=st['w_mo_buf'][y])
                                w_tau_ptrs.append(int(wy.data.ptr))
                            for x in range(3):
                                g_ptr_x = g_base + x * g_step
                                for y, a_i in enumerate(_tau_map[x]):
                                    mkl.onemkl_dgemm(
                                        1, 0, nocc, nao_sub, ng,
                                        1.0, w_tau_ptrs[y], ng,
                                        ao_base + a_i * ao_step, ng,
                                        1.0, g_ptr_x, nocc)
                        st['exc1_ao'][idx] += (g_mo * cpos_mask[None, :, :]).sum(axis=2).T
            active = next_active
        exc1_dist = [st['exc1_ao'] for st in states]
    elif num_devices == 1:
        exc1_dist = [
            _get_exc_task(
                ni, mol, grids, xc_code, dms, mo_coeff, mo_occ,
                verbose=log.verbose, device_id=0, motion=motion)
        ]
    else:
        futures = []
        with ThreadPoolExecutor(max_workers=num_devices) as executor:
            for device_id in range(num_devices):
                future = executor.submit(
                    _get_exc_task,
                    ni, mol, grids, xc_code, dms, mo_coeff, mo_occ,
                    verbose=log.verbose, device_id=device_id)
                futures.append(future)
        exc1_dist = [future.result() for future in futures]
    exc1 = reduce_to_device(exc1_dist)
    # - sign because nabla_X = -nabla_x
    exc1 = -_reduce_to_atom(opt._sorted_mol, exc1)
    log.timer_debug1('grad vxc', *t0)
    return (motion.gradient() if motion is not None else None), exc1

def get_nlc_exc(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                max_memory=2000, verbose=None, motion=None):
    block_size = getattr(grids, '_rks_block_size', MIN_BLK_SIZE)
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    ready = saved = compact = None
    xctype = "GGA"
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mo_occ = cupy.asarray(dms.mo_occ)
    mo_coeff = cupy.asarray(dms.mo_coeff)

    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao
    dms = cupy.asarray(dms).reshape(-1,nao,nao)
    dms = opt.sort_orbitals(dms, axis=[1,2])
    nset = len(dms)
    assert nset == 1 or nset == 2
    if nset == 1:
        dm = dms[0]
        dms = None
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
    else:
        dm = dms[0] + dms[1]
        dms = None
        mo_coeff_0 = opt.sort_orbitals(mo_coeff[0], axis=[0])
        mo_coeff_1 = opt.sort_orbitals(mo_coeff[1], axis=[0])

    # VV10 depends only on the total density. Concatenate the occupied
    # columns so the same projected derivative covers both spin channels.
    combine = (nset == 2 and num_devices == 1 and getattr(ni, '_spin_wb97mv', False)
               and getattr(cupy, '__gpu4pyscf_cupy_facade__', False)
               and isinstance(xc_code, str) and xc_code.lower() == 'wb97m-v')
    if combine:
        mo_coeff = cupy.concatenate((mo_coeff_0, mo_coeff_1), axis=1)
        mo_occ = mo_occ.reshape(-1)
        nset = 1

    nlc_coefs = ni.nlc_coeff(xc_code)
    if len(nlc_coefs) != 1:
        raise NotImplementedError('Additive NLC')
    nlc_pars, fac = nlc_coefs[0]

    ao_deriv = 1
    if num_devices > 1 and getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and grids.coords.shape[0] >= block_size * 2:
        ngrids_nlc = grids.coords.shape[0]
        if getattr(grids, '_coords_host_ref', None) is not grids.coords:
            grids._coords_host = grids.coords.get() if hasattr(grids.coords, 'get') else numpy.asarray(grids.coords)
            grids._coords_host_ref = grids.coords
        if getattr(grids, '_weights_host_ref', None) is not grids.weights:
            grids._weights_host = grids.weights.get() if hasattr(grids.weights, 'get') else numpy.asarray(grids.weights)
            grids._weights_host_ref = grids.weights
        mo_o_h = mo_occ.get() if hasattr(mo_occ, 'get') else numpy.asarray(mo_occ)
        if nset == 1:
            mc_h = mo_coeff.get() if hasattr(mo_coeff, 'get') else numpy.asarray(mo_coeff)
        else:
            mc0_h = mo_coeff_0.get() if hasattr(mo_coeff_0, 'get') else numpy.asarray(mo_coeff_0)
            mc1_h = mo_coeff_1.get() if hasattr(mo_coeff_1, 'get') else numpy.asarray(mo_coeff_1)
        p1_states = []
        for dev_id in range(num_devices):
            gs, ge = numint.gen_grid_range(ngrids_nlc, dev_id)
            if ge <= gs:
                p1_states.append({'dev': dev_id, 'rho_list': [], 'iter': None})
                continue
            with cupy.cuda.Device(dev_id):
                mo_d = cupy.asarray(mo_o_h)
                if nset == 1:
                    mc_d = cupy.asarray(mc_h)
                    mc0_d = mc1_d = None
                else:
                    mc_d = None
                    mc0_d = cupy.asarray(mc0_h)
                    mc1_d = cupy.asarray(mc1_h)
                it = iter(ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory=max_memory, grid_range=(gs, ge)))
                p1_states.append({'dev': dev_id, 'rho_list': [], 'iter': it, 'mo': mo_d, 'mc': mc_d, 'mc0': mc0_d, 'mc1': mc1_d})
        active = [st for st in p1_states if st['iter'] is not None]
        while active:
            nxt = []
            for st in active:
                with cupy.cuda.Device(st['dev']):
                    blk = next(st['iter'], None)
                    if blk is None:
                        continue
                    nxt.append(st)
                    ao_mask, mask, weight, coords = blk
                    if nset == 1:
                        rho_b = numint.eval_rho2(_sorted_mol, ao_mask[:4], st['mc'][mask], st['mo'], None, xctype, with_lapl=False)
                    else:
                        rhoa = numint.eval_rho2(_sorted_mol, ao_mask[:4], st['mc0'][mask], st['mo'][0], None, xctype)
                        rhob = numint.eval_rho2(_sorted_mol, ao_mask[:4], st['mc1'][mask], st['mo'][1], None, xctype)
                        rho_b = rhoa + rhob
                    st['rho_list'].append(rho_b)
            active = nxt
        rho_parts_h = []
        for st in p1_states:
            if not st['rho_list']:
                continue
            with cupy.cuda.Device(st['dev']):
                rho_parts_h.append(cupy.hstack(st['rho_list']).get())
        rho = cupy.asarray(numpy.hstack(rho_parts_h))
        p1_states = rho_parts_h = None
    elif (nset == 1 and (projected := numint._nlc_projection(
            ni, _sorted_mol, grids, mo_coeff, mo_occ, max_memory, keep=True,
            compact=motion is None and not combine)) is not None):
        rho, ready, saved = projected
        if isinstance(saved, numint._NLCCompact):
            compact, saved = saved, None
        del projected
    else:
        vvrho = []
        for ao_mask, mask, weight, coords \
                in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory=max_memory):
            if nset == 1:
                mo_coeff_mask = mo_coeff[mask]
                rho = numint.eval_rho2(_sorted_mol, ao_mask[:4], mo_coeff_mask, mo_occ, None, xctype, with_lapl=False)
                vvrho.append(rho)
            else:
                mo_coeff_mask_0 = mo_coeff_0[mask]
                mo_coeff_mask_1 = mo_coeff_1[mask]
                rhoa = numint.eval_rho2(_sorted_mol, ao_mask[:4], mo_coeff_mask_0, mo_occ[0], None, xctype)
                rhob = numint.eval_rho2(_sorted_mol, ao_mask[:4], mo_coeff_mask_1, mo_occ[1], None, xctype)
                vvrho.append(rhoa + rhob)
        rho = cupy.hstack(vvrho)
        vvrho = None

    exc_vv, vxc = numint._vv10nlc(rho, grids.coords, grids.weights, nlc_pars,
                                  symmetric=combine or getattr(ni, '_device_wb97mv', False),
                                  motion=motion, pair_budget=compact.pair_budget if compact else None,
                                  scalar_energy=(nset == 1 and not combine and motion is None))
    ni._last_nlc_energy = float(cupy.sum(rho[0] * grids.weights * exc_vv))
    vv_vxc = xc_deriv.transform_vxc(rho, vxc, 'GGA', spin=0)

    ao_deriv = 2
    fixed = None
    if ready is not None and motion is None and not combine:
        fixed = numint._nlc_assembly(ni, grids, vv_vxc, ready, saved, compact=compact,
                                     vsigma=vxc[1] if compact else None)
    compact = None
    if fixed is not None:
        exc1 = fixed
    elif nset == 1 and getattr(cupy, '__gpu4pyscf_cupy_facade__', False):
        # Low-rank MO-factored NLC gradient (both 1-tile and multi-tile)
        save_vnlc = num_devices == 1 and getattr(ni, '_return_nlc_matrix', False)
        project = combine or (num_devices == 1 and getattr(ni, '_device_wb97mv', False))
        if project:
            from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
            project = hasattr(libdpnp_helper, 'sycl_projected_xc_gradient')
        if save_vnlc:
            native_vnlc = cupy.zeros((nao, nao), dtype=numpy.float64)
        ngrids_nlc = grids.coords.shape[0]
        if getattr(grids, '_coords_host_ref', None) is not grids.coords:
            grids._coords_host = grids.coords.get() if hasattr(grids.coords, 'get') else numpy.asarray(grids.coords)
            grids._coords_host_ref = grids.coords
        if getattr(grids, '_weights_host_ref', None) is not grids.weights:
            grids._weights_host = grids.weights.get() if hasattr(grids.weights, 'get') else numpy.asarray(grids.weights)
            grids._weights_host_ref = grids.weights
        vv_vxc_h = vv_vxc.get() if num_devices > 1 else None
        if ready is None:
            from gpu4pyscf.lib.dpnp_helper import _occupied_factors
            cpos_0 = _occupied_factors(mo_coeff, mo_occ)
        else:
            cpos_0 = ready
        nocc_nlc = int(cpos_0.shape[1])
        cpos_h = cpos_0.get() if num_devices > 1 else None
        use_multi = (num_devices > 1 and ngrids_nlc >= block_size * 2)
        p2_states = []
        for dev_id in range(num_devices if use_multi else 1):
            gs, ge = numint.gen_grid_range(ngrids_nlc, dev_id) if use_multi else (0, ngrids_nlc)
            with cupy.cuda.Device(dev_id):
                exc1_d = cupy.zeros((nao, 3))
                if ge <= gs:
                    p2_states.append({'dev': dev_id, 'exc1': exc1_d, 'iter': None})
                    continue
                vv_d = cupy.asarray(vv_vxc_h[:, gs:ge]) if use_multi else vv_vxc
                cpos_d = cupy.asarray(cpos_h) if use_multi else cpos_0
                cpos_buf = cupy.empty((nao, nocc_nlc), dtype=numpy.float64)
                c_mo_buf = (None if saved is not None else
                            cupy.empty((4, nocc_nlc, block_size), dtype=numpy.float64))
                w0_buf = cupy.empty((nocc_nlc, block_size), dtype=numpy.float64)
                g_mo_buf = cupy.empty((3, nao, nocc_nlc), dtype=numpy.float64)
                aow_buf = cupy.empty(block_size * max(nao * 3, 4))
                it = iter(ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory,
                                        grid_range=(gs, ge) if use_multi else None))
                p2_states.append({
                    'dev': dev_id, 'exc1': exc1_d, 'vv': vv_d, 'cpos': cpos_d,
                    'cpos_buf': cpos_buf, 'c_mo_buf': c_mo_buf, 'w0_buf': w0_buf,
                    'g_mo_buf': g_mo_buf, 'aow_buf': aow_buf, 'p0': 0, 'iter': it,
                })
        active = [st for st in p2_states if st['iter'] is not None]
        while active:
            nxt = []
            for st in active:
                with cupy.cuda.Device(st['dev']):
                    blk = next(st['iter'], None)
                    if blk is None:
                        continue
                    nxt.append(st)
                    ao_mask, mask, weight, coords = blk
                    p0 = st['p0']
                    ng = weight.size
                    p1 = p0 + ng
                    st['p0'] = p1
                    nao_sub = len(mask)
                    if nao_sub == 0:
                        continue
                    wv = st['vv'][:, p0:p1] * weight
                    wv[0] *= .5
                    if save_vnlc:
                        # Reuse the native quadrature for the first Fock build
                        # of subsequent external potentials at this geometry.
                        aow = numint._scale_ao(ao_mask[:4], wv[:4], out=st['aow_buf'])
                        numint.add_sparse(native_vnlc, ao_mask[0].dot(aow.T), mask)
                    if ready is not None:
                        cpos_mask = st['cpos_buf'][:nao_sub]
                        numint._occupied_rows(libdpnp_helper.sycl_occupied_rows,
                                             cpos_mask, st['cpos'], mask)
                    else:
                        cpos_mask = cupy.take(st['cpos'], mask, axis=0, out=st['cpos_buf'][:nao_sub])
                    mkl = cupy.cuda.cublas._onemkl()
                    if saved is not None:
                        c_mo = saved[p0*4*nocc_nlc:p1*4*nocc_nlc].reshape(4, nocc_nlc, ng)
                    else:
                        c_mo = ndarray((4, nocc_nlc, ng), dtype=numpy.float64, buffer=st['c_mo_buf'])
                        cpos_ptr = int(cpos_mask.data.ptr)
                        ao_base = int(ao_mask.data.ptr)
                        ao_step = nao_sub * ng * 8
                        c_base = int(c_mo.data.ptr)
                        c_step = nocc_nlc * ng * 8
                        for i in range(4):
                            mkl.onemkl_dgemm(0, 1, ng, nocc_nlc, nao_sub, 1.0,
                                             ao_base + i * ao_step, ng, cpos_ptr, nocc_nlc,
                                             0.0, c_base + i * c_step, ng)
                    if motion is not None and (not project or not ao_mask.flags.c_contiguous):
                        raise ValueError('Expected a contiguous projected NLC block')
                    if project and ao_mask.flags.c_contiguous:
                        st['exc1'][mask] += _projected_xc_gradient(
                            ao_mask, cpos_mask, c_mo, wv, st['w0_buf'],
                            st['aow_buf'], st['g_mo_buf'], mkl, motion, p0)
                        continue
                    w0 = numint._scale_ao(c_mo, wv[:4], out=st['w0_buf'])
                    w0_ptr = int(w0.data.ptr)
                    g_mo = ndarray((3, nao_sub, nocc_nlc), dtype=numpy.float64, buffer=st['g_mo_buf'])
                    g_base = int(g_mo.data.ptr)
                    g_step = nao_sub * nocc_nlc * 8
                    for x in range(3):
                        mkl.onemkl_dgemm(1, 0, nocc_nlc, nao_sub, ng, 1.0, w0_ptr, ng,
                                         ao_base + (1 + x) * ao_step, ng,
                                         0.0, g_base + x * g_step, nocc_nlc)
                    aow3 = _make_dR_dao_w(ao_mask, wv[:4], out=st['aow_buf'])
                    aow3_base = int(aow3.data.ptr)
                    for x in range(3):
                        mkl.onemkl_dgemm(1, 0, nocc_nlc, nao_sub, ng, 1.0, c_base, ng,
                                         aow3_base + x * ao_step, ng,
                                         1.0, g_base + x * g_step, nocc_nlc)
                    st['exc1'][mask] += (g_mo * cpos_mask[None, :, :]).sum(axis=2).T
            active = nxt
        exc1 = reduce_to_device([st['exc1'] for st in p2_states]) if use_multi else p2_states[0]['exc1']
        if save_vnlc:
            numint.transpose_sum(native_vnlc)
            ni._native_nlc_matrix = opt.unsort_orbitals(native_vnlc, axis=[0, 1])
        p2_states = None
    elif num_devices > 1 and getattr(cupy, '__gpu4pyscf_cupy_facade__', False) and grids.coords.shape[0] >= block_size * 2:
        ngrids_nlc = grids.coords.shape[0]
        vv_vxc_h = vv_vxc.get()
        dm_h = dm.get() if hasattr(dm, 'get') else numpy.asarray(dm)
        p2_states = []
        for dev_id in range(num_devices):
            gs, ge = numint.gen_grid_range(ngrids_nlc, dev_id)
            with cupy.cuda.Device(dev_id):
                exc1_d = cupy.zeros((nao, 3))
                if ge <= gs:
                    p2_states.append({'dev': dev_id, 'exc1': exc1_d, 'iter': None})
                    continue
                vv_d = cupy.asarray(vv_vxc_h[:, gs:ge])
                dm_d = cupy.asarray(dm_h)
                dm_mask_buf = cupy.empty(nao * nao)
                vtmp_buf = cupy.empty(3 * nao * nao)
                aow_buf = cupy.empty(block_size * max(nao * 3, 4))
                it = iter(ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory, grid_range=(gs, ge)))
                p2_states.append({
                    'dev': dev_id, 'exc1': exc1_d, 'vv': vv_d, 'dm': dm_d,
                    'dm_mask_buf': dm_mask_buf, 'vtmp_buf': vtmp_buf, 'aow_buf': aow_buf,
                    'p0': 0, 'iter': it,
                })
        active = [st for st in p2_states if st['iter'] is not None]
        while active:
            nxt = []
            for st in active:
                with cupy.cuda.Device(st['dev']):
                    blk = next(st['iter'], None)
                    if blk is None:
                        continue
                    nxt.append(st)
                    ao_mask, mask, weight, coords = blk
                    p0 = st['p0']
                    p1 = p0 + weight.size
                    st['p0'] = p1
                    if len(mask) == 0:
                        continue
                    wv = st['vv'][:, p0:p1] * weight
                    wv[0] *= .5
                    vmat_tmp = _gga_grad_sum_(ao_mask, wv, buf=st['aow_buf'], out=st['vtmp_buf'])
                    dm_mask = take_last2d(st['dm'], mask, out=st['dm_mask_buf'])
                    st['exc1'][mask] += cupy.einsum('nij,ij->ni', vmat_tmp, dm_mask).T
            active = nxt
        exc1 = reduce_to_device([st['exc1'] for st in p2_states])
        p2_states = None
    else:
        exc1 = cupy.zeros((nao,3))
        p1 = 0
        for ao_mask, mask, weight, coords \
                in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory):
            p0, p1 = p1, p1 + weight.size
            wv = vv_vxc[:,p0:p1] * weight
            wv[0] *= .5  # *.5 because vmat + vmat.T at the end
            vmat_tmp = _gga_grad_sum_(ao_mask, wv)
            #add_sparse(vmat, vmat_tmp, mask)
            dm_mask = dm[mask[:,None],mask]
            exc1[mask] += cupy.einsum('nij,ij->ni', vmat_tmp, dm_mask).T

    # - sign because nabla_X = -nabla_x
    exc1 = -_reduce_to_atom(opt._sorted_mol, exc1)
    log.timer_debug1('grad nlc vxc', *t0)
    return (motion.gradient() if motion is not None else None), exc1

def _reduce_to_atom(mol, exc1):
    assert exc1.ndim == 2 and exc1.shape[1] == 3
    exc1 = cupy.asnumpy(exc1)
    ao_loc = mol.ao_loc
    dims = ao_loc[1:] - ao_loc[:-1]
    atm_id_for_ao = numpy.repeat(mol._bas[:,ATOM_OF], dims)
    return groupby(atm_id_for_ao, exc1, op='sum')

def _make_dR_dao_w(ao, wv, out=None):
    assert ao.shape[0] >= 10
    #:aow = numpy.einsum('nip,p->nip', ao[1:4], wv[0])
    if not ao.flags.c_contiguous or ao.dtype != numpy.float64:
        aow = ndarray(ao[:3].shape, dtype=ao.dtype, buffer=out)
        tmp = cupy.empty_like(ao[0])
        numint._scale_ao(ao[1], wv[0], out=aow[0])  # dX nabla_x
        numint._scale_ao(ao[2], wv[0], out=aow[1])  # dX nabla_y
        numint._scale_ao(ao[3], wv[0], out=aow[2])  # dX nabla_z
        # XX, XY, XZ = 4, 5, 6
        # YX, YY, YZ = 5, 7, 8
        # ZX, ZY, ZZ = 6, 8, 9
        aow[0] += numint._scale_ao(ao[4], wv[1], out=tmp)  # dX nabla_x
        aow[0] += numint._scale_ao(ao[5], wv[2], out=tmp)  # dX nabla_y
        aow[0] += numint._scale_ao(ao[6], wv[3], out=tmp)  # dX nabla_z
        aow[1] += numint._scale_ao(ao[5], wv[1], out=tmp)  # dY nabla_x
        aow[1] += numint._scale_ao(ao[7], wv[2], out=tmp)  # dY nabla_y
        aow[1] += numint._scale_ao(ao[8], wv[3], out=tmp)  # dY nabla_z
        aow[2] += numint._scale_ao(ao[6], wv[1], out=tmp)  # dZ nabla_x
        aow[2] += numint._scale_ao(ao[8], wv[2], out=tmp)  # dZ nabla_y
        aow[2] += numint._scale_ao(ao[9], wv[3], out=tmp)  # dZ nabla_z
        return aow

    assert ao.flags.c_contiguous
    assert wv.flags.c_contiguous

    _, nao, ngrids = ao.shape
    aow = ndarray([3,nao,ngrids], buffer=out)
    stream = cupy.cuda.get_current_stream()
    err = libgdft.GDFT_make_dR_dao_w(
        ctypes.cast(aow.data.ptr, ctypes.c_void_p),
        ctypes.cast(ao.data.ptr, ctypes.c_void_p),
        ctypes.cast(wv.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ngrids), ctypes.c_int(nao),
        ctypes.cast(stream.ptr, ctypes.c_void_p))
    if err != 0:
        raise RuntimeError('CUDA Error')
    return aow

def _d1_dot_(ao1, ao2, alpha=1.0, beta=0.0, transpose=False, out=None):
    ao1 = cupy.asarray(ao1)
    ao2 = cupy.asarray(ao2)
    dtype = numpy.result_type(ao1, ao2)
    if not transpose:
        out = ndarray([3, ao1.shape[1], ao2.shape[1]], dtype=dtype, buffer=out)
        out = contract('bik,km->bim', ao1.conj(), ao2, alpha=alpha, beta=beta, out=out)
    else:
        out = ndarray([3, ao2.shape[1], ao1.shape[1]], dtype=dtype, buffer=out)
        out = contract('bik,km->bmi', ao1.conj(), ao2, alpha=alpha, beta=beta, out=out)
    return out

def _gga_grad_sum_(ao, wv, accumulate=False, buf=None, out=None):
    #:aow = numpy.einsum('npi,np->pi', ao[:4], wv[:4])
    buf = ndarray((3, ao.shape[1], ao.shape[2]), dtype=ao.dtype, buffer=buf)
    aow = numint._scale_ao(ao[:4], wv[:4], out=buf[0])
    if not accumulate:
        vmat = _d1_dot_(ao[1:4], aow.T, out=out)
    else:
        assert out is not None
        vmat = _d1_dot_(ao[1:4], aow.T, beta=1.0, out=out)
    aow = _make_dR_dao_w(ao, wv[:4], out=buf)
    vmat = _d1_dot_(aow, ao[0].T, beta=1, out=vmat)
    return vmat

# XX, XY, XZ = 4, 5, 6
# YX, YY, YZ = 5, 7, 8
# ZX, ZY, ZZ = 6, 8, 9
def _tau_grad_dot_(ao, wv, accumulate=False, buf=None, out=None):
    '''The tau part of MGGA functional'''
    idx1 = [4, 5, 6]
    idx2 = [5, 7, 8]
    idx3 = [6, 8, 9]
    aow = numint._scale_ao(ao[1], wv, out=buf)
    if accumulate:
        assert out is not None
        out = _d1_dot_(ao[idx1], aow.T, beta=1, out=out)
    else:
        out = _d1_dot_(ao[idx1], aow.T, out=out)
    aow = numint._scale_ao(ao[2], wv, out=aow)
    _d1_dot_(ao[idx2], aow.T, beta=1, out=out)
    aow = numint._scale_ao(ao[3], wv, out=aow)
    _d1_dot_(ao[idx3], aow.T, beta=1, out=out)
    return out

def get_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                          max_memory=2000, verbose=None):
    '''Full response including the response of the grids'''
    if (num_devices == 1 and hermi == 1 and getattr(ni, '_device_wb97mv', False)
            and isinstance(xc_code, str) and xc_code.lower() == 'wb97m-v'
            and getattr(dms, 'ndim', None) == 2
            and getattr(dms, 'mo_coeff', None) is not None
            and hasattr(dms, 'mo_occ')):
        from gpu4pyscf.grad._grid_response import GridResponse, supported
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        if (supported(mol, grids)
                and hasattr(libdpnp_helper, 'mgga_occupied_weights')
                and hasattr(libdpnp_helper, 'sycl_projected_xc_gradient')):
            return get_exc(ni, mol, grids, xc_code, dms, verbose=verbose,
                           motion=GridResponse(mol, grids))
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    omega = ni.omega
    ni = numint.NumInt() # Don't mess up with the old numint object
    ni.omega = omega
    xctype = ni._xc_type(xc_code)

    grids = grids.copy()
    grids.build(sort_grids_of_each_atom = True)
    ngrids = grids.coords.shape[0]

    ni.gdftopt = None
    ni.build(mol, grids.coords)
    opt = ni.gdftopt

    natm = mol.natm
    mol = None
    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao
    dms = cupy.asarray(dms)
    assert dms.ndim == 2
    dms = opt.sort_orbitals(dms, axis=[0,1])

    de_grid_response_rho = cupy.zeros((natm, 3))
    dvmat_orbital_response = cupy.zeros((3, nao, nao))
    dm_mask_buf = cupy.empty(nao*nao)

    if xctype == 'LDA':
        ao_deriv = 0
        ncomp = 1
    elif xctype == 'GGA':
        ao_deriv = 1
        ncomp = 4
    elif xctype == 'MGGA':
        ao_deriv = 1
        ncomp = 5
    else:
        raise NotImplementedError(f"Unrecognized xctype = {xctype}")

    rho = cupy.empty([ncomp, ngrids])
    g1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, deriv = ao_deriv):
        g0, g1 = g1, g1 + weight.size
        dms_masked = take_last2d(dms, idx, out=dm_mask_buf)
        rho[:, g0:g1] = numint.eval_rho(_sorted_mol, ao, dms_masked, xctype = xctype, hermi = 1)
    assert g1 == ngrids

    exc, vxc = ni.eval_xc_eff(xc_code, rho, 1, xctype=xctype, spin=0)[:2]
    wv = grids.weights * vxc
    nonzero_weight_mask = cupy.abs(grids.weights) > 1e-14

    from gpu4pyscf.hessian.rks import get_dweight_dA

    de_grid_response_weight = cupy.zeros((natm, 3))
    dweightdA_right = rho[0] * exc
    del rho

    available_gpu_memory = get_avail_mem()
    available_gpu_memory = int(available_gpu_memory * 0.1) # Don't use too much gpu memory
    ao_nbytes_per_grid = ((2*3) * natm) * 8
    ngrids_per_batch = int(available_gpu_memory / ao_nbytes_per_grid)
    if ngrids_per_batch < 16:
        raise MemoryError(f"Out of GPU memory for XC energy first derivative, available gpu memory = {get_avail_mem()}"
                          f" bytes, nao = {nao}, natm = {natm}, ngrids (nonzero rho) = {ngrids}")
    ngrids_per_batch = (ngrids_per_batch + 16 - 1) // 16 * 16
    ### Don't split the batch too small for get_dweight_dA()
    # ngrids_per_batch = min(ngrids_per_batch, MIN_BLK_SIZE)

    for g0 in range(0, ngrids, ngrids_per_batch):
        g1 = min(g0 + ngrids_per_batch, ngrids)
        dweight_dA = get_dweight_dA(_sorted_mol, grids, (g0,g1))
        de_grid_response_weight += cupy.einsum("Adg->Ad", dweight_dA * dweightdA_right[g0:g1])
    del dweight_dA
    del dweightdA_right
    del exc

    g0 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv + 1):
        g1 = g0 + weight.shape[0]

        ao = ao[:, :, nonzero_weight_mask[g0:g1]]

        if ao.size == 0:
            g0 = g1
            continue

        dms_masked = take_last2d(dms, idx, out=dm_mask_buf)

        i_atom = int(grids.atm_idx[g0])
        assert cupy.max(cupy.abs(grids.atm_idx[g0:g1] - i_atom)) == 0 # Guaranteed by grids.build(sort_grids_of_each_atom = True)

        if xctype == 'LDA':
            split_wv = cupy.ascontiguousarray(wv[:, g0:g1][:, nonzero_weight_mask[g0:g1]])

            aow = numint._scale_ao(ao[0], split_wv[0])
            vtmp = _d1_dot_(ao[1:4], aow.T)

            add_sparse(dvmat_orbital_response, vtmp, idx)
            de_grid_response_rho[i_atom] += cupy.einsum('xij,ji->x', vtmp, dms_masked) * 2

        elif xctype == 'GGA':
            split_wv = cupy.ascontiguousarray(wv[:, g0:g1][:, nonzero_weight_mask[g0:g1]])
            split_wv[0] *= .5

            vtmp = _gga_grad_sum_(ao, split_wv[:4])

            add_sparse(dvmat_orbital_response, vtmp, idx)
            de_grid_response_rho[i_atom] += cupy.einsum('xij,ji->x', vtmp, dms_masked) * 2

        elif xctype == 'NLC':
            raise ValueError("You see a bug, please report to the developer team.")

        elif xctype == 'MGGA':
            split_wv = cupy.ascontiguousarray(wv[:, g0:g1][:, nonzero_weight_mask[g0:g1]])
            split_wv[0] *= .5
            split_wv[4] *= .5 # for the factor 1/2 in tau

            vtmp = _gga_grad_sum_(ao, split_wv[:4])
            _tau_grad_dot_(ao, split_wv[4], accumulate=True, out=vtmp)

            add_sparse(dvmat_orbital_response, vtmp, idx)
            de_grid_response_rho[i_atom] += cupy.einsum('xij,ji->x', vtmp, dms_masked) * 2

        else:
            raise NotImplementedError(f"Unrecognized xctype = {xctype}")

        g0 = g1
    assert g1 == ngrids

    excsum = de_grid_response_weight + de_grid_response_rho
    excsum = excsum.get()
    # - sign because nabla_X = -nabla_x
    excsum -= rhf_grad.contract_h1e_dm(opt._sorted_mol, dvmat_orbital_response, dms, hermi=1)

    log.timer_debug1('rks grad vxc full response', *t0)
    return excsum, 0

def get_nlc_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                              max_memory=2000, verbose=None):
    '''Full NLC functional response including the response of the grids'''

    if (num_devices == 1 and hasattr(dms, 'mo_occ')
            and isinstance(xc_code, str) and xc_code.lower() == 'wb97m-v'
            and ((getattr(ni, '_device_wb97mv', False) and dms.ndim == 2)
                 or (getattr(ni, '_spin_wb97mv', False) and dms.ndim == 3))):
        from gpu4pyscf.grad._grid_response import GridResponse, supported
        if supported(mol, grids):
            return get_nlc_exc(ni, mol, grids, xc_code, dms, verbose=verbose,
                               motion=GridResponse(mol, grids))
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    grids = grids.copy()
    grids.build(sort_grids_of_each_atom = True)

    ni = numint.NumInt() # Don't mess up with the old numint object
    ni.gdftopt = None
    ni.build(mol, grids.coords)
    opt = ni.gdftopt

    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao
    natm = _sorted_mol.natm
    mol = None
    dms = cupy.asarray(dms).reshape(-1,nao,nao)
    nset = len(dms)
    assert nset == 1 or nset == 2
    if nset == 1:
        dms = dms[0]
    else:
        dms = dms[0] + dms[1]
    dms_sorted = opt.sort_orbitals(dms, axis=[0,1])
    dm_mask_buf = cupy.empty(nao * nao)
    dms = None

    nlc_coefs = ni.nlc_coeff(xc_code)
    if len(nlc_coefs) != 1:
        raise NotImplementedError('Additive NLC')
    nlc_pars, fac = nlc_coefs[0]

    kappa_prefactor = nlc_pars[0] * 1.5 * numpy.pi * (9 * numpy.pi)**(-1.0/6.0)
    C_in_omega = nlc_pars[1]
    beta = 0.03125 * (3.0 / nlc_pars[0]**2)**0.75

    ngrids_full = grids.coords.shape[0]
    rho_drho = cupy.empty([4, ngrids_full])
    g1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, deriv = 1):
        g0, g1 = g1, g1 + weight.size
        dms_masked = take_last2d(dms_sorted, idx, out = dm_mask_buf)
        rho_drho[:, g0:g1] = numint.eval_rho(_sorted_mol, ao, dms_masked, xctype = "NLC", hermi = 1)
    assert g1 == ngrids_full

    rho_i = rho_drho[0,:]

    rho_nonzero_mask = cupy.logical_and(
        rho_i >= NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD,
        cupy.abs(grids.weights) > 1e-14,
    )

    rho_i = rho_i[rho_nonzero_mask]
    grids_coords = cupy.ascontiguousarray(grids.coords[rho_nonzero_mask, :])
    grids_weights = grids.weights[rho_nonzero_mask]
    ngrids = grids_coords.shape[0]

    nabla_rho_i = cupy.ascontiguousarray(rho_drho[1:4, rho_nonzero_mask])
    gamma_i = batched_vec_norm2(nabla_rho_i.T)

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
        raise RuntimeError('CUDA Error in vv10 gradient (grid response) kernel')
    kappa_i = kappa_prefactor * rho_i**(1.0/6.0)
    dkappa_drho_i = (kappa_prefactor * (1.0/6.0)) * rho_i**(-5.0/6.0)

    rho_weight_i = rho_i * grids_weights

    U_i = cupy.empty(ngrids)
    W_i = cupy.empty(ngrids)
    E_i = cupy.empty(ngrids)
    err = libgdft.VXC_vv10nlc_fock_eval_UWE(
        ctypes.cast(U_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(W_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(E_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(grids_coords.data.ptr, ctypes.c_void_p),
        ctypes.cast(rho_weight_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(omega_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(kappa_i.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ngrids),
        ctypes.cast(stream.ptr, ctypes.c_void_p),
    )
    if err != 0:
        raise RuntimeError('CUDA Error in vv10 gradient (grid response) kernel')

    fw_rho_i = (beta + E_i + rho_i * (dkappa_drho_i * U_i + domega_drho_i * W_i)) * grids_weights
    fw_gamma_i = rho_i * domega_dgamma_i * W_i * grids_weights
    del dkappa_drho_i, domega_drho_i, domega_dgamma_i
    del U_i, W_i

    fw_gamma_vxc_form = 2 * nabla_rho_i * fw_gamma_i
    del fw_gamma_i, nabla_rho_i

    dvmat_orbital_response = cupy.zeros((3, nao, nao))
    de_grid_response_rho = cupy.zeros((natm, 3))

    g0_full = 0
    g0_nonzero = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, deriv = 2):
        g1_full = g0_full + weight.shape[0]

        ao = ao[:, :, rho_nonzero_mask[g0_full : g1_full]]

        if ao.size == 0:
            g0_full = g1_full
            continue

        g1_nonzero = g0_nonzero + ao.shape[-1]

        i_atom_of_grids = int(grids.atm_idx[g0_full])
        assert cupy.max(cupy.abs(grids.atm_idx[g0_full : g1_full] - i_atom_of_grids)) == 0 # Guaranteed by grids.build(sort_grids_of_each_atom = True)

        wv = cupy.vstack([fw_rho_i[g0_nonzero : g1_nonzero], fw_gamma_vxc_form[:, g0_nonzero : g1_nonzero]])
        wv[0] *= .5
        vtmp = _gga_grad_sum_(ao, wv)
        add_sparse(dvmat_orbital_response, vtmp, idx)
        dms_masked = take_last2d(dms_sorted, idx, out = dm_mask_buf)
        de_grid_response_rho[i_atom_of_grids] += cupy.einsum('xij,ji->x', vtmp, dms_masked) * 2

        del wv, vtmp

        g0_nonzero = g1_nonzero
        g0_full = g1_full
    assert g1_full == ngrids_full
    assert g1_nonzero == ngrids

    from gpu4pyscf.hessian.rks import get_dweight_dA

    de_grid_response_weight = cupy.zeros((natm, 3))
    dweightdA_right = rho_i * (beta + E_i)

    available_gpu_memory = get_avail_mem()
    available_gpu_memory = int(available_gpu_memory * 0.5) # Don't use too much gpu memory
    ao_nbytes_per_grid = ((2*3) * natm) * 8
    ngrids_per_batch = int(available_gpu_memory / ao_nbytes_per_grid)
    if ngrids_per_batch < 16:
        raise MemoryError(f"Out of GPU memory for NLC energy first derivative, available gpu memory = {get_avail_mem()}"
                          f" bytes, nao = {nao}, natm = {natm}, ngrids (nonzero rho) = {ngrids}")
    ngrids_per_batch = (ngrids_per_batch + 16 - 1) // 16 * 16
    ### Don't split the batch too small, it'll damage the performance of VXC_vv10nlc_grad_eval_E_grid_response_offdiagonal kernel
    # ngrids_per_batch = min(ngrids_per_batch, MIN_BLK_SIZE)

    g0_nonzero = 0
    for g0_full in range(0, ngrids_full, ngrids_per_batch):
        g1_full = min(g0_full + ngrids_per_batch, ngrids_full)

        dweight_dA = get_dweight_dA(_sorted_mol, grids, (g0_full, g1_full))
        dweight_dA = dweight_dA[:, :, rho_nonzero_mask[g0_full : g1_full]]

        g1_nonzero = g0_nonzero + dweight_dA.shape[2]
        de_grid_response_weight += cupy.einsum("Adg->Ad", dweight_dA * dweightdA_right[g0_nonzero : g1_nonzero])

        g0_nonzero = g1_nonzero
        del dweight_dA
    del dweightdA_right
    assert g1_nonzero == ngrids

    grid_to_atom_index_map = grids.atm_idx[rho_nonzero_mask]
    assert cupy.all(grid_to_atom_index_map >= 0) # There shouldn't be padded grids not from any atom with sort_grids_of_each_atom = True
    grid_offsets_of_atom = cupy.bincount(grid_to_atom_index_map, minlength = natm)
    grid_offsets_of_atom = cupy.concatenate((cupy.array([0]), grid_offsets_of_atom))
    grid_offsets_of_atom = cupy.cumsum(grid_offsets_of_atom)
    grid_offsets_of_atom = cupy.asarray(grid_offsets_of_atom, dtype = cupy.int32)

    assert grid_offsets_of_atom.shape == (natm + 1,)
    for i_atom in range(natm):
        assert cupy.all(grid_to_atom_index_map[grid_offsets_of_atom[i_atom] : grid_offsets_of_atom[i_atom + 1]] == i_atom)
    assert cupy.all(grid_to_atom_index_map[grid_offsets_of_atom[natm] : ] < 0)

    de_grid_response_phi = cupy.zeros((natm, 3))

    for g0 in range(0, ngrids, ngrids_per_batch):
        g1 = min(g0 + ngrids_per_batch, ngrids)

        E_Bgr_i = cupy.empty([natm, 3, g1-g0], order = "C")
        err = libgdft.VXC_vv10nlc_grad_eval_E_grid_response_offdiagonal(
            ctypes.cast(E_Bgr_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(grids_coords.data.ptr, ctypes.c_void_p),
            ctypes.cast(rho_weight_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(omega_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(kappa_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(grid_to_atom_index_map.data.ptr, ctypes.c_void_p),
            ctypes.cast(grid_offsets_of_atom.data.ptr, ctypes.c_void_p),
            ctypes.c_int(natm),
            ctypes.c_int(g0),
            ctypes.c_int(g1-g0),
            ctypes.cast(stream.ptr, ctypes.c_void_p),
        )
        if err != 0:
            raise RuntimeError('CUDA Error in vv10 gradient (grid response) kernel')

        for i_atom in range(natm):
            range_0, range_1 = grid_offsets_of_atom[i_atom] - g0, grid_offsets_of_atom[i_atom + 1] - g0
            range_0 = max(range_0, 0)
            range_1 = min(range_1, g1)
            if range_0 >= g1 or range_1 < 0:
                continue

            E_Bgr_i[i_atom, :, range_0:range_1] = \
                -cupy.sum(E_Bgr_i[:, :, range_0:range_1], axis = 0)

        de_grid_response_phi += cupy.einsum("Adg->Ad", E_Bgr_i * rho_weight_i[g0:g1])

    del omega_i, kappa_i
    del rho_weight_i

    exc1 = de_grid_response_rho + de_grid_response_weight + de_grid_response_phi
    exc1 = exc1.get()
    exc1 += -rhf_grad.contract_h1e_dm(_sorted_mol, dvmat_orbital_response, dms_sorted, hermi=1)

    log.timer_debug1('grad nlc vxc full response', *t0)

    return exc1, 0

# JCP 98, 5612 (1993); DOI:10.1063/1.464906
def grids_response_cc(grids):
    if not getattr(grids_response_cc, "_warned", False):
        grids_response_cc._warned = True
        warnings.warn("grids_response_cc() in GPU4PySCF is not used or tested anymore",
                      DeprecationWarning)

    # Notice: the returned grid order could be different from pyscf.grad.rks.grids_response_cc()!
    mol = grids.mol

    grid_to_atom_index_map = grids.atm_idx
    atom_to_grid_index_map = [cupy.where(grid_to_atom_index_map == i_atom)[0] for i_atom in range(mol.natm)]
    grid_to_atom_index_map = None

    from gpu4pyscf.hessian.rks import get_dweight_dA # Avoid circular dependency

    for i_atom in range(mol.natm):
        i_g = atom_to_grid_index_map[i_atom]
        fake_grids = type('FakeGrid', (object,), {})()
        fake_grids.coords = grids.coords[i_g, :]
        fake_grids.weights = grids.weights[i_g]
        fake_grids.quadrature_weights = grids.quadrature_weights[i_g]
        fake_grids.atm_idx = cupy.zeros(len(i_g), dtype = cupy.int32) + i_atom
        fake_grids.atomic_radii = grids.atomic_radii
        fake_grids.radii_adjust = grids.radii_adjust
        fake_grids.becke_scheme = grids.becke_scheme
        dw_dA_i = get_dweight_dA(mol, fake_grids)
        yield fake_grids.coords, fake_grids.weights, dw_dA_i

def grids_noresponse_cc(grids):
    if not getattr(grids_noresponse_cc, "_warned", False):
        grids_noresponse_cc._warned = True
        warnings.warn("grids_noresponse_cc() in GPU4PySCF is not used or tested anymore",
                      DeprecationWarning)

    # same as above but without the response, for nlc grids response routine
    # Similarly, the returned grid order could be different from pyscf.grad.rks.grids_noresponse_cc()!
    mol = grids.mol

    grid_to_atom_index_map = grids.atm_idx
    atom_to_grid_index_map = [cupy.where(grid_to_atom_index_map == i_atom)[0] for i_atom in range(mol.natm)]
    grid_to_atom_index_map = None

    for i_atom in range(mol.natm):
        i_g = atom_to_grid_index_map[i_atom]
        yield grids.coords[i_g, :], grids.weights[i_g]

class Gradients(rhf_grad.Gradients):
    from gpu4pyscf.lib.utils import to_gpu, device

    grid_response = rks_grad.Gradients.grid_response

    _keys = rks_grad.Gradients._keys

    def __init__ (self, mf):
        rhf_grad.Gradients.__init__(self, mf)
        self.grids = None
        self.nlcgrids = None

    energy_ee = energy_ee

Grad = Gradients
