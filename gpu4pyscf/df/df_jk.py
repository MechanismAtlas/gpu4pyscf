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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
# Modified by Xiaojie Wu <wxj6000@gmail.com>

import os
import cupy
from gpu4pyscf.lib.cusolver import eigh_std
import numpy
import cupy as cp
from cupyx.scipy.linalg import solve_triangular
from pyscf import lib
from pyscf.scf import dhf
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    contract, transpose_sum, tag_array, CPArrayWithTag, cholesky)
from gpu4pyscf.dft import rks, uks
from gpu4pyscf.scf import hf, uhf, rohf
from gpu4pyscf.scf.jk import _check_rsh_factors
from gpu4pyscf.scf import ghf
from gpu4pyscf.lib.cupy_helper import asarray, ndarray, get_avail_mem
from gpu4pyscf.lib import multi_gpu
num_devices = multi_gpu.num_devices

def density_fit(mf, auxbasis=None, with_df=None, only_dfj=False):
    '''For the given SCF object, update the J, K matrix constructor with
    corresponding density fitting integrals.
    Args:
        mf : an SCF object
    Kwargs:
        auxbasis : str or basis dict
            Same format to the input attribute mol.basis.  If auxbasis is
            None, optimal auxiliary basis based on AO basis (if possible) or
            even-tempered Gaussian basis will be used.
        only_dfj : str
            Compute Coulomb integrals only and no approximation for HF
            exchange. Same to RIJONX in ORCA
    Returns:
        An SCF object with a modified J, K matrix constructor which uses density
        fitting integrals to compute J and K
    Examples:
    '''
    from gpu4pyscf.df import df
    assert isinstance(mf, hf.SCF)

    if with_df is None:
        if isinstance(mf, dhf.UHF):
            with_df = df.DF4C(mf.mol)
        else:
            with_df = df.DF(mf.mol)
        with_df.max_memory = mf.max_memory
        with_df.stdout = mf.stdout
        with_df.verbose = mf.verbose
        with_df.auxbasis = auxbasis

    if isinstance(mf, _DFHF):
        if mf.with_df is None:
            mf.with_df = with_df
        elif getattr(mf.with_df, 'auxbasis', None) != auxbasis:
            #logger.warn(mf, 'DF might have been initialized twice.')
            mf = mf.copy()
            mf.with_df = with_df
            mf.only_dfj = only_dfj
        return mf

    dfmf = _DFHF(mf, with_df, only_dfj)
    return lib.set_class(dfmf, (_DFHF, mf.__class__))

from gpu4pyscf.lib import utils
class _DFHF:
    '''
    Density fitting SCF class
    Attributes for density-fitting SCF:
        auxbasis : str or basis dict
            Same format to the input attribute mol.basis.
            The default basis 'weigend+etb' means weigend-coulomb-fit basis
            for light elements and even-tempered basis for heavy elements.
        with_df : DF object
            Set mf.with_df = None to switch off density fitting mode.
    '''
    to_gpu = utils.to_gpu
    device = utils.device
    __name_mixin__ = 'DF'
    _keys = {'disp', 'screen_tol', 'with_df', 'only_dfj'}

    range_separated_mode = 'mix_outside_kernel' # Other options are 'mix_inside_kernel'

    def __init__(self, mf, dfobj, only_dfj):
        self.__dict__.update(mf.__dict__)
        self._eri = None
        self.direct_scf = bool(only_dfj)
        self.with_df = dfobj
        self.only_dfj = only_dfj
        if only_dfj:
            self.range_separated_mode = 'mix_inside_kernel'

    def undo_df(self):
        '''Remove the DFHF Mixin'''
        obj = lib.view(self, lib.drop_class(self.__class__, _DFHF))
        del obj.with_df, obj.only_dfj
        return obj

    def reset(self, mol=None):
        self.with_df.reset(mol)
        return super().reset(mol)

    def get_j(self, mol=None, dm=None, hermi=1, omega=None):
        return self.get_jk(mol, dm, hermi, with_j=True, with_k=False, omega=omega)[0]

    def get_k(self, mol=None, dm=None, hermi=1,
              omega=None, lr_factor=None, sr_factor=None):
        if mol is None:
            mol = self.mol
        omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

        range_separated_mode = getattr(self, 'range_separated_mode', 'mix_outside_kernel')
        if range_separated_mode == 'mix_inside_kernel':
            return self.get_jk(mol, dm, hermi, False, True, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[1]
        else:
            assert range_separated_mode == 'mix_outside_kernel'

        if sr_factor == 0:
            # Only LR
            vk = self.get_jk(mol, dm, hermi, False, True, omega=omega)[1]
            vk *= lr_factor
            return vk

        vk = self.get_jk(mol, dm, hermi, False, True)[1]

        if sr_factor != 1:
            vk *= sr_factor

        if lr_factor != sr_factor:
            vklr = self.get_jk(mol, dm, hermi, False, True, omega=abs(omega))[1]
            vklr *= lr_factor - sr_factor
            vk += vklr
        return vk

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True,
               omega=None, lr_factor=None, sr_factor=None):
        if mol is None: mol = self.mol
        if dm is None: dm = self.make_rdm1()

        if isinstance(self, ghf.GHF):
            nao = mol.nao
            if with_k and not self.only_dfj:
                factor_l, factor_r = factorize_dm(dm, hermi)
                if factor_r is None:
                    # Occupied spinors represent D = C_occ @ C_occ.conj().T.
                    factor_r = factor_l.conj()
                n2c, nocc = factor_l.shape[-2:]
                nao = n2c // 2
                factor_l = factor_l.reshape(-1, n2c, nocc)
                factor_r = factor_r.reshape(-1, n2c, nocc)
                la = factor_l[:,:nao]
                lb = factor_l[:,nao:]
                ra = factor_r[:,:nao]
                rb = factor_r[:,nao:]
                is_real = dm.dtype == cp.float64
                if dm.ndim == 2:
                    n_dm = 1
                else:
                    n_dm = len(dm)

            def get_jk_spin_free(mf, mol, dm, hermi, with_j=True, with_k=True,
                                 omega=None, lr_factor=None, sr_factor=None):
                vj = vk = None
                if with_j:
                    vj = mf.with_df.get_jk(dm, hermi, with_k=False)[0]

                if not with_k:
                    return vj, vk

                if self.only_dfj:
                    vk = hf.SCF.get_k(self, mol, dm, hermi, omega=omega,
                                      lr_factor=lr_factor, sr_factor=sr_factor)
                    return vj, vk

                if is_real:
                    # leading dimension of dm corresponds to aa,bb,ab,ba
                    factor_l = cp.vstack([la, lb, la, lb])
                    factor_r = cp.vstack([ra, rb, rb, ra])
                else:
                    # leading dimension of dm corresponds to
                    # aaR,bbR,abR,baR,aaI,bbI,abI,baI
                    factor_l = cp.stack([
                        la.real, la.imag, # laR*raR - laI*raI
                        lb.real, lb.imag, # lbR*rbR - lbI*rbI
                        la.real, la.imag, # laR*rbR - laI*rbI
                        lb.real, lb.imag, # lbR*raR - lbI*raI
                        la.real, la.imag, # laR*raI + laI*raR
                        lb.real, lb.imag, # lbR*rbI + lbI*rbR
                        la.real, la.imag, # laR*rbI + laI*rbR
                        lb.real, lb.imag, # lbR*raI + lbI*raR
                    ]).reshape(8,2, n_dm,nao,nocc).transpose(0,2,3,1,4).reshape(8*n_dm, nao, 2*nocc)
                    factor_r = cp.stack([
                        ra.real, -ra.imag,
                        rb.real, -rb.imag,
                        rb.real, -rb.imag,
                        ra.real, -ra.imag,
                        ra.imag, ra.real,
                        rb.imag, rb.real,
                        rb.imag, rb.real,
                        ra.imag, ra.real,
                    ]).reshape(8,2, n_dm,nao,nocc).transpose(0,2,3,1,4).reshape(8*n_dm, nao, 2*nocc)
                dm = tag_array(dm, factor_l=factor_l, factor_r=factor_r)
                vk = self.with_df.get_jk(dm, hermi=0, with_j=False, omega=omega,
                                         lr_factor=lr_factor, sr_factor=sr_factor)[1]
                return vj, vk

            vj, vk = ghf._get_jk(self, mol, dm, hermi, with_j, with_k,
                                 jkbuild=get_jk_spin_free, omega=omega,
                                 lr_factor=lr_factor, sr_factor=sr_factor)
            symmetrize = getattr(dm, 'symmetrize', 0)
            if with_k and not self.only_dfj and symmetrize:
                # Hermitian conjugation also swaps the alpha-beta blocks.
                # Symmetrize the assembled spinor K, not each AO block.
                shape = vk.shape
                vk = transpose_sum(vk.reshape(-1, shape[-1], shape[-1]),
                                   hermi=symmetrize).reshape(shape)
            return vj, vk

        vj = vk = None
        if self.only_dfj:
            if with_j:
                vj = self.with_df.get_jk(dm, hermi, with_k=False, omega=omega,
                                         lr_factor=lr_factor, sr_factor=sr_factor)[0]
            if with_k:
                vk = hf.SCF.get_k(self, mol, dm, hermi, omega=omega,
                                  lr_factor=lr_factor, sr_factor=sr_factor)
        else:
            # Full DF mode (DF J + DF K)
            vj, vk = self.with_df.get_jk(dm, hermi, with_j, with_k, omega=omega,
                                         lr_factor=lr_factor, sr_factor=sr_factor)
        return vj, vk

    def Gradients(self):
        if self.istype('_Solvation'):
            raise NotImplementedError(
                'Gradients of solvent are not computed. '
                'Solvent must be applied after density fitting method, e.g.\n'
                'mf = mol.RKS().to_gpu().density_fit().PCM()')
        from gpu4pyscf.dft import ucdft
        if isinstance(self, ucdft.CDFT_UKS):
            from gpu4pyscf.df.grad import ucdft as ucdft_grad
            return ucdft_grad.Gradients(self)
        if isinstance(self, rks.RKS):
            from gpu4pyscf.df.grad import rks as rks_grad
            return rks_grad.Gradients(self)
        if isinstance(self, hf.RHF):
            from gpu4pyscf.df.grad import rhf as rhf_grad
            return rhf_grad.Gradients(self)
        if isinstance(self, uks.UKS):
            from gpu4pyscf.df.grad import uks as uks_grad
            return uks_grad.Gradients(self)
        if isinstance(self, uhf.UHF):
            from gpu4pyscf.df.grad import uhf as uhf_grad
            return uhf_grad.Gradients(self)
        raise NotImplementedError()

    def Hessian(self):
        if self.istype('_Solvation'):
            raise NotImplementedError(
                'Hessian of solvent are not computed. '
                'Solvent must be applied after density fitting method, e.g.\n'
                'mf = mol.RKS().to_gpu().density_fit().PCM()')
        from gpu4pyscf.dft.rks import KohnShamDFT
        if isinstance(self, hf.RHF):
            if isinstance(self, KohnShamDFT):
                from gpu4pyscf.df.hessian import rks as rks_hess
                return rks_hess.Hessian(self)
            else:
                from gpu4pyscf.df.hessian import rhf as rhf_hess
                return rhf_hess.Hessian(self)
        elif isinstance(self, uhf.UHF):
            if isinstance(self, KohnShamDFT):
                from gpu4pyscf.df.hessian import uks as uks_hess
                return uks_hess.Hessian(self)
            else:
                from gpu4pyscf.df.hessian import uhf as uhf_hess
                return uhf_hess.Hessian(self)
        else:
            raise NotImplementedError

    @property
    def auxbasis(self):
        return getattr(self.with_df, 'auxbasis', None)

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        '''
        effective potential
        '''
        if mol is None: mol = self.mol
        if dm is None: dm = self.make_rdm1()
        assert self.only_dfj or not self.direct_scf
        log = logger.new_logger(self)

        if isinstance(self, rohf.ROHF):
            dm = rohf._to_uhf_dm(dm)

        use_inc = bool(
            self.only_dfj and self.direct_scf and
            not isinstance(self, (rohf.ROHF, ghf.GHF)) and
            dm_last is not None and
            getattr(vhf_last, 'vj', None) is not None
        )
        store_inc = bool(
            self.only_dfj and self.direct_scf and
            not isinstance(self, (rohf.ROHF, ghf.GHF))
        )

        # for DFT
        if isinstance(self, rks.KohnShamDFT):
            t0 = log.init_timer()
            ni = self._numint
            vj_tag = None
            if isinstance(self, (uhf.UHF, rohf.ROHF)): # UKS
                if self.grids.coords is None:
                    rks.initialize_grids(self, mol, dm[0]+dm[1])
                n, exc, vxc = ni.nr_uks(mol, self.grids, self.xc, dm)
                exx = enlc = 0
                log.debug('nelec by numeric integration = %s', n)
                if self.do_nlc():
                    if ni.libxc.is_nlc(self.xc):
                        xc = self.xc
                    else:
                        assert ni.libxc.is_nlc(self.nlc)
                        xc = self.nlc
                    n, enlc, vnlc = ni.nr_nlc_vxc(mol, self.nlcgrids, xc, dm)
                    exc += enlc
                    vxc += vnlc
                    log.debug('nelec with nlc grids = %s', n)
                t0 = log.timer('vxc', *t0)

                _dm_in = dm
                dm_orig = dm = cupy.asarray(dm)
                if hasattr(_dm_in, 'mo_coeff'):
                    dm_orig = dm = tag_array(dm, mo_coeff=_dm_in.mo_coeff, mo_occ=_dm_in.mo_occ)
                elif hasattr(_dm_in, 'factor_l'):
                    dm_orig = dm = tag_array(dm, factor_l=_dm_in.factor_l, factor_r=_dm_in.factor_r)
                if use_inc:
                    dm_last_arr = asarray(dm_last)
                    dm_eval = dm - dm_last_arr
                else:
                    dm_last_arr = None
                    dm_eval = dm

                if not ni.libxc.is_hybrid_xc(self.xc):
                    vj = self.get_j(mol, dm_eval[0]+dm_eval[1], hermi)
                    vhf = vj
                    ecoul = uhf._trace_ecoul(vj, dm_eval, dm_last_arr, vhf_last) if use_inc else float(cupy.einsum('sij,ji->', dm_orig, vj).real.get()) * .5
                    if use_inc:
                        vhf = vhf + asarray(vhf_last.vj)
                    vxc += vhf
                    if store_inc:
                        vj_tag = vhf
                else:
                    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(self.xc, spin=mol.spin)

                    if omega != 0:
                        range_separated_mode = getattr(self, 'range_separated_mode', 'mix_outside_kernel')
                        if range_separated_mode == 'mix_outside_kernel':
                            vj, vk = self.get_jk(mol, dm_eval, hermi)
                            vk *= hyb
                            vklr = self.get_k(mol, dm_eval, hermi, omega=omega)
                            vklr *= (alpha - hyb)
                            vk += vklr
                        elif range_separated_mode == 'mix_inside_kernel':
                            vj = self.get_j(mol, dm_eval[0]+dm_eval[1], hermi)
                            vk = self.get_k(mol, dm_eval, hermi, omega=omega, lr_factor=alpha, sr_factor=hyb)
                        else:
                            raise ValueError(f'range_separated_mode = {range_separated_mode} is not supported')
                    else: # omega == 0
                        vj, vk = self.get_jk(mol, dm_eval, hermi)
                        vk *= hyb
                    if vj.ndim == 3:
                        vj = vj[0] + vj[1]
                    ecoul = uhf._trace_ecoul(vj, dm_eval, dm_last_arr, vhf_last) if use_inc else float(cupy.einsum('sij,ji->', dm_orig, vj).real.get()) * .5
                    vhf = vj - vk
                    if use_inc:
                        vhf += asarray(vhf_last.vj)
                    vxc += vhf
                    exx = float(cupy.einsum('sij,sji->', dm_orig, vhf).real.get()) * .5 - ecoul
                    exc += exx
                    if store_inc:
                        vj_tag = vhf

            elif isinstance(self, hf.RHF):
                rks.initialize_grids(self, mol, dm)
                n, exc, vxc = ni.nr_rks(mol, self.grids, self.xc, dm)
                exx = enlc = 0
                log.debug('nelec by numeric integration = %s', n)
                if self.do_nlc():
                    if ni.libxc.is_nlc(self.xc):
                        xc = self.xc
                    else:
                        assert ni.libxc.is_nlc(self.nlc)
                        xc = self.nlc
                    n, enlc, vnlc = ni.nr_nlc_vxc(mol, self.nlcgrids, xc, dm)
                    exc += enlc
                    vxc += vnlc
                    log.debug('nelec with nlc grids = %s', n)
                t0 = log.timer('vxc', *t0)

                _dm_in = dm
                dm_orig = dm = cupy.asarray(dm)
                if hasattr(_dm_in, 'mo_coeff'):
                    dm_orig = dm = tag_array(dm, mo_coeff=_dm_in.mo_coeff, mo_occ=_dm_in.mo_occ)
                    if hasattr(_dm_in, '_closed_shell'):
                        dm._closed_shell = _dm_in._closed_shell
                elif hasattr(_dm_in, 'factor_l'):
                    dm_orig = dm = tag_array(dm, factor_l=_dm_in.factor_l, factor_r=_dm_in.factor_r)
                if use_inc:
                    dm_last_arr = asarray(dm_last)
                    dm_eval = dm - dm_last_arr
                else:
                    dm_last_arr = None
                    dm_eval = dm

                if not ni.libxc.is_hybrid_xc(self.xc):
                    vj = self.get_j(mol, dm_eval, hermi)
                    vhf = vj
                    ecoul = hf._trace_ecoul(vj, dm_eval, dm_last_arr, vhf_last) if use_inc else float(cupy.einsum('ij,ji->', dm_orig, vj).real.get()) * .5
                    if use_inc:
                        vhf = vhf + asarray(vhf_last.vj)
                    vxc += vhf
                    if store_inc:
                        vj_tag = vhf
                else:
                    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(self.xc, spin=mol.spin)

                    if omega != 0:
                        range_separated_mode = getattr(self, 'range_separated_mode', 'mix_outside_kernel')
                        if range_separated_mode == 'mix_outside_kernel':
                            vj, vk = self.get_jk(mol, dm_eval, hermi)
                            vk *= hyb
                            vklr = self.get_k(mol, dm_eval, hermi, omega=abs(omega))
                            vklr *= (alpha - hyb)
                            vk += vklr
                        elif range_separated_mode == 'mix_inside_kernel':
                            vj = self.get_j(mol, dm_eval, hermi)
                            vk = self.get_k(mol, dm_eval, hermi, omega=omega, lr_factor=alpha, sr_factor=hyb)
                        else:
                            raise ValueError(f'range_separated_mode = {range_separated_mode} is not supported')
                    else: # omega == 0
                        vj, vk = self.get_jk(mol, dm_eval, hermi)
                        vk *= hyb
                    energy = getattr(self, '_restricted_energy', None)
                    if energy is not None and not store_inc:
                        result = energy.assemble(_dm_in, vj, vk, vxc, exc, enlc)
                        if result is not None:
                            return result
                    ecoul = hf._trace_ecoul(vj, dm_eval, dm_last_arr, vhf_last) if use_inc else float(cupy.einsum('ij,ji->', dm_orig, vj).real.get()) * .5
                    vhf = vj - vk * .5
                    if use_inc:
                        vhf += asarray(vhf_last.vj)
                    vxc += vhf
                    exx = float(cupy.einsum('ij,ji->', dm_orig, vhf).real.get()) * .5 - ecoul
                    exc += exx
                    if store_inc:
                        vj_tag = vhf
            elif isinstance(self, ghf.GHF):
                exx = enlc = 0
                if hermi == 2:  # because rho = 0
                    n, exc, vxc = 0, 0, 0
                else:
                    max_memory = self.max_memory - lib.current_memory()[0]
                    if self.grids.coords is None:
                        rks.initialize_grids(self, mol, dm)
                    n, exc, vxc = ni.get_vxc(mol, self.grids, self.xc, dm,
                                             hermi=hermi, max_memory=max_memory)
                    log.debug('nelec by numeric integration = %s', n)
                    t0 = log.timer('vxc', *t0)
                    
                    if self.do_nlc():
                        if ni.libxc.is_nlc(self.xc):
                            xc = self.xc
                        else:
                            assert ni.libxc.is_nlc(self.nlc)
                            xc = self.nlc
                        n_nlc, enlc, vnlc = ni.nr_nlc_vxc(mol, self.nlcgrids, xc, dm,
                                                      hermi=hermi, max_memory=max_memory)
                        exc += enlc
                        vxc += vnlc
                        log.debug('nelec with nlc grids = %s', n_nlc)

                if not ni.libxc.is_hybrid_xc(self.xc):
                    vk = None
                    vj = self.get_j(mol, dm, hermi)
                    vxc += vj
                else:
                    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(self.xc, spin=mol.spin)
                    range_separated_mode = getattr(self, 'range_separated_mode', 'mix_outside_kernel')

                    if omega == 0:
                        vj, vk = self.get_jk(mol, dm, hermi)
                        vk *= hyb
                    else:
                        if range_separated_mode == 'mix_outside_kernel':
                            if alpha == 0:
                                vj = self.get_j(mol, dm, hermi)
                                vk = self.get_k(mol, dm, hermi, omega=-omega)
                                vk *= hyb
                            elif hyb == 0:
                                vj = self.get_j(mol, dm, hermi)
                                vk = self.get_k(mol, dm, hermi, omega=omega)
                                vk *= alpha
                            else:
                                vj, vk = self.get_jk(mol, dm, hermi)
                                vk *= hyb
                                vklr = self.get_k(mol, dm, hermi, omega=omega)
                                vklr *= (alpha - hyb)
                                vk += vklr
                        elif range_separated_mode == 'mix_inside_kernel':
                            vj = self.get_j(mol, dm, hermi)
                            vk = self.get_k(mol, dm, hermi, omega=omega, lr_factor=alpha, sr_factor=hyb)
                        else:
                            raise ValueError(f'range_separated_mode = {range_separated_mode} is not supported')
                    vxc += vj - vk
                    exx = -float(cupy.einsum('ij,ji->', dm, vk).real.get()) * .5
                    exc += exx
                ecoul = cupy.einsum('ij,ji->', dm, vj).real * .5
            else:
                raise NotImplementedError("DF only supports R/U/RO KS.")
            t0 = log.timer('veff', *t0)
            if vj_tag is not None:
                return tag_array(vxc, ecoul=ecoul, exc=exc, exx=exx, enlc=enlc, vj=vj_tag)
            return tag_array(vxc, ecoul=ecoul, exc=exc, exx=exx, enlc=enlc)

        if isinstance(self, (uhf.UHF, rohf.ROHF)):
            dm_eval = cupy.asarray(dm)
            dm_last_arr = None
            if use_inc:
                dm_last_arr = asarray(dm_last)
                dm_eval = dm_eval - dm_last_arr
            vj, vk = self.get_jk(mol, dm_eval, hermi=hermi)
            vj = vj[0] + vj[1]
            vhf = vj - vk
            ecoul = uhf._trace_ecoul(vj, dm_eval, dm_last_arr, vhf_last) if use_inc else float(cp.einsum('sij,ji->', dm, vj).real.get()) * .5
            if use_inc:
                vhf += asarray(vhf_last.vj)
            if store_inc:
                return tag_array(vhf, ecoul=ecoul, vj=vhf)
            return tag_array(vhf, ecoul=ecoul)
        elif isinstance(self, hf.RHF):
            dm_eval = cupy.asarray(dm)
            dm_last_arr = None
            if use_inc:
                dm_last_arr = asarray(dm_last)
                dm_eval = dm_eval - dm_last_arr
            vj, vk = self.get_jk(mol, dm_eval, hermi=hermi)
            vhf = vj - vk * .5
            ecoul = hf._trace_ecoul(vj, dm_eval, dm_last_arr, vhf_last) if use_inc else float(cp.einsum('ij,ji->', dm, vj).real.get()) * .5
            if use_inc:
                vhf += asarray(vhf_last.vj)
            if store_inc:
                return tag_array(vhf, ecoul=ecoul, vj=vhf)
            return tag_array(vhf, ecoul=ecoul)
        elif isinstance(self, ghf.GHF): # GHF branch
            vj, vk = self.get_jk(mol, dm, hermi=hermi)
            vhf = vj - vk
            ecoul = float(cp.einsum('ij,ji->', dm, vj).real.get()) * .5
            return tag_array(vhf, ecoul=ecoul)
        else:
            raise NotImplementedError("DF only supports R/U/RO/G HF.")

    def to_cpu(self):
        obj = self.undo_df().to_cpu().density_fit()
        obj = utils.to_cpu(self, obj)
        if hasattr(self, 'collinear'):
            obj.collinear = self.collinear
        if hasattr(self, 'spin_samples'):
            obj.spin_samples = self.spin_samples
        return obj

def get_jk(dfobj, dms, hermi=0, with_j=True, with_k=True,
           omega=None, lr_factor=None, sr_factor=None):
    '''
    get jk with density fitting
    '''
    log = logger.new_logger(dfobj.mol, dfobj.verbose)
    t1 = t0 = log.init_timer()
    if dfobj._cderi is None:
        log.debug('Build CDERI ...')
        dfobj.build(omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
        t1 = log.timer_debug1('init jk', *t0)

    out_cupy = isinstance(dms, cp.ndarray)
    dm_factor_l, dm_factor_r = factorize_dm(dms, hermi)
    symmetrize = getattr(dms, 'symmetrize', 0)

    nspin = 1
    if dm_factor_l.ndim == 4: # for UHF-TDDFT and UHF-hessian
        assert dms.ndim == 4
        nspin = 2

    if dm_factor_r is None:
        dm_factor_mode = 0
    elif dm_factor_l.ndim == dm_factor_r.ndim:
        dm_factor_mode = 1
    elif dm_factor_l.ndim < dm_factor_r.ndim:
        dm_factor_mode = 2
    else: # dm_factor_l.ndim > dm_factor_r.ndim:
        dm_factor_mode = 3

    nao, nocc = dm_factor_l.shape[-2:]
    dms_3d = cp.asarray(dms).reshape(-1,nao,nao)
    n_dm = dms_3d.shape[0] // nspin

    if nocc == 0:
        # dms equals to 0. vj and vk must be all zeros.
        return dms, dms

    if with_j:
        pair_addresses, diags = dfobj._cderi_idx
        rows, cols = divmod(cp.asarray(pair_addresses), nao)
        dm_sparse = dms_3d[:,rows,cols]
        if hermi == 0:
            dm_sparse += dms_3d[:,cols,rows]
        else:
            dm_sparse *= 2
        dm_sparse[:,diags] *= .5

    _is_sycl_multi = (
        getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
        multi_gpu.num_devices > 1
    )
    cderi_dt0 = numpy.dtype(getattr(dfobj, 'cderi_compute_dtype', None) or (
        numpy.float64 if dfobj._cderi[0].dtype == numpy.int16 else dfobj._cderi[0].dtype))
    # occ-RI-K multiplies by C_o twice (B^T C_o and Q W^T); keep it FP64-only so
    # near-linear-dependent bases never amplify FP32 rounding by kappa(C_o)^2.
    action = getattr(dfobj, '_occupied_k', None)
    if not (with_k and not with_j and hermi == 1 and nspin == 1
            and (n_dm == 1 or (n_dm == 2 and cderi_dt0 == numpy.float64))
            and multi_gpu.num_devices == 1 and dm_factor_mode == 0
            and symmetrize == 0 and hasattr(dms, 'mo_coeff') and hasattr(dms, 'mo_occ')):
        action = None
    _use_occ_ri_k = (
        with_k and not with_j and
        (getattr(dfobj, 'occ_ri_k', False) or
         (action is not None and action.reference is not None)) and
        cderi_dt0 == numpy.float64 and
        dm_factor_mode == 0 and
        nspin == 1 and n_dm in (1, 2) and
        symmetrize == 0 and
        hasattr(dms, 'mo_occ')
    )
    dm_factor_l_host = dm_factor_l.get() if _is_sycl_multi else None
    dm_factor_r_host = (
        dm_factor_r.get() if (_is_sycl_multi and dm_factor_r is not None) else None
    )
    if _is_sycl_multi and with_k and cderi_dt0 == numpy.float32:
        dm_factor_l_host = numpy.ascontiguousarray(dm_factor_l_host, dtype=numpy.float32)
        if dm_factor_r_host is not None:
            dm_factor_r_host = numpy.ascontiguousarray(dm_factor_r_host, dtype=numpy.float32)
    dm_sparse_host = dm_sparse.get() if (_is_sycl_multi and with_j) else None

    def contract_once():
        dev_id = cp.cuda.Device().id
        # Cross-device copies require C- or F-contiguous factors; staging once
        # on host for SYCL multi-tile prevents Device d from syncing Device 0.
        factor_l = cp.asarray(
            dm_factor_l_host if dm_factor_l_host is not None else dm_factor_l,
            order='A').reshape(nspin,-1,nao,nocc)
        factor_r = dm_factor_r
        if factor_r is not None:
            factor_r = cp.asarray(
                dm_factor_r_host if dm_factor_r_host is not None else factor_r,
                order='A').reshape(nspin,-1,nao,nocc)

        vj = vk = None
        if with_j:
            _dm_sparse = cp.asarray(
                dm_sparse_host if dm_sparse_host is not None else dm_sparse)
            vj = cp.zeros_like(_dm_sparse)

        _raw_dt = dfobj._cderi[dev_id].dtype
        cderi_dt = numpy.dtype(getattr(dfobj, 'cderi_compute_dtype', None) or (
            numpy.float64 if _raw_dt == numpy.int16 else _raw_dt))
        _use_split_bf16 = (
            with_k and
            cderi_dt == numpy.float32 and
            _raw_dt in (numpy.float32, numpy.int16) and
            isinstance(dfobj._cderi[dev_id], cp.ndarray) and
            dm_factor_mode == 0 and
            nocc <= max(64, nao // 3) and
            not _use_occ_ri_k and
            getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
            (os.environ.get('GPU4PYSCF_K_SPLIT_BF16', '0') == '1' or
             getattr(dfobj, '_prefer_sbf16_k', False))
        )
        _use_split_fp16 = (
            not _use_split_bf16 and
            with_k and
            cderi_dt == numpy.float32 and
            _raw_dt in (numpy.float32, numpy.int16) and
            isinstance(dfobj._cderi[dev_id], cp.ndarray) and
            dm_factor_mode == 0 and
            nocc <= max(64, nao // 3) and
            not _use_occ_ri_k and
            getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
            os.environ.get('GPU4PYSCF_K_SPLIT_FP16', '1') == '1'
        )
        _use_split_tf32 = (
            not _use_split_bf16 and
            not _use_split_fp16 and
            with_k and
            cderi_dt == numpy.float32 and
            _raw_dt in (numpy.float32, numpy.int16) and
            isinstance(dfobj._cderi[dev_id], cp.ndarray) and
            dm_factor_mode == 0 and
            nocc <= max(64, nao // 3) and
            not _use_occ_ri_k and
            getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
            os.environ.get('GPU4PYSCF_K_SPLIT_TF32', '1') == '1'
        )
        # Reuse cached DF.loop unpack blksize on this device so work_full is
        # never reallocated when cached buffers lower reported free HBM.
        _use_u16_pair = (_use_split_bf16 or _use_split_fp16)
        _max_blk = 64 if (_use_u16_pair or _use_split_tf32) else 128
        sparse = None
        if _use_split_fp16 and getattr(dfobj, '_fixed_geometry', False) and nao >= 704:
            if nao >= 2048:
                _max_blk = 32
            # Packing pays off when enough occupied orbitals share the
            # screened AO pairs. Leave the smaller dense builds unchanged.
            direct = _raw_dt == numpy.float32 and nao < 2048 and nocc >= 56
            quantized = _raw_dt == numpy.int16 and nao >= 2048
            if (multi_gpu.num_devices == 1 and not with_j and hermi == 1
                    and nspin == n_dm == 1 and (quantized or direct)
                    and not hasattr(dms, 'symmetrize')):
                from gpu4pyscf.df._sparse_exchange import Exchange
                sparse = Exchange.plan(dfobj, nao, nocc, get_avail_mem(exclude_memory_pool=True))
        _loop_entry = getattr(dfobj, '_loop_work_fp16_by_dev' if _use_u16_pair else '_loop_work_by_dev', None)
        if _loop_entry is not None and dev_id in _loop_entry and (_use_u16_pair or _loop_entry[dev_id][0].dtype == cderi_dt):
            blksize = min(_loop_entry[dev_id][0].shape[2], _max_blk)
        else:
            blksize = min(dfobj.get_blksize(mem_fraction=0.30 if (_use_u16_pair or _use_split_tf32) else 0.35), _max_blk)
        if sparse is not None:
            blksize = sparse.block
        reference = update = None
        if (_use_occ_ri_k and getattr(action, 'incremental', False) and n_dm == 1
                and cderi_dt == numpy.float64 and _raw_dt == numpy.float32
                and getattr(dfobj, '_fixed_geometry', False) and blksize >= 64):
            from gpu4pyscf.df._sparse_exchange import ProjectionReference
            if action.projection is not None:
                update = action.projection.update(dfobj, factor_l[0, 0])
            elif not getattr(dfobj, '_capture_occupied_fit', False):
                reference = ProjectionReference.plan(
                    dfobj, factor_l[0, 0], get_avail_mem(exclude_memory_pool=True))
            if reference is not None or update is not None:
                blksize = 64
        if with_k:
            if cderi_dt == numpy.float32 and factor_l.dtype != numpy.float32:
                factor_l = factor_l.astype(numpy.float32)
            if cderi_dt == numpy.float32 and factor_r is not None and factor_r.dtype != numpy.float32:
                factor_r = factor_r.astype(numpy.float32)
            if _use_occ_ri_k:
                vk = cupy.zeros((nspin, n_dm, nao, nocc), dtype=cderi_dt)
            else:
                vk = cupy.zeros((nspin, n_dm, nao, nao), dtype=cderi_dt)
            mem_avail = get_avail_mem(exclude_memory_pool=True)
            dm_batch_size = int(mem_avail * 0.6 / (blksize*nao*nocc * cderi_dt.itemsize))
            if dm_factor_mode == 1:
                dm_batch_size = dm_batch_size // 2
            dm_batch_size = max(1, min(dm_batch_size, n_dm))
            assert dm_batch_size > 0
            log.debug1('blksize=%d, dm_batch_size=%d', blksize, dm_batch_size)

            if dm_factor_mode == 0:
                buf_rows = dm_batch_size
            elif dm_factor_mode == 1:
                buf_rows = 2 * dm_batch_size
            else:
                buf_rows = dm_batch_size + 1
            buf_shape = (buf_rows, blksize * nao * nocc)
            # Reuse per-device scratch buffer across SCF cycles so multi-GB
            # allocations are not repeatedly created and deferred-freed.
            buf_cache = getattr(dfobj, '_jk_buf_by_dev', None)
            if buf_cache is None:
                buf_cache = dfobj._jk_buf_by_dev = {}
            cached_buf = buf_cache.get(dev_id)
            if (cached_buf is None or cached_buf.dtype != cderi_dt or
                    cached_buf.size < buf_rows * blksize * nao * nocc):
                cached_buf = cp.empty(buf_shape, dtype=cderi_dt)
                buf_cache[dev_id] = cached_buf
            buf = ndarray(buf_shape, dtype=cderi_dt, buffer=cached_buf)
            if dm_factor_mode >= 2:
                buf1 = buf[-1]
            m_occ_buf = None
            if _use_occ_ri_k:
                m_cache = getattr(dfobj, '_occ_rik_buf_by_dev', None)
                if m_cache is None:
                    m_cache = dfobj._occ_rik_buf_by_dev = {}
                m_need = blksize * nocc * nocc
                m_cached = m_cache.get(dev_id)
                if m_cached is None or m_cached.dtype != cderi_dt or m_cached.size < m_need:
                    m_cached = cp.empty(m_need, dtype=cderi_dt)
                    m_cache[dev_id] = m_cached
                m_occ_buf = m_cached

        # A near-converged RKS exchange build already forms B_L C_occ.
        # Contract its small occupied projection before forming the Gram matrix.
        # The gradient consumes it only for *identical* occupied factors.
        occupied_fit = fit_work = split_fit = fitted = None
        capture = getattr(dfobj, '_capture_occupied_fit', False)
        field = getattr(dfobj, '_field_exchange', None)
        use_field = (field is not None and field.enabled and not getattr(field, 'disabled', False)
                     and field.reference is not None
                     and sparse is not None and sparse.can_split and not sparse.direct
                     and blksize == sparse.block == 64 and cderi_dt == numpy.float32
                     and update is None and _use_split_fp16 and not _use_occ_ri_k
                     and getattr(dfobj, '_gram_overlap', None) is None
                     and getattr(dfobj, '_exchange_prediction', None) is None
                     and not getattr(dfobj, '_coarse_exchange', False)
                     and os.environ.get('GPU4PYSCF_K_SFP16_SYNC_EACH', '0') != '1')
        if (with_k and (capture or use_field) and
                multi_gpu.num_devices == 1 and dm_factor_mode == 0 and
                (_use_split_fp16 or cderi_dt == numpy.float64) and
                not with_j and hermi == 1 and n_dm == nspin == 1 and
                hasattr(dms, 'mo_coeff') and not hasattr(dms, 'symmetrize')):
            naux = dfobj._cderi[dev_id].shape[0]
            capacity = get_avail_mem(exclude_memory_pool=True)
            # The centered reference is released before the FP64 gradient.
            # Reserve that workspace across both phases and check space for
            # the live FP32 fit separately. No credit for other caches.
            cache = getattr(dfobj, '_centered_gram', None)
            credit = 0
            if (cache is not None and cache.fused and cache.exchange is sparse
                    and cderi_dt == numpy.float32 and _use_split_fp16):
                credit = cache.reference.nbytes
            cache = None
            if (capacity + credit > 16*naux*nocc**2 + 2.e9 and
                    (not credit or capacity > 4*naux*nocc**2 + 5.e9)):
                if use_field:
                    from gpu4pyscf.df._sparse_exchange import FittedExchange
                    fitted = FittedExchange.plan(
                        field, dm_factor_l, naux, nocc, sparse.block_order(naux))
                if fitted is not None:
                    occupied_fit = fitted.fit
                elif capture:
                    try:
                        occupied_fit = cp.empty((naux, nocc, nocc), dtype=cderi_dt)
                    except cp.cuda.memory.OutOfMemoryError:
                        # The force code can rebuild from the original integrals.
                        occupied_fit = None
                occ_start = 0
        _used_syrk = False
        vk_cross = None
        stf32_lo_buf = None
        sfp16_hi_buf = None
        sfp16_lo_buf = None
        fl_hi_lo = None
        _fp16_sc_c = 1.0
        _fp16_sc_fl = {}
        _fp16_sc_r = {}
        _fp16_sync_each = (
            os.environ.get('GPU4PYSCF_K_SFP16_SYNC_EACH', '0') == '1' or
            getattr(dfobj, '_fp16_sync_each_fallback', False)
        )
        # Only complete, single-density, restricted K builds can share a
        # reference. Coarse and row-selected predictors have their own order.
        save_gram = center = aligned = rotation = None
        gram_overlap = getattr(dfobj, '_gram_overlap', None)
        if (gram_overlap is not None and sparse is not None and not sparse.direct
                and _use_split_fp16 and not _fp16_sync_each and nao >= 3072
                and nspin == n_dm == 1 and dm_factor_mode == 0 and not with_j
                and getattr(dfobj, '_exchange_prediction', None) is None
                and not getattr(dfobj, '_coarse_exchange', False)):
            from gpu4pyscf.df._sparse_exchange import CenteredGram
            # factor_l is the reduced-precision GEMM input by this point.
            # Align in FP64 using the occupied factors of the input density.
            orbitals = dm_factor_l.reshape(nao, nocc)
            previous = getattr(dfobj, '_centered_gram', None)
            if previous is None and occupied_fit is None:
                save_gram = CenteredGram.start(
                    dfobj, sparse, orbitals, get_avail_mem(exclude_memory_pool=True))
            elif previous is not None and previous.exchange is sparse:
                aligned, rotation = previous.align(dfobj, orbitals, gram_overlap)
                if rotation is not None:
                    center = previous
        if _use_u16_pair:
            if _use_split_bf16:
                from gpu4pyscf.lib.dpnp_helper import split_to_bf16_pair as _split_u16
            else:
                from gpu4pyscf.lib.dpnp_helper import (
                    split_to_fp16_pair as _split_u16,
                    fp16_pow2_scale as _fp16_pow2_scale,
                    cderi_fp16_scale as _cderi_fp16_scale,
                )
                _fp16_sc_c = _cderi_fp16_scale(dfobj, dev_id)
            vk_cross = cupy.zeros((nspin, n_dm, nao, nao), dtype=numpy.float32)
            sfp16_cache = getattr(dfobj, '_sfp16_rhok_by_dev', None)
            if sfp16_cache is None:
                sfp16_cache = dfobj._sfp16_rhok_by_dev = {}
            if sparse is not None:
                from gpu4pyscf.df._sparse_exchange import GramWorkspace
            need_h = nao * nocc * blksize
            entry_h = sfp16_cache.get(dev_id)
            if entry_h is None or entry_h[0].size < need_h:
                if sparse is not None:
                    entry_h = GramWorkspace.allocate(sparse, need_h)
                else:
                    entry_h = (cp.empty(need_h, dtype=numpy.uint16),
                               cp.empty(need_h, dtype=numpy.uint16))
                sfp16_cache[dev_id] = entry_h
            sfp16_hi_buf, sfp16_lo_buf = entry_h[0], entry_h[1]
            gram_work = None
            if (sparse is not None and occupied_fit is None and _use_split_fp16
                    and not _fp16_sync_each and not with_j and dm_factor_mode == 0
                    and n_dm == nspin == 1):
                gram_work = GramWorkspace.plan(sparse, buf, entry_h)
            fl_hi_lo = {}
            for s in range(nspin):
                for i0 in range(n_dm):
                    fl_c = cp.ascontiguousarray(factor_l[s, i0], dtype=numpy.float32)
                    fl_hi = cp.empty(fl_c.shape, dtype=numpy.uint16)
                    fl_lo = cp.empty(fl_c.shape, dtype=numpy.uint16)
                    if _use_split_bf16:
                        _split_u16(fl_c, fl_hi, fl_lo)
                        _fp16_sc_fl[(s, i0)] = 1.0
                    else:
                        orbital = fl_c if aligned is None else aligned
                        _sf = _fp16_pow2_scale(float(cp.max(cp.abs(orbital))))
                        _split_u16(orbital, fl_hi, fl_lo, pre_scale=_sf)
                        _fp16_sc_fl[(s, i0)] = _sf
                    fl_hi_lo[(s, i0)] = (fl_hi, fl_lo)
        elif _use_split_tf32:
            from gpu4pyscf.lib.dpnp_helper import split_to_tf32_pair as _split_tf32
            vk_cross = cupy.zeros((nspin, n_dm, nao, nao), dtype=numpy.float32)
            stf32_cache = getattr(dfobj, '_stf32_lo_by_dev', None)
            if stf32_cache is None:
                stf32_cache = dfobj._stf32_lo_by_dev = {}
            need_lo = nao * nocc * blksize
            c_lo_cached = stf32_cache.get(dev_id)
            if c_lo_cached is None or c_lo_cached.size < need_lo:
                c_lo_cached = cp.empty(need_lo, dtype=numpy.float32)
                stf32_cache[dev_id] = c_lo_cached
            stf32_lo_buf = c_lo_cached
            fl_hi_lo = {}
            for s in range(nspin):
                for i0 in range(n_dm):
                    fl_c = cp.ascontiguousarray(factor_l[s, i0], dtype=numpy.float32)
                    fl_hi = cp.empty_like(fl_c)
                    fl_lo = cp.empty_like(fl_c)
                    _split_tf32(fl_c, fl_hi, fl_lo)
                    fl_hi_lo[(s, i0)] = (fl_hi, fl_lo)

        centered_pair = None
        if center is not None and occupied_fit is not None:
            split_fit = center.plan_fit(
                fl_hi_lo[0, 0], _fp16_sc_fl[0, 0], buf, occupied_fit)
            if split_fit is not None:
                centered_pair = split_fit.operands[2:4]
        selected = offsets = partial_gram = None
        coarse = False
        if update is not None:
            blocks = update.blocks(dfobj)
        elif sparse is None:
            blocks = dfobj.loop(blksize=blksize, unpack=with_k,
                                unpack_tf32_pair=_use_split_tf32,
                                unpack_fp16_pair=_use_split_fp16,
                                unpack_bf16_pair=_use_split_bf16,
                                fp16_scale=_fp16_sc_c)
        else:
            prediction = getattr(dfobj, '_exchange_prediction', None)
            # Use only the leading products in the first coarse-grid K.
            # A preconditioner can also use leading products for a
            # low-weight suffix. Gradient intermediates need both residuals.
            coarse = (prediction is None and occupied_fit is None
                      and getattr(dfobj, '_coarse_exchange', False)
                      and sparse.supports_coarse())
            if prediction is not None and occupied_fit is None:
                selected = prediction.select(dfobj, blksize, nao, get_avail_mem(exclude_memory_pool=True))
            if selected is None:
                offsets = sparse.block_order(len(dfobj._cderi[dev_id]))
                # The leading block can dominate many of the subsequent
                # FP32 row products. Accumulate the smaller contributions
                # separately and add the eight partial Gram matrices in FP64.
                if (center is None and fitted is None and not sparse.direct and not coarse and
                        32 * nao**2 < get_avail_mem(exclude_memory_pool=True) // 8):
                    partial_gram = cp.zeros((8, nao, nao), dtype=numpy.float32)
            panel_rows = selected
            if coarse and nao >= 3072:
                # This guess does not contribute to the prediction tails.
                # Subsequent full builds and the gradient use every row.
                panel_rows = sparse.coarse_rows(dfobj)
                if panel_rows is not None:
                    offsets = None
        # On the coarse reference only, the small trailing Gram
        # matrices need one product instead of the full split expansion.
        # All convergence-eligible iterations use both residuals.
        tail = None
        if (selected is not None and prediction.state['fine_steps'] == 0
                and _use_split_fp16 and with_k and center is None
                and sparse.supports_coarse()):
            tail = prediction.leading_only
        if update is None and sparse is not None:
            # Preserve both residuals for all non-leading and force paths.
            leading_from = None
            if (with_k and not with_j and _use_split_fp16 and _use_u16_pair and
                    occupied_fit is None and center is None and save_gram is None and
                    blksize == sparse.block):
                leading_from = 0 if coarse else tail
            blocks = sparse.blocks(dfobj, fl_hi_lo[0, 0], _fp16_sc_c, panel_rows,
                                   offsets=offsets, leading_from=leading_from)
        for ib, (cderi, cderi_tril) in enumerate(blocks):
            leading = coarse or (tail is not None and ib * blksize >= tail)
            if selected is not None and ib * blksize == prediction.cut:
                prediction.capture(vk, vk_cross, _used_syrk)
            if with_j:
                auxvec = contract('np,Lp->nL', _dm_sparse, cderi_tril)
                contract('nL,Lp->np', auxvec, cderi_tril, beta=1, out=vj)

            if with_k:
                if _use_u16_pair and isinstance(cderi, tuple):
                    c_hi, c_lo = cderi
                    nL = blksize if sparse is not None else c_hi.shape[2]
                    mkl = cp.cuda.cublas._onemkl()
                    gemm_u16 = mkl.onemkl_bfgemm_f32 if _use_split_bf16 else mkl.onemkl_hgemm_f32
                    inv_lo = 1.0 if _use_split_bf16 else (1.0 / 1024.0)
                    c_hi_p = int(c_hi.data.ptr)
                    c_lo_p = int(c_lo.data.ptr)
                    n_iL = nao * nL
                    k_dim = nL * nocc
                    for s in range(nspin):
                        for i0 in range(n_dm):
                            fl_hi, fl_lo = fl_hi_lo[(s, i0)]
                            fl_hi_p = int(fl_hi.data.ptr)
                            fl_lo_p = int(fl_lo.data.ptr)
                            a1 = 1.0 / (_fp16_sc_c * _fp16_sc_fl[(s, i0)])
                            rhok = ndarray((nao, nL, nocc), dtype=numpy.float32, buffer=buf)
                            r_p = int(rhok.data.ptr)
                            if sparse is not None:
                                rhok = rhok.reshape(nao, nocc, nL)
                            if isinstance(entry_h, tuple):
                                r_hi = ndarray(rhok.shape, dtype=numpy.uint16, buffer=sfp16_hi_buf)
                                r_lo = ndarray(rhok.shape, dtype=numpy.uint16, buffer=sfp16_lo_buf)
                            else:
                                r_hi = sfp16_hi_buf[:rhok.size].reshape(rhok.shape)
                                r_lo = sfp16_lo_buf[:rhok.size].reshape(rhok.shape)
                            pitched = False
                            scale = None
                            if sparse is not None:
                                if sparse.can_split and not _use_split_bf16 and not _fp16_sync_each:
                                    scale = _fp16_sc_r.get((s, i0))
                                if save_gram is not None:
                                    r_hi = save_gram.reference[ib]
                                if center is not None:
                                    keep = occupied_fit is not None and centered_pair is None
                                    if gram_work is not None and center.fused:
                                        pitched = gram_work.project(
                                            a1, center.scale, reference=center.reference[ib])
                                    if not pitched:
                                        center.project(ib, r_hi, r_lo, a1, out=rhok if keep else None,
                                                       pair=centered_pair)
                                elif scale is None:
                                    sparse.contract(rhok, a1, coarse=leading)
                                else:
                                    if (ib == 1 and occupied_fit is not None and not leading
                                            and _use_split_fp16 and nao >= 3072):
                                        from gpu4pyscf.df._sparse_exchange import SplitOccupiedFit
                                        split_fit = SplitOccupiedFit.plan(
                                            (fl_hi, fl_lo), (r_hi, r_lo), rhok, fit_work,
                                            occupied_fit, 1. / (scale * _fp16_sc_fl[s, i0]))
                                    keep = occupied_fit is not None and split_fit is None
                                    if gram_work is not None:
                                        pitched = gram_work.project(
                                            a1, scale, leading=leading,
                                            saved=r_hi if save_gram is not None else None)
                                    if not pitched:
                                        sparse.contract_split(
                                            r_hi, None if leading else r_lo, a1, scale,
                                            out=rhok if keep else None)
                                if occupied_fit is not None:
                                    # Gradients need the original auxiliary order.
                                    start = offsets[ib]
                                    stop = start + len(cderi_tril)
                                    if split_fit is not None:
                                        hi, lo = centered_pair or (r_hi, r_lo)
                                        split_fit.apply(hi, lo, start, stop)
                                    else:
                                        from gpu4pyscf.df._sparse_exchange import project_occupied
                                        fit_work = project_occupied(
                                            rhok, fl_c, occupied_fit[start:stop], fit_work)
                                    occ_start += len(cderi_tril)
                            else:
                                gemm_u16(0, 1, nocc, n_iL, nao, a1, fl_hi_p, nocc, c_hi_p, n_iL, 0.0, r_p, nocc)
                                gemm_u16(0, 1, nocc, n_iL, nao, a1 * inv_lo, fl_lo_p, nocc, c_hi_p, n_iL, 1.0, r_p, nocc)
                                gemm_u16(0, 1, nocc, n_iL, nao, a1 * inv_lo, fl_hi_p, nocc, c_lo_p, n_iL, 1.0, r_p, nocc)
                                if occupied_fit is not None:
                                    contract('iLk,il->Lkl', rhok, fl_c,
                                             out=occupied_fit[occ_start:occ_start+nL])
                                    occ_start += nL
                            stride = gram_work.stride if pitched else k_dim
                            r_hi_p = gram_work.high if pitched else int(r_hi.data.ptr)
                            r_lo_p = gram_work.low if pitched else int(r_lo.data.ptr)
                            if center is not None:
                                # The kernel scales the difference by an extra 64.
                                weight = 1. / (64. * center.scale**2)
                                err = gemm_u16(1, 0, nao, nao, k_dim, weight,
                                               r_lo_p, stride, r_hi_p, stride,
                                               1., int(vk_cross[s, i0].data.ptr), nao)
                                if err:
                                    raise RuntimeError('SYCL exchange Gram update failed')
                                continue
                            if _use_split_bf16:
                                _split_u16(rhok, r_hi, r_lo)
                                a2 = 1.0
                            elif scale is not None:
                                a2 = 1.0 / (scale * scale)
                            else:
                                _sr = None if _fp16_sync_each else _fp16_sc_r.get((s, i0))
                                if _sr is None:
                                    # Probe block 0 once with target=1024 (64x headroom below FP16 max
                                    # 65504) to avoid 100+ per-block GPU->CPU host syncs per SCF cycle.
                                    _sr = _fp16_pow2_scale(
                                        float(cp.max(cp.abs(rhok))),
                                        target=2048.0 if _fp16_sync_each else 1024.0,
                                    )
                                    if not _fp16_sync_each:
                                        _fp16_sc_r[(s, i0)] = _sr
                                _split_u16(rhok, r_hi, r_lo, pre_scale=_sr)
                                a2 = 1.0 / (_sr * _sr)
                            if fitted is not None:
                                fitted.add(r_hi, r_lo, start, stop, _fp16_sc_r[s, i0])
                                continue
                            vk_p = int(vk[s, i0].data.ptr)
                            vkc_p = int(vk_cross[s, i0].data.ptr)
                            # Bound the FP32 reduction length as in a 32-auxiliary
                            # dense block. A single long high product adds SCF noise.
                            if partial_gram is not None:
                                index = 0 if ib == 0 else 1 + (ib - 1) % 7
                                vk_p = int(partial_gram[index].data.ptr)
                            step = k_dim // 2 if sparse is not None else k_dim
                            for start in range(0, k_dim, step):
                                src = r_hi_p + 2 * start
                                if sparse is not None and nao >= 3072:
                                    sparse.add_gram(gemm_u16, src, vk_p, stride, step, a2)
                                    _used_syrk = True
                                else:
                                    gemm_u16(1, 0, nao, nao, step, a2, src, k_dim, src, k_dim, 1.0, vk_p, nao)
                            if not leading:
                                gemm_u16(1, 0, nao, nao, k_dim, a2 * inv_lo, r_lo_p, stride, r_hi_p, stride, 1.0, vkc_p, nao)
                    rhok = None
                    continue
                if _use_split_tf32 and isinstance(cderi, tuple):
                    c_hi, c_lo = cderi
                    nL = c_hi.shape[2]
                    mkl = cp.cuda.cublas._onemkl()
                    c_hi_p = int(c_hi.data.ptr)
                    c_lo_p = int(c_lo.data.ptr)
                    n_iL = nao * nL
                    k_dim = nL * nocc
                    for s in range(nspin):
                        for i0 in range(n_dm):
                            fl_hi, fl_lo = fl_hi_lo[(s, i0)]
                            fl_hi_p = int(fl_hi.data.ptr)
                            fl_lo_p = int(fl_lo.data.ptr)
                            rhok = ndarray((nao, nL, nocc), dtype=numpy.float32, buffer=buf)
                            r_p = int(rhok.data.ptr)
                            mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fl_hi_p, nocc, c_hi_p, n_iL, 0.0, r_p, nocc, 1)
                            mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fl_lo_p, nocc, c_hi_p, n_iL, 1.0, r_p, nocc, 1)
                            mkl.onemkl_sgemm(0, 1, nocc, n_iL, nao, 1.0, fl_hi_p, nocc, c_lo_p, n_iL, 1.0, r_p, nocc, 1)
                            r_lo = ndarray(rhok.shape, dtype=numpy.float32, buffer=stf32_lo_buf)
                            _split_tf32(rhok, rhok, r_lo)
                            r_lo_p = int(r_lo.data.ptr)
                            vk_p = int(vk[s, i0].data.ptr)
                            vkc_p = int(vk_cross[s, i0].data.ptr)
                            mkl.onemkl_sgemm(1, 0, nao, nao, k_dim, 1.0, r_p, k_dim, r_p, k_dim, 1.0, vk_p, nao, 1)
                            mkl.onemkl_sgemm(1, 0, nao, nao, k_dim, 1.0, r_lo_p, k_dim, r_p, k_dim, 1.0, vkc_p, nao, 1)
                    rhok = None
                    continue
                nL = len(cderi_tril) if update is not None else len(cderi)
                from gpu4pyscf.lib import cutensor as _ct_mod
                use_phys_dgemm = update is not None or (
                    _ct_mod.cutensor is None and
                    not cderi.flags.c_contiguous and
                    cderi.transpose(1, 2, 0).flags.c_contiguous
                )
                if use_phys_dgemm:
                    # cderi was yielded as work[:, :, :nL].transpose(2, 0, 1) and is
                    # symmetric in (i, j); contracting in physical (nao, nao, nL) order
                    # avoids a 3D transpose+copy and maps both steps to direct BLAS GEMM/SYRK.
                    if update is None:
                        cderi_jiL = cderi.transpose(1, 2, 0)
                    _itemsize = 8 if cderi_dt == numpy.float64 else 4
                    _use_syrk = (
                        not _use_occ_ri_k and
                        dm_factor_mode == 0 and
                        getattr(cp, '__gpu4pyscf_cupy_facade__', False) and
                        (cderi_dt == numpy.float64 or _ct_mod._SYCL_SGEMM_MODE == 0) and
                        nL * nocc <= 65536 and
                        nao * nL * nocc * _itemsize < (1 << 30)
                    )
                    for s in range(nspin):
                        if dm_factor_mode == 0:
                            for i0 in range(n_dm):
                                rhok = ndarray((nao, nL, nocc), dtype=cderi_dt, buffer=buf)
                                if update is None:
                                    contract('jiL,jk->iLk', cderi_jiL, factor_l[s, i0], out=rhok)
                                    if reference is not None:
                                        reference.capture(ib, rhok)
                                else:
                                    update.project(ib, rhok)
                                if occupied_fit is not None and not _use_occ_ri_k:
                                    contract('iLk,il->Lkl', rhok, factor_l[s, i0],
                                             out=occupied_fit[occ_start:occ_start+nL])
                                    occ_start += nL
                                if _use_occ_ri_k:
                                    k_dim = nL * nocc
                                    m_mat = ndarray((k_dim, nocc), dtype=cderi_dt, buffer=m_occ_buf)
                                    fl_c = cp.ascontiguousarray(factor_l[s, i0])
                                    if getattr(cp, '__gpu4pyscf_cupy_facade__', False):
                                        mkl = cp.cuda.cublas._onemkl()
                                        if cderi_dt == numpy.float64:
                                            mkl.onemkl_dgemm(0, 1, nocc, k_dim, nao, 1.0,
                                                             int(fl_c.data.ptr), nocc,
                                                             int(rhok.data.ptr), k_dim,
                                                             0.0, int(m_mat.data.ptr), nocc)
                                            mkl.onemkl_dgemm(0, 0, nocc, nao, k_dim, 1.0,
                                                             int(m_mat.data.ptr), nocc,
                                                             int(rhok.data.ptr), k_dim,
                                                             1.0, int(vk[s, i0].data.ptr), nocc)
                                        else:
                                            _smode = int(_ct_mod._SYCL_SGEMM_MODE)
                                            mkl.onemkl_sgemm(0, 1, nocc, k_dim, nao, 1.0,
                                                             int(fl_c.data.ptr), nocc,
                                                             int(rhok.data.ptr), k_dim,
                                                             0.0, int(m_mat.data.ptr), nocc, _smode)
                                            mkl.onemkl_sgemm(0, 0, nocc, nao, k_dim, 1.0,
                                                             int(m_mat.data.ptr), nocc,
                                                             int(rhok.data.ptr), k_dim,
                                                             1.0, int(vk[s, i0].data.ptr), nocc, _smode)
                                    else:
                                        rhok_2d = rhok.reshape(nao, k_dim)
                                        cp.matmul(rhok_2d.T, fl_c, out=m_mat)
                                        vk[s, i0] += cp.matmul(rhok_2d, m_mat)
                                    if occupied_fit is not None:
                                        # The second contraction already formed
                                        # the L, occupied, occupied block.
                                        fit = m_mat.reshape(nL, nocc, nocc)
                                        if update is not None:
                                            fit = cp.matmul(update.rotation, fit)
                                        occupied_fit[occ_start:occ_start+nL] = fit
                                        occ_start += nL
                                elif _use_syrk:
                                    k_dim = nL * nocc
                                    mkl = cp.cuda.cublas._onemkl()
                                    if cderi_dt == numpy.float64:
                                        mkl.onemkl_dsyrk(0, 1, nao, k_dim, 1.0,
                                                         int(rhok.data.ptr), k_dim,
                                                         1.0, int(vk[s, i0].data.ptr), nao)
                                    else:
                                        mkl.onemkl_ssyrk(0, 1, nao, k_dim, 1.0,
                                                         int(rhok.data.ptr), k_dim,
                                                         1.0, int(vk[s, i0].data.ptr), nao)
                                    _used_syrk = True
                                else:
                                    contract('iLk,jLk->ij', rhok, rhok, beta=1, out=vk[s, i0])
                        elif dm_factor_mode == 1:
                            for i0 in range(n_dm):
                                rhok, rhok1 = ndarray((2, nao, nL, nocc), dtype=cderi_dt, buffer=buf)
                                contract('jiL,jk->iLk', cderi_jiL, factor_l[s, i0], out=rhok)
                                contract('jiL,jk->iLk', cderi_jiL, factor_r[s, i0], out=rhok1)
                                contract('iLk,jLk->ij', rhok, rhok1, beta=1, out=vk[s, i0])
                        elif dm_factor_mode == 2:
                            rhok = ndarray((nao, nL, nocc), dtype=cderi_dt, buffer=buf1)
                            contract('jiL,jk->iLk', cderi_jiL, factor_l[s, 0], out=rhok)
                            for i0 in range(n_dm):
                                rhok1 = ndarray((nao, nL, nocc), dtype=cderi_dt, buffer=buf)
                                contract('jiL,jk->iLk', cderi_jiL, factor_r[s, i0], out=rhok1)
                                contract('iLk,jLk->ij', rhok, rhok1, beta=1, out=vk[s, i0])
                        else:
                            rhok1 = ndarray((nao, nL, nocc), dtype=cderi_dt, buffer=buf1)
                            contract('jiL,jk->iLk', cderi_jiL, factor_r[s, 0], out=rhok1)
                            for i0 in range(n_dm):
                                rhok = ndarray((nao, nL, nocc), dtype=cderi_dt, buffer=buf)
                                contract('jiL,jk->iLk', cderi_jiL, factor_l[s, i0], out=rhok)
                                contract('iLk,jLk->ij', rhok, rhok1, beta=1, out=vk[s, i0])
                    rhok1 = rhok = None
                else:
                    for s in range(nspin):
                        if dm_factor_mode == 0:
                            for i0, i1 in lib.prange(0, n_dm, dm_batch_size):
                                rhok = ndarray((i1-i0,nao,nocc,nL), dtype=cderi_dt, buffer=buf)
                                contract('Lij,njk->nikL', cderi, factor_l[s,i0:i1], out=rhok)
                                if _use_occ_ri_k:
                                    for _k in range(i1 - i0):
                                        r2 = rhok[_k].reshape(nao, nocc * nL)
                                        m_tmp = cp.matmul(r2.T, factor_l[s, i0 + _k])
                                        vk[s, i0 + _k] += cp.matmul(r2, m_tmp)
                                else:
                                    contract('nikL,njkL->nij', rhok, rhok, beta=1, out=vk[s,i0:i1])
                        elif dm_factor_mode == 1:
                            for i0, i1 in lib.prange(0, n_dm, dm_batch_size):
                                rhok, rhok1 = ndarray((2,i1-i0,nao,nocc,nL), dtype=cderi_dt, buffer=buf)
                                contract('Lij,njk->nikL', cderi, factor_l[s,i0:i1], out=rhok)
                                contract('Lij,njk->nikL', cderi, factor_r[s,i0:i1], out=rhok1)
                                contract('nikL,njkL->nij', rhok, rhok1, beta=1, out=vk[s,i0:i1])
                        elif dm_factor_mode == 2:
                            rhok = ndarray((nao,nocc,nL), dtype=cderi_dt, buffer=buf1)
                            contract('Lij,jk->ikL', cderi, factor_l[s,0], out=rhok)
                            for i0, i1 in lib.prange(0, n_dm, dm_batch_size):
                                rhok1 = ndarray((i1-i0,nao,nocc,nL), dtype=cderi_dt, buffer=buf)
                                contract('Lij,njk->nikL', cderi, factor_r[s,i0:i1], out=rhok1)
                                contract('ikL,njkL->nij', rhok, rhok1, beta=1, out=vk[s,i0:i1])
                        else:
                            rhok1 = ndarray((nao,nocc,nL), dtype=cderi_dt, buffer=buf1)
                            contract('Lij,jk->ikL', cderi, factor_r[s,0], out=rhok1)
                            for i0, i1 in lib.prange(0, n_dm, dm_batch_size):
                                rhok = ndarray((i1-i0,nao,nocc,nL), dtype=cderi_dt, buffer=buf)
                                contract('Lij,njk->nikL', cderi, factor_l[s,i0:i1], out=rhok)
                                contract('nikL,jkL->nij', rhok, rhok1, beta=1, out=vk[s,i0:i1])
                    rhok1 = rhok = None
        if with_k:
            if fitted is not None:
                vk = fitted.symmetric()
                if vk is None:
                    # Reject a nonfinite or unrepresentable split action.
                    # Disable fitted exchange for the rest of this solve so
                    # subsequent cycles do not thrash on the same overflow.
                    field.disabled = True
                    dfobj._field_exchange = None
                    return None
                field.used = True
            elif vk_cross is not None:
                if partial_gram is None:
                    vk = vk.astype(numpy.float64)
                else:
                    vk = cp.sum(partial_gram, axis=0, dtype=numpy.float64).reshape(vk.shape)
                    partial_gram = None
                if save_gram is not None and _used_syrk:
                    save_gram.scale = _fp16_sc_r[(0, 0)]
                    save_gram.gram = vk.copy()
                    dfobj._centered_gram = save_gram
                if center is not None:
                    # A nonfinite scaled residual invalidates this update.
                    # Retry the whole contraction in the original orbital basis.
                    if not bool(cp.all(cp.isfinite(vk_cross))):
                        dfobj._gram_overlap = None
                        vars(dfobj).pop('_centered_gram', None)
                        return None
                    vk = center.gram.copy()
                    _used_syrk = True
                    if occupied_fit is not None and centered_pair is None:
                        center.restore(occupied_fit, rotation)
                vkc64 = vk_cross.astype(numpy.float64)
                vk += vkc64 + vkc64.transpose(0, 1, 3, 2)
                vk_cross = vkc64 = None
                # Block-0 FP16 pre-scaling can overflow on a later heteronuclear
                # or heavy-element block. Verify finiteness and signal retry.
                if _use_split_fp16 and not _fp16_sync_each and not bool(cp.all(cp.isfinite(vk))):
                    dfobj._fp16_sync_each_fallback = True
                    return None
            elif cderi_dt != numpy.float64:
                vk = vk.astype(numpy.float64)
            if _used_syrk:
                from gpu4pyscf.lib.cupy_helper import hermi_triu
                for s in range(nspin):
                    for i0 in range(n_dm):
                        hermi_triu(vk[s, i0], hermi=1, inplace=True)
        if reference is not None and reference.count == len(reference.source):
            action.projection = reference
        if selected is not None:
            if (field is not None and not field.enabled and _used_syrk
                    and not coarse and prediction.state['fine_steps'] == 0
                    and selected.size == len(dfobj._cderi[dev_id])):
                try:
                    field.reference = vk.reshape(nao, nao).copy()
                except cp.cuda.memory.OutOfMemoryError:
                    field.reference = None
            prediction.complete(vk)
        if capture and occupied_fit is not None and occ_start == naux:
            dfobj._occupied_fit = (occupied_fit, dm_factor_l.reshape(nao, nocc).copy())
            if centered_pair is not None:
                # Both occupied indices now use C U. Supply U to the force
                # contraction so it can work in that basis throughout.
                dfobj._occupied_fit += (rotation,)
        return vj, vk

    def proc():
        # Both optional contractions disable themselves before requesting
        # a retry. Unwind their buffers before retrying and avoid a
        # self-referencing closure retaining every fit until cyclic GC.
        result = contract_once()
        return contract_once() if result is None else result

    results = multi_gpu.run(proc, non_blocking=True)

    vj = vk = None
    if with_j:
        vj_sparse = multi_gpu.array_reduce([x[0] for x in results], inplace=True)
        vj = cp.zeros_like(dms_3d)
        vj[:,cols,rows] = vj[:,rows,cols] = vj_sparse
        vj = vj.reshape(dms.shape)
        if not out_cupy: vj = vj.get()

    if with_k:
        vk = multi_gpu.array_reduce([x[1] for x in results], inplace=True)
        if action is not None and n_dm == 2:
            if _use_occ_ri_k:
                # The two spins share the same occupied mask. Zero padding
                # in the less populated spin contributes zero to the update.
                out = cp.empty_like(action.reference)
                for spin in range(2):
                    half = action.half_matrix(dm_factor_l[spin], vk[0, spin], spin)
                    out[spin] = half + half.T
                vk = out
            else:
                action.reference = vk[0].copy()
        elif action is not None and _use_occ_ri_k:
            x = dm_factor_l.reshape(nao, nocc)
            half = action.half_matrix(x, vk[0, 0])
            vk = (half + half.T).reshape(1, 1, nao, nao)
        elif action is not None:
            action.reference = vk[0, 0].copy()
        elif _use_occ_ri_k:
            ovlp = getattr(dfobj, '_ovlp_gpu', None)
            if ovlp is None:
                ovlp = cp.asarray(dfobj.mol.intor_symmetric('int1e_ovlp'))
                dfobj._ovlp_gpu = ovlp
            mo_occ_arr = cp.asarray(dms.mo_occ)
            if n_dm == 1:
                occ_vals = mo_occ_arr[mo_occ_arr > 0][None, :]
            else:
                occ_mask = (mo_occ_arr > 0).any(axis=0)
                occ_vals = mo_occ_arr[:, occ_mask]
            inv_sqrt = cp.where(occ_vals > 0, 1.0 / cp.sqrt(cp.maximum(occ_vals, 1e-30)), 0.0)
            fl_all = dm_factor_l.reshape(n_dm, nao, nocc)
            vk_full = cp.empty((n_dm, nao, nao), dtype=numpy.float64)
            for i0 in range(n_dm):
                c_o = fl_all[i0] * inv_sqrt[i0]
                w_c = vk[0, i0] * inv_sqrt[i0]
                q = ovlp @ c_o
                x = c_o.T @ w_c
                qw = q @ w_c.T
                vk_i = qw + qw.T - q @ (x @ q.T)
                vk_full[i0] = 0.5 * (vk_i + vk_i.T)
            vk = vk_full
        if symmetrize != 0:
            vk = transpose_sum(vk.reshape(-1,nao,nao), hermi=symmetrize)
        vk = vk.reshape(dms.shape)
        if not out_cupy: vk = vk.get()
    t1 = log.timer_debug1('vj and vk', *t1)
    return vj, vk

def _spherical_coulomb(opt, pairs, lower, budget):
    """Contract each Cartesian batch once and retain only spherical columns."""
    from gpu4pyscf.df import _contracted_fill
    from gpu4pyscf.df.df import _apply_auxiliary_columns, _auxiliary_columns

    cart, n = int(opt.auxmol.nao), len(lower)
    if (not 0 < n <= cart <= 4096 or lower.shape != (n, n)
            or lower.dtype != numpy.float64 or pairs * cart >= 2**31
            or 8 * (pairs * cart + n * (n + cart)) > budget):
        return None
    standard, _, offsets, _, context = opt.int3c2e_evaluator(
        ao_pair_batch_size=32768, reorder_aux=False, return_clone_context=True)
    if context is None or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != pairs:
        return None
    # Angular classes can exceed the requested batch size. Budget the
    # actual largest raw batch, plus the table, solves and pair metadata.
    batch = int(numpy.max(numpy.diff(offsets)))
    room = budget - 8 * (pairs * n + batch * cart + 3 * n**2 + 4 * pairs)
    if room <= 0 or not 0 < batch <= pairs:
        return None
    columns = _auxiliary_columns(opt.auxmol)
    if columns is None or columns[1].shape[1] != n:
        return None

    def gather(raw, dest, source):
        return _apply_auxiliary_columns(source, raw, dest)

    evaluate = _contracted_fill.build_coulomb(
        opt, context, offsets, standard, columns, gather, room)
    if evaluate is None:
        return None
    raw = cp.empty((batch, cart), dtype=numpy.float64)
    table = cp.empty((pairs, n), dtype=numpy.float64)
    for k, (first, last) in enumerate(zip(offsets, offsets[1:])):
        first, last = int(first), int(last)
        block, project = evaluate(k, raw[:last-first])
        project(block, table[first:last])
    inv_t = solve_triangular(lower, cp.eye(n), lower=True, overwrite_b=True).T
    inv_t = cp.ascontiguousarray(inv_t)
    return table, (lower, inv_t, inv_t)


def _coulomb_table(opt, nao, max_bytes, lower=None, *, spherical=False):
    """Tabulate the screened, unwhitened three-center integrals in FP64.

    Use the compact table only when pair addresses already index the
    original AO basis. General contractions stay on the direct engine.
    """
    from gpu4pyscf.df.int3c2e_bdiv import NCTR_OF
    if (opt.mol.mol.cart or opt.mol.mol.omega or opt.auxmol.mol.omega
            or numpy.any(cp.asnumpy(opt.mol.recontract_bas)[:, NCTR_OF] != 1)):
        return None
    naux = opt.auxmol.nao
    addr = opt.pair_and_diag_indices()[0]
    if not len(addr) or 8 * len(addr) * naux > max_bytes:
        return None
    # A diagonal shell block stores both orientations. Count each entry
    # just once there and supply the missing transpose on off-diagonals.
    idx = cp.asnumpy(addr)
    if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or len(idx) > nao**2
            or idx.min() < 0 or idx.max() >= nao**2):
        return None
    i, j = divmod(idx, nao)
    present = numpy.zeros(nao**2, dtype=bool)
    present[idx] = True
    if present.sum() != len(addr):
        return None
    weight = cp.asarray(numpy.where(present[j*nao+i], .5, 1.))
    if spherical:
        if lower is None:
            return None
        result = _spherical_coulomb(opt, len(addr), lower, max_bytes)
        if result is None:
            return None
        integrals, transform = result
        return integrals, addr, weight, transform

    evaluate, _, offsets, _ = opt.int3c2e_evaluator(
        ao_pair_batch_size=32768, reorder_aux=False)
    integrals = cp.empty((len(addr), naux), dtype=numpy.float64)
    for batch, (start, end) in enumerate(zip(offsets, offsets[1:])):
        evaluate(batch, out=integrals[start:end])
    # Factor out the auxiliary contraction and the triangular solves.
    # Only the small matrices C L^-T and L^-T persist alongside the table.
    # Keep the direct solves if these extra arrays do not fit the budget.
    transform = None
    if lower is not None:
        n = len(lower)
        if 8 * (len(addr) * naux + n * (n + naux)) <= max_bytes:
            inv_t = solve_triangular(lower, cp.eye(n), lower=True, overwrite_b=True).T
            inv_t = cp.ascontiguousarray(inv_t)
            basis = cp.ascontiguousarray(opt.auxmol.apply_C_dot(inv_t, axis=0))
            transform = (lower, inv_t, basis)
    return integrals, addr, weight, transform


def _table_j(table, dm, aux, lower):
    """Apply A M^-1 A.T to a symmetric density, with M = lower @ lower.T."""
    integrals, addr, weight, transform = table
    d = dm.ravel()[addr] * (2. * weight)
    rho = integrals.T @ d
    if transform is not None and transform[0] is lower:
        _, inv_t, basis = transform
        white = basis.T @ rho
        fit = inv_t @ white
        if basis is inv_t:
            # Spherical table. Explicit triangular inverses can amplify
            # rounding in diffuse fits. Refine with the original Cholesky
            # factors before using the coefficients for either contraction.
            residual = rho - lower @ (lower.T @ fit)
            fit = fit + inv_t @ (inv_t.T @ residual)
            projected = fit
        else:
            projected = basis @ white
    else:
        fit = solve_triangular(lower, aux.apply_CT_dot(rho), lower=True)
        fit = solve_triangular(lower.T, fit, lower=False)
        projected = aux.apply_C_dot(fit)
    j = cp.zeros(dm.size, dtype=dm.dtype)
    j[addr] = weight * (integrals @ projected)
    j = j.reshape(dm.shape)
    return j + j.T, fit


def _solve_coulomb_fit(dfobj, lower, rho):
    """Apply a cached triangular inverse and one step of FP64 refinement."""
    cached = getattr(dfobj, '_j_trisolve', None)
    if cached is None or cached[0] is not lower:
        n = len(lower)
        # Keep room for the identity, the solve and a contiguous copy.
        if get_avail_mem(exclude_memory_pool=True) < 32 * n**2 + 1.e9:
            return None
        inverse = solve_triangular(lower, cp.eye(n), lower=True, overwrite_b=True)
        cached = dfobj._j_trisolve = (lower, cp.ascontiguousarray(inverse))
    inverse = cached[1]
    white = inverse @ rho
    fit = inverse.T @ white
    # Form the residual with the original Cholesky factors. Never
    # construct the more ill-conditioned inverse of the full metric.
    residual = rho - lower @ (lower.T @ fit)
    correction = inverse @ residual
    return fit + inverse.T @ correction, cp.linalg.norm(white)


def get_j(dfobj, dm, hermi=1):
    from gpu4pyscf.df.int3c2e_bdiv import int2c2e
    from gpu4pyscf.df import j_engine_3c2e
    from pyscf.df import addons as df_addons

    j_auxbasis = getattr(dfobj, 'j_auxbasis', None)
    if j_auxbasis is not None:
        j_auxmol = getattr(dfobj, '_j_auxmol', None)
        if j_auxmol is None:
            j_auxmol = dfobj._j_auxmol = df_addons.make_auxmol(dfobj.mol, j_auxbasis)
        cd_attr = '_cd_j2c_j'
        j_eng_attr = '_j_engine_j'
    else:
        if dfobj.intopt is None:
            dfobj.build(build_cderi=False)
        j_auxmol = dfobj.auxmol
        cd_attr = '_cd_j2c'
        j_eng_attr = 'j_engine'

    if getattr(dfobj, cd_attr, None) is None:
        j2c = int2c2e(j_auxmol)
        setattr(dfobj, cd_attr + '_maxq', float(cp.sqrt(cp.max(cp.abs(cp.diag(j2c))))))
        checked = (getattr(dfobj, '_fixed_geometry', False)
                   and getattr(cp, '__gpu4pyscf_cupy_facade__', False))
        if checked:
            from gpu4pyscf.df import _metric_factor
            factor = _metric_factor.cholesky
            failure = _metric_factor.NotPositiveDefinite
        else:
            factor, failure = cholesky, RuntimeError
        try:
            setattr(dfobj, cd_attr, (factor(j2c), 'cd'))
        except failure:
            from gpu4pyscf.df.df import LINEAR_DEP_THR
            w, v = _metric_factor.eigh(j2c) if checked else cp.linalg.eigh(j2c)
            keep = cp.where(w > LINEAR_DEP_THR)[0]
            setattr(dfobj, cd_attr, (v[:, keep] / cp.sqrt(w[keep]), 'eig'))

    dm_shape = dm.shape
    if j_auxbasis is not None and dm.ndim == 3 and len(dm) > 1:
        # Handle multi-DM inputs with a separate j_auxbasis cleanly via j_engine
        # rather than falling back to k_auxbasis's dfobj.intopt.
        return cp.stack([get_j(dfobj, dm[i], hermi=hermi) for i in range(len(dm))], axis=0)
    intopt = getattr(dfobj, j_eng_attr, None)
    use_j_engine = (dm.ndim == 2 or len(dm) == 1)
    if use_j_engine:
        if intopt is None:
            j_cutoff = getattr(dfobj, 'int3c2e_cutoff', 1e-12)
            if j_cutoff < 1e-12:
                j_cutoff = 1e-12
            intopt = j_engine_3c2e.Int3c2eOpt(dfobj.mol, j_auxmol).build(cutoff=j_cutoff)
            setattr(dfobj, j_eng_attr, intopt)
    else:
        intopt = dfobj.intopt

    # Incremental J with rigorous Cauchy-Schwarz pair screening (exact to 1e-13)
    import math as _math
    max_q_aux = getattr(dfobj, cd_attr + '_maxq', 20.0)
    log_q_aux = _math.log(max(max_q_aux, 1.0))
    _inc_on = (
        use_j_engine and dm.ndim == 2 and hermi == 1 and
        os.environ.get('GPU4PYSCF_INC_J', '1') == '1'
    )
    dm_orig = dm
    vj_base = None
    fit_base = None
    keep_fit = _inc_on and getattr(dfobj, '_fixed_geometry', False)
    inc_count = 0
    inc_key = (id(intopt), dm_shape, hermi)
    if (keep_fit and getattr(dfobj, '_tabulate_j', False) and j_auxbasis is None
            and num_devices == 1 and dm.dtype == numpy.float64 and dfobj._cd_j2c[1] == 'cd'):
        spherical = getattr(dfobj, '_spherical_j', False)
        factor = dfobj._cd_j2c[0]
        table = getattr(dfobj, '_j_table', None)
        if table is None or (spherical and (table[3] is None or table[3][0] is not factor)):
            free = get_avail_mem(exclude_memory_pool=True)
            if spherical:
                # Retain space for other processes and the exchange fit.
                budget = min(8 << 30, (free - 16_000_000_000) // 2)
                try:
                    table = _coulomb_table(
                        dfobj.intopt, len(dm), budget, factor, spherical=True)
                except MemoryError:
                    table = None
                except cp.cuda.memory.OutOfMemoryError:
                    table = None
                if table is not None and get_avail_mem(exclude_memory_pool=True) < 8.e9:
                    table = None
            else:
                budget = min(1 << 30, free // 16)
                lower = None
                if len(dm) <= 512 and getattr(dfobj, '_fp64_exchange_fit', False):
                    lower = factor
                table = _coulomb_table(dfobj.intopt, len(dm), budget, lower)
            dfobj._j_table = table
            dfobj._tabulate_j = table is not None
        if dfobj._j_table is not None:
            vj, fit = _table_j(dfobj._j_table, dm, dfobj.intopt.auxmol, dfobj._cd_j2c[0])
            dfobj._inc_j_cache = (inc_key, intopt, dm.copy(), vj.copy(), 0, fit)
            return vj
    if _inc_on:
        cache = getattr(dfobj, '_inc_j_cache', None)
        if cache is not None and cache[0] == inc_key and cache[1] is intopt:
            _, _, dm_prev, vj_prev, prev_cnt, fit_prev = cache
            ddm = dm_orig - dm_prev
            ddm_max = float(cp.max(cp.abs(ddm)))
            if ddm_max == 0.0:
                return vj_prev.copy()
            dm_max = float(cp.max(cp.abs(dm_orig)))
            if prev_cnt < 12 and ddm_max < 0.25 * max(dm_max, 1e-12):
                dm = ddm
                vj_base = vj_prev
                fit_base = fit_prev
                inc_count = prev_cnt + 1

    mol = intopt.mol
    auxmol = intopt.auxmol
    dm = mol.apply_C_mat_CT(dm)
    j_screen_tol = max(1e-13, min(1e-8, getattr(dfobj, 'int3c2e_cutoff', 1e-12)))
    if getattr(dfobj, '_response_j', False):
        j_screen_tol = 1.e-13
    if use_j_engine and os.environ.get('GPU4PYSCF_INC_J', '1') == '1':
        rhoj = intopt.contract_dm(dm, hermi, screen_tol=j_screen_tol, log_q_aux_max=log_q_aux)
    else:
        rhoj = intopt.contract_dm(dm, hermi)
    rhoj = auxmol.apply_CT_dot(rhoj, axis=-1)

    coulomb_norm = None
    j2c, tag = getattr(dfobj, cd_attr)
    if tag == 'cd':
        solved = None
        if (keep_fit and rhoj.ndim == 1 and dm.dtype == numpy.float64 and
                num_devices == 1 and j_auxbasis is None and
                intopt.mol.nao >= 2048 and len(j2c) <= 8192 and
                getattr(cp, '__gpu4pyscf_cupy_facade__', False)):
            solved = _solve_coulomb_fit(dfobj, j2c, rhoj)
        if solved is not None:
            rhoj, coulomb_norm = solved
        elif rhoj.ndim == 1:
            # 1-d: .T is a no-op, but dpnp deprecates .T on non-2D arrays
            rhoj = solve_triangular(j2c, rhoj, lower=True)
            if keep_fit:
                # For M = L L.T and M a = rho, ||a||_M = ||L^-1 rho||_2.
                coulomb_norm = cp.linalg.norm(rhoj)
            rhoj = solve_triangular(j2c.T, rhoj, lower=False)
        else:
            rhoj = solve_triangular(j2c, rhoj.T, lower=True)
            rhoj = solve_triangular(j2c.T, rhoj, lower=False).T
    else:
        rhoj = rhoj.dot(j2c).dot(j2c.T)

    # Keep the fit in the original auxiliary ordering, before applying the
    # contraction coefficients. Accumulate exactly the same deltas as J.
    fit = None
    if keep_fit:
        if vj_base is None:
            fit = rhoj.copy()
        elif fit_base is not None:
            fit = fit_base + rhoj
    rhoj = auxmol.apply_C_dot(rhoj, axis=-1)
    if use_j_engine and os.environ.get('GPU4PYSCF_INC_J', '1') == '1':
        vj = intopt.contract_auxvec(rhoj, screen_tol=j_screen_tol,
                                    max_q_aux=max_q_aux, coulomb_norm=coulomb_norm)
    else:
        vj = intopt.contract_auxvec(rhoj)
    vj = mol.apply_CT_mat_C(vj)
    if vj_base is not None:
        vj = vj_base + vj
    if _inc_on:
        dfobj._inc_j_cache = (inc_key, intopt, dm_orig.copy(), vj.copy(), inc_count, fit)
    return vj.reshape(dm_shape)

def factorize_dm(dm, hermi=0):
    '''
    Factorize density matrices to the product of two low-rank tensors.

    Returns:
        orbol : list of ndarrays of shape (nao,*)
            Contains non-null eigenvectors of density matrix.
            When the input dm contains the mo_coeff attribute, orbol stores
            eigenvectors * sqrt(occupancies).
        orbor : list of ndarrays of shape (nao,*)
            Contains orbol * eigenvalues (occupancies).
            When the input dm contains the mo_coeff attribute, orbor is None
    '''
    if isinstance(dm, CPArrayWithTag):
        if hasattr(dm, 'mo_coeff'):
            mo_coeff = cp.asarray(dm.mo_coeff)
            mo_occ = cp.asarray(dm.mo_occ)
            assert mo_coeff.ndim == mo_occ.ndim + 1
            nocc = getattr(dm, '_closed_shell', None)
            if mo_coeff.ndim == 2 and nocc is not None:
                return cp.ascontiguousarray(mo_coeff[:, :nocc] * numpy.sqrt(2.)), None
            if getattr(cp, '__gpu4pyscf_cupy_facade__', False):
                from gpu4pyscf.lib.dpnp_helper import _occupied_factors
                return _occupied_factors(mo_coeff, mo_occ), None
            if mo_coeff.ndim == 2:
                mask = mo_occ > 0
                dm_factor = mo_coeff[:,mask]
                dm_factor *= cp.sqrt(mo_occ[mask])
            elif mo_coeff.ndim == 3:
                mask = (mo_occ > 0).any(axis=0)
                dm_factor = mo_coeff[:,:,mask]
                dm_factor *= cp.sqrt(mo_occ[:,None,mask])
            else:
                mask = (mo_occ > 0).any(axis=(0, 1))
                dm_factor = mo_coeff[:,:,:,mask]
                dm_factor *= cp.sqrt(mo_occ[:,:,None,mask])
            return dm_factor, None
        if hasattr(dm, 'factor_l'):
            return dm.factor_l, dm.factor_r

    dm = cp.asarray(dm)
    shape = dm.shape
    if len(shape) > 3:
        dm = dm.reshape(-1, *shape[-2:])
    l, r = decompose_rdm1_svd(dm, hermi)
    if len(shape) > 3:
        shape = shape[:-2] + l.shape[-2:]
        l = l.reshape(shape)
        r = r.reshape(shape)
    return l, r

def decompose_rdm1_svd(dm, hermi=0):
    '''Decompose density matrix as U.Vh using SVD

    Args:
        dm : ndarray or sequence of ndarrays of shape (*,nao,nao)
            Density matrices

    Returns:
        orbol : list of ndarrays of shape (nao,*)
            Contains non-null eigenvectors of density matrix
        orbor : list of ndarrays of shape (nao,*)
            Contains orbol * eigenvalues (occupancies)
    '''
    if hermi == 1:
        s, u = eigh_std(dm)
        mask = abs(s) > 1e-8
        if dm.ndim == 2:
            c = u[:,mask]
            return c, contract('i,pi->pi', s[mask], c).conj()
        else:
            mask = mask.any(axis=0)
            c = u[:,:,mask]
            return c, contract('si,spi->spi', s[:,mask], c).conj()

    u, s, vh = cp.linalg.svd(dm)
    mask = s > 1e-8
    if dm.ndim == 2:
        mask = cp.where(mask)[0]
        return u[:,mask], contract('i,ip->pi', s[mask], vh[mask])
    else:
        mask = cp.where(mask.any(axis=0))[0]
        return u[:,:,mask], contract('si,sip->spi', s[:,mask], vh[:,mask])

def _make_factorized_dm(factor_l, factor_r, symmetrize=1):
    '''Build A = factor_l @ factor_r.T and retain its factors for DF exchange.

    symmetrize=1 returns A + A.conj().T, 2 returns A - A.conj().T,
    and 0 returns A. Conjugation of factor_r must be supplied by the caller.
    '''
    if factor_l.ndim == 4 and factor_r.ndim == 3:
        dm = contract('snpi,sqi->snpq', factor_l, factor_r)
    else:
        dm = cp.matmul(factor_l, factor_r.swapaxes(-1, -2))
    if symmetrize == 1 or symmetrize == 2:
        nao = dm.shape[-1] # dm1 may have dimensions > 3
        transpose_sum(dm.reshape(-1,nao,nao), inplace=True, hermi=symmetrize)
    return tag_array(dm, factor_l=factor_l, factor_r=factor_r, symmetrize=symmetrize)

def _tag_factorize_dm(dm, hermi=0):
    if hasattr(dm, 'symmetrize'):
        # This dm should be created by the _make_factorized_dm
        return dm
    l, r = factorize_dm(dm, hermi)
    return tag_array(dm, factor_l=l, factor_r=r, symmetrize=0)

def _transpose_dm(dm):
    dm_T = dm.T
    if hasattr(dm, 'symmetrize'):
        dm_T.factor_l = dm.factor_r
        dm_T.factor_r = dm.factor_l
        dm_T.symmetrize = dm.symmetrize
    else:
        dm_T = dm_T.view(cp.ndarray)
    return dm_T

def _aggregate_dm_factor_l(dms):
    factor_l = cp.stack([x.factor_l for x in dms])
    factor_r = dms[0].factor_r
    assert all(x.symmetrize == 0 for x in dms)
    return tag_array(cp.stack(dms), factor_l=factor_l, factor_r=factor_r,
                     symmetrize=0)

def _stack_uhf_occ_oribtals(moa, mob):
    nocca = moa.shape[-1]
    noccb = mob.shape[-1]
    assert nocca >= noccb
    mo_ab = cp.empty((2,) + moa.shape, dtype=moa.dtype)
    mo_ab[0] = moa
    mo_ab[1,...,:noccb] = mob
    if nocca > noccb:
        mo_ab[1,...,noccb:] = 0.
    return mo_ab
