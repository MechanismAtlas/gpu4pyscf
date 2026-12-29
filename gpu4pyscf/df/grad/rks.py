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


import numpy as np
import cupy
import pyscf
from pyscf import lib
from gpu4pyscf.lib import logger
from gpu4pyscf.grad import rks as rks_grad
from gpu4pyscf.df.grad import rhf as df_rhf_grad


def _exchange_before_nlc(ks_grad, mol, dm, omega, alpha, hyb):
    """Finish the captured exchange fit before allocating the VV10 panels."""
    mf = ks_grad.base
    ni = mf._numint
    # evaluate_omol25 sets both flags only for a fixed-geometry series.
    # On the last environment both are False, but the fit is still live.
    if (type(getattr(ni, '_return_nlc_matrix', None)) is not bool
            or not getattr(ni, '_device_wb97mv', False)
            or not getattr(cupy, '__gpu4pyscf_cupy_facade__', False)
            or rks_grad.num_devices != 1 or ks_grad.grid_response
            or not ks_grad.auxbasis_response or getattr(mf, 'only_dfj', False)
            or getattr(mf, 'range_separated_mode', None) != 'mix_inside_kernel'
            or not (omega and alpha and hyb and ni.libxc.is_hybrid_xc(mf.xc))):
        return False
    grid = getattr(mf, 'nlcgrids', None)
    if ((ks_grad.nlcgrids is not None and ks_grad.nlcgrids is not grid)
            or getattr(grid, 'level', None) != 1 or getattr(grid, '_centered_block', None) != 4096
            or not 3072 <= mol.nao <= 4096 or dm.shape != (mol.nao, mol.nao)
            or dm.dtype != np.float64 or hasattr(dm, 'symmetrize')):
        return False
    df = getattr(mf, 'with_df', None)
    if (not getattr(df, '_fixed_geometry', False)
            or getattr(ks_grad.jk_energy_per_atom, '__func__', None)
            is not df_rhf_grad.Gradients.jk_energy_per_atom):
        return False
    # Match exactly the range-separated cache used by jk_energy_per_atom.
    om, lr, sr = df_rhf_grad._check_rsh_factors(df.mol, omega, alpha, hyb)
    key = 'omega_%.6f_lr_factor_%.6f_sr_factor_%.6f' % (om, lr, sr)
    k = df._rsh_df.get(key)
    return (getattr(k, '_rotated_metric', False)
            and type(getattr(k, '_retain_cderi', None)) is bool
            and getattr(k, '_cderi', None) is not None
            and getattr(k, '_aux_coef_device', None) is not None
            and getattr(k, '_sparse_exchange', None) is not None
            and getattr(k, '_occupied_fit', None) is not None)


def energy_ee(ks_grad, mol=None, dm=None, verbose=None):
    if mol is None: mol = ks_grad.mol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    mf = ks_grad.base
    if dm is None: dm = mf.make_rdm1()

    ni = mf._numint
    if ks_grad.grids is not None:
        grids = ks_grad.grids
    else:
        grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=False)

    #enabling range-separated hybrids
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)

    if ks_grad.grid_response:
        log.debug('Compute XC deriviatives with grid response')
        exc, exc1 = rks_grad.get_exc_full_response(
                ni, mol, grids, mf.xc, dm, verbose=log)
        #log.debug1('sum(grids response) %s', exc.sum(axis=0))
        #log.debug1('grids response %s', exc)
        exc1 *= 2
        exc1 += exc
    else:
        exc, exc1 = rks_grad.get_exc(ni, mol, grids, mf.xc, dm, verbose=log)
        exc1 *= 2
    t0 = log.timer('vxc total', *t0)

    if mf.do_nlc():
        early = _exchange_before_nlc(ks_grad, mol, dm, omega, alpha, hyb)
        if early:
            # The DF gradient consumes the occupied fit and releases SCF
            # scratch. Keep only its two small host arrays across VV10.
            ej = ks_grad.jk_energy_per_atom(
                dm, j_factor=1, k_factor=0, hermi=1, verbose=log)
            ek = ks_grad.jk_energy_per_atom(
                dm, j_factor=0, k_factor=1, hermi=1, omega=omega, lr_factor=alpha,
                sr_factor=hyb, verbose=log)
        enlc1_per_atom, enlc1_grid = rks_grad._get_denlc(ks_grad, mol, dm)
        nlc_explicit = enlc1_per_atom * 2
        if ks_grad.grid_response:
            nlc_explicit = nlc_explicit + enlc1_grid
        ks_grad._last_nlc_grad_explicit = (
            nlc_explicit.get() if hasattr(nlc_explicit, 'get') else np.asarray(nlc_explicit, dtype=np.float64)
        )
        exc1 += nlc_explicit
        if early:
            # Preserve the original order of the four force contributions.
            exc1 += ej
            exc1 += ek
            return exc1

    if ni.libxc.is_hybrid_xc(mf.xc) and omega != 0:  # For range separated Coulomb operator
        range_separated_mode = getattr(mf, 'range_separated_mode', 'mix_outside_kernel')
        if range_separated_mode == 'mix_outside_kernel':
            exc1 += ks_grad.jk_energy_per_atom(
                dm, j_factor=1, k_factor=hyb, hermi=1, verbose=log)

            beta = alpha - hyb
            ek_lr = ks_grad.jk_energy_per_atom(
                dm, j_factor=0, k_factor=beta, hermi=1, omega=omega, verbose=log)
            exc1 += ek_lr
        elif range_separated_mode == 'mix_inside_kernel':
            exc1 += ks_grad.jk_energy_per_atom(
                dm, j_factor=1, k_factor=0, hermi=1, verbose=log)

            exc1 += ks_grad.jk_energy_per_atom(
                dm, j_factor=0, k_factor=1, hermi=1, omega=omega, lr_factor=alpha, sr_factor=hyb, verbose=log)
        else:
            raise ValueError(f'range_separated_mode = {range_separated_mode} is not supported')
    else:
        exc1 += ks_grad.jk_energy_per_atom(
            dm, j_factor=1, k_factor=hyb, hermi=1, verbose=log)

    return exc1

class Gradients(rks_grad.Gradients):
    from gpu4pyscf.lib.utils import to_gpu, device

    _keys = {'with_df', 'auxbasis_response'}

    auxbasis_response = True

    energy_ee = energy_ee
    jk_energy_per_atom = df_rhf_grad.Gradients.jk_energy_per_atom

Grad = Gradients
