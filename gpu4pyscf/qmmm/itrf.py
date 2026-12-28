#!/usr/bin/env python
# Copyright 2025 The PySCF Developers. All Rights Reserved.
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

'''
QM/MM helper functions that modify the QM methods.
'''

import numpy as np
import cupy
import pyscf
from pyscf import gto, lib
from pyscf.qmmm import mm_mole

import gpu4pyscf
from gpu4pyscf.lib import utils, logger
from gpu4pyscf.gto.int3c1e import int1e_grids
from gpu4pyscf.gto.int3c1e_ip import int1e_grids_ip1, int1e_grids_ip2
from gpu4pyscf.grad.rhf import contract_h1e_dm


def add_mm_charges(scf_method, atoms_or_coords, charges, radii=None, unit=None):
    ''' Refer to the comments in the corresponding function in pyscf/qmmm/itrf.py '''
    mol = scf_method.mol
    if unit is None:
        unit = mol.unit
    mm_mol = mm_mole.create_mm_mol(atoms_or_coords, charges,
                                   radii=radii, unit=unit)
    return qmmm_for_scf(scf_method, mm_mol)

mm_charge = add_mm_charges

def qmmm_for_scf(method, mm_mol):
    ''' Refer to the comments in the corresponding function in pyscf/qmmm/itrf.py '''
    assert (isinstance(method, gpu4pyscf.scf.hf.SCF))

    if isinstance(method, QMMM):
        method.mm_mol = mm_mol
        method._e_nuc_ext = None
        method._mm_integrals = None
        return method

    cls = QMMMSCF

    return lib.set_class(cls(method, mm_mol), (cls, method.__class__))

class QMMM:
    __name_mixin__ = 'QMMM'

_QMMM = QMMM

class QMMMSCF(QMMM):
    _keys = {'mm_mol'}
    _mm_integrals = None

    def __init__(self, method, mm_mol=None):
        self.__dict__.update(method.__dict__)
        if mm_mol is None:
            mm_mol = gto.Mole()
        self.mm_mol = mm_mol
        # A bare method returned by undo_qmmm may still carry an old private cache.
        self._e_nuc_ext = None
        self._mm_integrals = None

    def undo_qmmm(self):
        obj = lib.view(self, lib.drop_class(self.__class__, QMMM))
        del obj.mm_mol
        return obj

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        logger.info(self, '** Add background charges for %s **',
                    self.__class__.__name__)
        if self.verbose >= logger.DEBUG:
            logger.debug(self, 'Charge      Location')
            coords = self.mm_mol.atom_coords()
            charges = self.mm_mol.atom_charges()
            for i, z in enumerate(charges):
                logger.debug(self, '%.9g    %s', z, coords[i])
        return self

    def get_hcore(self, mol=None):
        if mol is None:
            mol = self.mol
        h1e = super().get_hcore(mol)
        plan = self._mm_integrals
        if plan is not None and plan.mol is mol and plan.mm is self.mm_mol:
            h1e += plan.potential()
        else:
            h1e -= _mm_charge_integrals(self.mm_mol, mol, int1e_grids)
        return h1e

    def energy_nuc(self):
        # interactions between QM nuclei and MM particles
        nuc = super().energy_nuc()

        e_nuc_ext = getattr(self, '_e_nuc_ext', None)
        if e_nuc_ext is None:
            coords = self.mm_mol.atom_coords()
            charges = self.mm_mol.atom_charges()
            nuclear_charges = self.mol.atom_charges()
            nuclear_coords = self.mol.atom_coords()
            r_nuc_ext = np.linalg.norm(nuclear_coords[None, :, :] - coords[:, None, :], axis = 2)
            if self.mm_mol.charge_model == 'gaussian':
                from scipy.special import erf
                expnts = np.sqrt(self.mm_mol.get_zetas())[:, None]
                safe_r = np.where(r_nuc_ext > 1e-12, r_nuc_ext, 1.0)
                kernel = np.where(
                    r_nuc_ext > 1e-12,
                    erf(expnts * safe_r) / safe_r,
                    (2.0 / np.sqrt(np.pi)) * expnts,
                )
                e_nuc_ext = np.einsum(
                    "qA->",
                    (nuclear_charges[None, :] * charges[:, None]) * kernel,
                )
            elif self.mm_mol.charge_model == 'point':
                e_nuc_ext = np.einsum("qA->", (nuclear_charges[None, :] * charges[:, None]) / r_nuc_ext)
            else:
                raise NotImplementedError(f"Unsupported MM charge_model={self.mm_mol.charge_model!r}")
            self._e_nuc_ext = e_nuc_ext
        nuc += e_nuc_ext
        return nuc

    def reset(self, mol=None):
        self._e_nuc_ext = None
        self._mm_integrals = None
        return super().reset(mol)

    to_gpu = utils.to_gpu
    def to_cpu(self):
        obj = self.undo_qmmm().to_cpu()
        obj = pyscf.qmmm.itrf.qmmm_for_scf(obj, self.mm_mol)
        return utils.to_cpu(self, obj)

    def Gradients(self):
        scf_grad = super().Gradients()
        return qmmm_grad_for_scf(scf_grad)


def add_mm_charges_grad(scf_grad, atoms_or_coords, charges, radii=None, unit=None):
    ''' Refer to the comments in the corresponding function in pyscf/qmmm/itrf.py '''
    assert (isinstance(scf_grad, gpu4pyscf.grad.rhf.Gradients))
    mol = scf_grad.mol
    if unit is None:
        unit = mol.unit
    mm_mol = mm_mole.create_mm_mol(atoms_or_coords, charges,
                                   radii=radii, unit=unit)
    mm_grad = qmmm_grad_for_scf(scf_grad)
    # Reuse the SCF update path so the nuclear/MM energy cache is invalidated.
    qmmm_for_scf(mm_grad.base, mm_mol)
    return mm_grad

mm_charge_grad = add_mm_charges_grad

def qmmm_grad_for_scf(scf_grad):
    ''' Refer to the comments in the corresponding function in pyscf/qmmm/itrf.py '''
    if getattr(scf_grad.base, 'with_x2c', None):
        raise NotImplementedError('X2C with QM/MM charges')

    # Avoid to initialize QMMMGrad twice
    if isinstance(scf_grad, QMMMGrad):
        return scf_grad

    assert (isinstance(scf_grad.base, gpu4pyscf.scf.hf.SCF) and
           isinstance(scf_grad.base, QMMM))

    return scf_grad.view(lib.make_class((QMMMGrad, scf_grad.__class__)))

def _mm_charge_integrals(mm_mol, mol, integral_fn):
    '''Using the specified integral_fn to compute MM charge integrals for a QM molecule.'''
    coords = mm_mol.atom_coords()
    charges = mm_mol.atom_charges()
    if mm_mol.charge_model == 'gaussian':
        expnts = mm_mol.get_zetas()
    else:
        expnts = None
    return integral_fn(mol, coords, charges = charges, charge_exponents = expnts)


class _PointChargeIntegrals:
    """Share the Hermite pair list between the external potential and its gradients.

    This object belongs to one fixed-geometry OMol25 evaluation. Only the
    integration plan depends on positions alone. Each charge assignment
    gets its own signed coefficients and nuclear energy.
    """

    def __init__(self, mol, mm, previous=None):
        from gpu4pyscf.df.j_engine_3c2e import Int3c2eOpt

        self.mol, self.mm = mol, mm
        self.coords = mm.atom_coords()
        if (previous is not None and previous.mol is mol and
                np.array_equal(previous.coords, self.coords)):
            self.opt = previous.opt
        else:
            aux = gto.fakemol_for_charges(self.coords)
            self.opt = Int3c2eOpt(mol, aux).build(cutoff=1e-12)
        charges = cupy.asarray(-mm.atom_charges(), dtype=np.float64)
        self.coeff = self.opt.auxmol.apply_C_dot(charges, axis=-1)

    def potential(self):
        return self.opt.mol.apply_CT_mat_C(self.opt.contract_auxvec(self.coeff))

    def gradient(self, dm):
        d = self.opt.mol.apply_C_mat_CT(dm)
        qm, mm = self.opt.ej_ip1(d, self.coeff)
        # ej_ip1 visits the lower triangle with half-weighted diagonal pairs.
        return (2. * qm).get(), (2. * mm).get()


def _mm_grad_rys(mol, mm_mol, dm):
    '''Compute (extra_force_qm, grad_hcore_mm) in a single Rys sum_ejk_int3c2e_ip1 pass.

    Replaces separate int1e_grids_ip1 (~9s) + int1e_grids_ip2 (~2.4s) calls for
    point-charge MM environments, sharding across all assigned PVC/GPU tiles.
    '''
    import ctypes
    from gpu4pyscf.lib import multi_gpu
    from gpu4pyscf.gto.mole import SortedMole
    from gpu4pyscf.df.int3c2e_bdiv import (
        Int3c2eOpt, int3c2e_scheme, _get_rys_table, libvhf_rys, _split_l_ctr_groups)

    mm_coords = mm_mol.atom_coords()
    n_mm = len(mm_coords)
    if n_mm == 0:
        return np.zeros((mol.natm, 3)), np.zeros((0, 3))
    mm_charges = cupy.asarray(-mm_mol.atom_charges(), dtype=np.float64)
    fakemol = gto.fakemol_for_charges(mm_coords)
    sorted_mol = SortedMole.from_mol(mol, decontract=True)
    opt = Int3c2eOpt(sorted_mol, fakemol).build(cutoff=1e-6)
    sorted_mol = opt.mol
    dm_s = sorted_mol.apply_C_mat_CT(cupy.asarray(dm))

    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(gout_width=54, deriv=(1, 0, 0))
    lmax = sorted_mol.uniq_l_ctr[:, 0].max()
    shm_size_max = shm_size[0, :lmax + 1, :lmax + 1].max()
    bas_ij_idx, shl_pair_offsets = sorted_mol.aggregate_shl_pairs(
        opt.bas_ij_cache, nsp_per_block[0] * 16)
    auxmol = opt.auxmol
    n_devs = multi_gpu.num_devices
    _mm_kgrp = 128 if n_devs == 1 else 64
    _, aux_counts = _split_l_ctr_groups(auxmol.uniq_l_ctr, auxmol.l_ctr_counts, [_mm_kgrp])
    ksh_offsets_cpu = np.append(0, np.cumsum(aux_counts))
    ksh_offsets_gpu = cupy.asarray(ksh_offsets_cpu + sorted_mol.nbas, dtype=np.int32)
    int3c2e_envs = opt.int3c2e_envs
    kern = libvhf_rys.sum_ejk_int3c2e_ip1

    n_devs = multi_gpu.num_devices
    n_ksh_blocks = len(ksh_offsets_cpu) - 1
    if n_devs > 1 and n_ksh_blocks >= n_devs and getattr(cupy, '__gpu4pyscf_cupy_facade__', False):
        k_splits = list(np.linspace(0, n_ksh_blocks, n_devs + 1, dtype=int))
        dm_h = dm_s.get()
        q_h = mm_charges.get()
        sp_off_h = shl_pair_offsets.get()
        bas_ij_h = bas_ij_idx.get()
        ksh_off_h = ksh_offsets_gpu.get()
        gout_h = gout_stride.get()
        n_sp_blocks = len(sp_off_h) - 1
        handles = []
        for d in range(n_devs):
            kb0, kb1 = int(k_splits[d]), int(k_splits[d + 1])
            if kb1 <= kb0:
                continue
            with cupy.cuda.Device(d):
                envs_d = int3c2e_envs if d == int3c2e_envs.device.id else int3c2e_envs.copy()
                rys_d = _get_rys_table()
                dm_d = cupy.asarray(dm_h)
                q_d = cupy.asarray(q_h)
                sp_off_d = cupy.asarray(sp_off_h)
                bas_ij_d = cupy.asarray(bas_ij_h)
                ksh_off_d = cupy.asarray(ksh_off_h[kb0:kb1 + 1], dtype=np.int32)
                gout_d = cupy.asarray(gout_h)
                de_d = cupy.zeros((mol.natm, 3))
                de_aux_d = cupy.zeros((n_mm, 3))
                err = kern(
                    ctypes.cast(de_d.data.ptr, ctypes.c_void_p),
                    ctypes.cast(de_aux_d.data.ptr, ctypes.c_void_p),
                    ctypes.cast(dm_d.data.ptr, ctypes.c_void_p),
                    ctypes.cast(q_d.data.ptr, ctypes.c_void_p),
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
                    ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0),
                    ctypes.c_int(n_mm), ctypes.c_int(mol.natm),
                    ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
                if err != 0:
                    raise RuntimeError('sum_ejk_int3c2e_ip1 failed in _mm_grad_rys')
                handles.append((d, de_d, de_aux_d, dm_d, q_d, sp_off_d, bas_ij_d, ksh_off_d, gout_d, envs_d, rys_d))
        de_sum = np.zeros((mol.natm, 3), dtype=np.float64)
        de_aux_sum = np.zeros((n_mm, 3), dtype=np.float64)
        for d, de_d, de_aux_d, *_rest in handles:
            with cupy.cuda.Device(d):
                de_sum += de_d.get()
                de_aux_sum += de_aux_d.get()
        return de_sum * 2.0, de_aux_sum * 2.0

    rys = _get_rys_table()
    de = cupy.zeros((mol.natm, 3))
    de_aux = cupy.zeros((n_mm, 3))
    err = kern(
        ctypes.cast(de.data.ptr, ctypes.c_void_p),
        ctypes.cast(de_aux.data.ptr, ctypes.c_void_p),
        ctypes.cast(dm_s.data.ptr, ctypes.c_void_p),
        ctypes.cast(mm_charges.data.ptr, ctypes.c_void_p),
        ctypes.c_int(1),
        ctypes.byref(int3c2e_envs), ctypes.byref(rys),
        ctypes.c_int(shm_size_max),
        ctypes.c_int(len(shl_pair_offsets) - 1),
        ctypes.c_int(n_ksh_blocks),
        ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
        ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.cast(ksh_offsets_gpu.data.ptr, ctypes.c_void_p),
        ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
        lib.c_null_ptr(),
        ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0),
        ctypes.c_int(n_mm), ctypes.c_int(mol.natm),
        ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('sum_ejk_int3c2e_ip1 failed in _mm_grad_rys')
    return (de * 2.0).get(), (de_aux * 2.0).get()


class QMMMGrad:
    __name_mixin__ = 'QMMM'

    def __init__(self, scf_grad):
        self.__dict__.update(scf_grad.__dict__)

    def _get_mm_grad_pair(self, dm, mol=None):
        if mol is None:
            mol = self.mol
        mm_mol = self.base.mm_mol
        dm2 = dm[0] + dm[1] if dm.ndim == 3 else dm
        dm2_gpu = cupy.asarray(dm2)
        cache = getattr(self, '_mm_grad_rys_cache', None)
        if (cache is not None and cache[0] == (id(mol), id(mm_mol)) and
                cache[1].shape == dm2_gpu.shape and bool(cupy.array_equal(cache[1], dm2_gpu))):
            return cache[2], cache[3]
        plan = getattr(self.base, '_mm_integrals', None)
        if plan is not None and plan.mol is mol and plan.mm is mm_mol:
            ef, gmm = plan.gradient(dm2_gpu)
        else:
            ef, gmm = _mm_grad_rys(mol, mm_mol, dm2_gpu)
        self._mm_grad_rys_cache = ((id(mol), id(mm_mol)), dm2_gpu.copy(), ef, gmm)
        return ef, gmm

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        logger.info(self, '** Add background charges for %s **',
                    self.__class__.__name__)
        if self.verbose >= logger.DEBUG1:
            logger.debug1(self, 'Charge      Location')
            coords = self.base.mm_mol.atom_coords()
            charges = self.base.mm_mol.atom_charges()
            for i, z in enumerate(charges):
                logger.debug1(self, '%.9g    %s', z, coords[i])
        return self

    def get_hcore(self, mol=None, exclude_ecp=False):
        ''' (QM 1e grad) + <-d/dX i|q_mm/r_mm|j>'''
        if mol is None:
            mol = self.mol
        g_qm = super().get_hcore(mol, exclude_ecp)
        g_qm += _mm_charge_integrals(self.base.mm_mol, mol, int1e_grids_ip1)
        return g_qm

    def extra_force(self, atom_id=None):
        assert atom_id is None
        dm = self.base.make_rdm1()
        if dm.ndim == 3: #UHF
            dm = dm[0] + dm[1]
        if getattr(self.base.mm_mol, 'charge_model', 'point') == 'point':
            e1_grad, _ = self._get_mm_grad_pair(dm, self.mol)
            e1_grad = e1_grad + super().extra_force()
            return e1_grad
        h1 = _mm_charge_integrals(self.base.mm_mol, self.mol, int1e_grids_ip1)
        e1_grad = contract_h1e_dm(self.mol, h1, dm, hermi=1)
        e1_grad += super().extra_force()
        return e1_grad

    def grad_hcore_mm(self, dm, mol=None):
        r'''Nuclear gradients of the electronic energy
        with respect to MM atoms:

        ... math::
            g = \sum_{ij} \frac{\partial hcore_{ij}}{\partial R_{I}} P_{ji},

        where I represents MM atoms.

        Args:
            dm : array
                The QM density matrix.
        '''
        if mol is None:
            mol = self.mol
        mm_mol = self.base.mm_mol
        if getattr(mm_mol, 'charge_model', 'point') == 'point':
            _, gmm = self._get_mm_grad_pair(dm, mol)
            return gmm

        dm2 = dm[0] + dm[1] if getattr(dm, 'ndim', 2) == 3 else dm
        coords = mm_mol.atom_coords()
        charges = mm_mol.atom_charges()
        expnts = mm_mol.get_zetas()

        return int1e_grids_ip2(mol, coords, dm = dm2, charge_exponents = expnts).T.get() * charges[:, None]

    contract_hcore_mm = grad_hcore_mm

    def grad_nuc(self, mol=None, atmlst=None):
        if mol is None: mol = self.mol
        g_qm = super().grad_nuc(mol, atmlst)

        coords = self.base.mm_mol.atom_coords()
        charges = self.base.mm_mol.atom_charges()

        nuclear_charges = mol.atom_charges()
        nuclear_coords = mol.atom_coords()
        diff = nuclear_coords[None, :, :] - coords[:, None, :]
        r_nuc_ext = np.linalg.norm(diff, axis = 2)
        if self.base.mm_mol.charge_model == 'gaussian':
            from scipy.special import erf
            expnts = np.sqrt(self.base.mm_mol.get_zetas())[:, None]
            safe_r = np.where(r_nuc_ext > 1e-12, r_nuc_ext, 1.0)
            factor = np.where(
                r_nuc_ext > 1e-12,
                erf(expnts * safe_r) / safe_r**3
                - (2.0 * expnts / np.sqrt(np.pi)) * np.exp(-(expnts * safe_r)**2) / safe_r**2,
                0.0,
            )
        elif self.base.mm_mol.charge_model == 'point':
            factor = 1.0 / r_nuc_ext**3
        else:
            raise NotImplementedError(f"Unsupported MM charge_model={self.base.mm_mol.charge_model!r}")
        g_qm -= np.einsum("qA,qAd->Ad",
                          (nuclear_charges[None, :] * charges[:, None]) * factor,
                          diff)
        return g_qm

    def grad_nuc_mm(self, mol=None):
        '''Nuclear gradients of the QM-MM nuclear energy
        (point or Gaussian charge Coulomb interactions)
        with respect to MM atoms.
        '''
        if mol is None:
            mol = self.mol
        mm_mol = self.base.mm_mol
        coords = mm_mol.atom_coords()
        charges = mm_mol.atom_charges()

        nuclear_charges = mol.atom_charges()
        nuclear_coords = mol.atom_coords()
        diff = nuclear_coords[None, :, :] - coords[:, None, :]
        r_nuc_ext = np.linalg.norm(diff, axis = 2)
        if mm_mol.charge_model == 'gaussian':
            from scipy.special import erf
            expnts = np.sqrt(mm_mol.get_zetas())[:, None]
            safe_r = np.where(r_nuc_ext > 1e-12, r_nuc_ext, 1.0)
            factor = np.where(
                r_nuc_ext > 1e-12,
                erf(expnts * safe_r) / safe_r**3
                - (2.0 * expnts / np.sqrt(np.pi)) * np.exp(-(expnts * safe_r)**2) / safe_r**2,
                0.0,
            )
        elif mm_mol.charge_model == 'point':
            factor = 1.0 / r_nuc_ext**3
        else:
            raise NotImplementedError(f"Unsupported MM charge_model={mm_mol.charge_model!r}")
        g_mm = np.einsum("qA,qAd->qd",
                         (nuclear_charges[None, :] * charges[:, None]) * factor,
                         diff)
        return g_mm

    to_gpu = utils.to_gpu
    to_cpu = utils.to_cpu

_QMMMGrad = QMMMGrad

# Inject QMMM interface wrapper to other modules
gpu4pyscf.scf.hf.SCF.QMMM = mm_charge
gpu4pyscf.grad.rhf.Gradients.QMMM = mm_charge_grad
