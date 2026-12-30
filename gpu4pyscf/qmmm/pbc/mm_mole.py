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
# Author: Chenghan Li <lch004218@gmail.com>

import numpy
from pyscf import gto
from pyscf import pbc
from pyscf import qmmm
from pyscf.gto.mole import is_au
from pyscf.data.elements import charge
from pyscf.lib import param, logger
from scipy.special import lambertw
from pyscf import lib

import cupy as cp
from gpu4pyscf.lib import cupy_helper
from gpu4pyscf.qmmm.pbc.tools import get_multipole_tensors_pp, get_multipole_tensors_pg

contract = cupy_helper.contract

class Cell(qmmm.mm_mole.Mole, pbc.gto.Cell):
    '''Cell class for MM particles.

    Args:
        atoms : geometry of MM particles (unit Bohr).

            | [[atom1, (x, y, z)],
            |  [atom2, (x, y, z)],
            |  ...
            |  [atomN, (x, y, z)]]
        a : (3,3) ndarray
            Lattice primitive vectors. Each row represents a lattice vector
            Reciprocal lattice vectors are given by  b1,b2,b3 = 2 pi inv(a).T

    Kwargs:
        charges : 1D array
            fractional charges of MM particles
        rcut_ewald : float
            The real-space Ewald cutoff.
        rcut_hcore : float
            The cutoff for exact MM potential when computing hcore.
        zeta : 1D array
            Gaussian charge distribution parameter.
            rho(r) = charge * Norm * exp(-zeta * r^2)

    '''
    set_geom_ = NotImplemented

    def __init__(self, atoms, a,
            rcut_ewald=None, rcut_hcore=None,
            charges=None, zeta=None):
        pbc.gto.Cell.__init__(self)
        self.atom = self._atom = atoms
        self.unit = 'Bohr'
        self.charge_model = 'point'
        a = numpy.asarray(a, dtype=numpy.float64)
        assert a.shape == (3, 3) and abs(numpy.linalg.det(a)) > 1e-12, (
            "Lattice matrix a must be nonsingular (3, 3)"
        )
        self.a = a
        vol = abs(float(numpy.linalg.det(a)))
        heights = numpy.array([
            vol / numpy.linalg.norm(numpy.cross(a[1], a[2])),
            vol / numpy.linalg.norm(numpy.cross(a[2], a[0])),
            vol / numpy.linalg.norm(numpy.cross(a[0], a[1])),
        ], dtype=numpy.float64)
        min_height = float(numpy.min(heights))
        if rcut_ewald is None:
            rcut_ewald = min_height * 0.5
            logger.warn(self, "Setting rcut_ewald to be half minimum cell height")
        if rcut_hcore is None:
            rcut_hcore = min_height * 0.5
            logger.warn(self, "Setting rcut_hcore to be half minimum cell height")
        if rcut_ewald <= 0.0:
            raise ValueError(f"rcut_ewald must be strictly positive, got {rcut_ewald}")
        if rcut_hcore <= 0.0:
            raise ValueError(f"rcut_hcore must be strictly positive, got {rcut_hcore}")
        self.rcut_ewald = rcut_ewald
        self.rcut_hcore = rcut_hcore

        # Initialize ._atm and ._env to save the coordinates and charges and
        # other info of MM particles
        natm = len(atoms)
        _atm = numpy.zeros((natm,6), dtype=numpy.int32)
        _atm[:,gto.CHARGE_OF] = [charge(a[0]) for a in atoms]
        coords = numpy.asarray([a[1] for a in atoms], dtype=numpy.double)
        if charges is None:
            _atm[:,gto.NUC_MOD_OF] = gto.NUC_POINT
            charges = _atm[:,gto.CHARGE_OF:gto.CHARGE_OF+1]
        else:
            _atm[:,gto.NUC_MOD_OF] = gto.NUC_FRAC_CHARGE
            charges = numpy.asarray(charges)[:,numpy.newaxis]

        self._env = numpy.append(numpy.zeros(gto.PTR_ENV_START),
                                 numpy.hstack((coords, charges)).ravel())
        _atm[:,gto.PTR_COORD] = gto.PTR_ENV_START + numpy.arange(natm) * 4
        _atm[:,gto.PTR_FRAC_CHARGE] = gto.PTR_ENV_START + numpy.arange(natm) * 4 + 3

        if zeta is not None:
            self.charge_model = 'gaussian'
            zeta = numpy.asarray(zeta, dtype=float).ravel()
            self._env = numpy.append(self._env, zeta)
            _atm[:,gto.PTR_ZETA] = gto.PTR_ENV_START + natm*4 + numpy.arange(natm)

        self._atm = _atm

        eta, _ = self.get_ewald_params()
        e = self.precision
        Q = max(float(numpy.sum(self.atom_charges()**2)), 1.0)
        L = self.vol**(1/3)
        kmax = numpy.sqrt(3)*eta/2/numpy.pi * numpy.sqrt(lambertw( 4*Q**(2/3)/3/numpy.pi**(2/3)/L**2/eta**(2/3) / e**(4/3) ).real)
        a_norms = numpy.linalg.norm(self.lattice_vectors(), axis=1)
        self.mesh = numpy.maximum(numpy.ceil(a_norms * kmax).astype(int) * 2 + 1, 3)

        self._built = True

    def get_lattice_Ls(self, rcut=None):
        a = numpy.asarray(self.lattice_vectors(), dtype=numpy.float64)
        vol = abs(float(numpy.linalg.det(a)))
        heights = numpy.array([
            vol / numpy.linalg.norm(numpy.cross(a[1], a[2])),
            vol / numpy.linalg.norm(numpy.cross(a[2], a[0])),
            vol / numpy.linalg.norm(numpy.cross(a[0], a[1])),
        ], dtype=numpy.float64)
        if rcut is None:
            ew_cut = float(self.get_ewald_params()[1])
            rcut_hc = float(getattr(self, 'rcut_hcore', 0.0))
            rcut = max(ew_cut, rcut_hc)
        # Sources are reimaged into [-0.5, 0.5) fractional around qm_center, so
        # |f_k| <= 0.5; |n_k| <= ceil(rcut / h_k + 0.5) covers every image within rcut.
        nmax = numpy.maximum(numpy.ceil(float(rcut) / heights + 0.5).astype(int), 1)
        Ts = lib.cartesian_prod((
            numpy.arange(-int(nmax[0]), int(nmax[0]) + 1),
            numpy.arange(-int(nmax[1]), int(nmax[1]) + 1),
            numpy.arange(-int(nmax[2]), int(nmax[2]) + 1),
        ))
        Lall = numpy.dot(Ts, a)
        return Lall

    def get_ewald_params(self, precision=None, rcut=None):
        if rcut is None:
            ew_cut = self.rcut_ewald
        else:
            ew_cut = rcut
        if precision is None:
            precision = self.precision
        e = precision
        Q = max(float(numpy.sum(self.atom_charges()**2)), 1.0)
        ew_eta = 1 / ew_cut * numpy.sqrt(lambertw(1/e*numpy.sqrt(Q/2/self.vol)).real)
        return ew_eta, ew_cut

    def get_ewald_pot(self, coords1, coords2=None, charges2=None, zetas2=None):
        assert self.dimension == 3
        assert (coords2 is None and charges2 is None) or \
            (coords2 is not None and charges2 is not None and
             (self.charge_model != 'gaussian' or zetas2 is not None))
        coords1 = cp.asarray(coords1)
        if coords2 is not None:
            coords2 = cp.asarray(coords2)

        if charges2 is not None:
            assert len(charges2) == len(coords2)
            charges2 = cp.asarray(charges2)
            coords2 = cp.asarray(coords2)
        else:
            coords2 = coords1

        ew_eta, ew_cut = self.get_ewald_params()
        mesh = self.mesh

        logger.debug(self, f"Ewald exponent {ew_eta}")

        a_host = numpy.asarray(self.lattice_vectors(), dtype=numpy.float64)
        vol = abs(float(numpy.linalg.det(a_host)))
        ew_bg = float(numpy.pi / (ew_eta**2 * vol))
        qm_center = cp.mean(coords1, axis=0)
        rmax_qm_val = float(cp.max(cp.linalg.norm(coords1 - qm_center[None, :], axis=-1)))

        # Reimage external MM sources into [-0.5, 0.5) fractional cell around qm_center
        # so unwrapped input coordinates yield exact periodic-invariant potentials.
        if charges2 is not None:
            a_dev = cp.asarray(a_host, dtype=cp.float64)
            inv_a = cp.linalg.inv(a_dev)
            delta2 = coords2 - qm_center[None, :]
            frac2 = delta2 @ inv_a
            coords2 = qm_center[None, :] + (frac2 - cp.rint(frac2)) @ a_dev

        r_bound = max(float(ew_cut), float(self.rcut_hcore)) + rmax_qm_val
        if charges2 is not None and self.charge_model == 'gaussian':
            min_expnt_h = float(cp.min(cp.asarray(zetas2)))
            max_ewrcut_h = float(pbc.gto.cell._estimate_rcut(min_expnt_h, 0, 1., self.precision))
            r_bound = max(r_bound, max_ewrcut_h + rmax_qm_val)
        Lall = cp.asarray(self.get_lattice_Ls(rcut=r_bound))

        all_coords2 = (coords2[None,:,:] - Lall[:,None,:]).reshape(-1,3)
        all_coords2 = cp.asarray(all_coords2)
        if charges2 is not None:
            all_charges2 = cp.hstack([charges2] * len(Lall))
            all_zetas2 = cp.hstack([cp.asarray(zetas2)] * len(Lall)) if self.charge_model == 'gaussian' else None
        else:
            all_charges2 = None
            all_zetas2 = None
        dist2 = all_coords2 - qm_center[None]
        dist2 = contract('jx,jx->j', dist2, dist2)

        # Pre-filter external MM images to dist2 <= r_bound^2 before pairwise (N_qm, N_img) loops.
        # Every real-space mask (rcut_hcore, Gaussian max_ewrcut + rmax_qm, ew_cut + rmax_qm)
        # is a strict subset of dist2 <= r_bound^2, eliminating 30-80x redundant memory & int32 overflow.
        if all_charges2 is not None:
            keep_bound = dist2 <= (r_bound * r_bound + 1e-6)
            all_coords2 = cp.ascontiguousarray(all_coords2[keep_bound])
            all_charges2 = cp.ascontiguousarray(all_charges2[keep_bound])
            if all_zetas2 is not None:
                all_zetas2 = cp.ascontiguousarray(all_zetas2[keep_bound])
            dist2 = cp.ascontiguousarray(dist2[keep_bound])

        if all_charges2 is not None:
            ewovrl0 = cp.zeros(len(coords1))
            ewovrl1 = cp.zeros((len(coords1), 3))
            ewovrl2 = cp.zeros((len(coords1), 3, 3))
        else:
            ewovrl00 = cp.zeros((len(coords1), len(coords1)))
            ewovrl01 = cp.zeros((len(coords1), len(coords1), 3))
            ewovrl11 = cp.zeros((len(coords1), len(coords1), 3, 3))
            ewovrl02 = cp.zeros((len(coords1), len(coords1), 3, 3))
            ewself00 = cp.zeros((len(coords1), len(coords1)))
            ewself01 = cp.zeros((len(coords1), len(coords1), 3))
            ewself11 = cp.zeros((len(coords1), len(coords1), 3, 3))
            ewself02 = cp.zeros((len(coords1), len(coords1), 3, 3))

        n_img_active = max(len(all_coords2), 1)
        mem_avail = cupy_helper.get_avail_mem()
        # Conservative 256 B/pair estimate + cap blksize to avoid 32-bit SYCL index overflow.
        blksize = max(1, min(int(mem_avail / 256 / 3 / n_img_active), int(5e7 // n_img_active)))
        if len(all_coords2) > 0:
            for i0, i1 in lib.prange(0, len(coords1), blksize):
                R = coords1[i0:i1,None,:] - all_coords2[None,:,:]
                r = cp.linalg.norm(R, axis=-1)
                r[r<1e-16] = 1e100
                rmax_qm = max(cp.linalg.norm(coords1 - cp.mean(coords1, axis=0), axis=-1))

                # subtract the real-space Coulomb already included in hcore/QM-QM
                if all_charges2 is not None:
                    mask = dist2 <= self.rcut_hcore**2
                    if bool(cp.any(mask)):
                        Tij, Tija, Tijab = get_multipole_tensors_pp(R[:,mask], [0,1,2], r[:,mask])
                        charges = all_charges2[mask]
                        ewovrl0[i0:i1] += -contract('ij,j->i', Tij, charges)
                        ewovrl1[i0:i1] += -contract('j,ija->ia', charges, Tija)
                        ewovrl2[i0:i1] += -contract('j,ijab->iab', charges, Tijab) / 3
                else:
                    # Subtract exactly the central-cell (L=0) QM-QM interactions,
                    # consistent with grad_ewald in qmmm/pbc/itrf.py and independent
                    # of rcut_hcore (so QM images never leak in and no QM atom is truncated).
                    R0 = coords1[i0:i1, None, :] - coords1[None, :, :]
                    r0 = cp.linalg.norm(R0, axis=-1)
                    r0[r0 < 1e-16] = 1e100
                    Tij, Tija, Tijab = get_multipole_tensors_pp(R0, [0,1,2], r0)
                    ewovrl00[i0:i1] += -Tij
                    ewovrl01[i0:i1] +=  Tija
                    ewovrl11[i0:i1] +=  Tijab
                    ewovrl02[i0:i1] += -Tijab / 3
                    R0 = r0 = None

                # difference between MM gaussain charges and MM point charges
                if all_charges2 is not None and self.charge_model == 'gaussian':
                    zetas = cp.asarray(zetas2)
                    mask = dist2 > self.rcut_hcore**2
                    min_expnt = cp.min(zetas)
                    max_ewrcut = pbc.gto.cell._estimate_rcut(min_expnt, 0, 1., self.precision)
                    cut2 = (max_ewrcut + rmax_qm)**2
                    mask = mask & (dist2 <= cut2)
                    expnts = cp.sqrt(all_zetas2[mask])
                    if expnts.size != 0:
                        r_ = r[:,mask]
                        R_ = R[:,mask]
                        Tij, Tija, Tijab = get_multipole_tensors_pg(R_, expnts, [0,1,2], r_)
                        ewovrl0[i0:i1] -= contract('ij,j->i', Tij, all_charges2[mask])
                        ewovrl1[i0:i1] -= contract('j,ija->ia', all_charges2[mask], Tija)
                        ewovrl2[i0:i1] -= contract('j,ijab->iab', all_charges2[mask], Tijab) / 3

                # ewald real-space sum
                if all_charges2 is not None:
                    cut2 = (ew_cut + rmax_qm)**2
                    mask = dist2 <= cut2
                    if bool(cp.any(mask)):
                        r_ = r[:,mask]
                        R_ = R[:,mask]
                        all_charges2_ = all_charges2[mask]
                        Tij, Tija, Tijab = get_multipole_tensors_pg(R_, ew_eta, [0,1,2], r_)
                        ewovrl0[i0:i1] += contract('ij,j->i', Tij, all_charges2_)
                        ewovrl1[i0:i1] += contract('j,ija->ia', all_charges2_, Tija)
                        ewovrl2[i0:i1] += contract('j,ijab->iab', all_charges2_, Tijab) / 3
                else:
                    r_ = r
                    R_ = R
                    Tij, Tija, Tijab = get_multipole_tensors_pg(R_, ew_eta, [0,1,2], r_)
                    Tij = cp.sum(Tij.reshape(i1-i0, len(Lall), len(coords1)), axis=1)
                    Tija = cp.sum(Tija.reshape(i1-i0, len(Lall), len(coords1), 3), axis=1)
                    Tijab = cp.sum(Tijab.reshape(i1-i0, len(Lall), len(coords1), 3, 3), axis=1)
                    ewovrl00[i0:i1] += Tij
                    ewovrl01[i0:i1] -= Tija
                    ewovrl11[i0:i1] -= Tijab
                    ewovrl02[i0:i1] += Tijab / 3
                Tij = Tijab = None

                if all_charges2 is None:
                    ewself01[i0:i1] += 0
                    ewself02[i0:i1] += 0
                    ewself00[i0:i1] += -cp.eye(len(coords1))[i0:i1] * 2 * ew_eta / cp.sqrt(cp.pi)
                    ewself11[i0:i1] += -contract('ij,ab->ijab', cp.eye(len(coords1))[i0:i1], cp.eye(3)) \
                            * 4 * ew_eta**3 / 3 / cp.sqrt(cp.pi)

                r_ = R_ = all_charges2_ = None

        R = r = dist2 = all_charges2 = all_zetas2 = mask = None

        # g-space sum (using g grid)
        logger.debug(self, f"Ewald mesh {mesh}")

        Gv, Gvbase, weights = self.get_Gv_weights(mesh)
        Gv = cp.asarray(Gv)
        absG2 = contract('gx,gx->g', Gv, Gv)
        absG2[absG2==0] = 1e200

        coulG = 4*cp.pi / absG2
        coulG *= weights
        # NOTE Gpref is actually Gpref*2
        Gpref = cp.exp(-absG2/(4*ew_eta**2)) * coulG

        if charges2 is not None:
            # Batch over MM coords2 so large solvated boxes (N_mm = 50k-200k, nG = 15k-30k)
            # never exceed GPU HBM or trigger 32-bit SYCL kernel index overflow.
            nG = max(len(Gv), 1)
            mm_blk = max(1, min(4096, int(5e7 // nG)))
            zcosGvR2 = cp.zeros(nG, dtype=cp.float64)
            zsinGvR2 = cp.zeros(nG, dtype=cp.float64)
            for j0, j1 in lib.prange(0, len(coords2), mm_blk):
                coords_b = cp.ascontiguousarray(coords2[j0:j1].copy())
                q_b = cp.ascontiguousarray(charges2[j0:j1].copy())
                GvR2_b = contract('gx,ix->ig', Gv, coords_b)
                cos_b = cp.cos(GvR2_b)
                sin_b = cp.sin(GvR2_b)
                zc_b = contract('i,ig->g', q_b, cos_b)
                zs_b = contract('i,ig->g', q_b, sin_b)
                zcosGvR2 += zc_b
                zsinGvR2 += zs_b
                # Ensure async SYCL GEMMs finish before releasing temporary USM buffers.
                if hasattr(cp, 'cuda'):
                    cp.cuda.get_current_stream().synchronize()
                coords_b = q_b = GvR2_b = cos_b = sin_b = zc_b = zs_b = None

            GvR1 = contract('gx,ix->ig', Gv, coords1)
            cosGvR1 = cp.cos(GvR1)
            sinGvR1 = cp.sin(GvR1)
            # qm pc - mm pc
            ewg0  = contract('ig,g->i', cosGvR1, zcosGvR2 * Gpref)
            ewg0 += contract('ig,g->i', sinGvR1, zsinGvR2 * Gpref)
            # qm dip - mm pc
            tempGsR2  = contract('gx,g->gx', Gv, zsinGvR2 * Gpref)
            ewg1  = contract('gx,ig->ix', tempGsR2, cosGvR1)
            tempGcR2  = contract('gx,g->gx', Gv, zcosGvR2 * Gpref)
            ewg1 -= contract('gx,ig->ix', tempGcR2, sinGvR1)
            # qm quad - mm pc
            temp  =  contract('gx,gy->gxy', tempGcR2, Gv)
            ewg2  = -contract('gxy,ig->ixy', temp, cosGvR1)
            temp  =  contract('gx,gy->gxy', tempGsR2, Gv)
            ewg2 += -contract('gxy,ig->ixy', temp, sinGvR1)
            ewg2 /= 3
        else:
            GvR2 = contract('gx,ix->ig', Gv, coords2)
            cosGvR2 = cp.cos(GvR2)
            sinGvR2 = cp.sin(GvR2)
            # qm pc - qm pc
            #ewg00  = contract('ig,jg,g->ij', cosGvR2, cosGvR2, Gpref)
            #ewg00 += contract('ig,jg,g->ij', sinGvR2, sinGvR2, Gpref)
            temp   = contract('ig,g->ig', cosGvR2, Gpref)
            ewg00  = contract('ig,jg->ij', temp, cosGvR2)
            temp   = contract('ig,g->ig', sinGvR2, Gpref)
            ewg00 += contract('ig,jg->ij', temp, sinGvR2)
            # qm pc - qm dip
            #ewg01  = contract('gx,ig,jg,g->ijx', Gv, sinGvR2, cosGvR2, Gpref)
            #ewg01 -= contract('gx,ig,jg,g->ijx', Gv, cosGvR2, sinGvR2, Gpref)
            temp1   = contract('gx,g->gx', Gv, Gpref)
            temp   = contract('gx,ig->igx', temp1, sinGvR2)
            ewg01  = contract('igx,jg->ijx', temp, cosGvR2)
            temp   = contract('gx,ig->igx', temp1, cosGvR2)
            ewg01 -= contract('igx,jg->ijx', temp, sinGvR2)
            # qm dip - qm dip
            #ewg11  = contract('gx,gy,ig,jg,g->ijxy', Gv, Gv, cosGvR2, cosGvR2, Gpref)
            #ewg11 += contract('gx,gy,ig,jg,g->ijxy', Gv, Gv, sinGvR2, sinGvR2, Gpref)
            temp2   = contract('gx,gy->gxy', temp1, Gv)
            temp   = contract('gxy,ig->igxy', temp2, cosGvR2)
            ewg11  = contract('igxy,jg->ijxy', temp, cosGvR2)
            temp   = contract('gxy,ig->igxy', temp2, sinGvR2)
            ewg11 += contract('igxy,jg->ijxy', temp, sinGvR2)
            # qm pc - qm quad
            #ewg02  = -contract('gx,gy,ig,jg,g->ijxy', Gv, Gv, cosGvR2, cosGvR2, Gpref)
            #ewg02 += -contract('gx,gy,ig,jg,g->ijxy', Gv, Gv, sinGvR2, sinGvR2, Gpref)
            ewg02 = -ewg11 / 3

        temp = tempGcR2 = tempGsR2 = temp1 = temp2 = None

        if charges2 is not None:
            # Zero-mean point-Ewald background convention: subtract b * M where
            # b = pi / (eta^2 * V), eliminating splitting-parameter (eta) dependence
            # on charged QM-MM cross energies and aligning with classical MM -b M^2 / 2.
            return (ewovrl0 + ewg0) - ew_bg * cp.sum(charges2), ewovrl1 + ewg1, ewovrl2 + ewg2
        else:
            # Subtract b = pi / (eta^2 * V) from the QM-QM monopole Ewald matrix so
            # QM-image energy includes -b Q^2 / 2 and is strictly eta-independent.
            return (ewovrl00 + ewself00 + ewg00) - ew_bg, \
                   ewovrl01 + ewself01 + ewg01, \
                   ewovrl11 + ewself11 + ewg11, \
                   ewovrl02 + ewself02 + ewg02

def create_mm_mol(atoms_or_coords, a, charges=None, radii=None,
        rcut_ewald=None, rcut_hcore=None, unit='Angstrom'):
    '''Create an MM object based on the given coordinates and charges of MM
    particles.

    Args:
        atoms_or_coords : array-like
            Cartesian coordinates of MM atoms, in the form of a 2D array:
            [(x1, y1, z1), (x2, y2, z2), ...]
        a : (3,3) ndarray
            Lattice primitive vectors. Each row represents a lattice vector
            Reciprocal lattice vectors are given by  b1,b2,b3 = 2 pi inv(a).T

    Kwargs:
        charges : 1D array
            The charges of MM atoms.
        radii : 1D array
            The Gaussian charge distribuction radii of MM atoms.
        rcut_ewald : float
            The real-space Ewald cutoff.
        rcut_hcore : float
            The cutoff for exact MM potential whne computing hcore.
        unit : string
            The unit of the input. Default is 'Angstrom'.
    '''
    if isinstance(atoms_or_coords, numpy.ndarray):
        # atoms_or_coords == np.array([(xx, xx, xx)])
        # Patch ghost atoms
        atoms = [(0, c) for c in atoms_or_coords]
    elif (isinstance(atoms_or_coords, (list, tuple)) and
          atoms_or_coords and
          isinstance(atoms_or_coords[0][1], (int, float))):
        # atoms_or_coords == [(xx, xx, xx)]
        # Patch ghost atoms
        atoms = [(0, c) for c in atoms_or_coords]
    else:
        atoms = atoms_or_coords
    atoms = gto.format_atom(atoms, unit=unit)

    if radii is None:
        zeta = None
    else:
        radii = numpy.asarray(radii, dtype=float).ravel()
        if not numpy.all(numpy.isfinite(radii)) or numpy.any(radii <= 0.0):
            raise ValueError(
                "Gaussian MM radii must be finite and strictly positive; pass radii=None for point charges."
            )
        if not is_au(unit):
            radii = radii / param.BOHR
        zeta = 1 / radii**2

    kwargs = {'charges': charges, 'zeta': zeta}

    if not is_au(unit):
        a = a / param.BOHR
        if rcut_ewald is not None:
            rcut_ewald = rcut_ewald / param.BOHR
        if rcut_hcore is not None:
            rcut_hcore = rcut_hcore / param.BOHR

    if rcut_ewald is not None:
        kwargs['rcut_ewald'] = rcut_ewald
    if rcut_hcore is not None:
        kwargs['rcut_hcore'] = rcut_hcore

    return Cell(atoms, a, **kwargs)

create_mm_cell = create_mm_mol
