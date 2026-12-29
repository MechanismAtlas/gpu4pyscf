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

"""Private, per-evaluation SCF helpers for the SYCL OMol25 energy and gradients."""

import numpy as np
import cupy as cp
from gpu4pyscf.lib.cupy_helper import tag_array
from gpu4pyscf.df._metric_factor import cholesky, NotPositiveDefinite


def projected_pulay(fock, coeff, occ):
    """Return a closed-shell make_rdm1e using the physical occupied Fock.

    Diagonal orbital energies come from the extrapolated DIIS operator.
    For the derivative of the overlap constraint use the symmetric
    Lagrange multiplier Cocc.T F[D] Cocc instead. At self consistency
    this is the canonical formula in any occupied basis. Keep only the
    small occupied block across the SCF/gradient boundary.
    """
    occupations = cp.asnumpy(occ)
    n = np.count_nonzero(occupations)
    if not n or not np.all(occupations[:n] == 2.):
        # Fall back to the original gradient implementation at crossings.
        return None
    x = coeff[:, :n]
    f = x.T @ (fock @ x)
    multiplier = .5 * (f + f.T)

    def make_rdm1e(mo_energy, mo_coeff, mo_occ):
        c = mo_coeff[:, :n]
        return 2. * (c @ multiplier @ c.T)

    return make_rdm1e


def _closed_shell_error(s, d, f, q, source):
    """Return Qᵀ (SDF − FDS) Q using the exact projector from ClosedShell.

    The SCF driver removes array tags after building the potential. Only
    reuse the factors when the untagged view still has the original data
    pointer and layout. The source object keeps that allocation alive.
    """
    if (source is None or q is None or q.ndim != 2 or d.ndim != 2 or
            s.ndim != 2 or f.ndim != 2 or not getattr(source, '_closed_shell', None) or
            source.shape != d.shape or source.strides != d.strides or
            source.data.ptr != d.data.ptr or any(
                a.dtype != np.float64 for a in (source, s, d, f, q))):
        return None
    occupied = source.occ_coeff
    left = q.T @ (s @ occupied)
    right = q.T @ (f.T @ occupied)
    product = left @ right.T
    return (2. * (product - product.T)).ravel()


class _DevicePulay:
    """In-core closed-shell DIIS on the active SYCL stream.

    The lower triangle of the antisymmetric error suffices. Its Gram
    matrix differs from the full one only by a uniform factor of two.
    Keep both histories, the small solve and the output on the device.
    """

    def __init__(self, s, x, nocc, history, driver):
        self.overlap = s
        self.orth = x
        self.s = cp.ascontiguousarray(s)
        self.x = cp.ascontiguousarray(x)
        self.nocc = nocc
        n, m = x.shape
        self.saved = cp.empty((history, n*(n+1)//2), dtype=np.float64)
        self.errors = cp.empty((history, m*(m+1)//2), dtype=np.float64)
        self.work = cp.empty((n+2*m)*nocc + m*m, dtype=np.float64)
        self.state = cp.empty(driver.onemkl_pulay_size(), dtype=np.float64)
        self.driver = driver
        self.head = self.count = 0

    @classmethod
    def create(cls, owner, s, d, f, source):
        from gpu4pyscf.lib.cupy_helper import get_avail_mem

        x = owner.Corth
        if (not getattr(cp, '__gpu4pyscf_cupy_facade__', False)
                or source is None or not 1 <= owner.space <= 8
                or owner.rollback or owner.damp or owner.min_space != 1
                or x is None or x.ndim != 2 or owner.incore is False
                or any(a.dtype != np.float64 for a in (s, d, f, x, source))):
            return None
        n, m = x.shape
        nocc = getattr(source, '_closed_shell', 0)
        if not 0 < nocc < m <= n <= 6144 or s.shape != (n, n):
            return None
        need = 8 * (owner.space * (n*(n+1) + m*(m+1))//2
                    + (n+2*m)*nocc + m*m + 4*n*n)
        if need > .25*get_avail_mem(exclude_memory_pool=True):
            return None
        from gpu4pyscf.lib.onemkl_lapack import libonemkl
        if not hasattr(libonemkl, 'onemkl_pulay'):
            return None
        return cls(s, x, nocc, owner.space, libonemkl)

    def update(self, s, d, f, x, source):
        import ctypes

        # The SCF driver strips the tag. Check identity and layout before
        # using the occupied factors in place of its density matrix.
        if (s is not self.overlap or x is not self.orth or source is None
                or getattr(source, '_closed_shell', 0) != self.nocc
                or d.data.ptr != source.data.ptr or d.strides != source.strides
                or source.shape != d.shape or f.shape != self.s.shape or d.shape != f.shape
                or any(a.dtype != np.float64 for a in (d, f, source))):
            return None
        n, m = x.shape
        c = getattr(source, 'occ_coeff', None)
        if c is None or c.dtype != np.float64 or c.shape != (n, self.nocc):
            return None
        if (c.strides[1] != 8 or c.strides[0] % 8 or
                not self.nocc*8 <= c.strides[0] <= 6144*8):
            c = cp.ascontiguousarray(c)
        fock = cp.ascontiguousarray(f)
        out = cp.empty_like(fock)

        def pointers(*args):
            return [ctypes.c_void_p(v.data.ptr) for v in args]

        count = min(len(self.saved), self.count + 1)
        status = self.driver.onemkl_pulay(
            *pointers(self.s, fock, self.x, c), n, m, self.nocc,
            c.strides[0]//8, count, self.head,
            *pointers(self.saved, self.errors, self.state, self.work, out))
        if status:
            raise RuntimeError('SYCL Pulay extrapolation failed (%d)' % status)
        self.count = count
        self.head = (self.head + 1) % len(self.saved)
        return out


def _condition_charge(model, fock, orbitals, step):
    """Use two powers of the fitted charge response in the grid transition.

    For a fixed set of orbitals the screened map is I + R. Apply it to
    the correction itself to obtain R^2 F. The quadratic term damps the
    large charge-transfer modes as the linear term strengthens the
    response of the others. Only the DIIS trial uses this polynomial.
    """
    first = model.apply(fock, orbitals)
    if first is fock or not 1 <= step <= 3:
        return first
    try:
        delta = first - fock
        second = model.apply(delta, orbitals)
        if second is delta:
            return first
        # Dampen the second step when the explicit K prefix expands.
        gain = (1.45, 1.1, 1.55)[step-1]
        return fock + (1.55 * gain) * delta + (1.2 * gain) * (second - delta)
    except cp.cuda.memory.OutOfMemoryError:
        return first


def _condition_rotation(fock, overlap, source, energy, step):
    """Rescale the mixed occupied-virtual block, preserving both diagonals.

    Damp rotations while K and the grid are predicted. At the first
    complete build, boost low-gap pairs with a bounded Lorentzian factor.
    S C is the dual basis, including when C has fewer columns than rows.
    """
    k = getattr(source, '_closed_shell', 0)
    if not k or step not in (1, 2, 3) or energy is None:
        return fock
    c = source.mo_coeff
    if (c.dtype != np.float64 or energy.shape != (c.shape[1],)
            or not 0 < k < c.shape[1] or fock.shape != (len(c), len(c))
            or overlap.shape != fock.shape):
        return fock
    try:
        occ = c[:, :k]
        dual = overlap @ occ
        action = fock @ occ
        if step < 3:
            # Project out occupied components without forming C_virtual.
            shift = -.3 * (action - dual @ (occ.T @ action))
        else:
            vir = c[:, k:]
            gap = cp.maximum(energy[k:, None] - energy[None, :k], .04)
            gain = .075 / (gap*gap + .36**2)
            shift = overlap @ (vir @ (gain * (vir.T @ action)))
        change = shift @ dual.T
        return fock + (change + change.T)
    except cp.cuda.memory.OutOfMemoryError:
        return fock


class ChargeResponse:
    """Screen a DIIS step in a small space of atomic charge fluctuations.

    The density fit maps a unit charge on each atom to symmetric AO
    matrices Q. For occupied-virtual matrix elements Qia and positive
    excitation gaps g, form H = V + 4 Qia g^-1 Qia.T once, with the
    Coulomb metric V of the charges. On later iterations project the
    independent-particle response to the proposed Fock matrix into this
    space and solve with H. This is a preconditioner only. Neither the
    physical potential nor the energy or gradient uses these charges.
    """

    @staticmethod
    def _orbitals(source, energy, *, shift=.1, minimum=.065):
        occ = getattr(source, '_closed_shell', 0)
        if not occ or energy is None or energy.ndim != 1:
            return None
        c = source.mo_coeff
        if c.dtype != np.float64 or c.shape[1] != energy.size or occ >= energy.size:
            return None
        # A positive shift limits the response of nearly degenerate pairs.
        gap = cp.maximum(energy[None, occ:] - energy[:occ, None] + shift, minimum)
        return c[:, :occ], c[:, occ:], gap

    @classmethod
    def plan(cls, mol, df, orbitals, *, sparse=False):
        fits = getattr(df, '_rsh_df', None)
        if not fits or len(fits) != 1:
            return None
        fit = next(iter(fits.values()))
        if fit._cderi is None or len(fit._cderi) != 1 or fit._aux_coef_host is None:
            return None
        b = fit._cderi[0]
        order = fit._aux_sorting
        if fit._cderi_idx is None or not len(fit._cderi_idx):
            return None
        addr = fit._cderi_idx[0]
        if (not isinstance(b, cp.ndarray) or b.ndim != 2 or
                not isinstance(addr, cp.ndarray) or addr.shape != (b.shape[1],)):
            return None
        if sparse and (addr.dtype != np.int32 or not 0 < addr.size <= mol.nao**2):
            return None
        if b.dtype != np.float32 and not (
                sparse and mol.nao <= 640 and b.dtype == np.float64):
            return None
        o, v, gap = orbitals
        n, m = mol.nao, mol.natm
        aux = fit.intopt.auxmol
        a = fit._aux_coef_host
        if a.shape != (aux.nao, b.shape[0]) or not aux.cart or n != len(o):
            return None
        # Include temporary layout conversions. All workers on this tile
        # might build their preconditioners concurrently.
        need = 12*m*n*n + 16*m*o.size + 2*a.nbytes
        if need > 2.5e9 or cp.cuda.runtime.memGetInfo()[0] < need + 8.e9:
            return None
        try:
            if not isinstance(order, slice):
                a = a[order]
            if sparse:
                from gpu4pyscf.df._exchange_metric import AtomicResponse
                metric, packed = cls._probes(mol, aux, a, b)
                return AtomicResponse.plan(metric, packed, addr, n)
            return cls(mol, aux, a, b, addr, o, v, gap)
        except cp.cuda.memory.OutOfMemoryError:
            return None
        except np.linalg.LinAlgError:
            return None

    @staticmethod
    def _probes(mol, aux, a, b):
        from pyscf import gto
        # A single normalized s Gaussian per atom, slightly wider on H.
        zeta = np.where(mol.atom_charges() <= 1, 1., 1.6)
        probes = gto.fakemol_for_charges(mol.atom_coords(), expnt=zeta)
        metric = probes.intor_symmetric('int2c2e')
        with aux.with_range_coulomb(0.):
            cross = gto.intor_cross('int2c2e_cart', probes, aux)
        # Use the same Cartesian transform as the exchange gradient. The
        # probe metric itself is the full Coulomb metric.
        weights = cp.asarray(cross) @ cp.asarray(a)
        if b.dtype == np.float64:
            # Keep the fit and projection in double precision. Round only
            # the packed probes consumed by the trial preconditioner.
            return metric, (weights @ b).astype(np.float32)
        return metric, weights.astype(np.float32) @ b

    def __init__(self, mol, aux, a, b, addr, o, v, gap):
        n, k = o.shape
        m = mol.natm
        metric, packed = self._probes(mol, aux, a, b)
        tmp = cp.zeros((n*n, m), dtype=np.float32)
        row, col = divmod(addr, n)
        tmp[addr] = packed.T
        tmp[col*n + row] = packed.T
        self.q = cp.ascontiguousarray(tmp.T)
        del tmp, packed
        occ = cp.ascontiguousarray(o.astype(np.float32))
        virt = cp.ascontiguousarray(v.astype(np.float32))
        h = (self.q.reshape(-1, n) @ occ).reshape(m, n, k).transpose(0, 2, 1)
        ov = (cp.ascontiguousarray(h).reshape(m*k, n) @ virt).reshape(m, k, -1)
        response = (ov / cp.sqrt(gap.astype(np.float32))).reshape(m, -1)
        chi = (response @ response.T).get().astype(np.float64)
        hessian = metric + 2. * (chi + chi.T)
        inverse = np.linalg.inv(hessian)
        if not np.isfinite(inverse).all() or np.max(np.abs(inverse)) > 1.e4:
            raise np.linalg.LinAlgError('Singular charge response')
        self.inverse = cp.asarray(np.ascontiguousarray(inverse))

    def apply(self, fock, orbitals):
        o, v, gap = orbitals
        delta = -v @ ((o.T @ (fock @ v)) / gap).T
        dm = (delta @ o.T).astype(np.float32)
        dq = 4. * (self.q @ dm.ravel()).astype(np.float64)
        charges = self.inverse @ dq
        corr = (self.q.T @ charges.astype(np.float32)).reshape(fock.shape)
        # Discard an ill-conditioned or nonfinite trial step.
        if not float(cp.max(cp.abs(corr))) < .5:
            return fock
        return fock + .91 * corr.astype(np.float64)


def _screen_fock(mf, st, source, energy, fock):
    """Precondition the trial Fock and the matching transferred history."""
    cycle = st['cyc']
    if not 3 <= cycle <= 12 or not st['last_gradient'] < .65:
        return fock
    # Require a well-behaved early step. A late first update can disrupt
    # DIIS on systems with persistent charge oscillations.
    if cycle > 4 and 'charge_response' not in st:
        return fock
    if 'charge_response' in st and st['charge_response'] is None:
        return fock
    try:
        orbitals = ChargeResponse._orbitals(source, energy, minimum=.04)
        if orbitals is None:
            return fock
        if 'charge_response' not in st:
            st['charge_response'] = ChargeResponse.plan(mf.mol, mf.with_df, orbitals, sparse=True)
        model = st['charge_response']
        if model is not None:
            return model.apply(fock, orbitals)
    except cp.cuda.memory.OutOfMemoryError:
        st['charge_response'] = None
    return fock


class PotentialEnergy:
    """Assemble the restricted hybrid potential and energy traces together.

    The direct SCF loop holds the core matrix fixed. Use its trace once,
    only in the energy call following that same potential construction.
    Keep strong references to the original arguments, including the
    density before any internal views or tagging.
    """

    def __init__(self, mf, kernel):
        self.n = n = mf.mol.nao
        self.kernel = kernel
        self.scratch = cp.empty(3*((n*n+2047)//2048) + 3, dtype=np.float64)
        self.sums = np.empty(3, dtype=np.float64)
        self.summary = mf.scf_summary
        self.original = mf.energy_elec
        self.core = self.pending = None

    def energy(self, dm=None, h1e=None, vhf=None):
        pending, self.pending = self.pending, None
        if (pending is not None and self.core is h1e and dm is pending[0]
                and vhf is pending[1]):
            e1 = pending[2]
            coul, exc = vhf.ecoul.real, vhf.exc.real
            e2 = coul + exc
            self.summary.update(e1=e1, e2=e2, coul=coul, exc=exc, exx=vhf.exx, enlc=vhf.enlc)
            return e1 + e2, e2
        self.core = h1e if isinstance(h1e, cp.ndarray) else None
        return self.original(dm, h1e, vhf)

    def assemble(self, dm, j, k, xc, exc, enlc):
        from ctypes import c_void_p

        self.pending = None
        args = (dm, j, k, xc)
        if self.core is not None:
            args += (self.core,)
        ptr, flags = [], 0
        for i, a in enumerate(args):
            if (not isinstance(a, cp.ndarray) or a.shape != (self.n, self.n)
                    or a.dtype != np.float64
                    or not (a.flags.c_contiguous or a.flags.f_contiguous)):
                return None
            flags |= int(a.flags.f_contiguous) << i
            ptr.append(int(a.data.ptr))
        if any(i != 3 and abs(p-ptr[3]) < xc.nbytes for i, p in enumerate(ptr)):
            return None
        core = c_void_p(ptr[4]) if self.core is not None else None
        rc = self.kernel(c_void_p(ptr[3]), c_void_p(ptr[1]), c_void_p(ptr[2]), c_void_p(ptr[0]),
                         core, c_void_p(self.scratch.data.ptr), c_void_p(self.sums.ctypes.data),
                         self.n, self.scratch.size, flags)
        if rc:
            raise RuntimeError(f'Restricted potential assembly failed ({rc})')
        coul = .5 * float(self.sums[0])
        exchange = .5 * float(self.sums[1]) - coul
        result = tag_array(xc, ecoul=coul, exc=exc+exchange, exx=exchange, enlc=enlc)
        if core is not None:
            self.pending = dm, result, float(self.sums[2])
        return result



class ClosedShell:
    """Reuse the occupied prefix during a single closed-shell SCF.

    Check the frontier on every solve. The complement from OccupiedSolver
    need not be energy sorted. A strictly positive gap between the blocks
    is sufficient. Use the normal assignment for ties and crossings.
    """

    def __init__(self, mf):
        self.nocc = mf.mol.nelectron // 2
        self.summary = mf.scf_summary
        self.assign = mf.get_occ
        self.density = mf.make_rdm1
        self.gradient = mf.get_grad
        self.occ = None

    def get_occ(self, mo_energy=None, mo_coeff=None):
        from pyscf.data.nist import HARTREE2EV

        n = self.nocc
        if (mo_energy is not None and mo_energy.ndim == 1 and
                0 < n < mo_energy.size and mo_coeff is not None and
                mo_coeff.dtype == np.float64 and mo_coeff.shape[1] == mo_energy.size):
            e = cp.asnumpy(mo_energy)
            h, l = e[:n].max(), e[n:].min()
            if l > h and np.isfinite(e).all():
                self.summary['gap'] = float((l - h) * HARTREE2EV)
                if self.occ is None or self.occ.size != e.size:
                    occ = np.zeros(e.size)
                    occ[:n] = 2.
                    self.occ = cp.asarray(occ)
                return self.occ
        self.occ = None
        return self.assign(mo_energy, mo_coeff)

    def make_rdm1(self, mo_coeff=None, mo_occ=None, **kwargs):
        if mo_occ is None or mo_occ is not self.occ or mo_coeff is None:
            return self.density(mo_coeff, mo_occ, **kwargs)
        occ = mo_coeff[:, :self.nocc]
        dm = (occ * 2.) @ occ.T
        return tag_array(dm, occ_coeff=occ, mo_occ=mo_occ, mo_coeff=mo_coeff,
                         _closed_shell=self.nocc)

    def get_grad(self, mo_coeff, mo_occ, fock_ao):
        if mo_occ is None or mo_occ is not self.occ:
            return self.gradient(mo_coeff, mo_occ, fock_ao)
        occ, vir = mo_coeff[:, :self.nocc], mo_coeff[:, self.nocc:]
        return (vir.T @ (fock_ao @ occ) * 2.).ravel()


class _OrbitalStep:
    """Energy minimization in independent occupied/virtual coordinates.

    Work in the overlap-orthonormal MO basis already selected by SCF. For
    a rotation parameter X with shape (virtual, occupied), the columns of
    (O + V X) Z remain orthonormal for Z Z.T = inv(I + X.T X). This map
    preserves the alpha and beta electron counts even near a crossing.
    """

    def __init__(self, coeff, energy, nelec):
        self.blocks = []
        self.size = 0
        for c, eps, n in zip(coeff, energy, nelec):
            gap = eps[n:, None] - eps[None, :n]
            # Precondition by the orbital energy differences. Bound the
            # inverse curvature in a nearly degenerate subspace.
            scale = 1 / np.sqrt(2 * np.maximum(gap + .1, .1))
            self.blocks.append((c[:, :n], c[:, n:], scale))
            self.size += scale.size

    def project(self, vector):
        offset = 0
        self.trial = []
        for occ, vir, scale in self.blocks:
            x = vector[offset:offset+scale.size].reshape(scale.shape) * scale
            offset += scale.size
            chol = np.linalg.cholesky(np.eye(x.shape[1]) + x.T @ x)
            z = np.linalg.inv(chol.T)
            self.trial.append((vir, scale, x, z, (occ + vir @ x) @ z))
        return np.stack([a @ a.T for *_, a in self.trial])

    def gradient(self, fock):
        # Differentiate the occupied projector, including its normalization.
        parts = []
        for f, (vir, scale, x, z, a) in zip(fock, self.trial):
            w = f @ a
            residual = vir.T @ w - (x @ z) @ (a.T @ w)
            parts.append((2 * (residual @ z.T) * scale).ravel())
        return np.concatenate(parts)

    def trial_density(self, vector):
        """Tag the two trial projectors with the factors that formed them."""
        dm = cp.asarray(self.project(vector))
        # Spin channels share the last dimension. Give padded columns zero
        # occupation, including a completely empty minority spin channel.
        n = max(a.shape[1] for *_, a in self.trial)
        coeff = np.zeros((2, dm.shape[1], n))
        occ = np.zeros((2, n))
        for s, (*_, a) in enumerate(self.trial):
            coeff[s, :, :a.shape[1]] = a
            occ[s, :a.shape[1]] = 1.
        return tag_array(dm, mo_coeff=cp.asarray(coeff), mo_occ=cp.asarray(occ))


def spin_restart(mf, coeff, energy):
    """Find a lower-energy seed for a stalled open-shell DIIS iteration.

    Only used for small molecules. Keep the short line search on the CPU
    and evaluate the full fine-grid energy and Fock matrix on the device.
    The final energy and forces require a subsequent converged SCF.
    """
    from scipy.optimize import minimize

    step = _OrbitalStep(cp.asnumpy(coeff), cp.asnumpy(energy), mf.mol.nelec)
    h = mf.get_hcore()
    best = np.inf
    seed = None
    count = 0

    def evaluate(vector):
        nonlocal best, seed, count
        dm = step.trial_density(vector)
        veff = mf.get_veff(mf.mol, dm)
        e = float(mf.energy_tot(dm=dm, h1e=h, vhf=veff))
        if e < best:
            best, seed = e, dm
        count += 1
        return e, step.gradient(cp.asnumpy(h + veff))

    minimize(evaluate, np.zeros(step.size), jac=True, method='L-BFGS-B',
             options=dict(maxiter=10, maxfun=11, ftol=2.e-13, gtol=2.e-7, maxls=6))
    if seed is None or not np.isfinite(best):
        raise RuntimeError('Nonfinite energy during open-shell orbital minimization')
    return seed, count


class OccupiedPotential:
    """Reconstruct a symmetric potential with the exact occupied action.

    X contains occupied orbitals multiplied by sqrt(m), with m = 2
    for RKS and m = 1 per spin for UKS. Its dual Q = S X / m obeys
    Q.T X = I. With D = V X - V0 X, X.T D is symmetric.
    H Q.T + Q H.T therefore maps X to D when H = D - Q (X.T D) / 2.
    The virtual-virtual block comes from the most recent full potential
    V0. Use only inside SCF, after a full build on the fine grid.
    The same completion works for XC and for exact exchange.
    """

    def __init__(self, overlap, *, incremental=False):
        self.overlap = overlap
        self.reference = None
        self.enabled = False
        self.incremental = incremental
        self.projection = None

    def half_matrix(self, x, vx, spin=None):
        """Return half of the reference plus an unsymmetrized update."""
        q = self.overlap @ x
        if spin is None:
            q *= .5
            reference = self.reference
        else:
            reference = self.reference[spin]
        d = vx - reference @ x
        h = d - .5 * q @ (x.T @ d)
        return .5 * reference + h @ q.T


def _extend_symmetric(a, size):
    """Extend a symmetric eigenproblem without changing its spectrum of interest."""
    n = len(a)
    if size == n:
        return a
    # Every extra eigenvalue lies strictly above the spectral radius.
    # The added axes are independent of the AO/orthogonalized subspace.
    bound = cp.max(cp.sum(cp.abs(a), axis=1))
    extended = cp.zeros((size, size), dtype=np.float64)
    extended[:n, :n] = a
    extended[n:, n:] = cp.diag(bound + cp.arange(1, size-n+1, dtype=np.float64))
    return extended


def _padded_eigh(a, size):
    n = len(a)
    e, v = cp.linalg.eigh(_extend_symmetric(a, size))
    return e[:n], v[:n, :n]


def _eigenpair_layout(x, n):
    """Require a physical square block with one unit stride, allowing padding."""
    if x.shape != (n, n) or x.dtype != np.float64:
        return None
    ptr = getattr(x.data, 'ptr', 0)
    if not ptr or ptr % 8:
        return None
    row, col = x.strides
    for leading, unit, trans in ((row, col, 1), (col, row, 0)):
        if unit == 8 and n*8 <= leading <= 16384*8 and leading % 8 == 0:
            return ptr, leading // 8, trans


def _eigenpair_check(kernel, a, w, v, overlap):
    """Fast acceptance only. Retain both independent FP64 products and all rows."""
    import ctypes as ct

    n = len(w)
    if (not 1 <= n <= 6144 or w.dtype != np.float64 or w.shape != (n,)
            or w.strides != (8,) or not getattr(w.data, 'ptr', 0) or w.data.ptr % 8):
        return False
    am, vm = _eigenpair_layout(a, n), _eigenpair_layout(v, n)
    if am is None or vm is None:
        return False
    gram = v.T @ v
    av = a @ v
    gm, pm = _eigenpair_layout(gram, n), _eigenpair_layout(av, n)
    if gm is None or pm is None:
        return False
    tmp = cp.empty(4*n, dtype=np.float64)
    norms = np.full((4, n), np.nan, dtype=np.float64)
    ptr = ct.c_void_p
    status = kernel(ptr(cp.cuda.get_current_stream().ptr), n,
                    ptr(am[0]), *am[1:], ptr(vm[0]), *vm[1:], ptr(w.data.ptr),
                    ptr(gm[0]), *gm[1:], ptr(pm[0]), *pm[1:], ptr(tmp.data.ptr),
                    ct.c_size_t(tmp.size), ptr(norms.ctypes.data))
    if status == 3:
        raise RuntimeError('SYCL eigenpair verification failed')
    if status or not np.isfinite(norms).all() or (norms < 0.).any():
        return False
    with np.errstate(over='ignore'):
        orth, residual, scaled, mag = np.sqrt(np.sum(norms, axis=1))
        if not np.isfinite(orth + residual + scaled + mag):
            return False
    # Leave a ten percent margin. Near either cutoff the original verifier
    # decides, so a different reduction order cannot promote borderline data.
    return bool(orth + residual / (1. + mag) < .9e-8 and (not overlap or scaled < .9e-5))


def _valid_eigenpairs(a, w, v, *, overlap=False):
    """Check every vector in working precision before accepting a solve."""
    if getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        from gpu4pyscf.lib.onemkl_lapack import libonemkl
        kernel = getattr(libonemkl, 'onemkl_eigenpair_norms', None)
        if kernel is not None:
            try:
                if _eigenpair_check(kernel, a, w, v, overlap):
                    return True
            except cp.cuda.memory.OutOfMemoryError:
                # Drop partially allocated temporaries before the existing check.
                pass
    gram = cp.linalg.norm(v.T @ v - cp.eye(len(a)))
    error = a @ v - v * w
    residual = cp.linalg.norm(error) / (1. + cp.linalg.norm(w))
    if overlap:
        # S^(-1/2) amplifies relative error in small eigenvalues. Reuse
        # the full residual, also checking it in each column's own scale.
        scaled = error / cp.maximum(cp.abs(w), 1.e-6)
        if not float(cp.linalg.norm(scaled)) < 1.e-5:
            return False
    return (float(gram + residual) < 1.e-8
            and (len(w) < 2 or bool(cp.all(w[1:] >= w[:-1]))))


def _async_eigh_size(n, *, exchange=False):
    """Select the solve dimension before reserving the oneMKL scratchpad."""
    if 128 <= n < 2048:
        return (n + 127) // 128 * 128
    # With the first exchange fit on a concurrent queue, PVC can return
    # nonorthogonal vectors even at the next multiple of 128. A 256-wide
    # alignment reduces retries. Check every physical eigenpair as usual.
    if exchange and 3072 <= n <= 6144:
        return (n + 255) // 256 * 256
    return n


class OverlapSolve:
    """Hide the first FP64 diagonalization behind the initial potential.

    Keep the original overlap for the independent residual check and
    synchronous retry. No SCF update depends on the pending buffers.
    """

    def __init__(self, s, *, exchange=False):
        self.s = s
        self.exchange = exchange
        self.handle = None
        self._staged = None

    @staticmethod
    def _can_stage(mf):
        # A user or embedding-specific overlap must go through get_ovlp.
        from gpu4pyscf.scf.hf import SCF
        return (getattr(cp, '__gpu4pyscf_cupy_facade__', False)
                and getattr(mf.get_ovlp, '__func__', None) is SCF.get_ovlp
                and not mf.mol.cart)

    @classmethod
    def stage(cls, mf):
        """Reuse the molecular Cartesian overlap buffer for the first solve.

        The integral and transformation consume the raw matrix on the parent
        stream. The native solve waits on its barrier before using scratch.
        The transformed overlap has its own storage for independent checks.
        """
        import ctypes as ct
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        from gpu4pyscf.lib.onemkl_lapack import libonemkl as lib
        from gpu4pyscf.pbc.gto.int1e import Mole, _check_opt

        mol = mf.mol
        n = mol.nao
        if (not cls._can_stage(mf) or not isinstance(mol, Mole)
                or _async_eigh_size(n) != n
                or not hasattr(libdpnp_helper, 'transpose_dsum')
                or not all(hasattr(lib, 'onemkl_dsyevd_' + k)
                           for k in ('start', 'finish', 'workspace'))):
            return None
        lib.onemkl_dsyevd_workspace.restype = ct.c_int64
        need = lib.onemkl_dsyevd_workspace(n)
        if not n*n <= need <= 8*n*n:
            return None
        q = cp.cuda.get_current_stream().ptr
        try:
            # Same molecular branch and precision as int1e_ovlp, with buf.
            opt = _check_opt(mol, 1, None, None, 1.e-4)
            if len(opt.bvkmesh_Ls) != 1 or not 0 < opt.cell.nao**2 <= need:
                return None
            work = cp.empty(need, dtype=np.float64)
            s = opt.intor('PBCint1e_ovlp', 1, (0, 0), buf=work)
        except cp.cuda.memory.OutOfMemoryError:
            return None
        job = cls(s)
        if (s.shape == (n, n) and s.dtype == np.float64 and s.flags.c_contiguous
                and (s.data.ptr + s.nbytes <= work.data.ptr
                     or work.data.ptr + work.nbytes <= s.data.ptr)):
            job._staged = (q, work)
        return job

    @staticmethod
    def _private_copy(s, q):
        """Form (S + S.T) * .5 without temporary square allocations."""
        import ctypes as ct
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper

        v = cp.empty(s.shape, dtype=np.float64)
        rt = cp.cuda.runtime
        rt.memcpy(v.data.ptr, s.data.ptr, s.nbytes, rt.memcpyDeviceToDevice)
        status = libdpnp_helper.transpose_dsum(
            ct.c_void_p(v.data.ptr), ct.c_int(len(s)), ct.c_int(1), ct.c_int(1), ct.c_void_p(q))
        if status:
            raise RuntimeError('SYCL overlap symmetrization failed')
        cp.multiply(v, .5, out=v)
        return v

    def start_for_setup(self, reserve):
        """Submit mandatory work first, then measure room for concurrent setup."""
        if self._staged is None and cp.cuda.runtime.memGetInfo()[0] <= reserve:
            return False
        try:
            self.start()
        except cp.cuda.memory.OutOfMemoryError:
            pass
        else:
            if self.handle is not None and cp.cuda.runtime.memGetInfo()[0] > reserve:
                return True
        # Join before releasing any buffer. Retry after eager setup with
        # the original private matrix and ordinary scratch allocation.
        self.finish()
        self._staged = self.v = self.w = self.scratch = None
        return False

    def start(self):
        import ctypes as ct
        from gpu4pyscf.lib.onemkl_lapack import libonemkl as lib
        if self.handle is not None:
            raise RuntimeError('Overlap solve already in progress')
        staged, self._staged = self._staged, None
        if self.s.dtype != np.float64 or not hasattr(lib, 'onemkl_dsyevd_start'):
            return
        s = self.s
        n = len(s)
        size = _async_eigh_size(n, exchange=self.exchange)
        lib.onemkl_dsyevd_workspace.restype = ct.c_int64
        lib.onemkl_dsyevd_start.restype = ct.c_void_p
        need = lib.onemkl_dsyevd_workspace(size)
        if need < 1:
            return

        # The native solve overwrites the columns of a private FP64 buffer.
        if (staged is not None and staged[0] == cp.cuda.get_current_stream().ptr
                and size == n and not self.exchange and staged[1].size == need):
            self.v = self._private_copy(s, staged[0])
            self.w = cp.empty(size, dtype=np.float64)
            self.scratch = staged[1]
        else:
            staged = None
            self.v = cp.ascontiguousarray(_extend_symmetric((s + s.T) * .5, size))
            self.w = cp.empty(size, dtype=np.float64)
            self.scratch = cp.empty(need, dtype=np.float64)
        self.lib = lib
        self.handle = lib.onemkl_dsyevd_start(
            size, ct.c_void_p(self.v.data.ptr), ct.c_void_p(self.w.data.ptr),
            ct.c_void_p(self.scratch.data.ptr), ct.c_int64(need))

    def finish(self):
        """Join once even when building the initial potential raises."""
        import ctypes as ct
        if self.handle is None:
            return False
        err = self.lib.onemkl_dsyevd_finish(ct.c_void_p(self.handle))
        self.handle = None
        self.scratch = None
        return err == 0

    def _eigenpairs(self, s):
        if self.finish() and s is self.s:
            n = len(s)
            w, v = self.w[:n], self.v[:n, :n].T
            self.v = self.w = None
            if _valid_eigenpairs(s, w, v, overlap=True):
                self.min_eig = float(w[0]) if n > 0 else float('nan')
                return w, v
        w, v = _checked_eigh(s, overlap=True)
        self.min_eig = float(w[0]) if len(w) > 0 else float('nan')
        return w, v

    def __call__(self, s, verbose=None):
        from gpu4pyscf.scf.hf import check_linear_dependency
        return check_linear_dependency(s, solver=self._eigenpairs)


def _checked_eigh(a, *, overlap=False):
    """FP64 Hermitian solve with an independent residual and Gram check.

    On PVC, repeated oneMKL solves at some nonaligned dimensions can return
    nonorthogonal vectors without an error status. In particular a bad
    overlap solve invalidates every subsequent density. Retry in a different
    dimension before any of these vectors enter the SCF history.
    """
    n = len(a)
    a = (a + a.T) * .5
    aligned = (n + 127) // 128 * 128
    first = aligned if 128 <= n < 2048 else n
    for size in (first, aligned + 128, aligned + 256):
        w, v = _padded_eigh(a, size)
        if _valid_eigenpairs(a, w, v, overlap=overlap):
            return w, v
    raise np.linalg.LinAlgError('FP64 eigenpairs failed the residual or orthogonality check')


def _checked_overlap(s, verbose=None):
    from gpu4pyscf.scf.hf import check_linear_dependency
    def _solve(a):
        w, v = _checked_eigh(a, overlap=True)
        _checked_overlap.last_min_eig = float(w[0]) if len(w) > 0 else float('nan')
        return w, v
    return check_linear_dependency(s, solver=_solve)


_checked_overlap.last_min_eig = None


def _host_eigh(a):
    """Use host LAPACK for small Fock matrices in packed RKS calculations.

    Small repeated eigensolves on one tile compete for the same GPU.
    Check the result independently on the tile before using any vectors.
    """
    from scipy.linalg import eigh

    a = (a + a.T) * .5
    try:
        w, v = eigh(a.get().T, driver='evd', overwrite_a=True)
    except np.linalg.LinAlgError:
        pass
    else:
        w, v = cp.asarray(w), cp.asarray(v)
        if _valid_eigenpairs(a, w, v):
            return w, v
    return _checked_eigh(a)


def _checked_fock(h, s, overwrite=False, x=None, *, solver=_checked_eigh):
    if x is None:
        x = _checked_overlap(s)
    e, v = solver((x.T @ h) @ x)
    return e, x @ v


def _iterate_graph(f, oo, vo, vv, inv_gap, u, tol, maxiter):
    """Refine U in place. Return the two blocks of F [I; U], or None."""
    if getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        import ctypes
        from gpu4pyscf.lib.onemkl_lapack import libonemkl

        solve = getattr(libonemkl, 'onemkl_occupied_graph', None)
        n, nocc = len(f), len(oo)
        if (solve is not None and n <= 16384 and f.flags.c_contiguous and
                inv_gap.flags.c_contiguous and u.flags.c_contiguous):
            count = u.size
            w = cp.empty((n, nocc), dtype=np.float64)
            # Alternate iterate, U Wo, group sums and one final squared norm.
            work = cp.empty(2 * count + (count + 255) // 256 + 1, dtype=np.float64)
            args = [ctypes.c_void_p(t.data.ptr) for t in (f, inv_gap, u, w, work)]
            steps = solve(*args, n, nocc, maxiter, ctypes.c_double(tol))
            if steps < 0:
                raise RuntimeError('SYCL occupied-space iteration failed')
            return (w[:nocc], w[nocc:]) if steps else None

    previous = np.inf
    for _ in range(maxiter):
        top = oo + vo.T @ u
        bottom = vo + vv @ u
        residual = bottom - u @ top
        norm = float(cp.linalg.norm(residual))
        if norm < tol:
            return top, bottom
        if not np.isfinite(norm) or norm > 5. or norm > previous * .98:
            return None
        u -= residual * inv_gap
        previous = norm
    return None


def _positive_shift(vv, shift):
    """Certify Fvv - shift I by a norm bound, or request a Cholesky test."""
    if not getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        return False
    import ctypes
    from gpu4pyscf.lib.cupy_helper import get_avail_mem
    from gpu4pyscf.lib.onemkl_lapack import libonemkl

    n = len(vv)
    check = getattr(libonemkl, 'onemkl_positive_shift', None)
    if (check is None or not 256 <= n <= 6144 or vv.shape != (n, n)
            or vv.dtype != np.float64 or not vv.flags.c_contiguous):
        return False
    # Normalized matrix, Gram matrix, diagonal and reduction scratch.
    size = 2*n*n + n + (n*n+255)//256
    if size*8 > get_avail_mem(exclude_memory_pool=True) // 8:
        return False
    work = cp.empty(size, dtype=np.float64)
    status = check(ctypes.c_void_p(vv.data.ptr), ctypes.c_void_p(work.data.ptr),
                   n, ctypes.c_double(float(shift)))
    if status < 0:
        raise RuntimeError('SYCL positive definiteness test failed')
    return bool(status)


def _host_ritz(u, top, bottom):
    """Return occupied energies and the three factors completing the graph."""
    if not getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        return None
    import ctypes
    from gpu4pyscf.lib.onemkl_lapack import libonemkl

    driver = getattr(libonemkl, 'onemkl_occupied_ritz', None)
    v, n = u.shape
    if (driver is None or not 0 < n <= 768 or not 0 < v <= 16384
            or bottom.shape != u.shape or top.shape != (n, n)
            or any(x.dtype != np.float64 or not x.flags.c_contiguous
                   for x in (u, top, bottom))):
        return None
    p = n*n
    result = cp.empty(3*p+n, dtype=np.float64)
    args = [ctypes.c_void_p(x.data.ptr) for x in (u, top, bottom, result)]
    status = driver(*args, v, n)
    if status < 0:
        raise RuntimeError('SYCL occupied projection failed')
    if status == 0:
        return None
    q, a, b = result[:3*p].reshape(3, n, n)
    return result[3*p:], q, a, b


def _native_occupied(h, ref, nocc, tol, maxiter):
    """Solve in a fixed SCF frame. None requests a full diagonalization.

    Return NotImplemented for unsupported shapes or backends so the
    array implementation remains available on the same inputs.
    """
    if not getattr(cp, '__gpu4pyscf_cupy_facade__', False):
        return NotImplemented
    m, n = map(int, ref.shape)
    o = int(nocc)
    if (not (512 <= n <= 6144 and n <= m <= 8192 and 1 <= o <= 768 and o < n)
            or h.shape != (m, m) or ref.dtype != np.float64 or h.dtype != np.float64
            or not (h.flags.c_contiguous or h.flags.f_contiguous)
            or not ref.flags.c_contiguous):
        return NotImplemented
    import ctypes
    from gpu4pyscf.lib.cupy_helper import get_avail_mem
    from gpu4pyscf.lib.onemkl_lapack import libonemkl

    solve = getattr(libonemkl, 'onemkl_occupied_frame', None)
    if solve is None:
        return NotImplemented
    # Reuse one workspace for products in the retained subspace,
    # graph iterations, the spectral bound and the virtual complement.
    v = n - o
    peak = max(m*n, 3*v*o + (v*o + 255)//256 + 1,
               3*v*v + v + (v*v + 255)//256,
               2*m*o + n*o + v*o + 4*o*o + 1)
    capacity = n*n + v*o + n*o + 3*o*o + o + peak
    if 8*(capacity + m*n + n) > get_avail_mem(exclude_memory_pool=True) // 6:
        return NotImplemented
    w = cp.empty(n, dtype=np.float64)
    c = cp.empty((m, n), dtype=np.float64)
    work = cp.empty(capacity, dtype=np.float64)
    args = [ctypes.c_void_p(a.data.ptr) for a in (h, ref, w, c, work)]
    steps = solve(m, n, o, int(not h.flags.c_contiguous), *args,
                  ctypes.c_long(capacity), int(maxiter), ctypes.c_double(tol))
    if steps < 0:
        raise RuntimeError('SYCL occupied-space solver failed')
    if not steps:
        return None
    return w, c



def _occupied_eig(fock, reference, nocc, tol=1e-10, maxiter=48):
    """Return the canonical occupied orbitals, or None to request a full solve.

    The reference spans the retained overlap subspace, with C.T @ S @ C = I.
    In that frame, represent the occupied space by the graph [I, U.T].T.
    Its Riccati residual is the unnormalized off-diagonal Fock block.
    Work in FP64 throughout, including the occupied Rayleigh-Ritz solve.

    Only the occupied states need to be canonical for the density and
    energy-weighted density. The virtual columns form an orthonormal
    complement for the orbital gradient. Their energies are Rayleigh
    quotients, so this routine is private to the energy/gradient evaluator.
    """
    if (fock.dtype != np.float64 or reference.dtype != np.float64
            or not 0 < nocc < reference.shape[1]):
        return None
    native = _native_occupied(fock, reference, nocc, tol, maxiter)
    if native is not NotImplemented:
        return native
    f = reference.T @ (fock @ reference)
    f = (f + f.T) * .5
    oo = f[:nocc, :nocc].copy()
    vo = f[nocc:, :nocc].copy()
    vv = f[nocc:, nocc:].copy()
    eo, ev = cp.diag(oo).copy(), cp.diag(vv).copy()
    if not float(cp.min(ev) - cp.max(eo)) > .01:
        return None
    inv_gap = 1. / (ev[:, None] - eo[None, :])
    u = -vo * inv_gap
    blocks = _iterate_graph(f, oo, vo, vv, inv_gap, u, tol, maxiter)
    if blocks is None:
        return None
    top, bottom = blocks

    factors = _host_ritz(u, top, bottom)
    if factors is not None:
        eo, q, a, b = factors
    else:
        # Cholesky QR of the graph. Its Gram matrix is bounded below by I.
        from cupyx.scipy.linalg import solve_triangular
        eye = cp.eye(nocc)
        lower = cholesky(eye + u.T @ u)
        r = solve_triangular(lower, eye, lower=True).T
        focc = r.T @ (top + u.T @ bottom) @ r
        eo, rot = _checked_eigh(focc)
        q = r @ rot
        mix = solve_triangular(eye + lower, eye, lower=True)
        b = r @ mix
        a = mix + b

    # A small residual alone cannot exclude a level crossing. By interlacing,
    # lambda_min(Fvv) bounds the first omitted eigenvalue from below.
    if not float(cp.min(ev) - eo[-1]) > .005:
        return None
    shift = eo[-1] + 1.e-7
    if not _positive_shift(vv, shift):
        try:
            cholesky(vv - shift * cp.eye(vv.shape[0]))
        except NotPositiveDefinite:
            return None

    co, cv = reference[:, :nocc], reference[:, nocc:]
    vu = cv @ u
    occ = (co + vu) @ q

    # For P = [I; U] R, the complementary columns in the reference frame
    # are [0; I] - Z U.T, with Z = ([I; 0] + P) (I + lower)^-1.
    # Store Z as [A; U B] and compute just diag(Cv.T F Cv).
    vir = cv - (co @ a + vu @ b) @ u.T
    az = oo @ a + (vo.T @ u) @ b
    bz = vo @ a + (bottom - vo) @ b
    zfz = a.T @ az + b.T @ (u.T @ bz)
    ev += cp.sum(u * (u @ zfz - 2. * bz), axis=1)
    if not float(cp.min(ev) - eo[-1]) > 0:
        return None
    return cp.concatenate((eo, ev)), cp.hstack((occ, vir))


def _host_occupied_eig(fock, reference, nocc):
    """Solve the small occupied problem in a single host call.

    The rotation is returned in the orthonormal frame of the previous
    orbitals. An unsupported build, small gap or failed residual check
    requests the checked full solve.
    """
    import ctypes
    n = reference.shape[1]
    if (not 0 < nocc < n <= 512 or fock.dtype != np.float64
            or reference.dtype != np.float64):
        return None
    solve = getattr(cp.cuda.cublas._onemkl(), 'onemkl_occupied_host', None)
    if solve is None:
        return None
    f = reference.T @ (fock @ reference)
    f = cp.ascontiguousarray((f + f.T) * .5).get()
    rotation = np.empty((n, n))
    w = np.empty(n)
    args = [a.ctypes.data_as(ctypes.c_void_p) for a in (f, rotation, w)]
    if not solve(*args, ctypes.c_int(n), ctypes.c_int(nocc)):
        return None
    return cp.asarray(w), reference @ cp.asarray(rotation)


class OccupiedSolver:
    """Keep a single, well-conditioned MO frame for successive Fock matrices."""

    def __init__(self, mf, reference=None, *, host=False):
        self.full = mf.eig
        self.nocc = mf.mol.nelectron // 2
        self.reference = reference
        # Track the rapidly changing occupied space during the initial
        # iterations. Later steps and warm batches can use a fixed frame.
        self.solve = _host_occupied_eig if host else _occupied_eig
        self.refresh = (4 if host else 6) if reference is None else 0

    def __call__(self, h, s, overwrite=False, x=None):
        result = None
        if self.reference is not None:
            result = self.solve(h, self.reference, self.nocc)
        full_solve = result is None
        if full_solve:
            result = self.full(h, s, overwrite=overwrite, x=x)
        if full_solve or self.refresh:
            self.reference = cp.ascontiguousarray(result[1])
        if self.refresh:
            self.refresh -= 1
        return result


class GridCorrection:
    """Use a first-order grid correction during the initial SCF iterations.

    At the first fine-grid density, integrate on both grids. Linearize only
    the difference between the two semilocal energy functionals. The affine
    energy correction and the constant potential correction are derivatives
    of the same model. Discard it before testing convergence.
    """

    def __init__(self, integrate, coarse, fine, state, last=4):
        self.integrate = integrate
        self.coarse, self.fine = coarse, fine
        self.state = state
        self.last = last
        self.delta = None
        self.fine_reference = None

    @staticmethod
    def difference(dm, fine, coarse):
        n, e, v = fine
        nc, ec, vc = coarse
        dv = v - vc
        return n - nc, e - ec - float(cp.sum(dm * dv)), dv

    def __call__(self, mol, grids, xc, dm, *args, **kwargs):
        step = self.state['fine_steps']
        if grids is not self.fine or step < 1:
            self.delta = None
            self.fine_reference = None
            return self.integrate(mol, grids, xc, dm, *args, **kwargs)
        occupied = self.state.get('occupied_vxc')
        if step == 1:
            n, e, v = self.integrate(mol, grids, xc, dm, *args, **kwargs)
            # OccupiedPotential uses the virtual block of its last full integration.
            # Keep the two references separate while switching grids.
            if occupied is not None:
                self.fine_reference = occupied.reference
            nc, ec, vc = self.integrate(mol, self.coarse, xc, dm, *args, **kwargs)
            self.delta = self.difference(dm, (n, e, v), (nc, ec, vc))
            return n, e, v
        threshold = .009 if self.state.get('respond') else .004
        if step > self.last or self.delta is None or self.state['last_gradient'] < threshold:
            if occupied is not None and self.fine_reference is not None:
                occupied.reference = self.fine_reference
            self.fine_reference = None
            self.delta = None
            result = self.integrate(mol, grids, xc, dm, *args, **kwargs)
            if self.state.get('save_response'):
                # The caller later adds the Coulomb term in place.
                n, e, v = result
                self.state['fine_xc'] = n, e, v.copy()
            return result
        nc, ec, vc = self.integrate(mol, self.coarse, xc, dm, *args, **kwargs)
        dn, de, dv = self.delta
        self.state['predicted_step'] = step
        return nc + dn, ec + de + float(cp.sum(dm * dv)), vc + dv


class CoarseExchange:
    """Predict exchange on the coarse grid and during the grid transition.

    The initial MINAO density is not an occupied projector. Avoid its
    expensive full-rank factorization using an overlap-weighted guess.
    Subsequent predictions interpolate around a recent full DF build, with
    a screened atom-pair interaction in the symmetric orthogonal basis.
    When the row predictor reuses the last complete exchange, the same
    model estimates the change in its uncomputed tail. Neither predicted
    exchange nor coarse DIIS history is used to check convergence.
    """

    def __init__(self, mf, state, overlap=None):
        self.full = mf.get_k
        self.state = state
        self.s = mf.get_ovlp() if overlap is None else overlap
        self.anchor = None
        self.root = self.weight = None
        self.initial_range = None
        self.tail_density = None

    def first_fock(self, matrix, *, df):
        """Overlap the initial eigensolve with the first required exchange fit.

        The MINAO predictor skips the exact K, but provides its range parameters.
        The three-center integrals depend on geometry alone. Only the contraction
        with occupied orbitals must wait for the first Fock eigenvectors.
        """
        params, self.initial_range = self.initial_range, None
        if (params is None or self.state['cyc'] != 1
                or cp.cuda.runtime.memGetInfo()[0] < 42.e9):
            return _checked_eigh(matrix)
        from gpu4pyscf.lib.rys import _check_rsh_factors
        # Use exactly the signed omega and key chosen by _DFHF.get_k.
        omega, lr, sr = _check_rsh_factors(df.mol, *params)
        pending = OverlapSolve(matrix, exchange=True)
        pending.start()
        try:
            if pending.handle is not None:
                with df.range_coulomb(omega, lr, sr) as fit:
                    if fit._cderi is None:
                        fit.build(omega=omega, lr_factor=lr, sr_factor=sr)
            return pending._eigenpairs(matrix)
        finally:
            pending.finish()

    def prepare(self, mol, x):
        # S^(1/2) on the retained space, using the canonical orthogonalizer.
        vectors = x / cp.sqrt(cp.sum(x*x, axis=0))
        self.root = vectors @ (x.T @ self.s)
        xyz = mol.atom_coords()
        d2 = np.sum((xyz[:, None, :] - xyz[None, :, :])**2, axis=2)
        strength = .4 if self.state.get('short_transition') else .32
        gamma = cp.asarray(strength / np.sqrt(1. + d2 / 2.7**2))
        slices = mol.aoslice_by_atom()
        atom = cp.asarray(np.repeat(np.arange(mol.natm, dtype=np.int32),
                                    slices[:, 3] - slices[:, 2]))
        self.weight = gamma[atom[:, None], atom]

    def __call__(self, mol, dm, *args, **kwargs):
        if self.state['fine']:
            step = self.state.get('fine_steps', 0)
            prediction = self.state.get('exchange')
            # Only the partial updates around the last complete coarse
            # K can use its density. A fresh fine-grid anchor, a fallback
            # contraction or the final evaluations need no correction.
            respond = (prediction is not None and prediction.first == 0
                       and prediction.rotated and 1 <= step <= 3)
            if respond:
                # Only this call can confirm a partial build. A retry on
                # the same step may have fallen back to full exchange.
                prediction.updated = None
            if respond and step == 1 and self.anchor is not None:
                self.tail_density = self.anchor[1]
            self.anchor = None
            if not respond:
                self.tail_density = None
                if not self.state.get('native'):
                    self.root = self.weight = None
            k = self.full(mol, dm, *args, **kwargs)
            if (respond and prediction.updated == step and self.tail_density is not None
                    and self.root is not None):
                # Estimate only the omitted part of the exchange response.
                # Reduce the tail weight when the explicit prefix grows.
                early = step < getattr(prediction, 'expand', 3)
                if self.state.get('short_transition'):
                    scale = .24 if early else .15
                else:
                    scale = .18 if early else .09
                r = self.root
                delta = r @ (dm - self.tail_density) @ r
                k += scale * (r @ (self.weight * delta) @ r)
            if self.state.get('save_response') and self.root is not None:
                self.state['fine_k'] = self.root, self.weight, k.copy()
            return k
        step = self.state['cyc']
        if step == 1:
            if all(k in kwargs for k in ('omega', 'lr_factor', 'sr_factor')):
                self.initial_range = kwargs['omega'], kwargs['lr_factor'], kwargs['sr_factor']
            # An overlap-weighted occupied-space shift in the initial
            # MINAO guess reduces crossings with diffuse virtual orbitals.
            return .35 * (self.s @ dm @ self.s)
        if step in (3, 4, 6) and self.anchor is not None and self.root is not None:
            k, ref = self.anchor
            r = self.root
            return k + r @ (self.weight * (r @ (dm - ref) @ r)) @ r
        k = self.full(mol, dm, *args, **kwargs)
        self.anchor = (k, dm)
        return k


class FixedGeometry:
    """Within-call state for changes to the external one-electron potential."""

    def __init__(self):
        self.dm = self.mm_plan = self.coeff = None
        self.nuclear_plan = None
        self.retain = False
        self.delta = None

    def set_response(self, mf, dm, coarse, state):
        """Linearize the grid difference at the converged reference density."""
        if 'fine_k' not in state or 'fine_xc' not in state:
            return
        self.root, self.weight, self.k = state.pop('fine_k')
        self.coarse = coarse
        value = mf._numint.nr_rks(mf.mol, coarse, mf.xc, dm)
        self.delta = GridCorrection.difference(dm, state.pop('fine_xc'), value)

    def distance(self, dm, nocc):
        """Frobenius norm of the sines of the occupied principal angles."""
        c = getattr(dm, 'mo_coeff', None)
        if c is None:
            return 0.
        overlap = self.coeff[:, :nocc].T @ (self.s @ c[:, :nocc])
        return max(0., nocc - float(cp.sum(overlap * overlap)))**.5

    def predict_k(self, dm):
        # Reconstruct the screened response in the same Lowdin basis as
        # the reference. A modest extrapolation accelerates the first step.
        r = self.root
        update = r @ (dm - self.dm) @ r
        return self.k + 1.25 * r @ (self.weight * update) @ r

    def set_reference(self, mf, dm, veff, nlc):
        from gpu4pyscf.lib.cupy_helper import tag_array

        # The final SCF potential contains the frozen VV10 contribution.
        # Replace it with the potential at the native converged density.
        ni = mf._numint
        if nlc is not None:
            vnlc = getattr(ni, '_native_nlc_matrix', None)
            if vnlc is None:
                fresh = ni.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)
            else:
                fresh = (None, ni._last_nlc_energy, vnlc)
                ni._native_nlc_matrix = None
            veff = tag_array(veff - nlc[2] + fresh[2],
                             exc=veff.exc - veff.enlc + fresh[1], exx=veff.exx,
                             enlc=fresh[1], ecoul=veff.ecoul)
            nlc = fresh
        self.dm, self.coeff = dm, mf.mo_coeff
        self.df, self.ni = mf.with_df, ni
        self.grids, self.nlcgrids = mf.grids, mf.nlcgrids
        self.veff, self.nlc = veff, nlc


# Store only the isolated-atom projection. Geometry and spin occupations
# of a molecule are never stored in this bounded, process-local table.
_element_projections = {}


def _basis_signature(mol, atom, shells):
    from pyscf import gto
    rows = []
    for row in mol._bas[slice(*shells)]:
        np_, nc = row[gto.NPRIM_OF], row[gto.NCTR_OF]
        e, c = row[gto.PTR_EXP], row[gto.PTR_COEFF]
        rows.append((int(row[gto.ANG_OF]), int(row[gto.KAPPA_OF]), int(np_), int(nc),
                     mol._env[e:e+np_].tobytes(), mol._env[c:c+np_*nc].tobytes()))
    return mol.atom_symbol(atom), int(mol.atom_charge(atom)), tuple(rows)


def atomic_guess(mol, high_spin=False):
    """Assemble MINAO in host memory for small molecular RKS calculations."""
    from gpu4pyscf.scf import hf
    from pyscf import gto
    if (mol.cart or high_spin or mol.has_ecp() or not mol.natm
            or max(mol.atom_charges()) > 96):
        return hf.init_guess_by_minao(mol, high_spin)

    conf, keys = {}, {}
    atoms = [mol.atom_symbol(i) for i in range(mol.natm)]
    slices = mol.aoslice_by_atom()
    for i, name in enumerate(atoms):
        if name in keys:
            continue
        if gto.is_ghost_atom(name) or slices[i, 2] == slices[i, 3]:
            return hf.init_guess_by_minao(mol)
        key = _basis_signature(mol, i, slices[i, :2])
        keys[name] = key
        conf[name] = _element_projections.get(key)
    if any(v is None for v in conf.values()):
        # The standard implementation projects the isolated atom onto
        # the requested normalized basis. Keep host arrays across frames
        # without tying the cached values to a GPU context or its streams.
        projected = hf._atomic_minao_configs(mol)
        if len(_element_projections) + len(conf) > 128:
            _element_projections.clear()
        for name, key in keys.items():
            data = tuple(cp.asnumpy(a) for a in projected[name])
            conf[name] = _element_projections[key] = data

    n = sum(len(conf[name][0]) for name in atoms)
    occ = np.empty(n)
    coeff = np.zeros((mol.nao, n))
    dm = np.zeros((mol.nao, mol.nao))
    offset = 0
    for name, (_, _, a, b) in zip(atoms, slices):
        o, c, d = conf[name]
        end = offset + len(o)
        occ[offset:end] = o
        coeff[a:b, offset:end] = c
        dm[a:b, a:b] = d
        offset = end
    return tag_array(cp.asarray(dm), mo_coeff=cp.asarray(coeff), mo_occ=cp.asarray(occ))
