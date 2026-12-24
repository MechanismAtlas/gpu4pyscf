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
from gpu4pyscf.lib.cupy_helper import cholesky, tag_array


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
            scale = 1 / np.sqrt(2 * np.maximum(gap + .2, .1))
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
        dm = cp.asarray(step.project(vector))
        veff = mf.get_veff(mf.mol, dm)
        e = float(mf.energy_tot(dm=dm, h1e=h, vhf=veff))
        if e < best:
            best, seed = e, dm
        count += 1
        return e, step.gradient(cp.asnumpy(h + veff))

    minimize(evaluate, np.zeros(step.size), jac=True, method='L-BFGS-B',
             options=dict(maxiter=6, maxfun=7, ftol=2.e-13, gtol=2.e-7, maxls=6))
    if seed is None or not np.isfinite(best):
        raise RuntimeError('Nonfinite energy during open-shell orbital minimization')
    return seed, count


class OccupiedVxc:
    """Reconstruct a symmetric potential with the exact occupied action.

    X contains doubly occupied orbitals multiplied by sqrt(2). Its dual
    Q = S X / 2 obeys Q.T X = I. With D = V X - V0 X, X.T D is symmetric.
    H Q.T + Q H.T therefore maps X to D when H = D - Q (X.T D) / 2.
    The virtual-virtual block comes from the most recent full potential
    V0. Use only inside SCF, after a full build on the fine grid.
    """

    def __init__(self, overlap):
        self.overlap = overlap
        self.reference = None
        self.enabled = False

    def half_matrix(self, x, vx):
        """Return one half of the symmetric sum assembled in nr_rks."""
        q = (self.overlap @ x) * .5
        d = vx - self.reference @ x
        h = d - .5 * q @ (x.T @ d)
        return .5 * self.reference + h @ q.T


def _padded_eigh(a, size):
    """Extend a symmetric eigenproblem without changing its spectrum of interest."""
    n = len(a)
    if size == n:
        return cp.linalg.eigh(a)
    # Every extra eigenvalue lies strictly above the spectral radius.
    # The added axes are independent of the AO/orthogonalized subspace.
    bound = cp.max(cp.sum(cp.abs(a), axis=1))
    extended = cp.zeros((size, size), dtype=np.float64)
    extended[:n, :n] = a
    extended[n:, n:] = cp.diag(bound + cp.arange(1, size-n+1, dtype=np.float64))
    e, v = cp.linalg.eigh(extended)
    return e[:n], v[:n, :n]


def _checked_eigh(a):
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
        gram = cp.linalg.norm(v.T @ v - cp.eye(n))
        residual = cp.linalg.norm(a @ v - v * w) / (1. + cp.linalg.norm(w))
        if float(gram + residual) < 1e-8:
            return w, v
    raise np.linalg.LinAlgError('FP64 eigenpairs failed the residual or orthogonality check')


def _checked_overlap(s, verbose=None):
    from gpu4pyscf.scf.hf import check_linear_dependency
    return check_linear_dependency(s, solver=_checked_eigh)


def _checked_fock(h, s, overwrite=False, x=None):
    if x is None:
        x = _checked_overlap(s)
    e, v = _checked_eigh((x.T @ h) @ x)
    return e, x @ v


def _occupied_eig(fock, reference, nocc, tol=1e-10, maxiter=48):
    """Return the canonical occupied orbitals, or None to request a full solve.

    The reference spans the retained overlap subspace, with C.T @ S @ C = I.
    In that frame, represent the occupied space by the graph [I, U.T].T.
    Its Riccati residual is the unnormalized off-diagonal Fock block.
    Work in FP64 throughout, including the two small eigensolves.

    Only the occupied states need to be canonical for the density and
    energy-weighted density. The virtual columns form an orthonormal
    complement for the orbital gradient. Their energies are Rayleigh
    quotients, so this routine is private to the energy/gradient evaluator.
    """
    if (fock.dtype != np.float64 or reference.dtype != np.float64
            or not 0 < nocc < reference.shape[1]):
        return None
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
    previous = np.inf
    for _ in range(maxiter):
        top = oo + vo.T @ u
        bottom = vo + vv @ u
        residual = bottom - u @ top
        norm = float(cp.linalg.norm(residual))
        if norm < tol:
            break
        # Early changes of density may move the occupied space substantially.
        # A decreasing residual is cheap to refine compared with a full solve.
        if not np.isfinite(norm) or norm > 5. or norm > previous * .98:
            return None
        u -= residual * inv_gap
        previous = norm
    else:
        return None

    # Polar factor of [I, U.T].T followed by the occupied Rayleigh-Ritz solve.
    w, v = _checked_eigh(u.T @ u)
    s = cp.sqrt(1. + w)
    inv_root = (v / s) @ v.T
    mix = (v / (1. + s)) @ v.T
    focc = inv_root @ (top + u.T @ bottom) @ inv_root
    eo, rot = _checked_eigh(focc)

    # A small residual alone cannot exclude a level crossing. By interlacing,
    # lambda_min(Fvv) bounds the first omitted eigenvalue from below.
    if not float(cp.min(ev) - eo[-1]) > .005:
        return None
    try:
        cholesky(vv - (eo[-1] + 1e-7) * cp.eye(vv.shape[0]))
    except RuntimeError:
        return None

    co, cv = reference[:, :nocc], reference[:, nocc:]
    vu = cv @ u
    occ = (co + vu) @ (inv_root @ rot)
    vir = cv - ((co + vu @ mix) @ inv_root) @ u.T

    # In the reference frame the complementary columns are [0, I].T - Z U.T,
    # with Z = [I, (U mix).T].T inv_root. Compute just diag(Cv.T F Cv).
    z = mix @ inv_root
    az = oo @ inv_root + (vo.T @ u) @ z
    bz = vo @ inv_root + (bottom - vo) @ z
    zfz = inv_root @ az + z @ (u.T @ bz)
    ev += cp.sum(u * (u @ zfz - 2. * bz), axis=1)
    if not float(cp.min(ev) - eo[-1]) > 0:
        return None
    return cp.concatenate((eo, ev)), cp.hstack((occ, vir))


class OccupiedSolver:
    """Keep a single, well-conditioned MO frame for successive Fock matrices."""

    def __init__(self, mf, reference=None):
        self.full = mf.eig
        self.nocc = mf.mol.nelectron // 2
        self.reference = reference
        # Track the rapidly changing occupied space during the initial
        # iterations. Later steps and warm batches can use a fixed frame.
        self.refresh = 6 if reference is None else 0

    def __call__(self, h, s, overwrite=False, x=None):
        result = None
        if self.reference is not None:
            result = _occupied_eig(h, self.reference, self.nocc)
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

    def __call__(self, mol, grids, xc, dm, *args, **kwargs):
        step = self.state['fine_steps']
        if grids is not self.fine or step < 1:
            self.delta = None
            self.fine_reference = None
            return self.integrate(mol, grids, xc, dm, *args, **kwargs)
        occupied = self.state.get('occupied_vxc')
        if step == 1:
            n, e, v = self.integrate(mol, grids, xc, dm, *args, **kwargs)
            # OccupiedVxc uses the virtual block of its last full integration.
            # Keep the two references separate while switching grids.
            if occupied is not None:
                self.fine_reference = occupied.reference
            nc, ec, vc = self.integrate(mol, self.coarse, xc, dm, *args, **kwargs)
            dv = v - vc
            self.delta = n - nc, e - ec - float(cp.sum(dm * dv)), dv
            return n, e, v
        if step > self.last or self.delta is None or self.state['last_gradient'] < .004:
            if occupied is not None and self.fine_reference is not None:
                occupied.reference = self.fine_reference
            self.fine_reference = None
            self.delta = None
            return self.integrate(mol, grids, xc, dm, *args, **kwargs)
        nc, ec, vc = self.integrate(mol, self.coarse, xc, dm, *args, **kwargs)
        dn, de, dv = self.delta
        self.state['predicted_step'] = step
        return nc + dn, ec + de + float(cp.sum(dm * dv)), vc + dv


class CoarseExchange:
    """Predict exchange only while the coarse grid is active.

    The initial MINAO density is not an occupied projector. Avoid its
    expensive full-rank factorization using an overlap-weighted guess.
    Subsequent predictions interpolate around a recent full DF build, with
    a screened atom-pair interaction in the symmetric orthogonal basis.
    No approximate exchange or DIIS history crosses the fine-grid switch.
    """

    def __init__(self, mf, state):
        self.full = mf.get_k
        self.state = state
        self.s = mf.get_ovlp()
        self.anchor = None
        self.root = self.weight = None

    def prepare(self, mol, x):
        # S^(1/2) on the retained space, using the canonical orthogonalizer.
        vectors = x / cp.sqrt(cp.sum(x*x, axis=0))
        self.root = vectors @ (x.T @ self.s)
        xyz = mol.atom_coords()
        d2 = np.sum((xyz[:, None, :] - xyz[None, :, :])**2, axis=2)
        gamma = cp.asarray(.32 / np.sqrt(1. + d2 / 2.7**2))
        slices = mol.aoslice_by_atom()
        atom = cp.asarray(np.repeat(np.arange(mol.natm, dtype=np.int32),
                                    slices[:, 3] - slices[:, 2]))
        self.weight = gamma[atom[:, None], atom]

    def __call__(self, mol, dm, *args, **kwargs):
        if self.state['fine']:
            self.anchor = self.root = self.weight = None
            return self.full(mol, dm, *args, **kwargs)
        step = self.state['cyc']
        if step == 1:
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
        self.retain = False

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
