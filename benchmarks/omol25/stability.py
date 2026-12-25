# Licensed under the Apache License, Version 2.0.
"""Check unrestricted SCF stationary points on geometry-only CPU inputs.

A negative Hessian mode is a proposal. Directly re-evaluate the full
functional along an orthonormal path before reporting a descent direction.
The solver, stored controls and published labels stay independent.
"""

import argparse
from pathlib import Path

import numpy as np

import labels


def _arc(initial, proposed, overlap):
    """Interpolate real occupied subspaces using principal angles.

    A change of basis among occupied columns has no observable effect.
    The returned function evaluates the density for arbitrary arc parameter t.
    """
    x, y, s = (np.asarray(a) for a in (initial, proposed, overlap))
    if (x.ndim != 2 or y.shape != x.shape or s.shape != (len(x), len(x))
            or any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (x, y, s))):
        raise ValueError('Expected real, finite occupied coefficients and overlap')
    for a in (x, y):
        if not np.allclose(a.T @ s @ a, np.eye(a.shape[1]), atol=2.e-8, rtol=0.):
            raise ValueError('Occupied orbitals must be orthonormal in the AO metric')
    left, cosine, right = np.linalg.svd(x.T @ s @ y, full_matrices=False)
    x, y = x @ left, y @ right.T
    theta = np.arccos(np.clip(cosine, 0., 1.))
    delta = y - x * cosine

    def density(t):
        # sin(t theta) / sin(theta) has a finite limit at coincident orbitals.
        weight = t * np.sinc(t * theta / np.pi) / np.sinc(theta / np.pi)
        c = x * np.cos(t * theta) + delta * weight
        return c @ c.T

    return density


def _probe(energy, initial, proposed, overlap, e0, step):
    """Require descent on both sides, at two radii, above SCF noise."""
    e0 = labels.scalar(e0)
    if len(initial) != 2 or len(proposed) != 2 or not 0. < step < 1.:
        raise ValueError('Expected two spin channels and an interior arc step')
    paths = [_arc(x, y, overlap) for x, y in zip(initial, proposed)]

    def dm(t):
        return np.stack([path(t) for path in paths])

    samples = []

    def sample(h):
        minus, plus = (labels.scalar(energy(dm(t))) - e0 for t in (-h, h))
        if not np.isfinite([minus, plus]).all():
            raise ValueError('Nonfinite energy change')
        samples.append(dict(step=h, minus_Ha=minus, plus_Ha=plus,
                            curvature_Ha=(minus + plus) / h**2))
        return max(minus, plus) < -1.e-8

    outer = sample(step)
    inner = sample(step * .5)
    restart = None
    if inner and outer:
        restart = 1.
    elif inner and sample(step * .25):
        # A narrow basin can turn uphill before the outer radius.
        # Restart inside the verified region in this case.
        _, restart = min((x[key], sign * x['step'])
                         for x in samples[1:]
                         for key, sign in (('minus_Ha', -1.), ('plus_Ha', 1.)))
    report = dict(descent=restart is not None, samples=samples, restart_step=restart)
    return report, dm(restart) if restart is not None else None


def _occupied(coeff, occupations):
    blocks = []
    for c, occ in zip(coeff, occupations):
        if not np.all((occ == 0) | (occ == 1)):
            raise ValueError('Integer UKS occupations required')
        blocks.append(c[:, occ == 1])
    return blocks


def _frontier(coeff, occupations, spin, angle):
    """Rotate the highest occupied into the lowest empty orbital of one spin."""
    occ = np.flatnonzero(occupations[spin] == 1)
    vir = np.flatnonzero(occupations[spin] == 0)
    if not len(occ) or not len(vir):
        return None
    states = _occupied(coeff, occupations)
    c = coeff[spin]
    states[spin][:, -1] = c[:, occ[-1]] * np.cos(angle) + c[:, vir[0]] * np.sin(angle)
    return states


def _inspect(mf, forces):
    from pyscf.scf.stability import uhf_internal

    result = dict(converged=bool(mf.converged), cycles=int(mf.cycles))
    if not mf.converged:
        return result, None
    s, h = mf.get_ovlp(), mf.get_hcore()
    initial = _occupied(mf.mo_coeff, mf.mo_occ)

    def energy(dm):
        return float(mf.energy_tot(dm=dm, h1e=h))

    e0 = labels.scalar(energy(mf.make_rdm1()))
    if not abs(e0 - mf.e_tot) < 2.e-8:
        raise ValueError('Inconsistent energy at the converged density')
    result.update(energy_Ha=e0, spin_squared=labels.scalar(float(mf.spin_square()[0])))
    if forces:
        grad = mf.nuc_grad_method()
        grad.grid_response = False
        grad.auxbasis_response = True
        result['gradient_Ha_Bohr'] = labels.vectors(grad.kernel(), mf.mol.natm).tolist()

    # PySCF may omit nonlocal correlation from this Hessian. Only the
    # subsequent UKS total energies decide whether there is a downhill path.
    nvar = sum(a.shape[1] * (mf.mo_coeff[i].shape[1] - a.shape[1])
               for i, a in enumerate(initial))
    if not nvar:
        raise ValueError('No occupied to virtual rotations available')
    mo, stable = uhf_internal(mf, with_symmetry=False, return_status=True,
                              nroots=min(3, nvar), tol=1.e-5, verbose=0)
    result['internal_stable'] = bool(stable)
    seed = None
    if not stable:
        proposed = _occupied(mo, mf.mo_occ)
        result['internal_mode'], seed = _probe(energy, initial, proposed, s, e0, .25)

    for spin, name in enumerate(('alpha', 'beta')):
        trial = _frontier(mf.mo_coeff, mf.mo_occ, spin, .48)
        if trial is not None:
            result[name], alternative = _probe(energy, initial, trial, s, e0, .25)
            if seed is None:
                seed = alternative
    return result, seed


def diagnostic(row, start='minao', restarts=1, forces=False):
    g = labels.geometry(row)
    if g != row:
        raise ValueError('Expected geometry-only input')
    broken = g.get('unrestricted_singlet', False)
    if g['multiplicity'] == 1 and not broken:
        raise ValueError('Expected an unrestricted input')
    if start not in ('atom', 'minao') or restarts < 0:
        raise ValueError('Invalid initial guess or restart count')
    import pyscf
    from pyscf import dft

    mol = labels.molecule(g)
    history = []
    seed = None
    for attempt in range(restarts + 1):
        mf = dft.UKS(mol, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
        mf.small_rho_cutoff = 0
        mf.grids.level, mf.nlcgrids.level = 3, 1
        mf.conv_tol, mf.conv_tol_grad = 1.e-11, 2.e-7
        mf.max_cycle, mf.chkfile = 145, None
        mf.diis_space, mf.init_guess = 24, start
        if broken and attempt == 0:
            labels.rotate_initial_beta(mf)
        mf.level_shift = .08 if attempt else .18

        def remove_shift(env):
            if env['cycle'] >= 16:
                mf.level_shift = 0.
        mf.callback = remove_shift
        mf.kernel(dm0=seed)
        record, seed = _inspect(mf, forces)
        history.append(record)
        if seed is None:
            break
    return dict(id=g['id'], geometry_sha256=labels.fingerprint(g), start=start,
                method='uks-stability-diagnostic', pyscf=pyscf.__version__,
                libxc=dft.libxc.__version__, attempts=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', choices=('minao', 'atom'), default='minao')
    parser.add_argument('--restarts', type=int, default=1)
    parser.add_argument('--forces', action='store_true', help='Evaluate fixed-grid gradients')
    args = parser.parse_args()
    failed = False
    with args.output.open('x') as fp:
        for g in labels.records([args.inputs]):
            row = diagnostic(g, args.start, args.restarts, args.forces)
            labels.emit(fp, row)
            failed |= any(not r['converged'] for r in row['attempts'])
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
