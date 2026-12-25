# Licensed under the Apache License, Version 2.0.
"""Test a spin-breaking orbital minimization at converged PVC UKS solutions.

Supply only geometry records from labels.py prepare. This independent
FP64 diagnostic retains both stationary points and never changes the
production solver or the reference selection.
"""

import argparse
from pathlib import Path

import numpy as np

import labels


def rotate(coeff, nocc, angle):
    """Opposite alpha and beta rotations preserve each occupied dimension."""
    if (coeff.ndim != 3 or coeff.shape[0] != 2 or not 0 < nocc < coeff.shape[2]
            or coeff.dtype != np.float64 or not np.isfinite(coeff).all()
            or not 0. < abs(angle) < np.pi / 2):
        raise ValueError('Expected two real spin blocks and an interior rotation')
    occupied, virtual = nocc - 1, nocc
    out = coeff.copy()
    for i, theta in enumerate((angle, -angle)):
        x, y = coeff[i, :, occupied], coeff[i, :, virtual]
        out[i, :, occupied] = np.cos(theta) * x + np.sin(theta) * y
        out[i, :, virtual] = np.cos(theta) * y - np.sin(theta) * x
    return out


def inspect_solution(mf, overlap):
    import cupy as cp

    row = dict(converged=bool(mf.converged), cycles=int(mf.cycles))
    if not row['converged']:
        return row
    n = mf.mol.nelec[0]
    for c, occ in zip(mf.mo_coeff, mf.mo_occ):
        if (not bool(cp.all(occ == (cp.arange(occ.size) < n)))
                or not float(cp.linalg.norm(c.T @ overlap @ c - cp.eye(c.shape[1]))) < 1.e-6):
            raise ValueError('Unexpected UKS occupations or orbitals')
    dm = mf.make_rdm1()
    e = labels.scalar(float(mf.energy_tot(dm=dm, vhf=mf.get_veff(mf.mol, dm))))
    if not abs(e - mf.e_tot) < 2.e-8:
        raise ValueError('Inconsistent energy at the converged density')
    a, b = (c[:, :n] for c in mf.mo_coeff)
    spin = n - float(cp.sum((a.T @ overlap @ b)**2))
    grad = mf.nuc_grad_method()
    grad.auxbasis_response = True
    grad.grid_response = False
    gradient = labels.vectors(cp.asnumpy(grad.kernel()), mf.mol.natm)
    row.update(energy_Ha=e, spin_squared=labels.scalar(spin), gradient_Ha_Bohr=gradient.tolist())
    return row


def diagnostic(g, start='minao', angle=.2):
    if labels.geometry(g) != g or not g.get('unrestricted_singlet', False):
        raise ValueError('Supply a geometry-only unrestricted singlet')
    if start not in ('minao', 'atom') or not 0. < abs(angle) < np.pi / 2:
        raise ValueError('Invalid start or rotation')
    # Import the PVC backend before its CuPy compatibility layer.
    from gpu4pyscf.dft import uks
    import cupy as cp
    from gpu4pyscf.dft._omol25_uks import spin_seed
    from gpu4pyscf.lib import cutensor

    mol = labels.molecule(g)
    cutensor.set_sycl_sgemm_mode(0)
    mf = uks.UKS(mol, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit', only_dfj=False)
    mf.with_df.cderi_dtype = mf.with_df.cderi_compute_dtype = np.float64
    mf.with_df.int3c2e_cutoff = 1.e-10
    mf.small_rho_cutoff = 0
    mf.grids.level, mf.nlcgrids.level = 3, 1
    mf.conv_tol, mf.conv_tol_grad = 3.e-10, 1.e-6
    mf.max_cycle, mf.diis_space, mf.init_guess = 160, 24, start
    labels.rotate_initial_beta(mf)
    mf.level_shift = .18

    def remove_shift(env):
        if env['cycle'] >= 16:
            mf.level_shift = 0.

    mf.callback = remove_shift
    mf.kernel()
    overlap = mf.get_ovlp()
    first = inspect_solution(mf, overlap)
    result = dict(id=g['id'], geometry_sha256=labels.fingerprint(g), start=start,
                  angle_rad=angle, method='uks-spin-diagnostic', attempts=[first])
    if not first['converged']:
        return result
    rotated = rotate(cp.asnumpy(mf.mo_coeff), mol.nelec[0], angle)
    seed, steps = spin_seed(mf, cp.asarray(rotated), 65, tol=3.e-6)
    trial = labels.scalar(float(mf.energy_tot(dm=seed, vhf=mf.get_veff(mol, seed))))
    result.update(trial_energy_Ha=trial, steps=int(steps))
    if trial < first['energy_Ha'] - 1.e-8:
        mf.level_shift = 0.
        mf.kernel(dm0=seed)
        result['attempts'].append(inspect_solution(mf, overlap))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', choices=('minao', 'atom'), default='minao')
    parser.add_argument('--angle', type=float, default=.2, help='Frontier rotation in radians')
    args = parser.parse_args()
    failed = False
    with args.output.open('x') as fp:
        for g in labels.records([args.inputs]):
            row = diagnostic(g, args.start, args.angle)
            labels.emit(fp, row)
            failed |= any(not a['converged'] for a in row['attempts'])
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
