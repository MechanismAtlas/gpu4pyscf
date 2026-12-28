# Licensed under the Apache License, Version 2.0.
"""Measure a sequence of MM charge assignments at one fixed QM geometry.

Run on a single PVC tile to benchmark or on four tiles to prepare an
independent live-VV10 FP64 reference. The charge variations are synthetic.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from packing import BOHR_ANGSTROM, HARTREE_MEV, enzyme


CASES = ('native', 'half', 'vac', 'alt', 'local', 'quad')


def environments(mol, xyz, q):
    """Return charge variations in Angstrom and elementary charge units."""
    mask = q != 0
    center = mol.atom_coords(unit='Ang').mean(axis=0)
    # A reproducible perturbation, independent of any force-field dataset.
    alt = q.copy()
    alt[mask] *= 1. + np.random.default_rng(123).normal(0., .08, q[mask].shape)
    # Redistribute charge locally without changing its sum.
    selected = np.flatnonzero(mask)
    distance = np.linalg.norm(xyz - center, axis=1)
    selected = selected[np.argsort(distance[selected])[:32]]
    local = q.copy()
    change = -.12 * local[selected]
    local[selected] += change - change.mean()
    # Four remote sites with no net charge or dipole.
    sites = center + np.array([[0., 0., 25.], [0., 0., -25.], [25., 0., 0.], [-25., 0., 0.]])
    return dict(native=(xyz, q), half=(xyz, .5*q), vac=(xyz, np.zeros_like(q)),
                alt=(xyz, alt), local=(xyz, local),
                quad=(np.vstack((xyz, sites)), np.r_[q, .25, .25, -.25, -.25]))


def reference(mol, xyz, q, path):
    """Solve each case independently with FP64 density fitting and live VV10."""
    from gpu4pyscf.dft import rks
    from gpu4pyscf.lib import cutensor
    from gpu4pyscf.qmmm import itrf

    nonzero = q != 0
    mf = rks.RKS(mol, xc='wb97m-v').density_fit(
        auxbasis='def2-universal-jkfit', only_dfj=False)
    if nonzero.any():
        mf = itrf.add_mm_charges(mf, xyz[nonzero], q[nonzero], unit='Ang')
    mf.init_guess = 'minao'
    mf.range_separated_mode = 'mix_inside_kernel'
    mf.with_df.cderi_dtype = np.float64
    mf.with_df.cderi_compute_dtype = np.float64
    mf.with_df.int3c2e_cutoff = 1.e-10
    cutensor.set_sycl_sgemm_mode(0)
    mf.small_rho_cutoff = 0
    mf.nlcgrids.level = 1
    # The coarse solve supplies an initial guess only.
    mf.grids.level = 0
    mf.conv_tol, mf.max_cycle = 1.e-4, 25
    do_nlc = mf.do_nlc
    mf.do_nlc = lambda *args, **kwargs: False
    mf.kernel()
    guess = mf.make_rdm1()
    mf.grids.level = 3
    mf.grids.reset()
    mf.do_nlc = do_nlc
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-8, 1.e-5, 60
    energy = float(mf.kernel(dm0=guess))
    if not mf.converged:
        raise RuntimeError('Reference SCF did not converge')
    grad = mf.nuc_grad_method()
    grad.grid_response = False
    grad.auxbasis_response = True
    qm = np.asarray(grad.kernel())
    mm = np.zeros_like(xyz)
    if nonzero.any():
        mm[nonzero] = np.asarray(grad.grad_hcore_mm(mf.make_rdm1())) + np.asarray(grad.grad_nuc_mm())
    if not (np.isfinite(energy) and np.isfinite(qm).all() and np.isfinite(mm).all()):
        raise RuntimeError('Non-finite reference')
    with path.open('xb') as f:
        np.savez(f, e_tot=energy, g_qm=qm, g_mm=mm, mm_charges=q,
                 mm_coords_ang=xyz, qm_coords_bohr=mol.atom_coords())


def compare(mol, environment, result, path):
    xyz, q = environment
    with np.load(path, allow_pickle=False) as ref:
        np.testing.assert_array_equal(q, ref['mm_charges'])
        if 'mm_coords_ang' in ref:
            np.testing.assert_array_equal(xyz, ref['mm_coords_ang'])
            np.testing.assert_array_equal(mol.atom_coords(), ref['qm_coords_bohr'])
        qm, mm = result['grad_qm'], result['grad_mm']
        if qm.shape != (mol.natm, 3) or mm.shape != xyz.shape:
            raise ValueError('Unexpected gradient shape')
        if ref['g_qm'].shape != qm.shape or ref['g_mm'].shape != mm.shape:
            raise ValueError('Reference gradient shape mismatch')
        np.testing.assert_array_equal(mm[q == 0], 0.)
        de = abs(float(ref['e_tot']) - result['energy']) * HARTREE_MEV / mol.natm
        factor = HARTREE_MEV / BOHR_ANGSTROM
        df = float(np.max(np.abs(ref['g_qm'] - qm)) * factor)
        dmm = float(np.max(np.abs(ref['g_mm'] - mm)) * factor)
    return dict(ok=bool(result['converged'] and de < .15 and df < 5. and dmm < 5.),
                energy_meV_atom=de, max_qm_meV_A=df, max_mm_meV_A=dmm)


def prepare(bundle, references, cases, displacement=None):
    """Keep references local to a displacement, independent of solve order."""
    if displacement is None:
        mol, xyz, charges = enzyme(bundle)
    else:
        from perturbations import QM_SIGMA, displaced
        if not 1 <= displacement <= len(QM_SIGMA):
            raise ValueError('Invalid displacement index')
        mol, xyz, charges = displaced(bundle, displacement)
    envs = environments(mol, xyz, charges)
    todo = []
    for key in cases:
        if displacement is None:
            name = f'fp64_{key}'
        else:
            # Reuse the original enzyme reference from perturbations.py.
            name = f'fp64_d{displacement}'
            if key != 'native':
                name += '_' + key
        todo.append((key, envs[key], references / (name + '.npz')))
    return mol, todo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('references', type=Path)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--displacement', type=int,
                        help='One-based enzyme geometry from perturbations.py')
    parser.add_argument('--make-reference', action='store_true')
    args = parser.parse_args()
    mol, todo = prepare(args.bundle, args.references, args.cases, args.displacement)
    metadata = {} if args.displacement is None else {'displacement': args.displacement}
    if args.make_reference:
        args.references.mkdir(parents=True, exist_ok=True)
        for key, env, path in todo:
            if path.exists():
                raise FileExistsError(path)
            start = time.perf_counter()
            reference(mol, *env, path)
            print(json.dumps(dict(case=key, path=str(path), wall_s=time.perf_counter()-start,
                                  **metadata)),
                  flush=True)
        return

    from gpu4pyscf.dft.omol25 import evaluate_omol25_counterfactuals

    for _, _, path in todo:
        if not path.is_file():
            raise FileNotFoundError(path)
    start = time.perf_counter()
    results = evaluate_omol25_counterfactuals(mol, [env for _, env, _ in todo])
    wall = time.perf_counter() - start
    if len(results) != len(todo):
        raise RuntimeError('Incomplete batch')
    valid = True
    for i, ((key, env, path), result) in enumerate(zip(todo, results)):
        errors = compare(mol, env, result, path)
        valid &= errors['ok']
        print(json.dumps(dict(case=key, incremental=bool(i), cycles=int(result['cycles']),
                              **result['timings'], **errors, **metadata), allow_nan=False))
    print(json.dumps(dict(wall_s=wall, cases=len(results), ok=valid, **metadata)))
    if not valid:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
