# Licensed under the Apache License, Version 2.0.
"""Compare a displaced QM/MM frame or a distorted molecular cluster with FP64.

Use one case per process. Each enzyme case perturbs the QM nuclei. A
subset also rotates the entire QM/MM system. Gas-phase systems contain
either water or neutral ion-pair clusters at different orientations.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from packing import BOHR_ANGSTROM, HARTREE_MEV, enzyme, molecule


# Standard deviations of independent Cartesian displacements in Angstrom.
QM_SIGMA = (.002, .01, .025, .03, .05, .0125, .035, .02, .055, .008, .04, .015,
            .008, .022, .038, .01, .028, .055, .015, .025, .045, .004, .016, .033,
            .012, .024, .050, .008, .018, .035, .015, .03, .048, .01, .021, .04)
GAS_SIGMA = (.0125, .025, .04, .015, .032, .05, .015, .019, .024, .026, .06, .055)


def displaced(bundle, index):
    mol, mm, q = enzyme(bundle)
    xyz = mol.atom_coords(unit='Ang')
    rng = np.random.default_rng(170000 + index)
    delta = QM_SIGMA[index-1] * rng.normal(size=xyz.shape)
    coords = xyz + (delta - delta.mean(axis=0))
    if index >= 25 or (index >= 13 and index % 3 == 2):
        angle = rng.uniform(-np.pi, np.pi)
        a, b = np.cos(angle), np.sin(angle)
        rot = np.array([[a, -b, 0.], [b, a, 0.], [0., 0., 1.]])
        center = xyz.mean(axis=0)
        coords = (coords - center) @ rot + center
        mm = (mm - center) @ rot + center
    return mol.set_geom_(coords, unit='Ang', inplace=False), mm, q


def cluster(i, wide=False):
    from pyscf import gto

    rng = np.random.default_rng((120091 if wide else 815920) + i)
    units = 4 + i % 3 if wide else min(3, 1 + i // 3)
    water = i in ((3, 4, 5, 9, 10, 11) if wide else (2, 5, 9, 10))
    if water:
        j = np.arange(7 * units)
        centers = np.array([(j % 3)*3.1, ((j // 3) % 3)*2.93, (j // 9)*2.98]).T
        base = gto.M(atom='O 0 0 0; H .959 0 0; H -.24 .93 0',
                     basis='def2-tzvpd', ecp='def2-tzvpd', spin=0, verbose=0)
    else:
        centers = np.array([[0., 0., 0.], [8., -.15, .1], [3.95, 8.12, -.35],
                            [.2, .1, 5.56], [8., .2, 5.85], [4.11, 8.08, 5.01]])
        if not wide:
            centers[2] = [4.21, 8.1, -.4]
        centers = centers[:units]
        base = molecule(21)
    elements = [base.atom_symbol(k) for k in range(base.natm)]
    xyz = base.atom_coords(unit='Ang')
    angle = .04 if i % 2 == 0 else -.09
    a, b = np.cos(angle), np.sin(angle)
    atoms = []
    for center in centers:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rot = a*np.eye(3) + (1.-a)*np.outer(axis, axis) + b*np.cross(axis, np.eye(3))
        coords = xyz @ rot + center + GAS_SIGMA[i]*rng.normal(size=xyz.shape)
        atoms.extend(zip(elements, coords))
    return gto.M(atom=atoms, basis='def2-tzvpd', ecp='def2-tzvpd', spin=0, verbose=0)


def close_contacts(i):
    """Stress the same short inter-cluster contacts as the packed 63-atom fixture."""
    from pyscf import gto

    if not 0 <= i < 96:
        raise ValueError('Contact index must be between 0 and 95')
    mol = molecule(63)
    xyz = mol.atom_coords(unit='Ang')
    order = np.arange(mol.natm)
    if i < 36:
        rng = np.random.default_rng(252617300 + i)
        case = i // 6
        sigma = (.003, .012, .030, 0., .005, .042)
    else:
        rng = np.random.default_rng(252619500 + i - 36)
        case = (i - 36) // 12
        sigma = (.005, .018, .034, .010, .026)

    if case == 3:
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        if sigma[case]:
            xyz += rng.normal(size=xyz.shape) * sigma[case]
        xyz = xyz @ rotation + rng.uniform(-1., 1., size=3)
    elif case == 5:
        # Independent translations of the three 21-atom clusters.
        xyz += (rng.normal(size=(3, 3)) * sigma[case]).repeat(21, axis=0)
    else:
        xyz += rng.normal(size=xyz.shape) * sigma[case]
        if case == 4:
            order = rng.permutation(order)
    return gto.M(atom=[(mol.atom_symbol(k), xyz[k]) for k in order],
                 basis='def2-tzvpd', ecp='def2-tzvpd', spin=0, verbose=0)


def gas_reference(mol, wide, path):
    from gpu4pyscf.dft import rks
    from gpu4pyscf.lib import cutensor
    import cupy as cp

    cutensor.set_sycl_sgemm_mode(0)
    mf = rks.RKS(mol, xc='wb97m-v').density_fit(
        auxbasis='def2-universal-jkfit', only_dfj=False)
    mf.with_df.cderi_dtype = mf.with_df.cderi_compute_dtype = np.float64
    mf.with_df.int3c2e_cutoff = 1.e-10
    mf.small_rho_cutoff = 0
    mf.grids.level, mf.nlcgrids.level = 3, 1
    mf.conv_tol, mf.conv_tol_grad = (1.e-8, 1.e-5) if wide else (1.e-10, 1.e-6)
    mf.max_cycle = 80
    energy = float(mf.kernel())
    c = mf.mo_coeff
    gram = float(cp.linalg.norm(c.T @ mf.get_ovlp() @ c - cp.eye(c.shape[1])))
    if not (mf.converged and np.isfinite(energy) and gram < 1.e-6):
        raise RuntimeError('FP64 reference failed convergence or orthogonality')
    grad = mf.nuc_grad_method()
    grad.auxbasis_response = True
    grad.grid_response = False
    qm = np.asarray(grad.kernel())
    if qm.shape != (mol.natm, 3) or not np.isfinite(qm).all():
        raise RuntimeError('Invalid reference gradient')
    with path.open('xb') as f:
        np.savez(f, e_tot=energy, g_qm=qm, coords=mol.atom_coords())


def gas_errors(mol, result, path):
    with np.load(path, allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref['coords'], mol.atom_coords())
        qm = result['grad_qm']
        if qm.shape != (mol.natm, 3) or qm.shape != ref['g_qm'].shape:
            raise ValueError('Unexpected gradient shape')
        de = abs(float(ref['e_tot']) - result['energy']) * HARTREE_MEV / mol.natm
        df = float(np.max(np.abs(ref['g_qm'] - qm)) * HARTREE_MEV / BOHR_ANGSTROM)
    return dict(ok=bool(result['converged'] and de < .15 and df < 5.),
                energy_meV_atom=de, max_qm_meV_A=df)


def main():
    from counterfactuals import compare, reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=('enzyme', 'gas', 'wide', 'contacts'))
    parser.add_argument('index', type=int, help='One-based for enzyme, zero-based otherwise')
    parser.add_argument('references', type=Path)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--make-reference', action='store_true')
    args = parser.parse_args()
    mm = args.suite == 'enzyme'
    wide = args.suite == 'wide'
    if mm != bool(args.bundle):
        parser.error('Supply --bundle for enzyme only')
    i = args.index
    if mm:
        if not 1 <= i <= len(QM_SIGMA):
            parser.error('Invalid displacement index')
        inputs = displaced(args.bundle, i)
        path = args.references / f'fp64_d{i}.npz'
    elif args.suite == 'contacts':
        if not 0 <= i < 96:
            parser.error('Invalid contact index')
        inputs = (close_contacts(i),)
        path = args.references / f'contacts{i}.npz'
    else:
        if not 0 <= i < len(GAS_SIGMA):
            parser.error('Invalid cluster index')
        inputs = (cluster(i, wide),)
        path = args.references / (f'wide{i}.npz' if wide else f'med{i}.npz')

    if args.make_reference:
        args.references.mkdir(parents=True, exist_ok=True)
        if mm:
            reference(*inputs, path)
        else:
            gas_reference(inputs[0], wide, path)
        print(json.dumps(dict(reference=str(path))))
        return

    from gpu4pyscf.dft.omol25 import evaluate_omol25

    if not path.is_file():
        raise FileNotFoundError(path)
    start = time.perf_counter()
    result = evaluate_omol25(*inputs)
    wall = time.perf_counter() - start
    errors = (compare(inputs[0], inputs[1:], result, path) if mm else
              gas_errors(inputs[0], result, path))
    print(json.dumps(dict(suite=args.suite, index=i, atoms=inputs[0].natm, wall_s=wall,
                          cycles=int(result['cycles']), **errors), allow_nan=False))
    if not errors['ok']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
