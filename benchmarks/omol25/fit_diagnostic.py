# Licensed under the Apache License, Version 2.0.
"""CPU diagnostic for fitting J and K with optional orbital relaxation.

The calculation reads geometry records only. Compare the saved diagnostic
to stored labels in a separate step. No quantity enters the PVC solver.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import labels


def _trace(dm, v):
    return float(np.einsum('...ij,...ji->', dm, v, optimize=True))


def components(mf, dm):
    """Return signed changes to one energy in Hartree, keeping all orbitals fixed."""
    from pyscf import df, scf

    if not mf.converged:
        raise ValueError('The reference calculation must converge first')
    mol = mf.mol
    omega, long_range, hybrid = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    total = dm.sum(axis=0) if dm.ndim == 3 else dm
    # In restricted calculations the same density is shared by both spins.
    k_factor = -.5 if dm.ndim == 3 else -.25
    effective = mf.get_veff(mol, dm)
    baseline = float(mf.energy_tot(dm=dm, vhf=effective))
    if not abs(baseline - mf.e_tot) < 2e-8:
        raise ValueError('Inconsistent energy at the converged density')
    j_fit = float(effective.ecoul)
    k_fit = k_factor * _trace(dm, effective.vk)
    del effective
    j_basis = df.DF(mol, auxbasis='def2-universal-jfit')
    j = j_basis.get_jk(total, with_k=False)[0]
    delta_j = .5 * _trace(total, j) - j_fit
    del j_basis, j
    exact = (scf.UHF if dm.ndim == 3 else scf.RHF)(mol)
    exact.direct_scf_tol = 1.e-14
    j, full_k = exact.get_jk(mol, dm)
    if dm.ndim == 3:
        j = j.sum(axis=0)
    lr_k = exact.get_k(mol, dm, omega=omega)
    weighted = hybrid * full_k + (long_range - hybrid) * lr_k
    return dict(fitted_Ha=baseline, j_fit_Ha=j_fit, k_fit_Ha=k_fit,
                change_j_basis_Ha=delta_j,
                change_to_direct_j_Ha=.5 * _trace(total, j) - j_fit,
                change_to_direct_k_Ha=k_factor * _trace(dm, weighted) - k_fit)


def _response_grid(grid):
    """Use the same element radii for the energy and its Becke derivative.

    In CPU PySCF 2.14.0 the gradient indexes the radius table by the
    effective ionic charge. The energy uses the element, including for
    atoms with an ECP. Only the grid partition reads this private copy.
    """
    import copy
    from pyscf import gto

    mol = grid.mol
    if not mol.has_ecp():
        return grid
    numbers = np.array([gto.charge(symbol) for symbol in mol.elements])
    response = copy.copy(grid)
    response.mol = copy.copy(mol)
    response.mol.atom_charges = lambda: numbers.copy()
    return response


def _derivatives(mf):
    """Return the two gradient conventions without changing the solved SCF."""
    if not mf.converged:
        raise ValueError('Cannot differentiate an unconverged calculation')
    out = {}
    for motion, name in [(False, 'fixed'), (True, 'response')]:
        grad = mf.nuc_grad_method()
        grad.grid_response = motion
        grad.auxbasis_response = True
        if motion:
            grad.grids = _response_grid(mf.grids)
            grad.nlcgrids = _response_grid(mf.nlcgrids)
        value = labels.vectors(grad.kernel(), mf.mol.natm)
        out[name] = value.tolist()
    return out


def relaxed_diagnostic(mf, dm, parts):
    """Reoptimize at the same geometry with a J fit and direct exchange."""
    from pyscf import dft

    expected = (parts['fitted_Ha'] + parts['change_j_basis_Ha'] +
                parts['change_to_direct_k_Ha'])
    ks = dft.UKS if dm.ndim == 3 else dft.RKS
    alternate = ks(mf.mol, xc=mf.xc).density_fit(
        auxbasis='def2-universal-jfit', only_dfj=True)
    for name in ('grids', 'nlcgrids'):
        getattr(alternate, name).level = getattr(mf, name).level
    alternate.small_rho_cutoff = 0
    alternate.conv_tol, alternate.conv_tol_grad = 1.e-11, 2.e-7
    alternate.max_cycle, alternate.diis_space = 100, 18
    alternate.direct_scf_tol, alternate.chkfile = 1.e-14, None
    if not abs(alternate.energy_tot(dm=dm) - expected) < 5.e-8:
        raise ValueError('Failed to reproduce the frozen-density energy')
    alternate.kernel(dm0=dm)
    out = dict(converged=bool(alternate.converged), cycles=int(alternate.cycles),
               jkfit_gradients_Ha_Bohr=_derivatives(mf))
    if alternate.converged:
        if not abs(alternate.energy_tot(dm=alternate.make_rdm1()) - alternate.e_tot) < 2.e-8:
            raise ValueError('Inconsistent energy after relaxation')
        out.update(energy_Ha=float(alternate.e_tot),
                   alternate_gradients_Ha_Bohr=_derivatives(alternate))
    return out


def _score_gradients(target, row, results):
    """Score each pair of energy and gradient against the same label."""
    data = row['relaxation']
    if type(data['converged']) is not bool:
        raise ValueError('Invalid convergence flag for relaxation')
    for key, source in [('jkfit', 'fitted_Ha'), ('alternate', 'energy_Ha')]:
        if key == 'alternate' and not data['converged']:
            continue
        energy = row[source] if key == 'jkfit' else data[source]
        for grid in ('fixed', 'response'):
            grad = data[key + '_gradients_Ha_Bohr'][grid]
            prediction = dict(geometry_sha256=row['geometry_sha256'], converged=True,
                              energy_Ha=energy, gradient_Ha_Bohr=grad)
            item = labels.compare(target, prediction, 'ase2014')['labels']
            results[key + '_' + grid].append(item)


def _joint_summary(items):
    e = [abs(r['signed_energy_meV_atom']) for r in items]
    f = [r['max_force_meV_A'] for r in items]
    return dict(converged=len(items), passed=sum(int(r['passed']) for r in items),
                energy_passed=sum(int(x < labels.ENERGY_LIMIT) for x in e),
                median_abs_energy_meV_atom=float(np.median(e)) if items else None,
                max_abs_energy_meV_atom=max(e, default=None),
                median_max_force_meV_A=float(np.median(f)) if items else None,
                max_force_meV_A=max(f, default=None))


def diagnostic(row, start='minao', relax=False):
    import pyscf
    from pyscf import dft

    g = labels.geometry(row)
    if g != row:
        raise ValueError('Expected geometry-only input')
    m = labels.molecule(g)
    broken = g.get('unrestricted_singlet', False)
    ks = dft.UKS if m.spin or broken else dft.RKS
    mf = ks(m, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
    if start not in ('minao', 'atom'):
        raise ValueError('Unknown initial density')
    mf.init_guess = start
    mf.grids.level, mf.nlcgrids.level = 3, 1
    mf.small_rho_cutoff = 0
    mf.conv_tol, mf.conv_tol_grad = 1.e-11, 2.e-7
    mf.max_cycle, mf.chkfile = 125, None
    if broken:
        labels.rotate_initial_beta(mf)
    mf.kernel()
    out = dict(id=g['id'], geometry_sha256=labels.fingerprint(g), start=start,
               method='frozen-density-diagnostic', pyscf=pyscf.__version__,
               libxc=dft.libxc.__version__, converged=bool(mf.converged),
               cycles=int(mf.cycles))
    if relax:
        out['method'] = 'relaxed-fit-diagnostic'
    if mf.converged:
        dm = np.asarray(mf.make_rdm1())
        out.update(components(mf, dm))
        if relax:
            out['relaxation'] = relaxed_diagnostic(mf, dm, out)
    return out


def run(args):
    failed = False
    with args.output.open('x') as fp:
        for g in labels.records([args.inputs]):
            row = diagnostic(g, args.start, args.relax)
            labels.emit(fp, row)
            failed |= not row['converged']
            if args.relax and row['converged']:
                failed |= not row['relaxation']['converged']
    return int(failed)


def summarize(targets, rows):
    """Measure fixed-density energy sensitivity, never select an SCF solution."""
    h = labels.UNITS['ase2014'][0]
    terms = {
        'jkfit': (),
        'jfit_only': ('change_j_basis_Ha',),
        'direct_k_only': ('change_to_direct_k_Ha',),
        'jfit_direct_k': ('change_j_basis_Ha', 'change_to_direct_k_Ha'),
        'direct_jk': ('change_to_direct_j_Ha', 'change_to_direct_k_Ha'),
    }
    differences = {name: [] for name in terms}
    results = {r['id']: r for r in rows}
    n = len(results)
    modes = {r['method'] for r in results.values()}
    relaxed = modes == {'relaxed-fit-diagnostic'}
    if not relaxed and modes != {'frozen-density-diagnostic'}:
        raise ValueError('Expected one diagnostic method for the entire panel')
    joint = {k + '_' + g: [] for k in ('jkfit', 'alternate')
             for g in ('fixed', 'response')}
    for target in targets:
        g = labels.geometry(target)
        r = results.pop(g['id'], None)
        if (r is None or
                r['geometry_sha256'] != labels.fingerprint(g) or
                type(r['converged']) is not bool):
            raise ValueError(f"Missing or inconsistent diagnostic for {g['id']}")
        energy = labels.scalar(target['energy_eV'])
        if not r['converged']:
            continue
        if relaxed:
            _score_gradients(target, r, joint)
        for name, fields in terms.items():
            test = labels.scalar(r['fitted_Ha']) + sum(labels.scalar(r[k]) for k in fields)
            differences[name].append(abs(test*h - energy) * 1000. / len(g['numbers']))
    if results:
        raise ValueError('Extra diagnostic rows')
    summary = {}
    for name, values in differences.items():
        summary[name] = dict(within_energy_limit=sum(x < labels.ENERGY_LIMIT for x in values),
                             median_abs_meV_atom=float(np.median(values)) if values else None,
                             max_abs_meV_atom=max(values, default=None))
    report = dict(total=n, converged=len(differences['jkfit']), frozen_energy=summary)
    if relaxed:
        report['self_consistent'] = {k: _joint_summary(v) for k, v in joint.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    calc = sub.add_parser('run', help='Evaluate a small geometry-only panel on the CPU')
    calc.add_argument('inputs', type=Path)
    calc.add_argument('output', type=Path)
    calc.add_argument('--start', choices=['minao', 'atom'], default='minao')
    calc.add_argument('--relax', action='store_true',
                      help='Also solve with a J fit and direct K, then check both gradients')
    report = sub.add_parser('report', help='Compare saved diagnostics with stored labels')
    report.add_argument('targets', type=Path)
    report.add_argument('diagnostics', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        return run(args)
    summary = summarize(labels.records([args.targets]), labels.records([args.diagnostics]))
    print(json.dumps(summary, indent=2, allow_nan=False))
    original = summary['frozen_energy']['jkfit']
    incomplete = any(x['passed'] != summary['total']
                     for x in summary.get('self_consistent', {}).values())
    return int(incomplete or original['within_energy_limit'] != summary['total'])


if __name__ == '__main__':
    raise SystemExit(main())
