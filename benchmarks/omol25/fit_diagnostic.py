# Licensed under the Apache License, Version 2.0.
"""CPU diagnostic for the effect of fitting J and K at the same density.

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


def diagnostic(row, start='minao'):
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
    if mf.converged:
        out.update(components(mf, np.asarray(mf.make_rdm1())))
    return out


def run(args):
    failed = False
    with args.output.open('x') as fp:
        for g in labels.records([args.inputs]):
            row = diagnostic(g, args.start)
            labels.emit(fp, row)
            failed |= not row['converged']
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
    for target in targets:
        g = labels.geometry(target)
        r = results.pop(g['id'], None)
        if (r is None or r['method'] != 'frozen-density-diagnostic' or
                r['geometry_sha256'] != labels.fingerprint(g) or
                type(r['converged']) is not bool):
            raise ValueError(f"Missing or inconsistent diagnostic for {g['id']}")
        energy = labels.scalar(target['energy_eV'])
        if not r['converged']:
            continue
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
    return dict(total=n, converged=len(differences['jkfit']), frozen_energy=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    calc = sub.add_parser('run', help='Evaluate a small geometry-only panel on the CPU')
    calc.add_argument('inputs', type=Path)
    calc.add_argument('output', type=Path)
    calc.add_argument('--start', choices=['minao', 'atom'], default='minao')
    report = sub.add_parser('report', help='Compare saved energy diagnostics with stored labels')
    report.add_argument('targets', type=Path)
    report.add_argument('diagnostics', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        return run(args)
    summary = summarize(labels.records([args.targets]), labels.records([args.diagnostics]))
    print(json.dumps(summary, indent=2, allow_nan=False))
    original = summary['frozen_energy']['jkfit']
    return int(original['within_energy_limit'] != summary['total'])


if __name__ == '__main__':
    raise SystemExit(main())
