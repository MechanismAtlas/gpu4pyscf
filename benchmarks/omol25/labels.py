# Licensed under the Apache License, Version 2.0.
"""Blind the geometry input, run a molecular calculation, or audit saved predictions.

The external labels and an independent FP64 calculation answer different
questions. Never replace a missing external label with a calculated one.
"""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np


# The ASE ORCA reader and the existing numerical certification scripts use
# different editions of the physical constants. Pick one for the entire file.
UNITS = {
    'ase2014': (27.211386024367243, 0.5291772105638411),
    'cert': (27.211386245988, 0.529177210903),
}
ENERGY_LIMIT = 0.15  # meV per atom
FORCE_LIMIT = 5.0    # meV per angstrom
RELATIVE_LIMIT = 0.5  # meV per atom for a pair


def scalar(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError('Expected a finite real number')
    return float(x)


def vectors(x, n):
    a = np.asarray(x)
    if a.dtype.kind not in 'iuf' or a.shape != (n, 3) or not np.isfinite(a).all():
        raise ValueError(f'Expected a finite numeric ({n}, 3) array')
    return a.astype(np.float64, copy=False)


_FORBIDDEN_ENV_KEYS = frozenset({
    'mm_coords', 'mm_charges', 'mm_radii', 'mm_lattice',
    'rcut_ewald', 'rcut_hcore', 'external_field', 'lattice',
})


def geometry(row):
    env_leak = sorted(_FORBIDDEN_ENV_KEYS & set(row.keys()))
    if env_leak:
        raise ValueError(
            f'labels.py is molecular-only and refuses MM/PBC fields {env_leak}; '
            'use ee_shards.py for electrostatically embedded records'
        )
    z = row['numbers']
    q, mult = row['charge'], row['multiplicity']
    if (not isinstance(z, list) or not z or
            any(type(i) is not int or not 1 <= i <= 118 for i in z)):
        raise ValueError('Invalid atomic numbers')
    if type(q) is not int or type(mult) is not int or mult < 1:
        raise ValueError('Invalid charge or multiplicity')
    ne = sum(z) - q
    if ne < mult - 1 or (ne - mult + 1) % 2:
        raise ValueError('Inconsistent electron count and multiplicity')
    g = dict(id=row['id'], numbers=z, charge=q, multiplicity=mult,
             positions_A=vectors(row['positions_A'], len(z)).tolist())
    if 'unrestricted_singlet' in row:
        flag = row['unrestricted_singlet']
        if type(flag) is not bool or flag and mult != 1:
            raise ValueError('unrestricted_singlet must be boolean and requires a singlet if true')
        g['unrestricted_singlet'] = flag
    return g


def fingerprint(g):
    text = json.dumps(g, separators=(',', ':'), sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def records(paths):
    seen = set()
    for path in paths:
        with path.open() as src:
            for lineno, line in enumerate(src, 1):
                r = json.loads(line)
                key = r.get('id')
                if not isinstance(key, str) or not key.strip() or key in seen:
                    raise ValueError(f'Invalid or repeated id at {path} line {lineno}')
                seen.add(key)
                yield r
    if not seen:
        raise ValueError('Empty input')


def emit(fp, row):
    print(json.dumps(row, allow_nan=False), file=fp, flush=True)


def prepare(labels, output):
    with output.open('x') as fp:
        for row in records([labels]):
            g = geometry(row)
            scalar(row['energy_eV'])
            vectors(row['forces_eV_A'], len(g['numbers']))
            emit(fp, g)


@lru_cache(maxsize=118)
def _atom_basis(symbol):
    from pyscf import gto
    bas = gto.basis.load('def2-tzvpd', symbol)
    if gto.charge(symbol) == 56:
        # Official BSE/Turbomole 7.3/ORCA 6.0 contracted 4-primitive Ba f-shell
        ba_f = [3, [10.0, 0.073], [3.2, 0.210], [1.0, 0.350], [0.32, 0.360]]
        bas = [ba_f if (sh[0] == 3 and len(sh) == 2) else sh for sh in bas]
    return bas


@lru_cache(maxsize=118)
def _atom_ecp(symbol):
    from pyscf import gto
    return gto.basis.load_ecp('def2-tzvpd', symbol)


def molecule(g):
    """Build a fresh molecule while reusing parsed atomic basis data."""
    from pyscf import gto
    from pyscf.data.elements import ELEMENTS

    # Mirror the ordering used by Mole.build. Only Rb and heavier atoms
    # use an ECP in this basis. Skip missing-ECP diagnostics for light atoms.
    symbols = {ELEMENTS[z] for z in g['numbers']}
    basis = {s: _atom_basis(s) for s in symbols}
    ecp = {s: _atom_ecp(s) for s in symbols if gto.charge(s) >= 37}
    return gto.M(atom=list(zip(g['numbers'], g['positions_A'])), unit='Angstrom',
                 charge=g['charge'], spin=g['multiplicity'] - 1, verbose=0,
                 basis=basis, ecp=ecp)


def method(fp64, grid_response):
    if grid_response:
        return 'fp64-grid' if fp64 else 'grid'
    return 'fp64' if fp64 else 'default'


def rotate_initial_beta(mf):
    """Rotate the first beta HOMO-LUMO pair once for a broken-symmetry start."""
    diagonalize = mf.eig

    def initial_eig(*args, **kwargs):
        e, c = diagonalize(*args, **kwargs)
        n = mf.mol.nelec[1]
        if not 0 < n < c.shape[2]:
            raise ValueError('Singlet rotation requires occupied and virtual orbitals')
        occupied, virtual = c[1, :, n-1:n+1].copy().T
        a = math.radians(20)
        c[1, :, n-1] = math.cos(a) * occupied + math.sin(a) * virtual
        c[1, :, n] = math.cos(a) * virtual - math.sin(a) * occupied
        mf.eig = diagonalize
        return e, c

    mf.eig = initial_eig


def evaluate(g, fp64, grid_response=False, *, fp64_start=None):
    if fp64_start is not None and (not fp64 or fp64_start not in ('minao', 'atom')):
        raise ValueError('An alternative start requires an independent FP64 calculation')
    from pyscf import gto
    from gpu4pyscf.dft.omol25 import evaluate_omol25

    broken = g.get('unrestricted_singlet', False)
    if not fp64:
        result = evaluate_omol25(molecule(g), unrestricted_singlet=broken,
                                 grid_response=grid_response)
        return (result['converged'], result['cycles'], result['energy'],
                result['grad_qm'])

    from gpu4pyscf.dft import rks, uks
    from gpu4pyscf.lib import cutensor

    # Match production atomic basis (including official BSE 4-prim Ba f-shell) and ECPs.
    mol = molecule(g)
    cutensor.set_sycl_sgemm_mode(0)
    import cupy as cp

    unrestricted = mol.spin != 0 or broken
    ks = uks.UKS if unrestricted else rks.RKS
    mf = ks(mol, xc='wb97m-v').density_fit(auxbasis='def2-universal-jkfit')
    mf.with_df.j_auxbasis = 'def2-universal-jfit'
    mf.with_df.cderi_dtype = mf.with_df.cderi_compute_dtype = np.float64
    mf.with_df.int3c2e_cutoff = 1.e-10
    mf.small_rho_cutoff = 0
    mf.grids.level, mf.nlcgrids.level = 3, 1
    mf.conv_tol, mf.conv_tol_grad = 1.e-9, 1.e-6
    mf.max_cycle = 85
    if broken:
        mf.max_cycle = 110
        mf.diis_space = 12
        rotate_initial_beta(mf)
    if fp64_start is not None:
        # Use the same two cold starts on every structure in an audit.
        # Preserve the beta rotation for unrestricted singlets.
        mf.init_guess = fp64_start
        mf.max_cycle = 165
        mf.diis_space = 18 if fp64_start == 'atom' else 8
        mf.level_shift = .2 if fp64_start == 'atom' else 0.
    energy = mf.kernel()
    if not mf.converged:
        return False, mf.cycles, None, None

    s = mf.get_ovlp()
    for c in (mf.mo_coeff if unrestricted else (mf.mo_coeff,)):
        err = float(cp.linalg.norm(c.T @ s @ c - cp.eye(c.shape[1])))
        if not err < 1.e-6:
            raise RuntimeError('FP64 occupied and virtual orbitals are not orthonormal')
    grad = mf.nuc_grad_method()
    grad.auxbasis_response, grad.grid_response = True, grid_response
    return True, mf.cycles, energy, grad.kernel()


def prediction(row, fp64=False, grid_response=False, *, fp64_start=None):
    g = geometry(row)
    if set(g) != set(row):
        raise ValueError('Run prepare to remove target data before prediction')
    t = time.perf_counter()
    options = {} if fp64_start is None else dict(fp64_start=fp64_start)
    ok, cycles, energy, grad = evaluate(g, fp64, grid_response, **options)
    out = dict(id=g['id'], geometry_sha256=fingerprint(g), converged=bool(ok),
               cycles=int(cycles), seconds=time.perf_counter() - t,
               method=method(fp64, grid_response), **options)
    if ok:
        out.update(energy_Ha=scalar(float(energy)),
                   gradient_Ha_Bohr=vectors(grad, len(g['numbers'])).tolist())
    return out


def predict(args):
    failed = 0
    with args.output.open('x') as fp:
        for idx, row in enumerate(records([args.inputs])):
            if idx % args.parts != args.part:
                continue
            out = prediction(row, args.fp64, getattr(args, 'grid_response', False),
                             fp64_start=getattr(args, 'fp64_start', None))
            failed += int(not out['converged'])
            emit(fp, out)
    return failed


def values(g, prediction):
    if fingerprint(g) != prediction['geometry_sha256']:
        raise ValueError(f"Geometry, order, charge or spin state changed for {g['id']}")
    if type(prediction['converged']) is not bool:
        raise ValueError('Invalid convergence flag')
    if not prediction['converged']:
        return None
    return (scalar(prediction['energy_Ha']),
            vectors(prediction['gradient_Ha_Bohr'], len(g['numbers'])))


def errors(de, df, n):
    de = de * 1000. / n
    df = float(np.max(np.abs(df))) * 1000.
    return dict(signed_energy_meV_atom=de, max_force_meV_A=df,
                passed=abs(de) < ENERGY_LIMIT and df < FORCE_LIMIT)


def compare_starts(g, minao, atom, grid_response):
    """Choose by energy alone and keep the two-start disagreement visible."""
    if geometry(g) != g:
        raise ValueError('Use geometry-only inputs to compare independent controls')
    attempts = dict(minao=minao, atom=atom)
    solutions = {}
    for start, row in attempts.items():
        if (row['id'] != g['id'] or row.get('fp64_start') != start or
                row['method'] != method(True, grid_response)):
            raise ValueError(f'Expected a matching {start} FP64 control for {g["id"]}')
        solution = values(g, row)
        if solution is not None:
            solutions[start] = solution
    # The fixed order breaks exact ties. A double failure stays in the output.
    choice = min(solutions, key=lambda key: solutions[key][0], default=None)
    spread = None
    if len(solutions) == 2:
        h, b = UNITS['cert']
        em, gm = solutions['minao']
        ea, ga = solutions['atom']
        spread = errors((ea - em) * h, (gm - ga) * (h/b), len(g['numbers']))
    selected = dict(attempts[choice or 'minao'])
    selected['fp64_start'] = choice
    selected['converged_starts'] = list(solutions)
    selected['start_difference'] = spread
    return selected


def controls(args):
    minao = {r['id']: r for r in records(args.minao)}
    atom = {r['id']: r for r in records(args.atom)}
    selected = []
    for g in records([args.inputs]):
        key = g['id']
        if key not in minao or key not in atom:
            raise ValueError(f'Missing independent control for {key}')
        selected.append(compare_starts(g, minao.pop(key), atom.pop(key), args.grid_response))
    if minao or atom:
        raise ValueError('Controls without matching geometries')
    with args.output.open('x') as fp:
        for row in selected:
            emit(fp, row)
    both = [r['start_difference'] for r in selected if r['start_difference'] is not None]
    agree = sum(d['passed'] for d in both)
    print(json.dumps(dict(total=len(selected), converged=sum(r['converged'] for r in selected),
                          both_converged=len(both), both_agree=agree)))
    return agree != len(selected)


def disjoint_limits(reference_errors, units):
    """Identify disjoint open intervals around the two reference values.

    Express both half-widths in the published label units. If a pair of
    intervals touches at one endpoint the strict inequalities still fail.
    A force conflict on a single Cartesian component suffices.
    """
    h, b = UNITS[units]
    hc, bc = UNITS['cert']
    return dict(
        energy=abs(reference_errors['signed_energy_meV_atom']) >= ENERGY_LIMIT * (1 + h / hc),
        force=reference_errors['max_force_meV_A'] >= FORCE_LIMIT * (1 + (h / b) / (hc / bc)))


class Diagnostics:
    """Collect component error and every within-composition energy difference."""

    def __init__(self):
        self.groups = defaultdict(list)
        self.components = []

    def update(self, g, result, forces=None):
        key = (tuple(sorted(g['numbers'])), g['charge'], g['multiplicity'])
        self.groups[key].append(None if result is None else result['signed_energy_meV_atom'])
        if result is not None:
            self.components.append(np.abs(forces).ravel() * 1000.)

    def report(self):
        count = total = valid = outside = 0
        absolute = maximum = 0.
        for group in self.groups.values():
            if len(group) < 2:
                continue
            count += 1
            total += math.comb(len(group), 2)
            values = sorted(v for v in group if v is not None)
            n = len(values)
            if n >= 2:
                valid += math.comb(n, 2)
                maximum = max(maximum, values[-1] - values[0])
                # All earlier elements below the sliding window differ
                # from the current value by at least the pair limit.
                first = 0
                for v in values:
                    while v - values[first] >= RELATIVE_LIMIT:
                        first += 1
                    outside += first
                # Each sorted error is the larger term i times and the
                # smaller term n - 1 - i times in the sum over all pairs.
                absolute += math.fsum((2*i + 1 - n) * (v - values[0])
                                      for i, v in enumerate(values))
        out = dict(groups=count, total_pairs=total, compared_pairs=valid)
        if valid:
            out.update(relative_mae_meV_atom=absolute / valid, relative_max_meV_atom=maximum,
                       pairs_outside_limit=outside, pair_limit_meV_atom=RELATIVE_LIMIT)
        if self.components:
            f = np.concatenate(self.components)
            out.update(force_components=int(f.size), force_mae_meV_A=float(f.mean()),
                       force_p99_meV_A=float(np.percentile(f, 99)))
        return out


def compare(target, prediction, units, control=None, diagnostics=None):
    g = geometry(target)
    n = len(g['numbers'])
    energy = scalar(target['energy_eV'])
    forces = vectors(target['forces_eV_A'], n)
    h, b = UNITS[units]
    predicted = values(g, prediction)
    ref = values(g, control) if control is not None else None
    result = dict(id=g['id'], converged=predicted is not None)

    def add(key, delta=None):
        result[key] = None if delta is None else errors(*delta, n)
        if diagnostics is not None:
            diagnostics[key].update(g, result[key], None if delta is None else delta[1])

    def external(key, v):
        if v is None:
            add(key)
            return
        f = -v[1] * (h/b)
        add(key, (v[0] * h - energy, f - forces))
        # Rigid translation of an isolated molecule leaves its energy
        # unchanged. Compare the two raw force sums on the same records.
        result[key].update(net_force_meV_A=float(np.linalg.norm(f.sum(axis=0))) * 1000.,
                           label_net_force_meV_A=float(np.linalg.norm(forces.sum(axis=0))) * 1000.)

    external('labels', predicted)
    if control is not None:
        result['fp64_converged'] = ref is not None
        external('fp64_labels', ref)
        if ref is not None:
            result['fp64_labels']['disjoint_limits'] = disjoint_limits(result['fp64_labels'], units)
        # Use the certification constants for the internal numerical gate.
        hc, bc = UNITS['cert']
        delta = None
        if predicted is not None and ref is not None:
            delta = (predicted[0] - ref[0]) * hc, (ref[1] - predicted[1]) * (hc/bc)
        add('numerical', delta)
    return result


def summary(rows, field):
    vals = [row[field] for row in rows if row[field] is not None]
    result = dict(total=len(rows), compared=len(vals), passed=sum(x['passed'] for x in vals))
    if vals:
        e = [abs(x['signed_energy_meV_atom']) for x in vals]
        f = [x['max_force_meV_A'] for x in vals]
        result.update(median_abs_energy_meV_atom=statistics.median(e),
                      max_abs_energy_meV_atom=max(e),
                      median_max_force_meV_A=statistics.median(f), max_force_meV_A=max(f))
        if field in ('labels', 'fp64_labels'):
            for key in ('net_force_meV_A', 'label_net_force_meV_A'):
                norms = [x[key] for x in vals]
                result['median_' + key] = statistics.median(norms)
                result['max_' + key] = max(norms)
        if field == 'fp64_labels':
            conflicts = [x['disjoint_limits'] for x in vals]
            result['disjoint_limits'] = dict(
                energy=sum(x['energy'] for x in conflicts),
                force=sum(x['force'] for x in conflicts),
                either=sum(x['energy'] or x['force'] for x in conflicts))
    return result


def audit(args):
    """Compare independent FP64 controls to published labels across panels."""
    controls = {r['id']: r for r in records(args.control)}
    expected = method(True, args.grid_response)
    rows = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(Diagnostics))
    for target in records(args.labels):
        key = target['id']
        base = controls.pop(key, None)
        if base is None or base['method'] != expected:
            raise ValueError(f'Missing or unexpected FP64 control for {key}')
        part = 'singlets' if target['multiplicity'] == 1 else 'non_singlets'
        err = compare(target, base, args.units, diagnostics=groups[part])['labels']
        if err is not None:
            err['disjoint_limits'] = disjoint_limits(err, args.units)
        rows[part].append(dict(fp64_labels=err))
    if controls:
        raise ValueError('Controls without labels')
    # Multiplicity is part of the key. A group cannot span the two strata.
    overall = Diagnostics()
    stats = {}
    for part, entries in rows.items():
        info = groups[part]['labels']
        overall.groups.update(info.groups)
        overall.components.extend(info.components)
        stats[part] = summary(entries, 'fp64_labels')
        stats[part]['diagnostics'] = info.report()
    total = summary([r for part in rows.values() for r in part], 'fp64_labels')
    total['diagnostics'] = overall.report()
    print(json.dumps(dict(external_units=args.units, method=expected, all=total, **stats),
                     indent=2, allow_nan=False))
    return total['passed'] != total['total']


def score(args):
    pred = {r['id']: r for r in records(args.predictions)}
    ref = {r['id']: r for r in records(args.control)} if args.control else {}
    rows = []
    grid_response = getattr(args, 'grid_response', False)
    diagnostics = defaultdict(Diagnostics)
    for target in records([args.labels]):
        key = target['id']
        if key not in pred or (args.control and key not in ref):
            raise ValueError(f'Missing prediction or control for {key}')
        trial, base = pred.pop(key), ref.pop(key, None)
        if (trial['method'] != method(False, grid_response) or
                (base and base['method'] != method(True, grid_response))):
            raise ValueError(f'Unexpected method for {key}')
        rows.append(compare(target, trial, args.units, base, diagnostics))
    if pred or ref:
        raise ValueError('Predictions or controls without labels')
    if args.details:
        with args.details.open('x') as fp:
            for row in rows:
                emit(fp, row)
    fields = ['labels', 'numerical', 'fp64_labels'] if args.control else ['labels']
    stats = {name: summary(rows, name) for name in fields}
    for name, info in diagnostics.items():
        stats[name]['diagnostics'] = info.report()
    print(json.dumps(dict(external_units=args.units, method=method(False, grid_response), **stats), indent=2, allow_nan=False))
    return any(group['passed'] != len(rows) for group in stats.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    p = cmds.add_parser('prepare')
    p.add_argument('labels', type=Path)
    p.add_argument('output', type=Path)
    p = cmds.add_parser('predict')
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--grid-response', action='store_true',
                   help='Include motion of integration grids in analytical forces')
    p.add_argument('--fp64', action='store_true')
    p.add_argument('--fp64-start', choices=('minao', 'atom'),
                   help='Independent 165-cycle control with a prescribed starting guess')
    p.add_argument('--parts', type=int, default=1)
    p.add_argument('--part', type=int, default=0)
    p = cmds.add_parser('controls', help='Compare two cold FP64 starts without target labels')
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--minao', type=Path, nargs='+', required=True)
    p.add_argument('--atom', type=Path, nargs='+', required=True)
    p.add_argument('--grid-response', action='store_true')
    p = cmds.add_parser('audit', help='Compare FP64 controls and published labels by multiplicity')
    p.add_argument('--labels', type=Path, nargs='+', required=True)
    p.add_argument('--control', type=Path, nargs='+', required=True)
    p.add_argument('--grid-response', action='store_true')
    p.add_argument('--units', choices=UNITS, default='ase2014')
    p = cmds.add_parser('score')
    p.add_argument('labels', type=Path)
    p.add_argument('predictions', type=Path, nargs='+')
    p.add_argument('--grid-response', action='store_true',
                   help='Include motion of integration grids in analytical forces')
    p.add_argument('--control', type=Path, nargs='+')
    p.add_argument('--units', choices=UNITS, default='ase2014')
    p.add_argument('--details', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.labels, args.output)
    elif args.command == 'predict':
        if args.fp64_start and not args.fp64:
            parser.error('--fp64-start requires --fp64')
        if not 0 <= args.part < args.parts:
            parser.error('Expected 0 <= part < parts')
        return bool(predict(args))
    elif args.command == 'controls':
        return controls(args)
    elif args.command == 'audit':
        return audit(args)
    else:
        return score(args)


if __name__ == '__main__':
    raise SystemExit(main())
