# Licensed under the Apache License, Version 2.0.
"""Check OMol25 relative energies, force statistics and energy derivatives.

Generate independent input geometries before scoring. Only the local scoring
step needs labels. A directional check samples a derivative at each geometry.
Use --cartesian on both commands to test every component.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import labels


STEP = 8.e-4  # Bohr
OFFSETS = (-1., 1., -.5, .5)


def directions(g, cartesian):
    shape = len(g['numbers']), 3
    if cartesian:
        for i in range(3 * shape[0]):
            u = np.zeros(shape)
            u.flat[i] = 1.
            yield u
    else:
        # Seed from the input alone, independent of label, SCF and record order.
        rng = np.random.Generator(np.random.PCG64(int(labels.fingerprint(g)[:16], 16)))
        u = rng.standard_normal(shape)
        if len(u) > 1:
            u -= u.mean(axis=0)
        yield u / np.linalg.norm(u)


def probes(g, cartesian):
    yield g
    yield dict(g, id=g['id'] + '/repeat')
    xyz = np.asarray(g['positions_A'])
    for i, u in enumerate(directions(g, cartesian)):
        for j, offset in enumerate(OFFSETS):
            pos = xyz + offset * STEP * labels.UNITS['cert'][1] * u
            yield dict(g, id=f"{g['id']}/fd/{i}/{j}", positions_A=pos.tolist())


def prepare(inputs, output, cartesian):
    seen = set()
    with output.open('x') as fp:
        for row in labels.records([inputs]):
            g = labels.geometry(row)
            if g.keys() != row.keys():
                raise ValueError('Remove target data with labels.py prepare')
            for probe in probes(g, cartesian):
                if probe['id'] in seen:
                    raise ValueError('Input ID collides with a derivative probe')
                seen.add(probe['id'])
                labels.emit(fp, probe)


def check_derivatives(g, values, cartesian):
    base, repeat = values[:2]
    count = 0
    worst = None
    peak = None
    for i, u in enumerate(directions(g, cartesian)):
        displaced = values[2+4*i:6+4*i]
        if base is None or repeat is None or None in displaced:
            continue
        minus, plus, half_minus, half_plus = [v[0] for v in displaced]
        full = (plus - minus) / (2 * STEP)
        half = (half_plus - half_minus) / STEP
        extrapolated = (4 * half - full) / 3
        # Require both independent evaluations of the center to agree.
        err = max(abs(extrapolated - float((v[1] * u).sum())) for v in (base, repeat))
        if not np.isfinite(err):
            raise ValueError('Nonfinite derivative error')
        if worst is None or err > worst:
            worst, peak = err, i
        count += 1
    total = (len(values) - 2) // 4
    return dict(id=g['id'], tested=count, requested=total, worst_index=peak,
                max_error_Ha_Bohr=worst,
                center_repeat_Ha=abs(base[0] - repeat[0]) if base and repeat else None,
                passed=count == total and worst is not None and worst < 1.e-5)


def score(targets, predictions, cartesian=False, fp64=False, units='ase2014',
          grid_response=False):
    method = labels.method(fp64, grid_response)
    pred = {r['id']: r for r in labels.records(predictions)}
    diagnostics = defaultdict(labels.Diagnostics)
    rows, checks = [], []
    for target in labels.records([targets]):
        g = labels.geometry(target)
        values = []
        for probe in probes(g, cartesian):
            key = probe['id']
            p = pred.pop(key, None)
            if p is None or p['method'] != method:
                raise ValueError(f'Missing prediction or wrong method for {key}')
            values.append(labels.values(probe, p))
            if probe is g:
                rows.append(labels.compare(target, p, units, diagnostics=diagnostics))
        checks.append(check_derivatives(g, values, cartesian))
    if pred:
        raise ValueError('Unmatched predictions')
    stats = labels.summary(rows, 'labels')
    metrics = diagnostics['labels'].report()
    complete = stats['compared'] == stats['total']
    energy = (complete and metrics['compared_pairs'] == metrics['total_pairs'] > 0
              and metrics['relative_mae_meV_atom'] < .15
              and metrics['relative_max_meV_atom'] < .5)
    force = (complete and metrics['force_mae_meV_A'] < 5.
             and metrics['force_p99_meV_A'] < 15.)
    derivatives = all(row['passed'] for row in checks)
    absolute = stats['passed'] == stats['total']
    result = dict(method=method, external_units=units,
                  step_Bohr=STEP, directions='cartesian' if cartesian else 'sampled',
                  absolute=stats, diagnostics=metrics,
                  derivatives_tested=sum(c['tested'] for c in checks),
                  derivatives_requested=sum(c['requested'] for c in checks),
                  max_error_Ha_Bohr=max((c['max_error_Ha_Bohr'] for c in checks
                                         if c['tested']), default=None),
                  relative_energy_pass=energy, force_statistics_pass=force,
                  derivatives_pass=derivatives, absolute_pass=absolute,
                  gate0_pass=energy and force and derivatives)
    return result, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--cartesian', action='store_true')
    p = commands.add_parser('score')
    p.add_argument('targets', type=Path)
    p.add_argument('predictions', type=Path, nargs='+')
    p.add_argument('--cartesian', action='store_true')
    p.add_argument('--grid-response', action='store_true',
                   help='Include motion of integration grids in analytical forces')
    p.add_argument('--fp64', action='store_true')
    p.add_argument('--units', choices=labels.UNITS, default='ase2014')
    p.add_argument('--details', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.inputs, args.output, args.cartesian)
        return 0
    result, checks = score(args.targets, args.predictions, args.cartesian, args.fp64,
                           args.units, args.grid_response)
    if args.details:
        with args.details.open('x') as fp:
            for row in checks:
                labels.emit(fp, row)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not (result['gate0_pass'] and result['absolute_pass']))


if __name__ == '__main__':
    raise SystemExit(main())
