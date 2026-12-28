# Licensed under the Apache License, Version 2.0.
"""Compare six MM fields at fixed geometry, varying the starting field.

Run one sample per slot. The CPU-only report compares the same target in
each pair of samples, separating repeats from changes of starting field.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from counterfactuals import CASES, compare, prepare
from packing import HARTREE_MEV, BOHR_ANGSTROM

SLOTS = range(12)
UNITS = ('energy_meV_atom', 'max_qm_meV_A', 'max_mm_meV_A')


def order(slot):
    """Balance position, initial field and every ordered transition twice."""
    if slot not in SLOTS:
        raise ValueError('Expected a slot from 0 through 11')
    start = slot // 2 + 3 * (slot % 2)
    direction = 1 if slot % 2 else -1
    return tuple(CASES[(start + direction * i) % 6] for i in (0, -1, 1, -2, 2, -3))


def save(directory, slot, mol, todo, results, build):
    """Check each result and store signed errors relative to the same FP64 files."""
    if not build.strip():
        raise ValueError('Missing build identifier')
    if tuple(key for key, _, _ in todo) != order(slot) or len(results) != len(CASES):
        raise ValueError('Incomplete or misordered field series')
    fingerprints, arrays = {}, {}
    valid = True
    for (key, env, path), result in zip(todo, results):
        digest = sha256(path.read_bytes())
        for a in (mol.atom_coords(), *env):
            digest.update(np.asarray(a, dtype='<f8').tobytes())
        fingerprints[key] = digest.hexdigest()
        score = compare(mol, env, result, path)
        valid &= score['ok']
        with np.load(path, allow_pickle=False) as ref:
            factor = -HARTREE_MEV / BOHR_ANGSTROM
            arrays[key + '_e'] = (float(result['energy']) - float(ref['e_tot'])) * HARTREE_MEV / mol.natm
            arrays[key + '_qm'] = (result['grad_qm'] - ref['g_qm']) * factor
            arrays[key + '_mm'] = (result['grad_mm'] - ref['g_mm']) * factor
            arrays[key + '_conv'] = bool(result['converged'])
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / f'order-{slot:02d}.npz').open('xb') as f:
        np.savez(f, slot=slot, fields=order(slot), inputs=json.dumps(fingerprints, sort_keys=True),
                 build=build, **arrays)
    return valid


def _errors(sample, key):
    e, qm, mm, conv = (sample[key + suffix] for suffix in ('_e', '_qm', '_mm', '_conv'))
    if (e.shape or conv.shape or conv.dtype != np.bool_ or
            any(a.ndim != 2 or a.shape[1] != 3 or not len(a) for a in (qm, mm)) or
            not all(np.isfinite(a).all() for a in (e, qm, mm))):
        raise ValueError(f'Invalid data for {key}')
    return (float(e), qm, mm), bool(conv)


def _peak(errors):
    return [float(np.max(np.abs(a))) for a in errors]


def _spread(rows):
    largest = dict.fromkeys(UNITS, 0.)
    exceed = 0
    worst = None
    for key, i, j, a, b in rows:
        de, dq, dm = _peak([x - y for x, y in zip(a, b)])
        if dq >= 5 or dm >= 5:
            exceed += 1
        if worst is None or max(dq, dm) > worst['delta_meV_A']:
            worst = dict(target=key, slots=[i, j], starts=[order(i)[0], order(j)[0]],
                         delta_meV_A=max(dq, dm), part='QM' if dq >= dm else 'MM')
        for k, value in zip(UNITS, (de, dq, dm)):
            largest[k] = max(largest[k], value)
    return dict(comparisons=len(rows), peak=largest, force_spread_at_least_5=exceed, worst=worst)


def report(directory):
    """Compare only identical targets. Pair spreads are diagnostics."""
    samples = {}
    identity = None
    passed = 0
    reference = []
    for slot in SLOTS:
        with np.load(directory / f'order-{slot:02d}.npz', allow_pickle=False) as z:
            if z['slot'].item() != slot or tuple(z['fields']) != order(slot):
                raise ValueError('Slot or field order mismatch')
            current = (z['build'].item(), z['inputs'].item())
            if identity is None:
                identity = current
            elif current != identity:
                raise ValueError('Mixed inputs, references or builds')
            for k in CASES:
                v, conv = _errors(z, k)
                if slot and any(a.shape != b.shape for a, b in zip(v[1:], samples[0, k][1:])):
                    raise ValueError(f'Inconsistent shape for {k}')
                samples[slot, k] = v
                de, dq, dm = _peak(v)
                reference.append([de, dq, dm])
                passed += int(conv and de < .15 and dq < 5 and dm < 5)
    same, changed = [], []
    for k in CASES:
        for i, j in combinations(SLOTS, 2):
            group = same if order(i)[0] == order(j)[0] else changed
            group.append((k, i, j, samples[i, k], samples[j, k]))
    return dict(build=identity[0], count=len(reference), passed=passed, ok=passed == len(reference),
                max_vs_fp64=dict(zip(UNITS, np.max(reference, axis=0).tolist())),
                same_start=_spread(same), different_start=_spread(changed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sample = sub.add_parser('sample')
    sample.add_argument('directory', type=Path)
    sample.add_argument('bundle', type=Path)
    sample.add_argument('references', type=Path)
    sample.add_argument('slot', type=int, choices=SLOTS)
    sample.add_argument('--displacement', type=int)
    sample.add_argument('--build', required=True, help='Release or private build identifier')
    sub.add_parser('report').add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.mode == 'sample':
        if (args.directory / f'order-{args.slot:02d}.npz').exists():
            raise FileExistsError('This slot already has results')
        from gpu4pyscf.dft.omol25 import evaluate_omol25_counterfactuals
        mol, todo = prepare(args.bundle, args.references, order(args.slot), args.displacement)
        for _, _, path in todo:
            if not path.is_file():
                raise FileNotFoundError(path)
        results = evaluate_omol25_counterfactuals(mol, [env for _, env, _ in todo])
        valid = save(args.directory, args.slot, mol, todo, results, args.build)
        outcome = dict(slot=args.slot, order=order(args.slot), ok=valid)
    else:
        outcome = report(args.directory)
    print(json.dumps(outcome, allow_nan=False))
    if not outcome['ok']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
