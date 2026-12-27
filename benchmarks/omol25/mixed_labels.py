# Licensed under the Apache License, Version 2.0.
"""Measure energy ordering when extending a set of published OMol25 labels.

Group by elemental composition, charge and spin state. Evaluate every pair
with both energies recalculated, and both ways of recalculating just one
member. No fitted offsets or target energies enter the prediction step.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path

import labels


def _ties(values):
    return sum(math.comb(n, 2) for n in Counter(values).values())


def _reversals(pairs):
    """Count strict order inversions in O(n log n), excluding either tie."""
    # Sort ties on the published side by the new energy so that they
    # never create an inversion. Count strictly larger preceding ranks
    # using a Fenwick tree over the new energies.
    ranks = sorted({new for old, new in pairs})
    counts = [0] * (len(ranks) + 1)
    inversions = 0
    for seen, (_, new) in enumerate(sorted(pairs)):
        rank = i = bisect_left(ranks, new) + 1
        inversions += seen
        while i:
            inversions -= counts[i]
            i -= i & -i
        i = rank
        while i < len(counts):
            counts[i] += 1
            i += i & -i
    return inversions


def _mixed_order(published, new):
    """Count crossings when replacing each published energy in turn."""
    ordered = sorted(published)
    changes = ties = 0
    for x, y in zip(published, new):
        if x == y:
            continue
        # Crossings lie strictly between the old and new energies.
        # The original record is excluded from the count at x.
        a, b = sorted((x, y))
        left = bisect_right(ordered, a)
        right = bisect_left(ordered, b)
        changes += right - left
        ties += left - bisect_left(ordered, a) + bisect_right(ordered, b) - right - 1
    return changes, ties


class _Totals:
    def __init__(self):
        self.n = self.reversals = self.ties = 0
        self.absolute = self.peak = 0

    def add(self, n, absolute, peak, reversals, ties):
        self.n += n
        self.absolute += absolute
        self.peak = max(peak, self.peak)
        self.reversals += reversals
        self.ties += ties

    def result(self):
        result = dict(comparisons=self.n, rank_reversals=self.reversals,
                      ties_only_one=self.ties)
        if self.n:
            result.update(gap_mae_meV=float(self.absolute / self.n),
                          gap_max_meV=float(self.peak))
        return result


def compare(groups):
    """Summarize (published, recalculated) energies in eV for each group."""
    both, mixed = _Totals(), _Totals()
    count = structures = 0
    for pairs in groups:
        n = len(pairs)
        if n < 2:
            continue
        count += 1
        structures += n
        published, new = zip(*pairs)
        errors = sorted(1000 * (b - a) for a, b in pairs)
        # In a sorted list item i is the larger error i times, and the
        # smaller error n-1-i times. The pair error is their difference.
        absolute = sum((2*i + 1 - n) * e for i, e in enumerate(errors))
        ties = _ties(published) + _ties(new) - 2 * _ties(pairs)
        both.add(math.comb(n, 2), absolute, errors[-1] - errors[0],
                 _reversals(pairs), ties)

        # Keeping one member fixed cancels its energy exactly. Each
        # recalculated label participates in n-1 directed comparisons.
        magnitudes = list(map(abs, errors))
        mixed.add(n * (n-1), (n-1) * sum(magnitudes), max(magnitudes),
                  *_mixed_order(published, new))

    return dict(groups_with_pairs=count, structures_with_pairs=structures,
                both_recalculated=both.result(), one_recalculated=mixed.result())


def audit(targets, predictions, *, fp64=False, grid_response=False, units='ase2014'):
    """Check identity and completeness before comparing the energy gaps."""
    expected = labels.method(fp64, grid_response)
    # Keep the reported floating-point numbers and conversion factor
    # exact through the subtractions, including tests for ties.
    hartree = Fraction(labels.UNITS[units][0])
    inputs = {}
    for row in labels.records(targets):
        g = labels.geometry(row)
        n = g['numbers']
        labels.vectors(row['forces_eV_A'], len(n))
        key = (tuple(sorted(n)), g['charge'], g['multiplicity'],
               g.get('unrestricted_singlet', False))
        inputs[g['id']] = (key, labels.fingerprint(g), Fraction(labels.scalar(row['energy_eV'])))
    count = len(inputs)
    groups = defaultdict(list)
    for row in labels.records(predictions):
        record = inputs.pop(row['id'], None)
        if record is None:
            raise ValueError(f"Unexpected prediction for {row['id']}")
        key, fingerprint, e = record
        if row['method'] != expected or row['geometry_sha256'] != fingerprint:
            raise ValueError(f"Wrong method or geometry for {row['id']}")
        if row['converged'] is not True:
            raise ValueError(f"Unconverged prediction for {row['id']}")
        labels.vectors(row['gradient_Ha_Bohr'], len(key[0]))
        groups[key].append((e, Fraction(labels.scalar(row['energy_Ha'])) * hartree))
    if inputs:
        raise ValueError(f"Missing predictions for {len(inputs)} structures")
    return dict(method=expected, external_units=units, structures=count,
                groups=len(groups), **compare(groups.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('targets', type=Path)
    parser.add_argument('predictions', type=Path, nargs='+')
    parser.add_argument('--fp64', action='store_true')
    parser.add_argument('--grid-response', action='store_true')
    parser.add_argument('--units', choices=labels.UNITS, default='ase2014')
    args = parser.parse_args()
    report = audit([args.targets], args.predictions, fp64=args.fp64,
                   grid_response=args.grid_response, units=args.units)
    print(json.dumps(report, indent=2, allow_nan=False))
