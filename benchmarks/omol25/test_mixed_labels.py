# Licensed under the Apache License, Version 2.0.
"""Independent small-pair oracle and input alignment tests."""
import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest

import labels
import mixed_labels


def brute_force(groups, mixed):
    flips = ties = 0
    errors = []
    for group in groups:
        pairs = itertools.permutations(group, 2) if mixed else itertools.combinations(group, 2)
        for (a, b), (x, y) in pairs:
            old, new = a - x, b - (x if mixed else y)
            flips += int(old * new < 0)
            ties += int((old == 0) != (new == 0))
            errors.append(1000 * abs(old - new))
    out = dict(rank_reversals=flips, ties_only_one=ties, comparisons=len(errors))
    if errors:
        out.update(gap_mae_meV=sum(errors) / len(errors), gap_max_meV=max(errors))
    return out


class Mixing(unittest.TestCase):
    def test_constant_offset_can_reverse_mixed_pairs(self):
        d = mixed_labels.compare([[(0, 2), (1, 3)]])
        self.assertEqual(d['both_recalculated']['gap_max_meV'], 0)
        self.assertEqual(d['both_recalculated']['rank_reversals'], 0)
        self.assertEqual(d['one_recalculated']['rank_reversals'], 1)
        self.assertEqual(d['one_recalculated']['comparisons'], 2)
        self.assertEqual(d['one_recalculated']['gap_mae_meV'], 2000)

    def test_all_pair_counts_and_ties(self):
        rng = random.Random(10)
        for _ in range(80):
            groups = [[(rng.randint(-4, 3), rng.randint(-4, 3)) for _ in range(n)]
                      for n in (0, 1, 2, 4, 7, 18, 45)]
            out = mixed_labels.compare(groups)
            self.assertEqual(out['both_recalculated'], brute_force(groups, False))
            self.assertEqual(out['one_recalculated'], brute_force(groups, True))
            self.assertEqual(out['groups_with_pairs'], 5)
            self.assertEqual(out['structures_with_pairs'], 76)

    def test_many_equal_energies(self):
        d = mixed_labels.compare([[(10, 10)] * 5000])
        for name, count in [('one_recalculated', 24_995_000),
                            ('both_recalculated', 12_497_500)]:
            self.assertEqual(d[name]['comparisons'], count)
            self.assertEqual(d[name]['ties_only_one'], 0)
            self.assertEqual(d[name]['gap_max_meV'], 0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.input = root / 'targets'
        self.outputs = [root / 'a', root / 'b']
        self.preds = []
        with self.input.open('w') as fp:
            for i in range(5):
                g = dict(id=str(i), numbers=[1, 3] if i else [3, 1],
                         charge=2 if i == 2 else 0, multiplicity=3 if i == 3 else 1,
                         positions_A=[[0., 0., 0.], [0., 0., i+1.]])
                if i == 4:
                    g['unrestricted_singlet'] = True
                forces = [[0.] * 3] * 2
                labels.emit(fp, dict(g, energy_eV=-labels.UNITS['ase2014'][0]*(i+1),
                                     forces_eV_A=forces))
                self.preds.append(dict(id=str(i), method='default', converged=True,
                                       energy_Ha=-float(i+1), gradient_Ha_Bohr=forces,
                                       geometry_sha256=labels.fingerprint(g)))

    def check(self, rows, **kw):
        for f, part in zip(self.outputs, (rows[::2], rows[1::2])):
            f.write_text(''.join(json.dumps(x) + '\n' for x in part))
        return mixed_labels.audit([self.input], self.outputs, **kw)

    def test_strata_and_prediction_order(self):
        d = self.check(self.preds[::-1])
        self.assertEqual(d['structures'], 5)
        self.assertEqual(d['groups'], 4)
        self.assertEqual(d['structures_with_pairs'], 2)
        self.assertEqual(d['one_recalculated']['comparisons'], 2)
        self.assertEqual(d['one_recalculated']['gap_max_meV'], 0)
        converted = self.check(self.preds, units='cert')
        self.assertGreater(converted['one_recalculated']['gap_max_meV'], 0)
        alt = [dict(p, method='fp64-grid') for p in self.preds]
        self.assertEqual(self.check(alt, fp64=True, grid_response=True)['groups'], 4)

    def test_detect_incomplete_and_incompatible(self):
        bad = [self.preds[1:], self.preds + self.preds[:1]]
        for changes in (dict(id='extra'), dict(converged=False), dict(method='fp64'),
                        dict(geometry_sha256='incorrect'), dict(energy_Ha=float('nan')),
                        dict(gradient_Ha_Bohr=[[0., 0., 0.]])):
            bad.append([dict(self.preds[0], **changes)] + self.preds[1:])
        for i, values in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.check(values)


if __name__ == '__main__':
    unittest.main()
