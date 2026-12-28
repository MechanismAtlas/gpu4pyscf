# Licensed under the Apache License, Version 2.0.
"""CPU checks of the order design and signed QM/MM comparison."""
from collections import Counter
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import field_order as fo


class FieldOrder(unittest.TestCase):
    def test_balance(self):
        orders = [fo.order(i) for i in fo.SLOTS]
        for seq in orders:
            self.assertCountEqual(seq, fo.CASES)
        counts = Counter(fo.CASES * 2)
        for col in zip(*orders):
            self.assertEqual(Counter(col), counts)
        pairs = Counter(list(permutations(fo.CASES, 2)) * 2)
        self.assertEqual(Counter((seq[0], k) for seq in orders for k in seq[1:]), pairs)
        self.assertEqual(Counter(pair for seq in orders for pair in zip(seq, seq[1:])), pairs)
        for i in (-1, 12):
            with self.assertRaises(ValueError):
                fo.order(i)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mol = SimpleNamespace(natm=2, atom_coords=lambda: np.zeros((2, 3)))
        self.todo = {}
        for i, key in enumerate(fo.CASES):
            q = np.ones(2 + i)
            path = self.root / (key + '.npz')
            self.todo[key] = (key, (np.zeros((len(q), 3)), q), path)
            np.savez(path, e_tot=-1., g_qm=np.zeros((2, 3)), g_mm=np.zeros((len(q), 3)),
                     mm_charges=q)

    def populate(self, failed=False):
        for slot in fo.SLOTS:
            keys = fo.order(slot)
            todo = [self.todo[k] for k in keys]
            results = []
            for i, (key, (xyz, _), _) in enumerate(todo):
                g, m = np.zeros((2, 3)), np.zeros_like(xyz)
                if key == 'quad':
                    g[1, 2] = (3. if keys[0] == 'alt' else -3.) * fo.BOHR_ANGSTROM / fo.HARTREE_MEV
                if key == 'local':
                    m[0, 2] = (slot % 2) * fo.BOHR_ANGSTROM / fo.HARTREE_MEV
                results.append(dict(grad_qm=g, grad_mm=m, energy=-1.,
                                    converged=not (failed and slot == 0 and i == 1)))
            saved = fo.save(self.root, slot, self.mol, todo, results, 'test')
            self.assertEqual(saved, not (failed and slot == 0))

    def test_signed_spread(self):
        self.populate()
        scores = fo.report(self.root)
        self.assertTrue(scores['ok'])
        self.assertEqual(scores['passed'], 72)
        self.assertAlmostEqual(scores['max_vs_fp64']['max_qm_meV_A'], 3.)
        repeat, changed = scores['same_start'], scores['different_start']
        self.assertEqual(repeat['comparisons'], 36)
        self.assertEqual(changed['comparisons'], 360)
        self.assertEqual(repeat['peak']['max_qm_meV_A'], 0.)
        self.assertAlmostEqual(repeat['peak']['max_mm_meV_A'], 1.)
        self.assertAlmostEqual(changed['peak']['max_qm_meV_A'], 6.)
        self.assertEqual(changed['force_spread_at_least_5'], 20)
        self.assertEqual(changed['worst']['target'], 'quad')
        with self.assertRaises(FileExistsError):
            self.populate()

    def test_reject_incomplete_and_inconsistent_inputs(self):
        with self.assertRaises(FileNotFoundError):
            fo.report(self.root)
        with self.assertRaises(ValueError):
            fo.save(self.root, 2, self.mol, [], [], 'test')
        self.populate(failed=True)
        self.assertEqual(fo.report(self.root)['passed'], 71)
        path = self.root / 'order-03.npz'
        with np.load(path, allow_pickle=False) as z:
            valid = dict(z)
        for k, x in [('inputs', '{}'), ('build', 'other'), ('slot', 7),
                     ('fields', list(fo.order(0))), ('native_e', np.inf),
                     ('native_qm', np.full((2, 3), np.nan)), ('vac_mm', np.zeros((1, 3))),
                     ('half_conv', 'False')]:
            np.savez(path, **dict(valid, **{k: x}))
            with self.subTest(field=k), self.assertRaises(ValueError):
                fo.report(self.root)


if __name__ == '__main__':
    unittest.main()
