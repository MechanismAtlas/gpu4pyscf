# Licensed under the Apache License, Version 2.0.
"""Test preflight checks on synthetic orbitals without a GPU or network."""

import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec('pyscf'), 'requires PySCF')
class BasisCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import basis_check
        cls.check = basis_check

    def test_equivalent_subspaces(self):
        a = [[0, [1., 1.]], [0, [.4, 1.]], [1, [.5, 1.]]]
        b = [[0, [1., 1.], [.4, .2]], [0, [1., -.2], [.4, 1.]], [1, [.5, -1.]]]
        n, m, overlap = self.check.orbital_overlap('He', a, b)
        self.assertEqual(n, m)
        self.assertAlmostEqual(overlap, 1., places=12)

    def test_same_count_different_shell(self):
        a = [[3, [.6, 1.]]]
        b = [[3, [1., .5], [.3, .5]]]
        n, m, overlap = self.check.orbital_overlap('He', a, b)
        self.assertEqual(n, m)
        self.assertLess(overlap, .999)

    def test_dimension_change(self):
        a = [[0, [.5, 1.]]]
        b = [[1, [.5, 1.]]]
        self.assertEqual(self.check.orbital_overlap('He', a, b), (1, 3, 0.))

    def test_reject_foreign_file(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'invalid.bas'
            p.write_text('$DATA')
            with self.assertRaisesRegex(ValueError, 'pinned'):
                self.check.reference(p)


if __name__ == '__main__':
    unittest.main()
