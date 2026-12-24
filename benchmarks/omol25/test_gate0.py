# Licensed under the Apache License, Version 2.0.
"""Test the external parity audit using a known differentiable energy."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

import gate0
import labels


def write(path, rows):
    with path.open('w') as fp:
        for r in rows:
            labels.emit(fp, r)


def analytical(g):
    x = np.asarray(g['positions_A']) / labels.UNITS['cert'][1]
    v = x[0] - x[1]
    e = .5 * (v @ v) + np.sum(v**4)
    grad = v + 4. * v**3
    return dict(id=g['id'], geometry_sha256=labels.fingerprint(g), method='default',
                converged=True, energy_Ha=float(e), gradient_Ha_Bohr=[grad.tolist(), (-grad).tolist()])


class Gate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.input = root / 'geometry'
        self.target = root / 'labels'
        self.probes = root / 'samples'
        self.pred = root / 'predictions'
        self.geometries = [dict(id=str(i), numbers=[1, 1], charge=0, multiplicity=1,
                                positions_A=[[0., 0., 0.], [0., 0., x]])
                           for i, x in enumerate((.8, 1.2))]
        self.labels = []
        h, b = labels.UNITS['ase2014']
        for g in self.geometries:
            r = analytical(g)
            f = -np.array(r['gradient_Ha_Bohr']) * (h/b)
            self.labels.append(dict(g, energy_eV=r['energy_Ha'] * h, forces_eV_A=f.tolist()))
        write(self.input, self.geometries)
        write(self.target, self.labels)

    def simulate(self, cartesian=False):
        gate0.prepare(self.input, self.probes, cartesian)
        rows = list(labels.records([self.probes]))
        for r in rows:
            self.assertEqual(labels.geometry(r), r)
        return [analytical(x) for x in rows]

    def score(self, predictions, cartesian=False):
        write(self.pred, reversed(predictions))
        return gate0.score(self.target, [self.pred], cartesian)

    def test_force_convention(self):
        p = self.simulate()
        for fp64, name in ((False, 'grid'), (True, 'fp64-grid')):
            write(self.pred, [dict(x, method=name) for x in p])
            with self.assertRaises(ValueError):
                gate0.score(self.target, [self.pred], fp64=fp64)
            s, _ = gate0.score(self.target, [self.pred], fp64=fp64, grid_response=True)
            self.assertTrue(s['gate0_pass'] and s['absolute_pass'])
            self.assertEqual(s['method'], name)
        write(self.pred, p)
        with self.assertRaises(ValueError):
            gate0.score(self.target, [self.pred], grid_response=True)

    def test_component_check(self):
        p = self.simulate(True)
        self.assertEqual(len(p), 52)
        s, checks = self.score(p, True)
        self.assertTrue(s['gate0_pass'] and s['absolute_pass'])
        self.assertEqual(s['derivatives_tested'], 12)
        self.assertLess(s['max_error_Ha_Bohr'], 2.e-10)
        self.assertEqual(s['diagnostics']['compared_pairs'], 1)
        self.assertEqual(len(checks), 2)

    def test_sample_and_center_repeat(self):
        p = self.simulate()
        self.assertEqual(len(p), 12)
        s, _ = self.score(p)
        self.assertTrue(s['gate0_pass'] and s['absolute_pass'])
        p[1]['gradient_Ha_Bohr'][0][2] += .1
        s, rows = self.score(p)
        self.assertFalse(s['derivatives_pass'] or s['gate0_pass'])
        self.assertTrue(s['absolute_pass'])
        self.assertFalse(rows[0]['passed'])

    def test_absolute_and_relative_are_separate(self):
        p = self.simulate()
        for r in self.labels:
            r['energy_eV'] += .002
        write(self.target, self.labels)
        s, _ = self.score(p)
        self.assertFalse(s['absolute_pass'])
        self.assertTrue(s['relative_energy_pass'])
        self.labels[0]['energy_eV'] += .003
        write(self.target, self.labels)
        s, _ = self.score(p)
        self.assertFalse(s['relative_energy_pass'])

    def test_no_pairs_or_unconverged(self):
        p = self.simulate()
        p[3]['converged'] = False
        s, _ = self.score(p)
        self.assertEqual(s['derivatives_tested'], 1)
        self.assertEqual(s['derivatives_requested'], 2)
        self.assertFalse(s['gate0_pass'])
        p[3]['converged'] = True
        write(self.target, self.labels[:1])
        s, _ = self.score(p[:6])
        self.assertFalse(s['relative_energy_pass'])
        self.assertTrue(s['force_statistics_pass'] and s['derivatives_pass'])

    def test_bad_force_or_incomplete_record(self):
        p = self.simulate()
        self.labels[0]['forces_eV_A'][0][0] += .05
        write(self.target, self.labels)
        s, _ = self.score(p)
        self.assertFalse(s['force_statistics_pass'])
        with self.assertRaisesRegex(ValueError, 'Missing'):
            self.score(p[:-1])
        with self.assertRaisesRegex(ValueError, 'Geometry'):
            self.score([dict(p[0], geometry_sha256='wrong')] + p[1:])
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            self.score(p + [dict(p[0], id='extra')])

    def test_no_targets_on_worker(self):
        with self.assertRaisesRegex(ValueError, 'target'):
            gate0.prepare(self.target, self.probes, False)


if __name__ == '__main__':
    unittest.main()
