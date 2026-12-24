# Licensed under the Apache License, Version 2.0.
"""Exercise dispatch and result integrity without a device or dataset."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import labels
import pool


def record(i, count=2, element=1, spin=1):
    charge = (count * element - spin + 1) % 2
    return dict(id=str(i), numbers=[element] * count, charge=charge, multiplicity=spin,
                positions_A=[[0., 0., j + i * .01] for j in range(count)])


def simulate(pipe, tile, limit):
    """Report one unconverged record and vary worker response order."""
    pipe.send('ready')
    while True:
        row = pipe.recv()
        if row is None:
            return
        if row == 'release':
            pipe.send('released')
            continue
        start = time.perf_counter()
        i = int(row['id'])
        time.sleep(.0005 * (i % 5))
        result = dict(id=row['id'], method='default', converged=i != 4,
                      geometry_sha256=labels.fingerprint(row), start=start,
                      end=time.perf_counter())
        if result['converged']:
            result.update(energy_Ha=-1., gradient_Ha_Bohr=[[0., 0., 0.]] * len(row['numbers']))
        pipe.send(result)


def corrupt(pipe, tile, limit):
    pipe.send('ready')
    g = pipe.recv()
    pipe.send(dict(id=g['id'], method='default', geometry_sha256='wrong', converged=False))


class Dispatch(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        path = Path(root.name)
        self.args = SimpleNamespace(inputs=path / 'input.jsonl', output=path / 'measure',
                                    workers=4, tiles=2, window=19)
        dims = patch.object(pool, 'dimensions', return_value=(20, 40))
        dims.start()
        self.addCleanup(dims.stop)

    def test_capacity(self):
        for n, limit in ((21, 6), (22, 4), (42, 4), (43, 2), (63, 2), (64, 1)):
            self.assertEqual(pool.bucket(record(0, n), 6)[0], limit)
            self.assertLessEqual(pool.bucket(record(0, n), 2)[0], 2)
        self.assertEqual(pool.bucket(record(1, spin=3), 6)[0], 1)
        self.assertEqual(pool.bucket(dict(record(1), unrestricted_singlet=True), 6)[0], 1)
        self.assertEqual(pool.bucket(record(2, element=26), 6)[0], 1)
        self.assertEqual(pool.bucket(record(3, count=12, element=8), 6)[0], 4)
        with patch.object(pool, 'dimensions', return_value=(22, 40)):
            self.assertEqual(pool.bucket(record(1, 21), 6)[0], 4)
        with patch.object(pool, 'dimensions', return_value=(20, 41)):
            self.assertEqual(pool.bucket(record(1, 21), 6)[0], 4)

    def test_order_and_blinding(self):
        q = pool.plan([record(4), record(1, 6), record(2, 6)], 2)[2]
        self.assertEqual([q.pop()[2]['id'] for _ in range(3)], ['1', '2', '4'])
        with self.assertRaises(ValueError):
            pool.plan([dict(record(0), energy_eV=-7.)], 2)

    def test_windows_and_exclusivity(self):
        inputs = [record(i, (4, 6, 8, 43, 4, 64, 6)[i % 7]) for i in range(41)]
        with self.args.inputs.open('x') as fp:
            for row in inputs:
                labels.emit(fp, row)
        self.assertTrue(pool.run(self.args, worker=simulate))
        stats = json.loads((self.args.output / 'summary.json').read_text())
        self.assertEqual(stats['attempted'], 41)
        self.assertEqual(stats['converged'], 40)
        self.assertLessEqual(stats['evaluation_wall_s'], stats['end_to_end_s'])
        self.assertAlmostEqual(stats['end_to_end_converged_per_hour'],
                               3600 * 40 / stats['end_to_end_s'])
        results = list(labels.records([self.args.output / 'predictions.jsonl']))
        self.assertEqual({row['id'] for row in inputs}, {r['id'] for r in results})
        for r in results:
            g = inputs[int(r['id'])]
            self.assertEqual(r['converged'], labels.values(g, r) is not None)
            self.assertEqual(r['limit'], pool.bucket(g, self.args.workers)[0])
            self.assertTrue(0 <= r['worker'] < r['limit'])
            for other in results:
                if (other is not r and other['tile'] == r['tile'] and
                        r['start'] <= other['start'] < r['end']):
                    self.assertEqual(r['limit'], other['limit'])
                    self.assertNotEqual(r['worker'], other['worker'])

    def test_corrupt_result_aborts(self):
        self.args.tiles = self.args.workers = 1
        self.args.inputs.write_text(json.dumps(record(0)) + '\n')
        with self.assertRaisesRegex(ValueError, 'Geometry'):
            pool.run(self.args, worker=corrupt)
        self.assertFalse((self.args.output / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
