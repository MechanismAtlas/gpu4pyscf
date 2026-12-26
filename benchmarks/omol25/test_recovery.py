# Licensed under the Apache License, Version 2.0.
"""Exercise recovery of independent shards without a device or dataset."""

import json
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import labels
import pool
import recovery


def geometry(i):
    return dict(id=str(i), numbers=[1, 1], positions_A=[[0., 0., 0.], [0., .74 + i, 0.]],
                charge=0, multiplicity=1)


def simulate(pipe, tile, limit, *, crash=None):
    if crash == 'ready':
        os._exit(53)
    received = 0
    import time
    pipe.send('ready')
    while True:
        g = pipe.recv()
        if g is None:
            if crash == 'exit':
                os._exit(53)
            return
        if g == 'release':
            if crash == 'release':
                os._exit(53)
            pipe.send('released')
            continue
        received += 1
        if crash == 'second' and received == 2:
            os._exit(53)
        start = time.perf_counter()
        result = prediction(g)
        end = time.perf_counter()
        result.update(start=start, end=end, seconds=end-start)
        pipe.send(result)


def prediction(g):
    return dict(id=g['id'], method='default', converged=True, cycles=5, start=1., end=2.,
                tile=0, worker=0, limit=1, geometry_sha256=labels.fingerprint(g),
                energy_Ha=-1., gradient_Ha_Bohr=[[0., 0., 0.]] * 2)


class EngineFingerprint(unittest.TestCase):
    def test_detect_source_and_binary_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init = root / '__init__.py'
            init.write_text('')
            (root / 'lib').mkdir()
            lib = root / 'lib/gdft.so.2'
            lib.write_bytes(b'one')
            spec = SimpleNamespace(origin=str(init))
            with (patch.object(recovery.importlib.util, 'find_spec', return_value=spec),
                  patch.object(recovery.importlib.metadata, 'version', return_value='1.0')):
                original = recovery.implementation()
                (root / 'ignored.pyc').write_bytes(b'cached')
                self.assertEqual(recovery.implementation(), original)
                lib.write_bytes(b'two')
                self.assertNotEqual(recovery.implementation(), original)
                lib.write_bytes(b'one')
                init.write_text('new = 1')
                self.assertNotEqual(recovery.implementation(), original)


class Recovery(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.inputs = self.root / 'inputs'
        self.inputs.write_bytes(b''.join(recovery.encoded(geometry(i)) for i in range(6)))
        self.output = self.root / 'output'
        identity = patch.object(recovery, 'implementation', return_value='a'*64)
        identity.start()
        self.addCleanup(identity.stop)
        self.args = SimpleNamespace(tiles=1, workers=1, grid_response=False,
                                    checkpoint=True, window=16)

    def attempt(self, path, rows, suffix=b''):
        path = self.root / path
        path.mkdir()
        self.args.output = path
        prefix = recovery.checkpoint(self.args)
        with (path / 'predictions.jsonl').open('wb') as fp:
            for r in rows:
                item = dict(r, sha256=recovery.seal(prefix, r))
                fp.write(recovery.encoded(item))
            fp.write(suffix)
        return path

    def test_pool_journal(self):
        path = self.root / 'run'
        self.args.inputs = self.inputs
        self.args.output = path
        with patch.object(pool, 'dimensions', return_value=(1, 1)):
            self.assertFalse(pool.run(self.args, worker=simulate))
        stats = recovery.recover(self.inputs, [path], self.output, join=True)
        self.assertEqual(stats['accepted'], [6])
        with self.assertRaises(FileExistsError):
            recovery.recover(self.inputs, [path], self.output, join=True)
        rows = (path / 'predictions.jsonl').read_bytes().splitlines(True)
        (path / 'predictions.jsonl').write_bytes(b''.join(rows[:-1]))
        with self.assertRaisesRegex(ValueError, 'Summary'):
            recovery.recover(self.inputs, [path], self.root / 'truncated', join=False)
        self.assertFalse((self.root / 'truncated').exists())

    def test_interrupted_then_unconverged_then_complete(self):
        self.args.inputs = self.inputs
        first = self.attempt('one', [prediction(geometry(i)) for i in (5, 1)],
                             b'{"partial":true')
        second_inputs = self.root / 'retry'
        result = recovery.recover(self.inputs, [first], second_inputs, join=False)
        self.assertEqual(result['missing'], 4)
        self.assertEqual(result['incomplete_tails'], [1])
        self.assertEqual(list(labels.records([second_inputs])), [geometry(i) for i in (0, 2, 3, 4)])
        self.args.inputs = second_inputs
        rows = [prediction(geometry(i)) for i in (4, 0, 2, 3)]
        rows[1]['converged'] = False
        second = self.attempt('two', rows)
        with self.assertRaisesRegex(ValueError, 'Missing 1'):
            recovery.recover(self.inputs, [first, second], self.output, join=True)
        self.assertFalse(self.output.exists())
        third_inputs = self.root / 'last'
        recovery.recover(self.inputs, [first, second], third_inputs, join=False)
        self.assertEqual(list(labels.records([third_inputs])), [geometry(0)])
        self.args.inputs = third_inputs
        last = self.attempt('three', [prediction(geometry(0))])
        stats = recovery.recover(self.inputs, [first, second, last], self.output, join=True)
        self.assertEqual(stats['accepted'], [2, 3, 1])
        merged = list(labels.records([self.output]))
        self.assertEqual([r['source_attempt'] for r in merged], [3, 1, 2, 2, 2, 1])
        for i, item in enumerate(merged):
            self.assertIsNotNone(labels.values(geometry(i), item))
        with self.assertRaises(ValueError):
            recovery.recover(self.inputs, [last, first, second], self.root / 'out2', join=True)

    def test_identity_and_numeric_checks(self):
        self.args.inputs = self.inputs
        row = prediction(geometry(0))
        mutations = [dict(id='other'), dict(geometry_sha256='wrong'), dict(method='grid'),
                     dict(gradient_Ha_Bohr=[[1., 2., 3.]]), dict(worker=1), dict(cycles=0),
                     dict(worker=False), dict(start=True), dict(tile=0.), dict(limit=True)]
        for i, changes in enumerate(mutations):
            with self.subTest(i=i):
                path = self.attempt(str(i), [dict(row, **changes)])
                with self.assertRaises(ValueError):
                    recovery.recover(self.inputs, [path], self.output, join=False)
                self.assertFalse(self.output.exists())
        duplicate = self.attempt('dup', [row, row])
        with self.assertRaisesRegex(ValueError, 'repeated'):
            recovery.recover(self.inputs, [duplicate], self.output, join=False)
        source = self.attempt('corrupt', [row]) / 'predictions.jsonl'
        raw = json.loads(source.read_bytes())
        raw['energy_Ha'] += .0001
        source.write_bytes(recovery.encoded(raw))
        with self.assertRaisesRegex(ValueError, 'Damaged'):
            recovery.recover(self.inputs, [source.parent], self.output, join=False)
        source.write_bytes(b'{"bad"\n')
        with self.assertRaises(json.JSONDecodeError):
            recovery.recover(self.inputs, [source.parent], self.output, join=False)
        self.assertFalse(self.output.exists())

    def test_no_output_retry_and_summary_validation(self):
        self.args.inputs = self.inputs
        path = self.attempt('setup', [])
        (path / 'predictions.jsonl').unlink()
        stats = recovery.recover(self.inputs, [path], self.root / 'pending', join=False)
        self.assertEqual(stats['missing'], 6)
        self.assertEqual((self.root / 'pending').read_bytes(), self.inputs.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Repeated attempt'):
            recovery.recover(self.inputs, [path, path], self.output, join=False)
        for invalid in (None, [], {}, dict(attempted=True, converged=0)):
            (path / 'summary.json').write_bytes(recovery.encoded(invalid))
            with self.assertRaisesRegex(ValueError, 'Invalid summary'):
                recovery.recover(self.inputs, [path], self.output, join=False)
        self.assertFalse(self.output.exists())

    def test_checkpoint_types(self):
        self.args.inputs = self.inputs
        path = self.attempt('meta', [])
        meta = path / 'checkpoint.json'
        original = json.loads(meta.read_bytes())
        for key, value in (('version', True), ('tiles', True), ('workers', 1.),
                           ('engine', ''), ('method', 'fp64')):
            meta.write_bytes(recovery.encoded(dict(original, **{key: value})))
            with self.assertRaisesRegex(ValueError, 'Invalid checkpoint'):
                recovery.recover(self.inputs, [path], self.output, join=False)
        self.assertFalse(self.output.exists())

    def test_worker_loss(self):
        # A completed row is useful even if the worker later exits abnormally.
        alive = {p.pid for p in mp.active_children()}
        self.args.window = 2
        with patch.object(pool, 'dimensions', return_value=(1, 1)):
            for failure, count in (('ready', 0), ('second', 1), ('release', 6), ('exit', 6)):
                with self.subTest(failure=failure):
                    path = self.root / failure
                    self.args.inputs = self.inputs
                    self.args.output = path
                    with self.assertRaisesRegex(RuntimeError, 'Lost tile|Worker exit'):
                        pool.run(self.args, worker=partial(simulate, crash=failure))
                    self.assertFalse((path / 'summary.json').exists())
                    paths = [path]
                    pending = self.root / (failure + '.retry')
                    scan = recovery.recover(self.inputs, paths, pending, join=False)
                    self.assertEqual(scan['accepted'], [count])
                    self.assertEqual(scan['missing'], 6 - count)
                    done = self.root / (failure + '.join')
                    if count != 6:
                        with self.assertRaisesRegex(ValueError, 'Missing'):
                            recovery.recover(self.inputs, paths, done, join=True)
                        self.assertFalse(done.exists())
                        self.args.inputs = pending
                        self.args.output = self.root / (failure + '.later')
                        self.assertFalse(pool.run(self.args, worker=simulate))
                        paths.append(self.args.output)
                    scan = recovery.recover(self.inputs, paths, done, join=True)
                    self.assertEqual(sum(scan['accepted']), 6)
                    self.assertEqual([r['id'] for r in labels.records([done])],
                                     [str(i) for i in range(6)])
                    self.assertFalse({p.pid for p in mp.active_children()} - alive)

    def test_malformed_fields_and_array_elements(self):
        self.args.inputs = self.inputs
        g = geometry(0)
        for i, key in enumerate(('gradient_Ha_Bohr', 'energy_Ha', 'geometry_sha256', 'tile')):
            row = prediction(g)
            del row[key]
            path = self.attempt('missing' + str(i), [row])
            with self.assertRaises(ValueError):
                recovery.recover(self.inputs, [path], self.output, join=False)
        for i, bad in enumerate((True, None, '0.0')):
            row = prediction(g)
            row['gradient_Ha_Bohr'][0][0] = bad
            path = self.attempt('invalid' + str(i), [row])
            with self.assertRaises(ValueError):
                recovery.recover(self.inputs, [path], self.output, join=False)
        path = self.attempt('corrupt', [prediction(g)])
        f = path / 'predictions.jsonl'
        data = f.read_bytes()
        for token in (b'NaN', b'Infinity', b'-Infinity', b'1e999', b'-9,"energy_Ha":-1.0'):
            f.write_bytes(data.replace(b'"energy_Ha":-1.0', b'"energy_Ha":' + token))
            with self.assertRaises(ValueError):
                recovery.recover(self.inputs, [path], self.output, join=False)
        f.write_bytes(data)
        meta = path / 'checkpoint.json'
        original = meta.read_bytes()
        meta.write_bytes(b'{"version":2,' + original[1:])
        with self.assertRaisesRegex(ValueError, 'Repeated JSON'):
            recovery.recover(self.inputs, [path], self.output, join=False)
        meta.write_bytes(original)
        self.inputs.write_bytes(b'{"id":"different",' + self.inputs.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, 'Repeated JSON'):
            recovery.recover(self.inputs, [path], self.output, join=False)
        self.assertFalse(self.output.exists())

    def test_duplicate_input_across_windows(self):
        self.args.inputs = self.inputs
        self.args.output = self.root / 'dups'
        self.args.window = 2
        with self.inputs.open('ab') as fp:
            fp.write(recovery.encoded(geometry(0)))
        with patch.object(pool, 'dimensions', return_value=(1, 1)):
            with self.assertRaisesRegex(ValueError, 'repeated id'):
                pool.run(self.args, worker=simulate)
        self.assertFalse((self.args.output / 'summary.json').exists())
        with self.assertRaisesRegex(ValueError, 'repeated input id'):
            recovery.recover(self.inputs, [self.args.output], self.output, join=False)
        self.assertFalse(self.output.exists())

    def test_processing_chain(self):
        self.args.inputs = self.inputs
        path = self.attempt('one', [prediction(geometry(0))])
        for i, (grid, engine) in enumerate(((True, 'a'*64), (False, 'b'*64))):
            self.args.grid_response = grid
            with patch.object(recovery, 'implementation', return_value=engine):
                changed = self.attempt(str(i), [])
            with self.assertRaisesRegex(ValueError, 'implementation'):
                recovery.recover(self.inputs, [path, changed], self.output, join=False)
        self.inputs.write_bytes(self.inputs.read_bytes() + recovery.encoded(geometry(9)))
        with self.assertRaisesRegex(ValueError, 'Input file'):
            recovery.recover(self.inputs, [path], self.output, join=False)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
