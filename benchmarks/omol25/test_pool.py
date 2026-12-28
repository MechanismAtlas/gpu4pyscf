# Licensed under the Apache License, Version 2.0.
"""Exercise dispatch and result integrity without a device or dataset."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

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
        self.assertEqual(pool.bucket(record(1, spin=3), 6)[0], 3)
        self.assertEqual(pool.bucket(dict(record(1), unrestricted_singlet=True), 6)[0], 3)
        self.assertEqual(pool.bucket(record(1, count=22, spin=3), 6)[0], 1)
        self.assertEqual(pool.bucket(record(1, count=12, element=6, spin=3), 6)[0], 1)
        self.assertEqual(pool.bucket(record(1, count=12, element=6), 6, True)[0], 2)
        self.assertEqual(pool.bucket(record(1, count=22), 6, True)[0], 1)
        self.assertEqual(pool.bucket(record(1, element=29, spin=3), 6)[0], 1)
        self.assertEqual(pool.bucket(record(1, spin=3), 1)[0], 1)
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

    def test_advance_while_another_tile_is_busy(self):
        # Hold one response while the other tile drains two windows.
        released = []

        class Ready:
            def send(self, g):
                self.request = g

            def recv(self):
                g = self.request
                if g == 'release':
                    released.append(self)
                    return 'released'
                return dict(id=g['id'], method='default', converged=False,
                            geometry_sha256=labels.fingerprint(g))

        slow, fast = Ready(), Ready()

        def finish(req, timeout):
            return [fast if fast in req else slow]

        rows = [record(i, 64) for i in range(5)]
        windows = [pool.plan(rows[:2], 1), pool.plan(rows[2:4], 1), pool.plan(rows[4:], 1)]
        with patch.object(pool, 'wait', side_effect=finish):
            out = list(pool.dispatch(windows, [[slow], [fast]], 0.))
        self.assertEqual([t['id'] for t in out], ['1', '2', '3', '4', '0'])
        self.assertEqual([t['tile'] for t in out], [1, 1, 1, 1, 0])
        self.assertEqual(released, [fast, slow])

    def test_stalled_worker_while_other_tile_advances(self):
        # The idle timeout never fires. The worker on tile zero has yet
        # to send its first result as tile one finishes its third request.
        slow, fast = Mock(), Mock()
        now = [0.]
        budgets = []

        def finish(req, timeout):
            budgets.append(timeout)
            now[0] += min(2., timeout)
            return [fast]

        def result():
            g = fast.send.call_args.args[0]
            return dict(id=g['id'], method='default', converged=False,
                        geometry_sha256=labels.fingerprint(g))

        fast.recv.side_effect = result
        windows = [pool.plan([record(i, 64) for i in range(6)], 1)]
        with patch.object(pool, 'wait', side_effect=finish), \
                patch.object(pool.time, 'monotonic', side_effect=lambda: now[0]):
            it = pool.dispatch(windows, [[slow], [fast]], 3600, request_timeout=5.)
            self.assertEqual([next(it)['id'] for _ in range(3)], ['1', '2', '3'])
            with self.assertRaisesRegex(TimeoutError, 'Tile 0 worker 0 .* during 0') as caught:
                next(it)
        # The reply on the second tile was readable at expiry.
        self.assertEqual(json.loads(str(caught.exception).split('Outstanding requests ')[1]),
                         [dict(tile=0, worker=0, id='0', seconds=5.)])
        self.assertEqual(budgets, [5., 3., 1.])
        self.assertEqual(fast.send.call_count, 3)

    def test_timed_ready_release_and_retirement(self):
        # Every control message gets a fresh interval, even when reusing
        # a pipe or switching from a pipe to a process sentinel.
        for stage, messages in [('ready', 0), ('release', 2), ('exit', 1)]:
            with self.subTest(stage=stage):
                now = [0.]
                pipes = [Mock(), Mock()] if stage == 'exit' else [Mock()]
                jobs = {p: Mock() for p in pipes}
                for p in pipes:
                    p.recv.return_value = 'ready'
                windows = [pool.plan([record(1, 64)], 1)]
                received = []

                def finish(req, timeout):
                    self.assertEqual(timeout, 5.)
                    now[0] += timeout
                    if len(received) == messages:
                        return []
                    received.append(req)
                    return req

                with patch.object(pool, 'wait', side_effect=finish), \
                        patch.object(pool.time, 'monotonic', side_effect=lambda: now[0]):
                    it = pool.dispatch(windows, [pipes], 3600, jobs=jobs,
                                       whole=True, request_timeout=5.)
                    if stage == 'release':
                        pipes[0].recv.side_effect = [
                            'ready', dict(id='1', method='default', converged=False,
                                          geometry_sha256=labels.fingerprint(record(1, 64)))]
                        self.assertEqual(next(it)['id'], '1')
                    rank = 1 if stage == 'exit' else 0
                    message = f'Tile 0 worker {rank} .* during {stage}'
                    with self.assertRaisesRegex(TimeoutError, message) as caught:
                        next(it)
                    outstanding = str(caught.exception).split('Outstanding requests ')[1]
                    self.assertEqual(json.loads(outstanding),
                                     [dict(tile=0, worker=rank, stage=stage, seconds=5.)])

    def test_both_requests_on_stalled_tile(self):
        pipes = [[Mock(), Mock()]]
        rows = [record(i, 2) for i in range(2)]
        with patch.object(pool, 'wait', return_value=[]), \
                patch.object(pool.time, 'monotonic', side_effect=[1., 1.5, 2., 6.]):
            it = pool.dispatch([pool.plan(rows, 2)], pipes, 3600, request_timeout=5.)
            with self.assertRaisesRegex(TimeoutError, 'Tile 0 worker 0 .* during 0') as caught:
                next(it)
        self.assertEqual(json.loads(str(caught.exception).split('Outstanding requests ')[1]),
                         [dict(tile=0, worker=0, id='0', seconds=5.),
                          dict(tile=0, worker=1, id='1', seconds=4.5)])

    def test_expired_request_already_ready(self):
        pipe = Mock()
        pipe.recv.side_effect = [
            dict(id='0', method='default', converged=False, geometry_sha256=labels.fingerprint(record(0))),
            'released']
        with patch.object(pool, 'wait', side_effect=lambda keys, timeout: keys) as wait, \
                patch.object(pool.time, 'monotonic', side_effect=[0., 6., 10., 16.]):
            out = list(pool.dispatch([pool.plan([record(0)], 1)], [[pipe]], 3600, request_timeout=5.))
        self.assertEqual([r['id'] for r in out], ['0'])
        self.assertEqual([c.kwargs['timeout'] for c in wait.call_args_list], [0., 0.])

    def test_bad_request_timeout(self):
        for value in (0., -1., float('inf'), float('nan')):
            self.args.request_timeout = value
            with self.assertRaisesRegex(ValueError, 'request timeout'):
                pool.run(self.args, worker=simulate)
            self.assertFalse(self.args.output.exists())

    def test_reject_invalid_first_window_before_start(self):
        for line in ('', json.dumps(dict(record(0), energy_eV=1.))):
            self.args.inputs.write_text(line)
            with self.assertRaises(ValueError):
                pool.run(self.args, worker=simulate)
            self.assertFalse(self.args.output.exists())

    def test_fill_tile_across_small_windows(self):
        # Each window contains only one record. A tile can still use
        # both workers when the memory class stays the same.
        windows = [pool.plan([record(i, 4)], 2) for i in range(2)]
        pipes = [[Mock(), Mock()]]
        with patch.object(pool, 'wait', return_value=[]):
            with self.assertRaises(TimeoutError):
                list(pool.dispatch(windows, pipes, 0.))
        for i, pipe in enumerate(pipes[0]):
            self.assertEqual(pipe.send.call_args.args[0]['id'], str(i))

    def test_reopen_unused_rank_after_window_change(self):
        # Start one light job, then one job that needs an entire tile.
        # The next window again supplies enough work for a second light job.
        windows = [pool.plan([record(0, 4)], 2), pool.plan([record(1, 64)], 2),
                   pool.plan([record(i, 4) for i in range(2, 6)], 2)]
        pipes = [[Mock(), Mock()], [Mock(), Mock()]]
        with patch.object(pool, 'wait', return_value=[]):
            with self.assertRaises(TimeoutError):
                list(pool.dispatch(windows, pipes, 0.))
        self.assertEqual(pipes[0][0].send.call_args.args[0]['id'], '0')
        self.assertEqual(pipes[1][0].send.call_args.args[0]['id'], '1')
        self.assertIsNotNone(pipes[0][1].send.call_args)
        self.assertEqual(pipes[0][1].send.call_args.args[0]['id'], '2')
        pipes[1][1].send.assert_not_called()

    def test_tile_limits_allow_for_setup(self):
        # 100 large jobs and 150 small ones. The small jobs account for
        # 120 of 680 cost units after allowing for per-frame work.
        q = {1: [(5_000_000_000, -i, {}) for i in range(100)],
             6: [(200_000_000, -i, {}) for i in range(150)]}
        original = {k: list(rows) for k, rows in q.items()}
        limits = pool.tile_limits(q, 12)
        self.assertEqual(sorted(limits), [1] * 9 + [6] * 3)
        self.assertEqual([i for i, k in enumerate(limits) if k == 6], [0, 1, 6])
        self.assertEqual(q, original)
        self.assertEqual(pool.tile_limits({6: q[6]}, 12), [6] * 12)

    def test_complete_shard_limits(self):
        # Three classes with work shares of 1 / 4, 1 / 2, 1 / 4.
        q = {k: [(50, i, {}) for i in range(n)]
             for k, n in ((1, 2), (2, 4), (4, 2))}
        self.assertEqual(sorted(pool.tile_limits(q, 8)), [1, 1, 2, 2, 2, 2, 4, 4])
        self.assertEqual(pool.tile_limits(q, 1), [4])
        self.assertEqual(pool.tile_limits({2: q[2]}, 4), [2] * 4)
        # A very rare class still gets a tile.
        q[6] = [(5, 0, {})]
        self.assertIn(6, pool.tile_limits(q, 3))

    def test_whole_tile_downgrade(self):
        self.args.window = 100
        self.args.tiles = 1
        inputs = [record(i, n) for i, n in enumerate([64, 43, 7, 7, 7, 7, 7, 43, 64])]
        with self.args.inputs.open('x') as fp:
            for row in inputs:
                labels.emit(fp, row)
        self.assertTrue(pool.run(self.args, worker=simulate))
        results = list(labels.records([self.args.output / 'predictions.jsonl']))
        self.assertEqual(len(results), len(inputs))
        self.assertEqual([r['limit'] for r in results], [4] * 5 + [2] * 2 + [1] * 2)
        self.assertEqual({r['id'] for r in results}, {g['id'] for g in inputs})
        stats = json.loads((self.args.output / 'summary.json').read_text())
        self.assertEqual(stats['launched_workers'], [4])
        self.assertAlmostEqual(stats['setup_s'] + stats['evaluation_wall_s'] +
                               stats['teardown_s'], stats['end_to_end_s'])

    def test_larger_future_window(self):
        # The first window only sees k=1. A later one needs k=4.
        self.args.window = 2
        inputs = [record(i, n) for i, n in enumerate([64, 65, 6, 6, 6, 43])]
        with self.args.inputs.open('x') as fp:
            for row in inputs:
                labels.emit(fp, row)
        self.assertTrue(pool.run(self.args, worker=simulate))
        stats = json.loads((self.args.output / 'summary.json').read_text())
        self.assertEqual(stats['attempted'], 6)
        self.assertEqual(stats['launched_workers'], [4, 4])
        self.assertEqual(stats['by_worker_limit'], {'1': 2, '2': 1, '4': 3})


    def test_duplicate_across_windows(self):
        self.args.tiles = self.args.workers = self.args.window = 1
        row = json.dumps(record(11)) + '\n'
        self.args.inputs.write_text(row + row)
        with self.assertRaisesRegex(ValueError, 'repeated id'):
            pool.run(self.args, worker=simulate)
        self.assertFalse((self.args.output / 'summary.json').exists())

    def test_corrupt_result_aborts(self):
        self.args.tiles = self.args.workers = 1
        self.args.inputs.write_text(json.dumps(record(0)) + '\n')
        with self.assertRaisesRegex(ValueError, 'Geometry'):
            pool.run(self.args, worker=corrupt)
        self.assertFalse((self.args.output / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
